"""Run interactive benchmark tasks through the shared memory/context/agent boundaries."""

import argparse
import gzip
import json
from pathlib import Path
import sys

from memory_system.reasoningbank.system import ReasoningBankSystem
from memory_system.reasoningbank.retrieval import BgeM3
from .agents import HttpAgentClient
from .benchmark_agent_data import DATA, get_raw, iter_cases, task_input
from .benchmark_agent_envs import LocalSweSession, WebArenaSession, checked
from .benchmark_native import locked, make_chat, read_json, write_trace
from .context import ContextPipeline
from .credentials import read_key
from .records import ContextPolicy, ContextSeed, Query, plain, ref, restore_decision
from .stages import build_checkpoint, native_rank, retrieve_snapshot


class RetryingTaskModel:
    """Retry one transport/service failure with the identical request, retaining both calls."""

    def __init__(self, model):
        self.model, self.calls, self.config = model, model.calls, model.config

    def invoke(self, payload):
        try:
            return self.model.invoke(payload)
        except RuntimeError as exc:
            if not str(exc).startswith(("curl:", "HTTP 500:", "HTTP 502:", "HTTP 503:", "HTTP 504:")):
                raise
            self.calls[-1]["model_retries"] = 1
            return self.model.invoke(payload)


def run(args):
    with locked(args.bank):
        return _run(args)


def _run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    session = None
    try:
        raw = get_raw(args.data_dir, args.benchmark, args.case_id)
        case = task_input(raw, args.benchmark)
        config = read_json(args.config)
        (root / "task-input.json").write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
        bank_dir = args.bank.resolve()
        bank_dir.mkdir(parents=True, exist_ok=True)
        memory = ReasoningBankSystem(bank_dir, BgeM3(read_key(interactive=False)))
        memory.write([])
        bank_rows = [json.loads(line) for line in memory.path.read_text().splitlines() if line.strip()]
        memory_id = f"{args.benchmark}:{case['id']}"
        if any(row["task_id"] == memory_id for row in bank_rows):
            raise ValueError("This task is already in the bank. Use a fresh bank to avoid same-task leakage.")
        query = Query(memory_id, case["question"])
        checkpoint = build_checkpoint(memory, [], query, 1)
        retrieval = retrieve_snapshot(checkpoint.candidates, native_rank(checkpoint.candidates, 1), 1)
        if args.benchmark == "swebench":
            if not args.repo_dir:
                raise ValueError("Local SWE-bench requires --repo-dir and a task-specific --python environment")
            session = LocalSweSession(case, root, args.repo_dir, args.python)
        else:
            session = WebArenaSession(case, root, args.upstream, args.seed)
        messages = [{"role": "system", "content": session.instruction}]
        initial = getattr(session, "initial", None)
        seed = ContextSeed("Retrieved reasoning memories:\n", "\n\nTask:\n" + case["question"] +
                           ("\nInitial observation:\n" + json.dumps(initial) if initial else ""),
                           messages=tuple(messages), tools=session.tools)
        snapshot = ContextPipeline().capture(retrieval, seed, ContextPolicy(memory_chars=12000))
        recovered = None
        if args.prediction_from:
            if args.benchmark != "swebench" or bank_rows:
                raise ValueError("Saved-prediction recovery requires SWE-bench and an empty destination bank")
            source = args.prediction_from.resolve()
            if read_json(source / "task-input.json") != case:
                raise ValueError("Saved prediction belongs to another task")
            prediction = read_json(source / "prediction.json")
            if prediction["instance_id"] != case["id"] or not prediction["model_patch"].strip():
                raise ValueError("Saved prediction has no valid patch for this task")
            checked(["git", "apply", "-"], session.workspace, input=prediction["model_patch"])
            with gzip.open(source / "agent.json.gz", "rt", encoding="utf-8") as f:
                trace = json.load(f)
            with gzip.open(source / "context.json.gz", "rt", encoding="utf-8") as f:
                snapshot = restore_decision(json.load(f))
            recovered = dict(source=str(source), prediction_ref=ref(prediction), trace_ref=ref(trace),
                             note="Original model requests and context retained; no agent actions repeated")
            write_trace(root, "prediction-recovery", recovered)
        else:
            model = RetryingTaskModel(make_chat(config["task"], "interactive_task", args.seed))
            trace = HttpAgentClient(model, max_calls=args.max_calls, max_tools=args.max_calls * 2,
                                    wall_time_s=args.wall_time).run(snapshot.original_observation.prepared,
                                                                  session, ref(case), "native")
        write_trace(root, "context", snapshot)
        write_trace(root, "agent", trace)
        prediction = session.finish(trace.get("answer", "Agent stopped: " + trace.get("error", "no final answer")))
        (root / "prediction.json").write_text(json.dumps(prediction, indent=2), encoding="utf-8")
        feedback = session.evaluate(raw)
        (root / "feedback.json").write_text(json.dumps(feedback, indent=2), encoding="utf-8")
        writer = make_chat(config.get("experience_writer", config["task"]), "experience_writer", args.seed)
        # Gold references and test_patch are deliberately excluded from this prompt.
        trajectory = [e for e in trace["events"] if e["type"] in ("tool_call", "tool_result", "completed")]
        writer_prompt = [
            {"role": "system", "content": "Extract up to three concise reusable lessons from this agent episode. "
             "Use only observed actions and outcomes. Distinguish tested facts from hypotheses. "
             "Return plain text; do not repeat the task-specific answer or a patch."},
            {"role": "user", "content": json.dumps(dict(task=case["question"], trajectory=trajectory,
                                                         agent_status=trace["status"], feedback=feedback), ensure_ascii=False)},
        ]
        try:
            insight = writer.complete(writer_prompt)
        except Exception:
            write_trace(root, "memory-write-failed", dict(calls=writer.calls))
            raise
        write_trace(root, "memory-write", dict(calls=writer.calls, memory_items=[insight]))
        memory.write([dict(task_id=memory_id, query=case["question"], memory_items=[insight])])
        recalled = memory.recall(query)
        if not any(unit.id == memory_id for unit in recalled):
            raise RuntimeError("Memory write/readback check failed")
        write_trace(root, "memory-readback", dict(units=plain(recalled), calls=memory.embedder.calls))
        result = dict(status="completed", benchmark=args.benchmark, id=case["id"], feedback=feedback,
                      bank=str(memory.path), memory_readback="verified",
                      model_calls=0 if recovered else len(model.calls),
                      source_model_calls=len(trace["calls"]) if recovered else None,
                      prediction_recovery=recovered,
                      agent_status=trace["status"],
                      note="Post-write same-task recall is a storage check, not an evaluation prediction")
    except Exception as exc:
        result = dict(status="blocked_or_failed", benchmark=args.benchmark, id=args.case_id,
                      error=f"{type(exc).__name__}: {exc}")
    finally:
        if session:
            session.close()
    (root / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--data-dir", type=Path, default=DATA)
    listing.add_argument("--benchmark", choices=("swebench", "webarena"), required=True)
    listing.add_argument("--limit", type=int, default=5)
    runner = sub.add_parser("run")
    runner.add_argument("--data-dir", type=Path, default=DATA)
    runner.add_argument("--benchmark", choices=("swebench", "webarena"), required=True)
    runner.add_argument("--case-id", required=True)
    runner.add_argument("--config", type=Path, default=Path("assets/benchmark-agents-maas.json"))
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--bank", type=Path, required=True)
    runner.add_argument("--repo-dir", type=Path)
    runner.add_argument("--prediction-from", type=Path,
                        help="Re-evaluate a saved SWE prediction and rebuild its memory with corrected environment feedback")
    runner.add_argument("--python", type=Path, default=Path(sys.executable))
    runner.add_argument("--upstream", type=Path, default=DATA.parent / "upstream/reasoning-bank")
    runner.add_argument("--seed", type=int, default=42)
    runner.add_argument("--max-calls", type=int, default=40)
    runner.add_argument("--wall-time", type=float, default=600)
    args = parser.parse_args()
    if args.command == "list":
        from itertools import islice
        result = list(islice(iter_cases(args.data_dir, args.benchmark), args.limit))
    else:
        if args.max_calls < 1 or args.wall_time <= 0:
            parser.error("--max-calls and --wall-time must be positive")
        result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if isinstance(result, dict) and result.get("status") != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
