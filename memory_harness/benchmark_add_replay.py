"""Replay the content of rejected P1 ADDs when only the target ID is unambiguously recoverable."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path

from .agents import HttpAgentClient
from .benchmark_data import iter_gold
from .benchmark_development import DECISION_INPUT_VERSION, _load_or_run, _run_task
from .benchmark_experiment import DEFAULT_ROOT, registration, work_directory
from .benchmark_judging import judge_answer
from .benchmark_native import bind, locked, make_chat, read_json
from .benchmark_results import atomic_json
from .checks import exposure_assessment
from .context import ContextPipeline
from .policies import compile_plan
from .records import ref, restore_decision
from .view import ViewEditor


def canonical_add(decision):
    if decision.get("status") != "proposal_rejected":
        return None
    proposal = decision.get("proposal") or {}
    operations = proposal.get("operations", [])
    if proposal.get("kind") != "memory_operations" or len(operations) != 1:
        return None
    op = operations[0]
    values = op.get("values")
    if (op.get("kind"), op.get("scope")) != ("ADD", "U") or not isinstance(
        values, dict
    ):
        return None
    key = values.get("id")
    if (
        not isinstance(key, str)
        or not key.strip()
        or op.get("targets") not in ([], [key])
    ):
        return None
    canonical = deepcopy(
        {k: decision[k] for k in ("proposal", "decision", "must_preserve", "rationale")}
    )
    item = canonical["proposal"]["operations"][0]
    item["targets"] = [item["values"].pop("id")]
    return canonical


def run(root, system):
    plan, _ = registration(root)
    cfg = plan["config"]
    if system not in cfg["systems"]:
        raise ValueError("Unregistered memory system")
    out = root / "prompt-trials" / "P1-add-encoding" / system
    gold = {
        row["id"]: row for row in iter_gold(root / "data", "longmemeval", split="dev")
    }
    judge = dict(cfg["development_judge"], model_digest=cfg["qwen_digest"])
    planned = [(q, s) for q in plan["development_ids"] for s in cfg["seeds"]]
    with locked(out):
        bind(
            out / "plan.json",
            dict(
                parent=ref(plan),
                source=ref(Path(__file__).read_text()),
                policy=plan["initial_policy_refs"]["P1"],
                split="dev",
                system=system,
                slots=planned,
                decision_input=DECISION_INPUT_VERSION,
                scope="Post-diagnostic parser experiment. The registered P1 outcomes stay in the main experiment.",
                rule="One rejected ADD/U with an explicit nonempty values.id and either an empty or identical singleton target. Move that ID to targets and delete it from values. Retain every field, position, proposed text and must_preserve entry. Use the original compiler. Include every matching planned case regardless of score.",
                informed="Inspected ID placement and compilation only on 195a1a1b, 001be529 and 099778bb before registering the replay.",
            ),
        )
        rows = []
        for qid, seed in planned:
            paired = (
                work_directory(
                    root, "dev", "longmemeval", system, qid, seed, "discovery"
                )
                / "paired"
            )
            decision_path = (
                paired
                / DECISION_INPUT_VERSION
                / "policies/P1"
                / plan["initial_policy_refs"]["P1"]
                / "decision.json"
            )
            row = dict(id=qid, seed=seed, status="waiting_for_control")
            rows.append(row)
            if not decision_path.exists() or not (paired / "original.json").exists():
                continue
            decision = read_json(decision_path)
            normalized = canonical_add(decision)
            row.update(
                status="ineligible", decision=str(decision_path.relative_to(root))
            )
            if normalized is None:
                continue
            snapshot = restore_decision(read_json(paired / "snapshot.json"))
            baseline = read_json(paired / "original.json")
            if (
                snapshot.retrieval.query.id != qid
                or baseline["expected_payload"]
                != snapshot.original_observation.prepared.payload
            ):
                raise ValueError("Source control does not match the registered capture")
            folder = out / qid / str(seed)
            bind(
                folder / "proposal.json",
                dict(original_ref=ref(decision), canonical=normalized),
            )
            try:
                prepared, edits = compile_plan(
                    normalized, snapshot, ContextPipeline(), ViewEditor()
                )
            except (ValueError, TypeError, KeyError, NotImplementedError) as exc:
                row.update(status="rejected_after_encoding", reason=str(exc))
                continue
            bind(folder / "compiled.json", dict(prepared=prepared, edits=edits))
            if baseline["status"] != "completed":
                row.update(status="baseline_task_error")
                continue
            agent = HttpAgentClient(
                make_chat(cfg["task"], "task", seed), max_calls=cfg["task_calls"]
            )
            execute = partial(
                _run_task,
                prepared,
                snapshot,
                None,
                agent,
                baseline["pair_key"],
                "P1-add-encoding",
            )
            for _ in range(cfg["max_attempts"]):
                modified, path = _load_or_run(folder, "modified", execute)
                if not modified["retryable"]:
                    break
            if (
                baseline["initial_state_ref"],
                baseline["execution_config"],
                baseline["max_calls"],
            ) != (
                modified["initial_state_ref"],
                modified["execution_config"],
                modified["max_calls"],
            ):
                raise ValueError("Replay differs from its source execution settings")
            row.update(
                status=modified["status"],
                trace=str(path.relative_to(root)),
                exposure=exposure_assessment(baseline, modified)["state"],
            )
            if modified["status"] == "completed":
                for name, run_record in (("original", baseline), ("replay", modified)):
                    grade = judge_answer(
                        root / "judge",
                        gold[qid],
                        "longmemeval",
                        run_record["answer"],
                        judge_config=judge,
                        upstream=root / "upstream",
                    )
                    row[name] = dict(
                        score=grade["score"],
                        judge_trace=grade["trace"],
                        status=grade["status"],
                    )
            atomic_json(out / "audit.json", dict(planned=len(planned), rows=rows))
            print(
                qid,
                seed,
                row["status"],
                row["exposure"],
                row.get("original"),
                row.get("replay"),
                flush=True,
            )
        atomic_json(out / "audit.json", dict(planned=len(planned), rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--system", default="reasoningbank")
    args = parser.parse_args()
    run(args.root.resolve(), args.system)
