"""ReasoningBank delivery that keeps the top session's native prefix and excerpts the other hits."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from memory_harness.benchmark_candidates import focus_batch
from memory_harness import benchmark_execution as execution
from memory_harness import benchmark_native as native
from memory_harness.agents import HttpAgentClient
from memory_harness.benchmark_transport import bge_pacing, verify_ollama_model
from memory_harness.context import ContextPipeline
from memory_harness.core import Attribute, Unit
from memory_harness.pipeline import AnswerSession
from memory_harness.records import ContextPolicy, Query, ref, restore_decision, usage
from memory_harness.stages import CandidateBatch, build_checkpoint, native_rank, retrieve_snapshot
from .reasoningbank import ReasoningBankSystem


VERSION = "prefix-and-passages-v1"


def select_passages(batch, top_n, memory_chars):
    focused = focus_batch(batch, top_n, memory_chars)
    if focused is batch or not focused.units:
        return focused
    first = batch.units[0]
    if focused.units[0].native.get("source_unit") != first.id:
        return focused
    allowance = (memory_chars - top_n + 1) // top_n
    prefix = first.fields[Attribute.CONTENT][:allowance]
    if not prefix:
        return focused
    leading = Unit(
        f"{first.id}:0-{len(prefix)}",
        {Attribute.CONTENT: prefix},
        dict(source_unit=first.id, source_start=0, source_end=len(prefix), strategy=VERSION),
    )
    return CandidateBatch(batch.query, (leading, *focused.units[1:]), batch.store_ref)


class PrefixPassageReasoningBank(ReasoningBankSystem):
    """Ordinary native write and BGE recall, followed by the fixed delivery rule."""

    def __init__(self, workspace, embedder, *, top_n=5, memory_chars=12000):
        super().__init__(workspace, embedder)
        self.top_n = top_n
        self.memory_chars = memory_chars

    def recall(self, query):
        units = tuple(super().recall(query))
        batch = CandidateBatch(query, units, ref(self.path.read_text()))
        return select_passages(batch, self.top_n, self.memory_chars).units


def answer(history, question, cfg, settings, seed, directory):
    """Run native BGE recall and ordinary task QA from raw history, with bounded, resumable attempts."""
    query = Query(ref([history, question]), question)
    folder = Path(directory)
    top_n, size = settings["top_n"], settings["memory_chars"]
    with native.locked(folder), bge_pacing():
        binding = dict(history=ref(history), question=question, seed=seed, settings=settings,
                       task=cfg["task"], embedding=cfg["memory_embedding"], model_digest=cfg["qwen_digest"],
                       task_calls=cfg["task_calls"], max_attempts=cfg["max_attempts"], source=ref(Path(__file__).read_text()),
                       parent_version=execution.version_for("reasoningbank", cfg, dict(settings, rank="dialogue-passages-v1")))
        native.bind(folder / "input.json", binding)
        if (folder / "answer.json").exists():
            return native.read_json(folder / "answer.json")
        if not (folder / "model.json").exists():
            t = cfg["task"]
            digest = verify_ollama_model(t["endpoint"], t["model"], cfg["qwen_digest"], t["timeout"])
            native.bind(folder / "model.json", dict(model=t["model"], digest=digest))
        if not (folder / "capture.json").exists():
            execution._archive_unlinked_traces(folder)
            memory = native._memory_model("reasoningbank", cfg, seed)
            attempt = 1 + len(list(folder.glob("memory-attempt-*.json.gz")))
            if attempt > cfg["max_attempts"]:
                raise RuntimeError("Native memory attempts exhausted")
            started = monotonic()
            try:
                with TemporaryDirectory() as temp:
                    system = PrefixPassageReasoningBank(temp, memory, top_n=top_n, memory_chars=size)
                    checkpoint = build_checkpoint(system, history, query, top_n)
                    batch = checkpoint.candidates
                    hits = retrieve_snapshot(batch, native_rank(batch, top_n), top_n)
                    snapshot = ContextPipeline().capture(hits, system.seed(query), ContextPolicy(settings["context_strategy"], size))
            except Exception as exc:
                native.write_trace(folder, f"memory-attempt-{attempt}", dict(error=str(exc), calls=memory.calls))
                raise
            memory_usage = usage(memory.calls, wall_clock_ms=(monotonic() - started) * 1000)
            trace = native.write_trace(folder, f"memory-success-{attempt}", dict(calls=memory.calls, usage=memory_usage))
            native.bind(folder / "capture.json", dict(snapshot=snapshot, trace=trace, usage=memory_usage))
        captured = native.read_json(folder / "capture.json")
        snapshot = restore_decision(captured["snapshot"])
        prior = sorted(folder.glob("task-attempt-*.json.gz"))
        result = execution._gzip_json(prior[-1]) if prior else {}
        if result.get("status") == "completed":
            path = prior[-1].name
        else:
            attempt = len(prior) + 1
            if attempt > cfg["max_attempts"]:
                raise RuntimeError("Native task attempts exhausted")
            task = HttpAgentClient(native.make_chat(cfg["task"], "task", seed), max_calls=cfg["task_calls"])
            result = task.run(snapshot.original_observation.prepared, AnswerSession(), ref([query.id, seed]), VERSION)
            path = native.write_trace(folder, f"task-attempt-{attempt}", result)
        if result["status"] != "completed":
            raise RuntimeError(result.get("error", "Task did not produce an answer"))
        output = dict(answer=result["answer"], snapshot_ref=ref(snapshot), task_trace=path,
                      memory_usage=captured["usage"], task_usage=result["usage"])
        native.bind(folder / "answer.json", output)
        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSON with chronological history strings and a question")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = native.read_json(args.config)
    item = native.read_json(args.input)
    print(answer(item["history"], item["question"], config, config["baseline"], args.seed, args.out)["answer"])
