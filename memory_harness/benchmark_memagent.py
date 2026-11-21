"""Query-focused, chronological native MemAgent experiments on dialogue histories."""

from collections import Counter
import json
from math import ceil, log
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from memory_system.memagent import MemAgent
from memory_system.memagent.prompt import NO_MEMORY, UPDATE_MEMORY_TEMPLATE

from . import benchmark_execution as execution
from . import benchmark_native as native
from .agents import HttpAgentClient
from .benchmark_candidates import _question, _words
from .context import ContextPipeline
from .core import Attribute, Unit
from .pipeline import AnswerSession
from .records import ContextPolicy, Query, publish_json, ref, usage
from .stages import build_checkpoint, native_rank, retrieve_snapshot


VERSION = "selective-recurrent-v1"


def selected_indices(history, question):
    """Choose relevant complete sessions, then restore the original time order."""
    target = min(len(history), max(8, ceil(len(history) / 4)))
    if target == len(history):
        return list(range(len(history)))
    query = set(_words(_question(question)))
    counts = [Counter(_words(section)) for section in history]
    lengths = [sum(doc.values()) for doc in counts]
    avg = sum(lengths) / len(counts) or 1
    freq = Counter(word for doc in counts for word in query.intersection(doc))
    idf = {word: log(1 + (len(counts) - n + 0.5) / (n + 0.5)) for word, n in freq.items()}
    if not idf:
        return list(range(len(history)))
    scores = []
    for doc, length in zip(counts, lengths):
        norm = 1.2 * (0.25 + 0.75 * length / avg)
        scores.append(sum(idf[w] * 2.2 * doc[w] / (doc[w] + norm) for w in sorted(query & doc.keys())))
    chosen = sorted(range(len(history)), key=lambda i: (-scores[i], i))[:target]
    return sorted(chosen)


class SelectiveMemAgent(MemAgent):
    """Write the entire native store; restrict only query-time recurrent steps."""

    def recall(self, query):
        chunks = json.loads(self.path.read_text())
        self.selected_indices = selected_indices(chunks, query.text)
        memory = NO_MEMORY
        for i in self.selected_indices:
            prompt = UPDATE_MEMORY_TEMPLATE.format(prompt=query.text, memory=memory, chunk=chunks[i])
            memory = self.chat.complete([{"role": "user", "content": prompt}])
        if not chunks:
            return []
        return [Unit("working-memory", {Attribute.CONTENT: memory},
                     {"chunk_count": len(chunks), "selected_indices": self.selected_indices})]


def version_for(system, cfg, settings):
    if (system != "memagent" or settings.get("recall") != VERSION
            or settings.get("extraction") != "native" or settings.get("rank") != "native"):
        raise ValueError("Unsupported selective MemAgent profile")
    version = native.system_version(system, cfg, dict(settings, recall="native"))
    version["recall"] = VERSION
    from . import benchmark_candidates
    for file in (Path(__file__), Path(execution.__file__), Path(benchmark_candidates.__file__)):
        version["sources"]["memory_harness/" + file.name] = ref(file.read_text())
    return version


def _capture(directory, case, cfg, settings, seed, binding):
    if (directory / "capture.json").exists():
        return execution._get_capture(directory, binding)
    prev = len(list(directory.glob("memory-attempt-*.json.gz")))
    if prev >= cfg["max_attempts"]:
        raise RuntimeError("MemAgent memory attempts exhausted")
    chat = native._memory_model("memagent", cfg, seed)
    started = monotonic()
    system = None
    try:
        all_chunks = case["history"]
        query = Query(case["id"], case["question"])
        with TemporaryDirectory(prefix="selective-memagent-") as workspace:
            system = SelectiveMemAgent(workspace, chat)
            checkpoint = build_checkpoint(system, all_chunks, query, settings["top_n"])
            batch = checkpoint.candidates
            retrieved = retrieve_snapshot(batch, native_rank(batch, settings["top_n"]), settings["top_n"])
            policy = ContextPolicy(settings["context_strategy"], settings["memory_chars"])
            snapshot = ContextPipeline().capture(retrieved, system.seed(query), policy)
    except Exception as exc:
        native.write_trace(directory, f"memory-attempt-{prev+1}", dict(
            error=str(exc), calls=chat.calls, selected_indices=getattr(system, "selected_indices", []),
            usage=usage(chat.calls, wall_clock_ms=(monotonic() - started) * 1000)))
        raise
    process = dict(
        store_ref=batch.store_ref, source_history_ref=ref(all_chunks),
        selected_indices=system.selected_indices, total_sessions=len(all_chunks),
        candidate_count=len(batch.units), hits=len(retrieved.hits),
        truncations=len(snapshot.original_observation.prepared.truncations),
        usage=usage(chat.calls, wall_clock_ms=(monotonic() - started) * 1000),
    )
    trace = native.write_trace(directory, f"memory-success-{prev+1}", dict(calls=chat.calls, process=process))
    publish_json(directory / "capture.json", dict(snapshot=snapshot, process=process, trace=trace))
    return snapshot, process


def predict(directory, case, system, cfg, settings, seed, arm):
    """Run the registered alternative without changing any shared system factories."""
    directory = Path(directory).resolve()
    binding = execution._binding(case, seed, version_for(system, cfg, settings))
    with execution._execution_lock(directory), native.locked(directory):
        native.bind(directory / "capture-input.json", binding)
        native.bind(directory / "execution-input.json", dict(capture_input=binding, system=system, arm=arm,
                    category=case["category"], task_calls=cfg["task_calls"]))
        execution._archive_unlinked_traces(directory)
        prior = execution._restore_prediction(directory, case, system, cfg, seed, arm, binding)
        if prior is not None:
            return prior
        capture = _capture(directory, case, cfg, settings, seed, binding)
        attempt = len(list(directory.glob("task-attempt-*.json.gz"))) + 1
        if attempt > cfg["max_attempts"]:
            raise RuntimeError("MemAgent task attempts exhausted")
        model = native.make_chat(cfg["task"], "task", seed)
        agent = HttpAgentClient(model, max_calls=cfg["task_calls"])
        trace = agent.run(capture[0].original_observation.prepared, AnswerSession(), ref([case["id"], seed]), arm)
        filename = native.write_trace(directory, f"task-attempt-{attempt}", trace)
        if trace["status"] != "completed":
            raise RuntimeError(trace.get("error", "Task model failed"))
        result = execution._task_result(directory / filename, case, system, cfg, seed, arm, capture)
        publish_json(directory / "answer.json", result)
        return result
