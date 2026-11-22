"""Run native ReasoningBank with the same documented BGE input limit in both arms."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from memory_harness import benchmark_execution as execution
from memory_harness import benchmark_multi_passages as multi
from memory_harness import benchmark_native as native
from memory_harness.agents import HttpAgentClient
from memory_harness.context import ContextPipeline
from memory_harness.pipeline import AnswerSession
from memory_harness.records import ContextPolicy, Query, publish_json, ref, usage
from memory_harness.stages import build_checkpoint, native_rank, retrieve_snapshot
from . import prefix_passages
from .reasoningbank import ReasoningBankSystem


REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
TOKENIZER_SHA = "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
TOKEN_LIMIT = 8192
DELIVERY_STRATEGIES = {prefix_passages.VERSION, multi.VERSION}


def registered_control(directory, case, cfg, settings):
    from memory_harness import benchmark_formal_panel as panel
    folder = Path(directory).resolve()
    if len(folder.parents) < 7 or folder.parts[-7:-4] != ("predictions", case["split"], case["benchmark"]):
        return False
    study = folder.parents[6]
    if study.name == panel.DIRECTORY:
        study = study.parent
    profile = study / "bounded-reasoningbank.json"
    if not profile.is_file():
        freeze = study / "frozen/reasoningbank.json"
        if freeze.is_file() and "bge_limit" in native.read_json(freeze)["version"]:
            raise ValueError("The frozen system requires its matched baseline transport profile")
        return False
    control_version(study, native.read_json(study / "registration.json"), cfg, settings)
    return True


def control_version(root, plan, cfg, settings):
    profile = native.read_json(root / "bounded-reasoningbank.json")
    version = version_for("reasoningbank", cfg, settings)
    if profile["parent"] != ref(plan) or profile["versions"]["A"] != version:
        raise ValueError("The validation control no longer matches the registered common embedding adapter")
    return version


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    path = Path.home() / ".cache/memory-harness/bge-m3" / REVISION / "tokenizer.json"
    if sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("BGE tokenizer does not match the registered author release")
    return Tokenizer.from_file(str(path))


def embedding_input(text):
    tok = tokenizer()
    encoded = tok.encode(text)
    count = len(encoded.ids)
    if count <= TOKEN_LIMIT:
        return text, None
    content = [offset for offset, special in zip(encoded.offsets, encoded.special_tokens_mask) if not special]
    usable = TOKEN_LIMIT - sum(encoded.special_tokens_mask)
    end = content[usable - 1][1]
    clipped = text[:end]
    # Tokenization at a new right edge may differ from tokenization in context.
    bounded = len(tok.encode(clipped).ids)
    while bounded > TOKEN_LIMIT:
        usable -= 1
        clipped = text[:content[usable - 1][1]]
        bounded = len(tok.encode(clipped).ids)
    return clipped, dict(original=ref(text), submitted=ref(clipped), input_tokens=count, sent_tokens=bounded)


class LengthBoundedBge:
    def __init__(self, model):
        self.backend = model
        self.endpoint, self.model = model.endpoint, model.model
        self.calls = model.calls

    def embed(self, texts):
        adapted = [embedding_input(t) for t in texts]
        before = len(self.calls)
        try:
            return self.backend.embed([text for text, _ in adapted])
        finally:
            edits = [dict(index=i, **change) for i, (_, change) in enumerate(adapted) if change]
            if edits and len(self.calls) > before:
                self.calls[-1]["embedding_truncations"] = edits


def version_for(system, cfg, settings):
    from tokenizers import __version__ as tokenizer_version
    if system != "reasoningbank" or settings["rank"] not in {*DELIVERY_STRATEGIES, "native"}:
        raise ValueError("Unsupported ReasoningBank validation version")
    if (settings["recall"], settings["extraction"]) != ("native", "native"):
        raise ValueError("The revised comparison uses ordinary native write and recall")
    version = execution.version_for(system, cfg, dict(settings, rank="dialogue-passages-v1"))
    version.update(rank=settings["rank"], bge_tokenizer=TOKENIZER_SHA, tokenizer_version=tokenizer_version, bge_limit=TOKEN_LIMIT)
    version["sources"]["memory_system/prefix_passages.py"] = ref(Path(prefix_passages.__file__).read_text())
    version["sources"]["memory_system/" + Path(__file__).name] = ref(Path(__file__).read_text())
    if settings["rank"] == multi.VERSION:
        version["sources"]["memory_harness/benchmark_multi_passages.py"] = ref(
            Path(multi.__file__).read_text(encoding="utf-8")
        )
    return version


def _capture(directory, case, cfg, settings, seed, arm, binding):
    if (directory / "capture.json").exists():
        return execution._get_capture(directory, binding)
    attempt = 1 + len(list(directory.glob("memory-attempt-*.json.gz")))
    if attempt > cfg["max_attempts"]:
        raise RuntimeError("Both native memory attempts failed")
    memory = LengthBoundedBge(native._memory_model("reasoningbank", cfg, seed))
    query = Query(case["id"], case["question"])
    top, budget = settings["top_n"], settings["memory_chars"]
    cache = execution._history_cache(directory, case, "reasoningbank", seed, arm, binding)
    reuse = None
    start = monotonic()
    try:
        with TemporaryDirectory(prefix="reasoningbank-validation-") as work:
            bank = ReasoningBankSystem(work, memory)
            if cache is not None:
                reuse = execution._reuse_history(cache, bank, memory, case["history"])
            batch = build_checkpoint(bank, [] if cache is not None else case["history"], query, top).candidates
            delivery = batch
            if settings["rank"] == prefix_passages.VERSION:
                delivery = prefix_passages.select_passages(batch, top, budget)
            elif settings["rank"] == multi.VERSION:
                delivery = multi.select_passages(batch, top, budget)
            hits = retrieve_snapshot(delivery, native_rank(delivery, top), top)
            snapshot = ContextPipeline().capture(hits, bank.seed(query), ContextPolicy(settings["context_strategy"], budget))
    except Exception as exc:
        native.write_trace(directory, f"memory-attempt-{attempt}", dict(error=str(exc), calls=memory.calls,
            usage=usage(memory.calls, wall_clock_ms=(monotonic()-start)*1000)))
        raise
    process = dict(store_ref=batch.store_ref, candidate_count=len(batch.units), hits=len(hits.hits),
                   truncations=len(snapshot.original_observation.prepared.truncations),
                   usage=usage(memory.calls, wall_clock_ms=(monotonic()-start)*1000))
    if reuse is not None:
        process["history_cache"] = reuse
    trace = native.write_trace(
        directory, f"memory-success-{attempt}",
        dict(calls=memory.calls, process=process, native_candidates=batch, delivery_candidates_ref=ref(delivery)),
    )
    publish_json(directory / "capture.json", dict(snapshot=snapshot, process=process, trace=trace))
    return snapshot, process


def predict(directory, case, system, cfg, settings, seed, arm):
    directory = Path(directory).resolve()
    binding = execution._binding(case, seed, version_for(system, cfg, settings))
    with execution._execution_lock(directory), native.locked(directory):
        native.bind(directory / "capture-input.json", binding)
        native.bind(directory / "execution-input.json", dict(capture_input=binding, system=system, arm=arm,
                    category=case["category"], task_calls=cfg["task_calls"]))
        execution._archive_unlinked_traces(directory)
        old = execution._restore_prediction(directory, case, system, cfg, seed, arm, binding)
        if old is not None:
            return old
        capture = _capture(directory, case, cfg, settings, seed, arm, binding)
        attempt = 1 + len(list(directory.glob("task-attempt-*.json.gz")))
        if attempt > cfg["max_attempts"]:
            raise RuntimeError("Both native task attempts failed")
        task = native.make_chat(cfg["task"], "task", seed)
        trace = HttpAgentClient(task, max_calls=cfg["task_calls"]).run(
            capture[0].original_observation.prepared, AnswerSession(), ref([case["id"], seed]), arm)
        name = native.write_trace(directory, f"task-attempt-{attempt}", trace)
        if trace["status"] != "completed":
            raise RuntimeError(trace.get("error", "Native task failed"))
        result = execution._task_result(directory / name, case, system, cfg, seed, arm, capture)
        publish_json(directory / "answer.json", result)
        return result
