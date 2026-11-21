"""Execute frozen memory strategies in independent workspaces, with restartable audit records."""

from contextlib import contextmanager
from dataclasses import replace
import fcntl
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic

from memory_system.reasoningbank.retrieval import read_bank, retrieve

from . import benchmark_candidates as candidates
from . import benchmark_native as native
from .agents import HttpAgentClient, ModelConfig
from .context import ContextPipeline
from .pipeline import AnswerSession
from .records import ContextPolicy, Query, plain, publish_json, ref, restore_decision, usage
from .stages import build_checkpoint, lexical_rank, native_rank, retrieve_snapshot, reverse_rank


def version_for(system, cfg, settings):
    version = native.system_version(system, cfg, settings)
    if settings["rank"] == candidates.VERSION:
        if system != "reasoningbank" or settings["recall"] != "native":
            raise ValueError("Passage delivery requires independent native ReasoningBank BGE recall")
        for path in map(Path, (candidates.__file__, __file__)):
            version["sources"]["memory_harness/" + path.name] = ref(path.read_text(encoding="utf-8"))
    return version


def _sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _gzip_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _archive_unlinked_traces(directory):
    if (directory / "capture.json").exists():
        return []
    if (directory / "answer.json").exists() or any(directory.glob("task-attempt-*.json.gz")):
        raise ValueError("Task artifacts lack the capture that identifies their delivered input")
    archived = []
    for path in sorted(directory.glob("memory-success-*.json.gz")):
        # An interruption after linking but before unlinking is safe to retry.
        orphan = directory / ("orphan-" + _sha(path) + "-" + path.name)
        try:
            os.link(path, orphan)
        except FileExistsError:
            if _sha(orphan) != _sha(path):
                raise ValueError("Orphan trace digest mismatch")
        path.unlink()
        archived.append(orphan.name)
    return archived


def recover_capture(directory):
    """Keep traces from interrupted pre-publication writes, without assigning them to later calls."""
    directory = Path(directory)
    with native.locked(directory):
        return _archive_unlinked_traces(directory)


@contextmanager
def _execution_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prediction.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _binding(case, seed, version):
    return dict(
        id=case["id"],
        history_ref=ref(case["history"]),
        question=case["question"],
        group=case["group"],
        benchmark=case["benchmark"],
        split=case["split"],
        version_ref=ref(version),
        seed=seed,
    )


def _get_capture(directory, binding):
    raw = native.read_json(directory / "capture.json")
    snapshot = restore_decision(raw["snapshot"])
    query = snapshot.retrieval.query
    name = raw["trace"]
    if (query.id, query.text) != (binding["id"], binding["question"]) or (
        Path(name).name != name or not name.startswith("memory-success-") or not name.endswith(".json.gz")
    ):
        raise ValueError("Saved capture does not match the bound question or memory trace")
    if _gzip_json(directory / name)["process"] != raw["process"]:
        raise ValueError("Saved capture and memory trace disagree")
    return snapshot, raw["process"]


def _task_result(path, case, system, cfg, seed, arm, capture):
    data = _gzip_json(path)
    snapshot, process = capture
    expected = snapshot.original_observation.prepared.payload
    config = plain(replace(ModelConfig(**cfg["task"]), seed=seed))
    if (
        data.get("pair_key") != ref([case["id"], seed])
        or data.get("arm") != arm
        or data.get("execution_config") != config
        or data.get("max_calls") != cfg["task_calls"]
    ):
        raise ValueError("Saved task trace belongs to a different arm, model, budget, or pair")
    events = data.get("events", [])
    if (
        not events
        or events[0].get("type") != "context_accepted"
        or ref(events[0].get("payload")) != ref(expected)
    ):
        raise ValueError("Saved task trace was given different input from the bound capture")
    if data["status"] != "completed":
        return None
    answer = data.get("answer")
    if (
        not isinstance(answer, str)
        or not answer.strip()
        or events[-1].get("type") != "completed"
        or events[-1].get("answer") != answer
    ):
        raise ValueError("Completed task trace lacks an attested answer")
    return dict(
        id=case["id"],
        group=case["group"],
        category=case["category"],
        benchmark=case["benchmark"],
        system=system,
        split=case["split"],
        arm=arm,
        seed=seed,
        status="predicted",
        answer=answer,
        snapshot_ref=ref(snapshot),
        task_trace=path.name,
        memory_usage=process["usage"],
        task_usage=data["usage"],
    )


def _restore_prediction(directory, case, system, cfg, seed, arm, binding):
    output = directory / "answer.json"
    if not (directory / "capture.json").exists():
        return None
    capture = _get_capture(directory, binding)
    if output.exists():
        old = native.read_json(output)
        name = old["task_trace"]
        if Path(name).name != name or not name.startswith("task-attempt-") or not name.endswith(".json.gz"):
            raise ValueError("Unexpected saved task trace path")
        actual = _task_result(directory / name, case, system, cfg, seed, arm, capture)
        if actual != old:
            raise ValueError("Published answer differs from the bound task trace")
        return actual
    attempts = sorted(
        directory.glob("task-attempt-*.json.gz"), key=lambda p: int(p.name.split("-")[2].split(".")[0])
    )
    for path in attempts:
        saved = _task_result(path, case, system, cfg, seed, arm, capture)
        if saved is not None:
            publish_json(output, saved)
            return saved
    return None


def _history_cache(directory, case, system, seed, arm, binding):
    # Only questions from the same complete external LoCoMo conversation reuse
    # query-independent writes. Derive the namespace from the runner's actual path.
    if (
        case["benchmark"] != "locomo"
        or case["split"] != "external"
        or system not in {"reasoningbank", "memochat"}
    ):
        return None
    case_hash = sha256(case["id"].encode()).hexdigest()[:20]
    tail = ("predictions", case["split"], case["benchmark"], system, case_hash, str(seed), arm)
    if directory.parts[-len(tail) :] != tail:
        return None
    identity = {k: binding[k] for k in ("group", "history_ref", "benchmark", "split", "seed", "version_ref")}
    identity.update(system=system, arm=arm, execution_source=ref(Path(__file__).read_text()))
    return directory.parents[6] / "history-cache" / ref(identity), identity


def _reuse_history(cache, system, memory, history):
    cache_dir, identity = cache
    with native.locked(cache_dir):
        state = cache_dir / "state"
        hit = state.exists()
        if not hit:
            with TemporaryDirectory(dir=cache_dir) as tmp:
                pending = Path(tmp) / "state"
                pending.mkdir()
                offset = len(memory.calls)
                system.write(history)
                files = [system.path]
                if system.name == "reasoningbank" and system.recall_strategy == "native":
                    bank = read_bank(system.path)
                    sqlite = system.path.with_suffix(".sqlite")
                    # A bank record's own query is already a historical embedding.
                    # The native retriever fills only its historical cache, without
                    # adding the benchmark question to the shared SQLite file.
                    retrieve(bank, bank[0]["query"], embedder=memory, cache_path=sqlite, top_k=1)
                    files.append(sqlite)
                for path in files:
                    copyfile(path, pending / path.name)
                write_calls = memory.calls[offset:]
                native.write_trace(pending, "history-write", dict(calls=write_calls))
                manifest = dict(
                    identity=identity,
                    files={p.name: _sha(p) for p in files},
                    write_usage=usage(write_calls),
                    trace="history-write.json.gz",
                )
                publish_json(pending / "manifest.json", manifest)
                pending.rename(state)
        else:
            manifest = native.read_json(state / "manifest.json")
        if manifest["identity"] != identity:
            raise ValueError(
                "Shared historical store belongs to a different conversation, arm, seed or version"
            )
        if hit:
            allowed = {system.path.name, system.path.with_suffix(".sqlite").name}
            if system.path.name not in manifest["files"] or set(manifest["files"]) - allowed:
                raise ValueError("Unexpected historical cache filenames")
            for name, digest in manifest["files"].items():
                source = state / name
                if _sha(source) != digest:
                    raise ValueError("Shared historical store failed its checksum")
                copyfile(source, system.path.parent / name)
        return dict(
            hit=hit,
            identity_ref=ref(identity),
            history_ref=identity["history_ref"],
            trace=str(state / manifest["trace"]),
            saved_model_calls=manifest["write_usage"]["model_calls"] if hit else 0,
        )


def _capture(directory, case, system_name, cfg, settings, seed, binding, cache):
    if (directory / "capture.json").exists():
        return _get_capture(directory, binding)
    attempts = len(list(directory.glob("memory-attempt-*.json.gz")))
    if attempts >= cfg["max_attempts"]:
        raise RuntimeError(f"Native capture exhausted its attempts in {directory}")
    memory = native._memory_model(system_name, cfg, seed)
    options = {}
    if settings["recall"] != "native":
        options["recall_strategy"] = settings["recall"]
    if settings["extraction"] != "native":
        options["extraction"] = settings["extraction"]
    query = Query(case["id"], case["question"])
    started = monotonic()
    cache_event = None
    try:
        with TemporaryDirectory(prefix="benchmark-arm-") as work:
            system = native.SYSTEMS[system_name](work, memory, **options)
            if cache is not None:
                cache_event = _reuse_history(cache, system, memory, case["history"])
            checkpoint = build_checkpoint(
                system, [] if cache is not None else case["history"], query, settings["top_n"]
            )
            batch = checkpoint.candidates
            if settings["rank"] == candidates.VERSION:
                delivery = candidates.focus_batch(batch, settings["top_n"], settings["memory_chars"])
                rank = native_rank
            else:
                delivery = batch
                rank = {"native": native_rank, "reverse": reverse_rank, "lexical-v1": lexical_rank}[
                    settings["rank"]
                ]
            ranked = retrieve_snapshot(delivery, rank(delivery, settings["top_n"]), settings["top_n"])
            policy = ContextPolicy(settings["context_strategy"], settings["memory_chars"])
            snapshot = ContextPipeline().capture(ranked, system.seed(query), policy)
    except Exception as exc:
        native.write_trace(
            directory,
            f"memory-attempt-{attempts + 1}",
            dict(
                error=str(exc),
                calls=memory.calls,
                history_cache=cache_event,
                usage=usage(memory.calls, wall_clock_ms=(monotonic() - started) * 1000),
            ),
        )
        raise
    process = dict(
        store_ref=batch.store_ref,
        candidate_count=len(batch.units),
        hits=len(ranked.hits),
        truncations=len(snapshot.original_observation.prepared.truncations),
        usage=usage(memory.calls, wall_clock_ms=(monotonic() - started) * 1000),
    )
    if cache_event is not None:
        process["history_cache"] = cache_event
    evidence = dict(calls=memory.calls, process=process)
    if settings["rank"] == candidates.VERSION:
        evidence["native_candidates"] = batch
        process.update(native_candidates_ref=ref(batch), delivery_candidates_ref=ref(delivery))
    trace = native.write_trace(directory, f"memory-success-{attempts + 1}", evidence)
    publish_json(directory / "capture.json", dict(snapshot=snapshot, process=process, trace=trace))
    return snapshot, process


def predict(directory, case, system, cfg, settings, seed, arm):
    """Run ordinary query-dependent recall and task QA. No proposal agent enters this path."""
    directory = Path(directory).resolve()
    if len(directory.parts) >= 7 and directory.parts[-7] == "predictions":
        expected = (
            case["split"],
            case["benchmark"],
            system,
            sha256(case["id"].encode()).hexdigest()[:20],
            str(seed),
            arm,
        )
        if directory.parts[-6:] != expected:
            raise ValueError("Prediction directory and requested case/arm binding disagree")
    binding = _binding(case, seed, version_for(system, cfg, settings))
    cache = _history_cache(directory, case, system, seed, arm, binding)
    with _execution_lock(directory):
        with native.locked(directory):
            if (directory / "capture.json").exists() and not (directory / "capture-input.json").exists():
                raise ValueError("Persisted capture has no trusted input binding")
            native.bind(directory / "capture-input.json", binding)
            native.bind(
                directory / "execution-input.json",
                dict(
                    capture_input=binding,
                    system=system,
                    arm=arm,
                    category=case["category"],
                    task_calls=cfg["task_calls"],
                ),
            )
            _archive_unlinked_traces(directory)
            old = _restore_prediction(directory, case, system, cfg, seed, arm, binding)
            if old is not None:
                return old
        if settings["rank"] != candidates.VERSION and cache is None:
            return native.normal_prediction(directory, case, system, cfg, settings, seed, arm)
        with native.locked(directory):
            capture = _capture(directory, case, system, cfg, settings, seed, binding, cache)
            attempts = len(list(directory.glob("task-attempt-*.json.gz")))
            if attempts >= cfg["max_attempts"]:
                raise RuntimeError(f"Task attempts exhausted in {directory}")
            snapshot, _ = capture
            task = native.make_chat(cfg["task"], "task", seed)
            trace = HttpAgentClient(task, max_calls=cfg["task_calls"]).run(
                snapshot.original_observation.prepared, AnswerSession(), ref([case["id"], seed]), arm
            )
            name = native.write_trace(directory, f"task-attempt-{attempts + 1}", trace)
            if trace["status"] != "completed":
                raise RuntimeError(trace.get("error", "Task model failed"))
            result = _task_result(directory / name, case, system, cfg, seed, arm, capture)
            publish_json(directory / "answer.json", result)
            return result
