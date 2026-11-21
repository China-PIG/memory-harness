"""Replay native memory and QA with a durable record of the actual HTTP exchanges."""

from contextlib import contextmanager
from dataclasses import replace
import fcntl
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from urllib.parse import urlsplit

from memory_system import SYSTEMS
from memory_system.reasoningbank.retrieval import BgeConfig, BgeM3

from .agents import ChatModel, HttpAgentClient, ModelConfig
from .context import ContextPipeline
from .credentials import read_key
from .evaluation import SystemRunner
from .pipeline import AnswerSession
from .records import ContextPolicy, Query, plain, publish_json, ref, restore_decision, usage
from .stages import build_checkpoint, lexical_rank, native_rank, retrieve_snapshot, reverse_rank


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bind(path, value):
    try:
        publish_json(path, value)
    except FileExistsError:
        if ref(read_json(path)) != ref(value):
            raise ValueError(f"Artifact binding differs: {path}")


@contextmanager
def locked(directory):
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".native.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def write_trace(directory, name, value):
    """Atomic publication including for multi-MB model input ledgers."""
    directory = Path(directory)
    target = directory / (name + ".json.gz")
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        try:
            with gzip.GzipFile(fileobj=tmp, mode="wb", compresslevel=2, mtime=0) as dst:
                dst.write(json.dumps(plain(value), ensure_ascii=False, allow_nan=False).encode())
            tmp.flush()
            os.link(tmp.name, target)
        finally:
            os.unlink(tmp.name)
    return target.name


def make_chat(config, role, seed):
    cfg = replace(ModelConfig(**config), seed=seed)
    # Only the project's designated MaaS endpoint receives its Keychain credential.
    key = read_key(interactive=False) if (
        urlsplit(cfg.endpoint).scheme, urlsplit(cfg.endpoint).netloc
    ) == ("https", "api.modelarts-maas.com") else None
    return ChatModel(cfg, role, key)


def system_version(system, config, settings):
    factory = SYSTEMS[system]
    if system == "reasoningbank":
        memory = BgeConfig(timeout=config["memory_embedding"]["timeout"])
        if plain(memory) != config["memory_embedding"]:
            raise ValueError("Different native embedding model or endpoint")
    else:
        memory = ModelConfig(**config["memory_chat"])
    runner = SystemRunner(factory, memory, ModelConfig(**config["task"]), None)
    version = runner.version(**settings)
    version["upstream_commit"] = factory.upstream_commit
    version["benchmark_native_source"] = ref(Path(__file__).read_text(encoding="utf-8"))
    return version


def _memory_model(system, config, seed):
    if system == "reasoningbank":
        return BgeM3(read_key(interactive=False), BgeConfig(timeout=config["memory_embedding"]["timeout"]))
    return make_chat(config["memory_chat"], "memory_pipeline", seed)


def native_capture(directory, case, system_name, config, settings, seed):
    """Build each arm from its own authorized history. Reuse only its completed capture."""
    directory = Path(directory)
    with locked(directory):
        version = system_version(system_name, config, settings)
        binding = dict(id=case["id"], history_ref=ref(case["history"]), question=case["question"],
                       group=case["group"], benchmark=case["benchmark"], split=case["split"],
                       version_ref=ref(version), seed=seed)
        bind(directory / "capture-input.json", binding)
        snapshot_file = directory / "capture.json"
        if snapshot_file.exists():
            capture = read_json(snapshot_file)
            return restore_decision(capture["snapshot"]), capture["process"]
        attempts = len(list(directory.glob("memory-attempt-*.json.gz")))
        if attempts >= config["max_attempts"]:
            raise RuntimeError(f"Native capture exhausted its attempts in {directory}")
        memory = _memory_model(system_name, config, seed)
        options = {}
        if settings["extraction"] != "native":
            options["extraction"] = settings["extraction"]
        if settings["recall"] != "native":
            options["recall_strategy"] = settings["recall"]
        started = monotonic()
        try:
            with TemporaryDirectory(prefix="memory-benchmark-") as work:
                system = SYSTEMS[system_name](work, memory, **options)
                query = Query(case["id"], case["question"])
                checkpoint = build_checkpoint(system, case["history"], query, settings["top_n"])
                batch = checkpoint.candidates
                rank = {"native":native_rank, "lexical-v1":lexical_rank, "reverse":reverse_rank}[settings["rank"]]
                ranked = retrieve_snapshot(batch, rank(batch, settings["top_n"]), settings["top_n"])
                context = ContextPipeline().capture(ranked, system.seed(query),
                    ContextPolicy(settings["context_strategy"], settings["memory_chars"]))
        except Exception as exc:
            write_trace(directory, f"memory-attempt-{attempts+1}", dict(
                error=str(exc), calls=memory.calls, usage=usage(memory.calls, wall_clock_ms=(monotonic()-started)*1000)))
            raise
        process = dict(store_ref=batch.store_ref, candidate_count=len(batch.units), hits=len(ranked.hits),
                       truncations=len(context.original_observation.prepared.truncations),
                       usage=usage(memory.calls, wall_clock_ms=(monotonic()-started)*1000))
        # Raw calls identify precisely which historical text generated each memory.
        trace = write_trace(directory, f"memory-success-{attempts+1}", dict(calls=memory.calls, process=process)) if not (
            directory / f"memory-success-{attempts+1}.json.gz").exists() else f"memory-success-{attempts+1}.json.gz"
        bind(snapshot_file, dict(snapshot=context, process=process, trace=trace))
        return context, process


def normal_prediction(directory, case, system, config, settings, seed, arm):
    """Formal A and B use their own retrieved context, with no proposal policy in this path."""
    directory = Path(directory)
    snapshot, process = native_capture(directory, case, system, config, settings, seed)
    with locked(directory):
        output = directory / "answer.json"
        if output.exists():
            return read_json(output)
        prior = sorted(directory.glob("task-attempt-*.json.gz"))
        if len(prior) >= config["max_attempts"]:
            raise RuntimeError(f"Task attempts exhausted in {directory}")
        task = make_chat(config["task"], "task", seed)
        trace = HttpAgentClient(task, max_calls=config["task_calls"]).run(
            snapshot.original_observation.prepared, AnswerSession(), ref([case["id"],seed]), arm)
        path = write_trace(directory, f"task-attempt-{len(prior)+1}", trace)
        if trace["status"] != "completed":
            raise RuntimeError(trace.get("error", "Task model failed"))
        result = dict(id=case["id"], group=case["group"], category=case["category"],
                      benchmark=case["benchmark"], system=system, split=case["split"],
                      arm=arm, seed=seed, status="predicted", answer=trace["answer"],
                      snapshot_ref=ref(snapshot), task_trace=path,
                      memory_usage=process["usage"], task_usage=trace["usage"])
        publish_json(output, result)
        return result
