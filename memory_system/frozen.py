"""Run a frozen native memory version on ordinary history and a question."""

import argparse
from pathlib import Path

from memory_harness import benchmark_execution, benchmark_memagent
from memory_harness.benchmark_native import bind, read_json
from memory_harness.benchmark_transport import bge_pacing, verify_ollama_model
from memory_harness.records import ref
from . import bounded_reasoningbank


def _executor(system, settings, *, bounded=False):
    if bounded or settings["rank"] in bounded_reasoningbank.DELIVERY_STRATEGIES:
        if system != "reasoningbank":
            raise ValueError("Bounded passage delivery requires ReasoningBank")
        return bounded_reasoningbank
    if system == "memagent" and settings["recall"] == benchmark_memagent.VERSION:
        return benchmark_memagent
    return benchmark_execution


def system_version(system, config, settings, *, bounded=False):
    return _executor(system, settings, bounded=bounded).version_for(system, config, settings)


def normal_prediction(directory, case, system, config, settings, seed, arm):
    if system == "reasoningbank" and arm in {"A", "B"} and settings["rank"] == "native":
        if bounded_reasoningbank.registered_control(directory, case, config, settings):
            return bounded_reasoningbank.predict(directory, case, system, config, settings, seed, arm)
    return _executor(system, settings).predict(directory, case, system, config, settings, seed, arm)


def export_runtime(path, frozen, config):
    system = frozen["system"]
    roles = ("task", "memory_embedding" if system == "reasoningbank" else "memory_chat")
    runtime = {k: config[k] for k in (*roles, "task_calls", "max_attempts")}
    bounded = "bge_limit" in frozen["version"]
    if system_version(system, runtime, frozen["settings"], bounded=bounded) != frozen["version"]:
        raise ValueError("The executable source does not match the frozen system")
    manifest = dict(system=system, settings=frozen["settings"], version=frozen["version"],
                    runtime=runtime, seeds=config["seeds"], model_digest=config["qwen_digest"],
                    freeze_ref=ref(frozen), selected=frozen["selected"])
    bind(Path(path), manifest)
    return manifest


def answer(manifest, question, history, directory, *, seed=None):
    if not isinstance(question, str) or not question.strip() or not isinstance(history, list) or not all(
        isinstance(chunk, str) for chunk in history
    ):
        raise ValueError("Supply a nonempty question and a list of chronological history strings")
    system, cfg, settings = manifest["system"], manifest["runtime"], manifest["settings"]
    bounded = "bge_limit" in manifest["version"]
    executor = _executor(system, settings, bounded=bounded)
    if executor.version_for(system, cfg, settings) != manifest["version"]:
        raise ValueError("The installed native system does not match the exported version")
    seed = manifest["seeds"][0] if seed is None else seed
    if type(seed) is not int:
        raise ValueError("A task seed must be an integer")
    qid = ref([question, history])
    case = dict(id=qid, question=question, history=history, group=qid,
                split="standalone", benchmark="ordinary-qa", category="qa")
    work = Path(directory) / qid / str(seed) / ref(manifest)
    if cfg["task"]["protocol"] == "ollama" and not (work / "answer.json").exists():
        chat = cfg["task"]
        digest = verify_ollama_model(chat["endpoint"], chat["model"], manifest["model_digest"], chat["timeout"])
        bind(work / "model-attestation.json", dict(model=chat["model"], digest=digest))
    with bge_pacing():
        if bounded and settings["rank"] == "native":
            return executor.predict(work, case, system, cfg, settings, seed, "frozen")
        return normal_prediction(work, case, system, cfg, settings, seed, "frozen")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path, help="JSON with question and history strings")
    p.add_argument("--out", required=True, type=Path, help="Directory for independent memory and answer traces")
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    item = read_json(args.input)
    print(answer(read_json(args.manifest), item["question"], item["history"], args.out, seed=args.seed)["answer"])
