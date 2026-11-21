"""Compare the original P0/P1 on recovered, development-only native candidate snapshots."""

import argparse
from pathlib import Path

from .benchmark_data import iter_gold
from .benchmark_development import run_paired_development
from .benchmark_experiment import DEFAULT_ROOT, candidate, registration, system_version
from .benchmark_judging import judge_answer
from .benchmark_native import bind, make_chat, read_json
from .benchmark_results import atomic_json
from .prompts import POLICY_PRESETS
from .records import ref


def run(root):
    plan, _ = registration(root)
    cfg = plan["config"]
    qid = plan["development_ids"][0]
    out = root / "prompt-trials/native-recovery"
    slots = []
    if {k: ref(v) for k, v in POLICY_PRESETS.items()} != plan["initial_policy_refs"]:
        raise ValueError("Initial P0/P1 versions differ from registration")
    for system in ("memochat", "memagent"):
        version, = read_json(root / "validation" / system / "candidate-set.json")
        item = candidate(root, system, version)
        if item["plan_ref"] != ref(plan) or ref(item) != version or item["version"] != system_version(system, cfg, item["settings"]):
            raise ValueError("Candidate version differs from its sealed development artifact")
        for seed in cfg["seeds"]:
            slots.append(dict(system=system, candidate=version, version_ref=ref(item["version"]), seed=seed, id=qid))
    bind(out / "plan.json", dict(registration=ref(plan), slots=slots, policies=plan["initial_policy_refs"],
                                 split="dev", selection="First registered development question and both seeds of each system. "
                                 "Use available saved native candidate captures, including missing slots in coverage. "
                                 "This comparison is conditional on candidate native writing and retrieval."))
    rows = []
    for slot in slots:
        system, seed = slot["system"], slot["seed"]
        row = dict(slot, status="no_saved_capture")
        rows.append(row)
        matches = []
        for f in (root / "candidate-dev" / system).rglob("capture-input.json"):
            binding = read_json(f)
            if all(binding.get(key) == value for key, value in
                   dict(id=qid, split="dev", benchmark="longmemeval", seed=seed, version_ref=slot["version_ref"]).items()):
                if (f.parent / "capture.json").is_file():
                    matches.append(f.parent)
        if not matches:
            continue
        if len(matches) != 1:
            raise ValueError("Multiple candidate captures exist for the same development slot")
        folder, = matches
        snapshot = read_json(folder / "capture.json")["snapshot"]
        work = out / system / str(seed)
        bind(work / "source.json", dict(slot=slot, capture=str(folder.relative_to(root)), snapshot_ref=ref(snapshot)))
        for _ in range(cfg["max_attempts"]):
            record = run_paired_development(work / "paired", snapshot, benchmark="longmemeval", system=system,
                decision_model=make_chat(cfg["decision"], "decision", seed), task_model=make_chat(cfg["task"], "task", seed),
                max_task_calls=cfg["task_calls"])
            if all(value is not None for value in record["answers"].values()):
                break
        if record["snapshot_ref"] != ref(snapshot) or record["task_id"] != qid:
            raise ValueError("Development comparison does not match the saved native candidate snapshot")
        gold = next(g for g in iter_gold(root / "data", "longmemeval", split="dev") if g["id"] == qid)
        grades = {}
        for arm, answer in record["answers"].items():
            if answer is not None:
                j = judge_answer(root / "judge", gold, "longmemeval", answer, upstream=root / "upstream",
                                 judge_config=dict(cfg["development_judge"], model_digest=cfg["qwen_digest"]))
                grades[arm] = dict(score=j["score"], status=j["status"], trace=j["trace"])
        row.update(status="processed", report=str((work / "paired" / record["report_file"]).relative_to(root)),
                   arms=record["arms"], grades=grades)
        atomic_json(out / "audit.json", dict(planned=slots, rows=rows))
        print(system, seed, [(k, v["status"], v.get("exposure")) for k, v in record["arms"].items()],
              {a: g["score"] for a,g in grades.items()}, flush=True)
    atomic_json(out / "audit.json", dict(planned=slots, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run(parser.parse_args().root.resolve())
