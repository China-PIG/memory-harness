"""Development follow-up on retaining native evidence when adding complementary passages."""

import argparse
from pathlib import Path
import subprocess

from memory_system import prefix_passages
from .benchmark_data import iter_cases, iter_gold
from .benchmark_experiment import DEFAULT_ROOT, identifier, registration, work_directory
from .benchmark_judging import judge_answer
from .benchmark_native import bind, read_json
from .benchmark_results import atomic_json
from .records import ref


def run(primary):
    root = primary / read_json(primary / "execution-roots.json")["reasoningbank"]["development"]
    plan, _ = registration(root)
    cfg = plan["config"]
    v1, = read_json(primary / "validation/reasoningbank/candidate-set.json")
    design, counterexample = "099778bb", "6aeb4375_abs"
    sources = {design: root, counterexample: primary}
    if set(sources) - set(plan["development_ids"]) or ref(registration(primary)[0]) != ref(plan):
        raise ValueError("All follow-up questions must belong to the same registered development split")
    d = work_directory(root, "dev", "longmemeval", "reasoningbank", design, 42, "discovery")
    active = d / "discovery-6208e21d8a88907b138f4e55e90dd0a2d66c562bb1259debbffaf920e08d329e.json"
    active_record = read_json(active)
    if active_record["id"] != design or active_record["arms"]["P1"]["delivered"] is not True:
        raise ValueError("The motivating active development comparison is missing")
    evidence = []
    for qid, source in sources.items():
        for seed in cfg["seeds"]:
            directory = source / "candidate-dev/reasoningbank" / v1 / identifier(qid) / str(seed)
            complete = []
            for path in sorted(directory.glob("comparison-*.json")):
                old = read_json(path)
                if old["id"] == qid and old["seed"] == seed and old["version"] == v1 and all(
                        arm["score"] is not None and arm["track"] == "qwen_ollama" for arm in old["comparison"].values()):
                    complete.append(path)
            if len(complete) != 1:
                raise ValueError(f"Expected one completed native development comparison for {qid}/{seed}")
            path, = complete
            evidence.append(dict(id=qid, seed=seed, comparison=str(path.relative_to(primary)), comparison_ref=ref(read_json(path))))
    out = root / "candidate-dev/reasoningbank" / prefix_passages.VERSION
    bind(out / "plan.json", dict(split="dev", registration=ref(plan), prior_candidate=v1, slots=evidence,
        policy_source=ref(Path(prefix_passages.__file__).read_text()), motivating_intervention=str(active.relative_to(primary)),
        selection="The development percentage question motivates retaining the leading native prefix. The earlier restaurant abstention regression is a counterexample check. Both seeds are included.",
        formal_eligibility="Development only. The separately sealed primary candidate set is unaffected."))
    cases = {c["id"]: c for c in iter_cases(root / "data", "longmemeval", split="dev") if c["id"] in sources}
    gold = {g["id"]: g for g in iter_gold(root / "data", "longmemeval", split="dev") if g["id"] in sources}
    rows = []
    for slot in evidence:
        qid, seed = slot["id"], slot["seed"]
        case = cases[qid]
        folder = out / identifier(qid) / str(seed)
        original = read_json(primary / slot["comparison"])["comparison"]
        row = dict(id=qid, seed=seed, baseline=original["original"]["score"], previous=original["candidate"]["score"],
                   score=None, previous_comparison=slot["comparison"])
        rows.append(row)
        for attempt in range(1, cfg["max_attempts"] + 1):
            try:
                result = prefix_passages.answer(case["history"], case["question"], cfg, cfg["baseline"], seed, folder)
                break
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                row["error"] = repr(exc)
                diagnostic = dict(seed=seed, id=qid, attempt=attempt, error=repr(exc))
                bind(folder / ("trial-error-" + ref(diagnostic) + ".json"), diagnostic)
        else:
            row["status"] = "no_prediction"
            atomic_json(out / "results.json", dict(planned=len(evidence), rows=rows))
            continue
        row.pop("error", None)
        grade = judge_answer(root / "judge", gold[qid], "longmemeval", result["answer"], upstream=root / "upstream",
                             judge_config=dict(cfg["development_judge"], model_digest=cfg["qwen_digest"]))
        row.update(status=grade["status"], score=grade["score"], judge=grade["trace"],
                   prediction=str((folder / "answer.json").relative_to(root)))
        atomic_json(out / "results.json", dict(planned=len(evidence), rows=rows))
        print(qid, seed, row["baseline"], row["previous"], row["score"], flush=True)


def score_saved(primary):
    """Resolve pending blind grades after the native runs without starting any new prediction."""
    root = primary / read_json(primary / "execution-roots.json")["reasoningbank"]["development"]
    plan, _ = registration(root)
    cfg = plan["config"]
    out = root / "candidate-dev/reasoningbank" / prefix_passages.VERSION
    cohort = read_json(out / "plan.json")
    results = read_json(out / "results.json")
    slots = {(x["id"], x["seed"]) for x in cohort["slots"]}
    if cohort["registration"] != ref(plan) or {(x["id"], x["seed"]) for x in results["rows"]} != slots:
        raise ValueError("Wait for all registered native development slots before refreshing scores")
    gold = {g["id"]: g for g in iter_gold(root / "data", "longmemeval", split="dev") if g["id"] in {q for q, _ in slots}}
    for row in results["rows"]:
        if row.get("status") != "pending" or not row.get("prediction"):
            continue
        path = out / identifier(row["id"]) / str(row["seed"]) / "answer.json"
        if str(path.relative_to(root)) != row["prediction"]:
            raise ValueError("A pending grade points at another native run")
        j = judge_answer(root / "judge", gold[row["id"]], "longmemeval", read_json(path)["answer"],
                         upstream=root / "upstream", judge_config=dict(cfg["development_judge"], model_digest=cfg["qwen_digest"]))
        row.update(status=j["status"], score=j["score"], judge=j["trace"])
        atomic_json(out / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--score-saved", action="store_true")
    args = parser.parse_args()
    (score_saved if args.score_saved else run)(args.root.resolve())
