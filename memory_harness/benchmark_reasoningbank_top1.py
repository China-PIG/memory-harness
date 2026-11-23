"""Run a separately registered top-1 distilled-experience LongMemEval pilot."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

from memory_system.reasoningbank.experience import (
    BASE_WRITER, historical_query, numbered_turns, parse_items, task_messages, writer_messages,
)
from memory_system.reasoningbank.retrieval import BgeM3, retrieve

from .benchmark_analysis import write_paired_report
from .benchmark_data import iter_cases, iter_gold
from .benchmark_evidence import annotations
from .benchmark_execution import _gzip_json
from .benchmark_experiment import BASE, identifier
from .benchmark_formal_panel import _balanced, priority
from .benchmark_judging import judge_answer
from .benchmark_native import bind, locked, make_chat, read_json, write_trace
from .benchmark_results import atomic_json
from .benchmark_scoring import SOURCES
from .benchmark_transport import bge_pacing
from .credentials import read_key
from .records import ref

SYSTEM = "reasoningbank-top1"
BENCHMARK = "longmemeval"
CONFIG = BASE / "assets/benchmark-experiment-maas.json"
PRIOR_PANEL = BASE / "assets/benchmark-formal-panel-40-60.json"
DEFAULT_DATA = BASE / "runs/local/official-bench/data"
DEFAULT_ROOT = BASE / "runs/local/reasoningbank-top1-distilled"
LIMIT = 12000


class DispatchPace:
    def __init__(self, seconds):
        self.seconds = seconds
        self.last = 0.0
        self.lock = Lock()

    def wait(self):
        with self.lock:
            sleep(max(0, self.last + self.seconds - monotonic()))
            self.last = monotonic()


def plan_study(data, root):
    destination = root / "plan.json"
    manifest = read_json(data / "manifest.json")
    cfg = read_json(CONFIG)
    if destination.exists():
        plan = read_json(destination)
        if plan["dataset_ref"] != ref(manifest):
            raise ValueError("The registered dataset changed")
        return plan
    members = manifest["members"][BENCHMARK]
    prior = read_json(PRIOR_PANEL)
    seen = set(prior["ids"][BENCHMARK]) | set(prior["excluded"][BENCHMARK])
    by_path = {identifier(qid): qid for qid in members}
    for path in (BASE / "runs/local").glob("**/predictions/test/longmemeval/*/*"):
        if path.is_dir() and path.name in by_path:
            seen.add(by_path[path.name])
    pool = [qid for qid, row in members.items() if row["split"] == "test" and qid not in seen]
    abstentions = sorted((qid for qid in pool if qid.endswith("_abs")), key=lambda q: priority(BENCHMARK, q))
    test = _balanced(SYSTEM, pool, members, 24, abstentions[:1])
    if len({members[qid]["category"] for qid in test}) != 6:
        raise ValueError("The pilot requires all six held-out question categories")
    panel = {
        stage: sorted(qid for qid, row in members.items() if row["split"] == stage)
        for stage in ("dev", "validation")
    }
    panel["test"] = test
    plan = dict(
        dataset_ref=ref(manifest), excluded=sorted(seen), panel=panel, seeds=[42, 43],
        top_n=1, memory_chars=LIMIT, task=dict(cfg["task"], max_tokens=8192, timeout=150),
        writer=dict(cfg["maas_judge"], max_tokens=2048, timeout=90),
        judge=cfg["maas_judge"], upstream_scorer=SOURCES["LongMemEval"][1],
        max_attempts=2, baseline_writer=BASE_WRITER,
        selection="Require complete validation scoring, strictly positive gain, and no loss by seed. "
                  "Run the independent held-out pilot on the preregistered candidate regardless of the gate.",
    )
    bind(destination, plan)
    return plan


def case_path(root, case):
    return root / "predictions" / case["split"] / BENCHMARK / SYSTEM / identifier(case["id"])


def choose_history(root, case, embedder):
    directory = case_path(root, case)
    destination = directory / "top1.json"
    provenance = dict(id=case["id"], history_ref=ref(case["history"]), question=case["question"])
    if destination.exists():
        saved = read_json(destination)
        if saved["input"] != provenance:
            raise ValueError("Saved recall belongs to a different task")
        return saved["hit"]
    trace_path = directory / "recall.json.gz"
    if trace_path.exists():
        saved = _gzip_json(trace_path)
        if saved["input"] != provenance:
            raise ValueError("Saved recall trace belongs to a different task")
        bind(destination, dict(input=provenance, hit=saved["hit"], trace=trace_path.name))
        return saved["hit"]
    records = [
        dict(task_id=f"history-{i}", query=historical_query(session), memory_items=[])
        for i, session in enumerate(case["history"], 1)
    ]
    embedder.calls.clear()
    top, = retrieve(records, case["question"], embedder=embedder,
                    cache_path=root / "query-embeddings.sqlite", top_k=1)
    hit = {key: top[key] for key in ("task_id", "query", "rank", "score")}
    directory.mkdir(parents=True, exist_ok=True)
    trace = write_trace(directory, "recall", dict(input=provenance, hit=hit, calls=embedder.calls))
    bind(destination, dict(input=provenance, hit=hit, trace=trace))
    return hit


def get_experience(root, session, instruction, plan, pace):
    messages = writer_messages(session, instruction)
    binding = dict(messages=messages, writer=plan["writer"])
    directory = root / "experiences" / ref(binding)
    with locked(directory):
        destination = directory / "experience.json"
        if destination.is_file():
            saved = read_json(destination)
            if saved["data_ref"] != ref(binding):
                raise ValueError("Saved experience has a different writing input")
            return saved
        previous = sorted(directory.glob("attempt-*.json"))
        # Recover successful attempts if their final receipt was not published.
        for path in previous:
            saved = read_json(path)
            if saved.get("items"):
                result = dict(data_ref=ref(binding), items=saved["items"])
                bind(destination, result)
                return result
        model = make_chat(plan["writer"], "experience_writer", plan["writer"]["seed"])
        for attempt in range(len(previous) + 1, plan["max_attempts"] + 1):
            pace.wait()
            try:
                content = model.complete(messages)
                items = parse_items(content, len(numbered_turns(session)))
                bind(directory / f"attempt-{attempt}.json", dict(items=items, call=model.calls[-1]))
                result = dict(data_ref=ref(binding), items=items)
                bind(destination, result)
                return result
            except (RuntimeError, ValueError, KeyError) as exc:
                bind(directory / f"attempt-{attempt}.json", dict(error=str(exc), call=model.calls[-1]))
                sleep(2)
        return None


def task_answer(root, case, hit, arm, seed, instruction, plan, pace):
    directory = case_path(root, case) / str(seed) / arm
    row = {key: case[key] for key in ("id", "group", "category", "split", "benchmark")}
    with locked(directory):
        prediction = directory / "prediction.json"
        if prediction.exists():
            return read_json(prediction)
        session = case["history"][int(hit["task_id"].split("-")[-1]) - 1]
        experience = get_experience(root, session, instruction, plan, pace)
        common = dict(row, system=SYSTEM, seed=seed, arm=arm, track="maas_rubric", hit=hit["task_id"])
        if experience is None:
            result = dict(common, status="error", stage="extraction")
            bind(prediction, result)
            return result
        messages = task_messages(case["question"], experience["items"], plan["memory_chars"])
        common.update(experience_ref=experience["data_ref"], items=experience["items"], messages=messages)
        model = make_chat(plan["task"], "task", seed)
        previous = sorted(directory.glob("attempt-*.json"))
        for path in previous:
            saved = read_json(path)
            if saved.get("answer"):
                result = dict(common, status="predicted", answer=saved["answer"])
                bind(prediction, result)
                return result
        for attempt in range(len(previous) + 1, plan["max_attempts"] + 1):
            try:
                answer = model.complete(messages)
                bind(directory / f"attempt-{attempt}.json", dict(answer=answer, call=model.calls[-1]))
                result = dict(common, status="predicted", answer=answer)
                bind(prediction, result)
                return result
            except (RuntimeError, ValueError, KeyError) as exc:
                bind(directory / f"attempt-{attempt}.json", dict(error=str(exc), call=model.calls[-1]))
                sleep(2)
        result = dict(common, status="error", stage="task")
        bind(prediction, result)
        return result


def run_stage(root, data, upstream, plan, split, arms, workers, report, key):
    ids = set(plan["panel"][split])
    pace = DispatchPace(1.25)
    embedder = BgeM3(key)
    cases = {
        case["id"]: case for case in iter_cases(data, BENCHMARK, split=split) if case["id"] in ids
    }
    if cases.keys() != ids:
        raise ValueError("Registered questions missing from the dataset")
    jobs = []
    with ThreadPoolExecutor(max_workers=workers) as pool, bge_pacing(root):
        for qid in plan["panel"][split]:
            case = cases[qid]
            for attempt in range(plan["max_attempts"]):
                try:
                    hit = choose_history(root, case, embedder)
                    break
                except RuntimeError:
                    if attempt + 1 == plan["max_attempts"]:
                        raise
                    sleep(3)
            for seed in plan["seeds"]:
                for arm, instruction in arms.items():
                    jobs.append(pool.submit(task_answer, root, case, hit, arm, seed, instruction, plan, pace))
            print(split, "ranked", qid, hit["task_id"], flush=True)
        predictions = [f.result() for f in as_completed(jobs)]
    print(split, "predictions", dict(Counter(p["status"] for p in predictions)), flush=True)

    # References and annotation fields enter only after every prediction is saved.
    gold = {row["id"]: row for row in iter_gold(data, BENCHMARK, split=split) if row["id"] in ids}

    def score(prediction):
        row = {k: v for k, v in prediction.items() if k not in {"items", "messages", "answer"}}
        row["score"] = None
        if prediction["status"] == "predicted":
            for _ in range(plan["max_attempts"]):
                pace.wait()
                judgment = judge_answer(root / "judge", gold[row["id"]], BENCHMARK,
                                        prediction["answer"], judge_config=plan["judge"], upstream=upstream)
                if judgment["status"] != "pending":
                    break
            row.update(score=judgment["score"], judge_trace=judgment["trace"],
                       status={"complete": "scored", "exhausted": "judge_error",
                               "pending": "pending_score"}[judgment["status"]])
        raw = gold[row["id"]]["raw"]
        supporting, _ = annotations(raw, cases[row["id"]]["history"])
        row["supporting_history_hit"] = row["hit"] in supporting
        marked = {t["turn"] for t in supporting.get(row["hit"], ())}
        cited = {n for item in prediction.get("items", ()) for n in item["source_turns"]}
        row["cited_marked_turns"] = sorted(marked & cited)
        row["marked_turns_in_hit"] = sorted(marked)
        return row

    with ThreadPoolExecutor(max_workers=min(4, workers)) as pool:
        rows = list(pool.map(score, sorted(predictions, key=lambda r: (r["id"], r["seed"], r["arm"]))))
    atomic_json(report / "rows.json", rows)
    scored = Counter((r["arm"], r["status"]) for r in rows)
    print(split, "scored outcomes", dict(scored), flush=True)
    if set(arms) == {"A", "B"}:
        return write_paired_report(report, rows, planned=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("diagnose", "compare"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_DATA.parent / "upstream")
    parser.add_argument("--candidate", type=Path, help="Development-based writer addendum in plain text")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or (args.phase == "compare" and args.candidate is None):
        parser.error("Use positive workers and supply --candidate for the compare phase")
    root, data, upstream = args.root.resolve(), args.data.resolve(), args.upstream.resolve()
    key = read_key(interactive=False)
    with locked(root):
        plan = plan_study(data, root)
        baseline = {"A": plan["baseline_writer"]}
        if args.phase == "diagnose":
            run_stage(root, data, upstream, plan, "dev", baseline, args.workers, root / "diagnosis", key)
            return
        diagnosis = read_json(root / "diagnosis/rows.json")
        addendum = args.candidate.read_text(encoding="utf-8").strip()
        if not addendum:
            raise ValueError("The candidate writer addendum must contain instructions")
        candidate = dict(addendum=addendum, diagnosis_ref=ref(diagnosis))
        arms = dict(baseline, B=baseline["A"] + "\n\n" + candidate["addendum"])
        bind(root / "candidate.json", candidate)
        bind(root / "writer-prompts.json", arms)
        run_stage(root, data, upstream, plan, "dev", arms, args.workers, root / "reports/dev", key)
        validation = run_stage(root, data, upstream, plan, "validation", arms, args.workers,
                               root / "reports/validation", key)
        section, = validation["systems"]
        paired = section["paired_micro"]
        eligible = (paired["n_scored"] == paired["n_planned"] and paired["delta"] > 0
                    and all(row["delta"] is not None and row["delta"] >= 0 for row in section["by_seed"].values()))
        bind(root / "frozen.json", dict(plan_ref=ref(plan), writers=arms,
                                       validation_ref=ref(validation), validation_passed=eligible,
                                       source_refs={
                                           name: ref((BASE / name).read_text(encoding="utf-8"))
                                           for name in ("memory_harness/benchmark_reasoningbank_top1.py",
                                                        "memory_system/reasoningbank/experience.py")
                                       }))
        print("Validation gate", eligible, flush=True)
        run_stage(root, data, upstream, plan, "test", arms, args.workers, root / "reports/test", key)
        print("Top-1 pilot complete", root / "reports/test/report.md", flush=True)


if __name__ == "__main__":
    main()
