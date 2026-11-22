"""Registered native memory experiment: python -m memory_harness.benchmark_experiment --help."""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from statistics import mean

from memory_system import bounded_reasoningbank
from memory_system.frozen import export_runtime, normal_prediction, system_version

from .benchmark_multi_passages import VERSION as MULTI_PASSAGES
from .benchmark_data import iter_cases, iter_gold
from .benchmark_development import run_paired_development
from . import benchmark_formal_panel as panel
from .benchmark_execution import recover_capture
from .benchmark_native import bind, make_chat, native_capture, read_json
from .benchmark_judging import TRACKS, rubric_config
from .benchmark_transport import bge_pacing
from .prompts import POLICY_PRESETS
from .records import ref, restore_decision

BASE = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = BASE / "runs/local/official-bench"
DEFAULT_CONFIG = BASE / "assets/benchmark-experiment.json"


def identifier(case_id):
    return sha256(case_id.encode("utf-8")).hexdigest()[:20]


def register(root, config_path):
    cfg = read_json(config_path)
    data = read_json(root / "data/manifest.json")
    groups = defaultdict(list)
    for case_id, member in data["members"]["longmemeval"].items():
        if member["split"] == "dev":
            groups[member["category"]].append(case_id)
    for ids in groups.values():
        ids.sort(key=identifier)
    discovery = [
        groups[g][i]
        for i in range(cfg["development"]["discovery_per_category"])
        for g in sorted(groups)
        if i < len(groups[g])
    ]
    versions = {s: system_version(s, cfg, cfg["baseline"]) for s in cfg["systems"]}
    plan = dict(
        config=cfg,
        data_manifest_ref=ref(data),
        development_ids=discovery,
        sources=data["sources"],
        members_ref=data["membership_sha256"],
        initial_policy_refs={k: ref(v) for k, v in POLICY_PRESETS.items()},
        baseline_versions=versions,
    )
    bind(root / "registration.json", plan)
    return plan


def registration(root):
    plan = read_json(root / "registration.json")
    manifest = read_json(root / "data/manifest.json")
    if plan["data_manifest_ref"] != ref(manifest):
        raise ValueError("Frozen data manifest changed")
    return plan, manifest


def candidate(root, system, name):
    return read_json(root / "candidates" / system / (name + ".json"))


def add_candidate(root, system, settings_path, evidence_path, basis):
    plan, _ = registration(root)
    cfg = plan["config"]
    evidence_path = evidence_path.resolve()
    if not evidence_path.is_relative_to(
        (root / "predictions/dev/longmemeval" / system).resolve()
    ):
        raise ValueError(
            "Candidate evidence must belong to this system's development run"
        )
    evidence = read_json(evidence_path)
    if (
        evidence.get("split") != "dev"
        or evidence.get("id") not in plan["development_ids"]
    ):
        raise ValueError("Unregistered development evidence")
    if (root / "validation" / system / "candidate-set.json").exists():
        raise ValueError("Validation candidate set already sealed")
    settings = dict(cfg["baseline"])
    patch = read_json(settings_path)
    if not patch or set(patch) - settings.keys() or not basis.strip():
        raise ValueError(
            "Supply an actual supported strategy change and a development basis"
        )
    settings.update(patch)
    validate_settings(settings, cfg["baseline"])
    if settings == cfg["baseline"]:
        raise ValueError("Candidate duplicates native")
    version = system_version(system, cfg, settings)
    if settings["rank"] == MULTI_PASSAGES:
        profile = root / "bounded-reasoningbank.json"
        if not profile.exists():
            control = system_version(system, cfg, cfg["baseline"], bounded=True)
            bind(profile, dict(parent=ref(plan), versions={"A": control}))
        bounded_reasoningbank.control_version(root, plan, cfg, cfg["baseline"])
    artifact = dict(
        system=system,
        settings=settings,
        version=version,
        basis=basis,
        evidence_path=str(evidence_path.relative_to(root)),
        evidence_ref=ref(evidence),
        plan_ref=ref(plan),
    )
    name = ref(artifact)
    bind(root / "candidates" / system / (name + ".json"), artifact)
    return name


def validate_settings(settings, baseline):
    if settings["rank"] not in {
        "native",
        "lexical-v1",
        "reverse",
        "dialogue-passages-v1",
        "prefix-and-passages-v1",
        MULTI_PASSAGES,
    } or settings["context_strategy"] not in {
        "plain-fields-v1",
        "unit-id-order-v1",
        "whole-fields-v1",
    }:
        raise ValueError("Unknown native rank or delivery strategy")
    if type(settings["top_n"]) is not int or settings["top_n"] < 1:
        raise ValueError("Invalid retrieval depth")
    if (
        type(settings["memory_chars"]) is not int
        or not 0 <= settings["memory_chars"] <= baseline["memory_chars"]
    ):
        raise ValueError("Candidate exceeds the common delivery budget")


def arms_for(root, plan, phase, system):
    cfg = plan["config"]
    baseline = cfg["baseline"]
    if plan["baseline_versions"][system] != system_version(system, cfg, baseline):
        raise ValueError("Runtime differs from registered native system")
    if phase == "dev":
        return {"discovery": baseline}
    control = None
    if system == "reasoningbank" and (root / "bounded-reasoningbank.json").is_file():
        control = bounded_reasoningbank.control_version(root, plan, cfg, baseline)
    if phase == "validation":
        names = sorted(p.stem for p in (root / "candidates" / system).glob("*.json"))
        if not names:
            raise ValueError(
                "Register a development-grounded candidate before validation"
            )
        arms = {"A": baseline}
        for name in names:
            obj = candidate(root, system, name)
            if obj["plan_ref"] != ref(plan) or obj["version"] != system_version(
                system, cfg, obj["settings"]
            ):
                raise ValueError("Candidate differs from the registered implementation")
            if obj["settings"]["rank"] == MULTI_PASSAGES and control is None:
                raise ValueError("Multi-passage validation requires the matching embedding control")
            if control is not None and obj["settings"]["rank"] not in bounded_reasoningbank.DELIVERY_STRATEGIES:
                raise ValueError("The candidate does not use this validation study's embedding adapter")
            arms[name] = obj["settings"]
        bind(root / "validation" / system / "candidate-set.json", names)
        return arms
    frozen = read_json(root / "frozen" / (system + ".json"))
    if "bge_limit" in frozen["version"] and control is None:
        raise ValueError("Frozen ReasoningBank requires the matched embedding control")
    version = control if control and frozen["identity_control"] else system_version(
        system, cfg, frozen["settings"])
    if frozen["plan_ref"] != ref(plan) or frozen["version"] != version:
        raise ValueError("Frozen system differs from this registered executable")
    return {"A": baseline, "B": frozen["settings"]}


def member_ids(plan, manifest, benchmark, split, *, scope=None):
    if (benchmark == "locomo") != (split == "external"):
        raise ValueError("External evaluation requires LoCoMo")
    if scope and split in panel.FORMAL:
        return scope["ids"][benchmark]
    if split == "dev":
        return plan["development_ids"]
    return sorted(
        (i for i, m in manifest["members"][benchmark].items() if m["split"] == split),
        key=identifier,
    )


def work_directory(root, split, benchmark, system, case_id, seed, arm):
    return (
        panel.output_root(root, split)
        / "predictions"
        / split
        / benchmark
        / system
        / identifier(case_id)
        / str(seed)
        / arm
    )


def _discovery(directory, case, system, cfg, settings, seed, captures_from=None):
    capture_source = None
    if captures_from is None:
        recover_capture(directory)
        snapshot, process = native_capture(directory, case, system, cfg, settings, seed)
    else:
        source = work_directory(captures_from, "dev", case["benchmark"], system, case["id"], seed, "discovery")
        binding = read_json(source / "capture-input.json")
        capture = read_json(source / "capture.json")
        snapshot = restore_decision(capture["snapshot"])
        if (binding["id"], binding["seed"], binding["history_ref"], binding["question"]) != (
            case["id"], seed, ref(case["history"]), case["question"]
        ) or (snapshot.retrieval.query.id, snapshot.retrieval.query.text,
              snapshot.retrieval.top_n, snapshot.original_observation.prepared.policy.memory_chars,
              snapshot.original_observation.prepared.policy.version) != (
            case["id"], case["question"], settings["top_n"], settings["memory_chars"], settings["context_strategy"]
        ):
            raise ValueError("Development capture differs from the registered question, seed, history, or budget")
        capture_source = dict(path=str(source / "capture.json"), snapshot_ref=ref(snapshot), input_ref=ref(binding))
        bind(directory / "replay-capture.json", capture_source)
        process = {"usage": None}
    report = run_paired_development(
        directory / "paired",
        snapshot,
        benchmark=case["benchmark"],
        system=system,
        decision_model=make_chat(cfg["decision"], "decision", seed),
        task_model=make_chat(cfg["task"], "task", seed),
        max_task_calls=cfg["task_calls"],
    )
    # Every revision (including retryable partial reports) has a new content-addressed reference.
    summary = dict(
        id=case["id"],
        split="dev",
        group=case["group"],
        category=case["category"],
        seed=seed,
        system=system,
        benchmark=case["benchmark"],
        answers=report["answers"],
        arms=report["arms"],
        report_file="paired/" + report["report_file"],
        decision_input=report["decision_input"],
        memory_usage=process["usage"],
    )
    if capture_source is not None:
        summary["capture_source"] = capture_source
    bind(directory / ("discovery-" + ref(summary) + ".json"), summary)
    return summary


def run(root, args):
    plan, manifest = registration(root)
    cfg = plan["config"]
    captures_from = getattr(args, "dev_captures_from", None)
    if captures_from is not None:
        captures_from = captures_from.resolve()
        if args.split != "dev" or captures_from == root:
            raise ValueError("Development replay requires a separate source and a dev run")
        _, source_manifest = registration(captures_from)
        if source_manifest["membership_sha256"] != manifest["membership_sha256"]:
            raise ValueError("Development replay source uses different benchmark membership")
    benchmark = "locomo" if args.split == "external" else "longmemeval"
    names = args.system or cfg["systems"]
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    if (
        set(seeds) - set(cfg["seeds"])
        or set(names) - set(cfg["systems"])
        or args.workers < 1
    ):
        raise ValueError("Unregistered system or seed or invalid worker count")
    if args.split == "dev" and plan["initial_policy_refs"] != {
        k: ref(v) for k, v in POLICY_PRESETS.items()
    }:
        raise ValueError("P0 or P1 differs from registration")
    scope = panel.read_scope(root, manifest) if args.split in panel.FORMAL else None
    if scope:
        eligible = []
        for system in names:
            file = root / "frozen" / (system + ".json")
            if file.exists():
                arms_for(root, plan, args.split, system)
                if panel.admit(root, plan, system, read_json(file), scope):
                    eligible.append(system)
        if not eligible:
            print("No eligible non-identity frozen system for this panel. No formal jobs dispatched.")
            return 0
        names = eligible
    ordered = member_ids(plan, manifest, benchmark, args.split, scope=scope)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        ordered = ordered[: args.limit]
    arms = {s: arms_for(root, plan, args.split, s) for s in names}
    wanted = set(ordered)
    cases = {
        c["id"]: c
        for c in iter_cases(root / "data", benchmark, split=args.split)
        if c["id"] in wanted
    }
    failures = 0

    def run_one(case, system, seed, arm, settings):
        directory = work_directory(
            root, args.split, benchmark, system, case["id"], seed, arm
        )
        for attempt in range(1, cfg["max_attempts"] + 1):
            try:
                if args.split == "dev":
                    result = _discovery(directory, case, system, cfg, settings, seed, captures_from)
                    if result["answers"]["original"] is None or any(
                        arm["status"] in {"decision_error", "agent_error"}
                        for arm in result["arms"].values()
                    ):
                        raise RuntimeError(
                            "A development transport or execution branch lacks its prediction"
                        )
                    return {k: bool(value) for k, value in result["answers"].items()}
                result = normal_prediction(
                    directory, case, system, cfg, settings, seed, arm
                )
                return result["status"]
            except Exception as exc:
                error = dict(
                    id=case["id"],
                    system=system,
                    benchmark=benchmark,
                    split=args.split,
                    arm=arm,
                    seed=seed,
                    error=repr(exc),
                    attempt=attempt,
                )
                directory.mkdir(parents=True, exist_ok=True)
                bind(directory / ("error-" + ref(error) + ".json"), error)
                if attempt == cfg["max_attempts"]:
                    raise
                time.sleep(2)

    # Only submitted cases enter the executor; output paths isolate arms and seeds.
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {
            executor.submit(run_one, cases[i], s, seed, a, settings): (s, i, seed, a)
            for i in ordered
            for s in names
            for seed in seeds
            for a, settings in arms[s].items()
        }
        for job in as_completed(jobs):
            try:
                status = job.result()
            except Exception as err:
                status = f"error: {err}"
                failures += 1
            print(*jobs[job], status, flush=True)
    return int(bool(failures))


def probe_candidate(root, system, name, case_ids, candidate_origin=None, *, saved_only=False):
    """Run a complete candidate system and compare its answer to the shared original on development."""
    from .benchmark_judging import judge_answer

    plan, _ = registration(root)
    cfg = plan["config"]
    origin = Path(candidate_origin).resolve() if candidate_origin else root
    if ref(registration(origin)[0]) != ref(plan):
        raise ValueError("Candidate and labeled development captures belong to different experiments")
    item = candidate(origin, system, name)
    if ref(item) != name or item["plan_ref"] != ref(plan) or item["version"] != system_version(system, cfg, item["settings"]):
        raise ValueError("Candidate source differs from registration")
    full_panel = case_ids is None
    if full_panel:
        case_ids = plan["development_ids"]
    if set(case_ids) - set(plan["development_ids"]):
        raise ValueError("Candidate probes require registered development members")
    if origin != root or full_panel:
        filename = "full-panel.json" if full_panel else "probe-plan.json"
        bind(root / "candidate-dev" / system / name / filename,
             dict(candidate=name, origin=str(origin), plan_ref=ref(plan), members=case_ids,
                  seeds=cfg["seeds"], scope="Development-only native transfer test"))
    gold = {
        g["id"]: g
        for g in iter_gold(root / "data", "longmemeval", split="dev")
        if g["id"] in case_ids
    }
    track = cfg.get("validation_track", "qwen")
    judge = rubric_config(cfg, track)
    for case in iter_cases(root / "data", "longmemeval", split="dev"):
        qid = case["id"]
        if qid not in case_ids:
            continue
        for seed in cfg["seeds"]:
            base = (
                work_directory(
                    root, "dev", "longmemeval", system, qid, seed, "discovery"
                )
                / "paired/original.json"
            )
            baseline = read_json(base) if base.is_file() else {}
            original_answer = baseline.get("answer") if baseline.get("status") == "completed" else None
            exhausted = []
            if original_answer is None:
                exhausted = [p for p in sorted(base.parent.parent.glob("error-*.json"))
                             if read_json(p)["attempt"] == cfg["max_attempts"]]
                if not exhausted:
                    print("waiting for native development answer", qid, seed, flush=True)
                    continue
            directory = (
                root / "candidate-dev" / system / name / identifier(qid) / str(seed)
            )
            if saved_only and not (directory / "answer.json").is_file():
                continue
            result = None
            for attempt in range(1, cfg["max_attempts"] + 1):
                try:
                    result = normal_prediction(directory, case, system, cfg, item["settings"], seed, name)
                    break
                except Exception as exc:
                    error = dict(split="dev", id=qid, seed=seed, candidate=name, attempt=attempt, error=repr(exc))
                    bind(directory / ("probe-error-" + ref(error) + ".json"), error)
                    if attempt == cfg["max_attempts"]:
                        print(qid, seed, "candidate did not produce a prediction", repr(exc), flush=True)
            if result is None:
                continue
            comparison = {}
            for arm, answer in (
                ("original", original_answer),
                ("candidate", result["answer"]),
            ):
                if answer is None:
                    comparison[arm] = dict(answer=None, score=None, track=TRACKS[track], trace=None,
                                           execution_error=str(exhausted[0].relative_to(root)))
                    continue
                j = judge_answer(
                    root / "judge",
                    gold[qid],
                    "longmemeval",
                    answer,
                    judge_config=judge,
                    upstream=root / "upstream",
                )
                comparison[arm] = dict(
                    answer=answer, score=j["score"], track=j["track"], trace=j["trace"]
                )
            out = dict(
                split="dev", id=qid, seed=seed, version=name, comparison=comparison
            )
            bind(directory / ("comparison-" + ref(out) + ".json"), out)
            print(qid, seed, {k: v["score"] for k, v in comparison.items()}, flush=True)


def verified_judge_failure(root, row):
    if row.get("status") != "judge_error" or not row.get("judge_trace") or not row.get("prediction_ref"):
        return False
    folder = Path(row["judge_trace"]).resolve()
    if folder.parent != (root / "judge/longmemeval").resolve() or not (folder / "exhausted.json").is_file():
        return False
    from .benchmark_judging import _fingerprint, _journal, generation_sent

    source = read_json(folder / "input.json")
    terminal = read_json(folder / "exhausted.json")
    journal = _journal(folder)
    return (folder.name == _fingerprint(source) and source["track"] == terminal["track"] == row.get("track", "qwen_ollama")
            and terminal["status"] == "exhausted" and terminal["score"] is None
            and source["id"] == row["id"] and ref(source["prediction"]) == row["prediction_ref"]
            and not any(j["status"] == "ok" for j in journal)
            and sum(j["status"] == "error" and generation_sent(j) for j in journal) >= 2)


def freeze_system(root, system):
    plan, manifest = registration(root)
    cfg = plan["config"]
    track = TRACKS[cfg.get("validation_track", "qwen")]
    names = read_json(root / "validation" / system / "candidate-set.json")
    ids = member_ids(plan, manifest, "longmemeval", "validation")
    eligible = []
    checks = {}
    for name in ["A", *names]:
        rows = read_json(
            root
            / "scores"
            / track
            / "validation"
            / "longmemeval"
            / system
            / (name + ".json")
        )
        expected = {(qid, seed) for qid in ids for seed in cfg["seeds"]}
        by_key = {(r["id"], r["seed"]): r for r in rows}
        if (
            set(by_key) != expected
            or len(by_key) != len(rows)
            or any(
                r.get("track") != track
                or r.get("system") != system
                or r.get("arm") != name
                or r.get("split") != "validation"
                or r.get("benchmark") != "longmemeval"
                or not (
                    (
                        r.get("score") in (0, 1)
                        and r["status"] in {"scored", "completed"}
                    )
                    or (
                        r.get("score") is None
                        and r["status"] == "error"
                        and r.get("error_file")
                    )
                    or (r.get("score") is None and verified_judge_failure(root, r))
                )
                for r in rows
            )
        ):
            raise ValueError(
                "Validation has missing, pending or incorrectly bound fixed-judge slots"
            )
        bind(root / "validation" / system / "score-snapshots" / (ref(rows) + ".json"), rows)
        if name == "A":
            baseline = by_key
            checks[name] = dict(scores_ref=ref(rows))
            continue
        unavailable = sum(
            by_key[k]["score"] is None or baseline[k]["score"] is None for k in expected
        )
        if unavailable:
            checks[name] = dict(
                eligible=False, unavailable_pairs=unavailable, scores_ref=ref(rows)
            )
            continue
        diffs = [
            mean(by_key[i, seed]["score"] - baseline[i, seed]["score"] for i in ids)
            for seed in cfg["seeds"]
        ]
        checks[name] = dict(delta_by_seed=diffs, scores_ref=ref(rows))
        obj = candidate(root, system, name)
        if min(diffs) >= 0 and mean(diffs) > 0:
            edits = sum(cfg["baseline"][k] != v for k, v in obj["settings"].items())
            eligible.append((-mean(diffs), edits, name))
    selected = min(eligible)[2] if eligible else "A"
    settings = (
        cfg["baseline"]
        if selected == "A"
        else candidate(root, system, selected)["settings"]
    )
    if selected == "A" and system == "reasoningbank" and (root / "bounded-reasoningbank.json").is_file():
        version = bounded_reasoningbank.control_version(root, plan, cfg, settings)
    else:
        version = system_version(system, cfg, settings)
    out = dict(
        system=system,
        plan_ref=ref(plan),
        selected=selected,
        checks=checks,
        settings=settings,
        version=version,
        identity_control=selected == "A",
    )
    bind(root / "frozen" / (system + ".json"), out)
    export_runtime(root / "frozen/runtime" / (system + ".json"), out, cfg)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = p.add_subparsers(dest="action", required=True)
    init = sub.add_parser("register")
    init.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    launch = sub.add_parser("run")
    launch.add_argument(
        "--split", choices=["dev", "validation", "test", "external"], required=True
    )
    launch.add_argument("--system", action="append")
    launch.add_argument("--seed", type=int)
    launch.add_argument("--limit", type=int)
    launch.add_argument("--workers", type=int, default=2)
    launch.add_argument("--dev-captures-from", type=Path, help="Replay registered development captures from this run")
    cand = sub.add_parser("candidate")
    cand.add_argument("--system", required=True)
    cand.add_argument("--settings", type=Path, required=True)
    cand.add_argument("--evidence", type=Path, required=True)
    cand.add_argument("--basis", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--system", required=True)
    probe.add_argument("--candidate", required=True)
    members = probe.add_mutually_exclusive_group(required=True)
    members.add_argument("--id", action="append")
    members.add_argument("--all-dev", action="store_true", help="Compare the sealed native candidate on every registered development question and seed")
    probe.add_argument("--candidate-origin", type=Path, help="Identically registered root holding the sealed candidate")
    probe.add_argument("--saved-only", action="store_true", help="Score existing native probe predictions without starting new tasks")
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--system", required=True)
    score = sub.add_parser("score")
    score.add_argument(
        "--split", choices=["dev", "validation", "test", "external"], required=True
    )
    score.add_argument("--system", action="append")
    score.add_argument("--track", choices=TRACKS, required=True)
    score.add_argument("--prime", action="store_true", help="Judge available predictions without publishing an incomplete score panel")
    report = sub.add_parser("report")
    report.add_argument("--track", choices=TRACKS, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "register":
        print("registered", ref(register(root, args.config)))
    elif args.action == "score":
        from .benchmark_results import score_phase

        score_phase(root, args.split, args.system, args.track, prime=args.prime)
    elif args.action == "report":
        from .benchmark_results import formal_report

        formal_report(root, args.track)
    elif args.action == "probe":
        with bge_pacing(root):
            probe_candidate(root, args.system, args.candidate, args.id, args.candidate_origin, saved_only=args.saved_only)
    elif args.action == "candidate":
        print(
            add_candidate(root, args.system, args.settings, args.evidence, args.basis)
        )
    elif args.action == "freeze":
        print(freeze_system(root, args.system)["selected"])
    else:
        with bge_pacing(root):
            return run(root, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
