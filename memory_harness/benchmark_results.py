"""Join registered prediction slots to the original scoring data only after inference."""

import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from .benchmark_analysis import summarize_paired, write_paired_report
from .benchmark_costs import judge_costs, native_usage
from .benchmark_data import iter_gold
from .benchmark_judging import judge_answer
from . import benchmark_formal_panel as panel
from .benchmark_native import bind, read_json
from .records import ref


def atomic_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def reconcile_judgments(by_arm):
    """Use a completed blind judgment for every identical input in this scoring pass."""
    rows = [row for panel in by_arm.values() for row in panel if row.get("judge_trace")]

    def key(row):
        return row["id"], row["prediction_ref"], row["track"], row["judge_trace"]

    completed = {}
    for row in rows:
        if row["status"] == "scored":
            value = completed.setdefault(key(row), row["score"])
            if value != row["score"]:
                raise ValueError("One immutable judge trace contains conflicting grades")
    for row in rows:
        identity = key(row)
        if row["status"] == "pending_score" and identity in completed:
            row.update(score=completed[identity], status="scored", resolved_from_shared_judgment=True)
            row.pop("reason", None)


def score_phase(root, split, names, track, *, cached_only=False, prime=False):
    from .benchmark_experiment import member_ids, registration, work_directory

    plan, manifest = registration(root)
    cfg = plan["config"]
    benchmark = "locomo" if split == "external" else "longmemeval"
    if benchmark == "locomo":
        if track != "official":
            raise ValueError("LoCoMo uses its official local evaluator")
        actual_track = "official_locomo"
    else:
        actual_track = "qwen_ollama" if track == "qwen" else "official_openai"
    systems = names or cfg["systems"]
    if set(systems) - set(cfg["systems"]):
        raise ValueError("Unknown system")
    scope = panel.read_scope(root, manifest) if split in panel.FORMAL else None
    if scope:
        selected = panel.selection(root)
        systems = [s for s in systems if selected and selected["system"] == s]
        if not systems:
            return actual_track
        frozen = read_json(root / "frozen" / (systems[0] + ".json"))
        if not panel.admit(root, plan, systems[0], frozen, scope):
            raise ValueError("Selected frozen system changed")
    if split in ("test", "external") and any(not (root / "frozen" / (s + ".json")).is_file() for s in systems):
        raise ValueError("Formal scoring requires a frozen system")
    ids = member_ids(plan, manifest, benchmark, split, scope=scope)
    wanted = set(ids)
    refs = {}
    for g in iter_gold(root / "data", benchmark, split=split):
        if g["id"] not in wanted:
            continue
        raw = g["raw"]
        if benchmark == "longmemeval":
            raw = {
                k: raw[k]
                for k in ("question_id", "question", "answer", "question_type")
            }
        refs[g["id"]] = dict(g, raw=raw)
    for system in systems:
        if split == "dev":
            arm_names = ["original", *cfg["development"]["policies"]]
        elif split == "validation":
            arm_names = [
                "A",
                *read_json(root / "validation" / system / "candidate-set.json"),
            ]
        else:
            arm_names = ["A", "B"]
        by_arm = defaultdict(list)
        for qid in ids:
            member = manifest["members"][benchmark][qid]
            for seed in cfg["seeds"]:
                for arm in arm_names:
                    directory = work_directory(
                        root,
                        split,
                        benchmark,
                        system,
                        qid,
                        seed,
                        "discovery" if split == "dev" else arm,
                    )
                    row = dict(
                        benchmark=benchmark,
                        system=system,
                        id=qid,
                        group=member["group"],
                        category=member["category"],
                        seed=seed,
                        split=split,
                        arm=arm,
                        track=actual_track,
                        status="not_run",
                        score=None,
                    )
                    answer = None
                    if split == "dev":
                        files = sorted(
                            directory.glob("discovery-*.json"),
                            key=lambda p: p.stat().st_mtime_ns,
                        )
                        files = [
                            f
                            for f in files
                            if read_json(f).get("decision_input", {}).get("version")
                            == "decision-v2"
                        ]
                        if files:
                            record = read_json(files[-1])
                            answer = record["answers"][arm]
                            row.update(
                                prediction_file=str(files[-1].relative_to(root)),
                                status="pending_score"
                                if answer is not None
                                else "error",
                            )
                            if arm != "original":
                                row["intervention"] = record["arms"][arm]
                    elif (directory / "answer.json").exists():
                        result = read_json(directory / "answer.json")
                        if any(
                            result[k] != row[k]
                            for k in (
                                "id",
                                "system",
                                "seed",
                                "arm",
                                "split",
                                "benchmark",
                            )
                        ):
                            raise ValueError(
                                "Prediction does not belong to this registered slot"
                            )
                        answer = result["answer"]
                        row.update(
                            status="pending_score",
                            prediction_file=str(
                                (directory / "answer.json").relative_to(root)
                            ),
                            memory_usage=result["memory_usage"],
                            task_usage=result["task_usage"],
                        )
                    if answer is None:
                        errors = sorted(
                            directory.glob("error-*.json"),
                            key=lambda p: p.stat().st_mtime_ns,
                        )
                        if (
                            errors
                            and read_json(errors[-1]).get("attempt")
                            == cfg["max_attempts"]
                        ):
                            row.update(
                                status="error",
                                error_file=str(errors[-1].relative_to(root)),
                            )
                    if answer is not None:
                        missing_key = actual_track == "official_openai" and not os.environ.get("OPENAI_API_KEY")
                        judged = judge_answer(
                            root / "judge",
                            refs[qid],
                            benchmark,
                            answer,
                            judge_config={
                                **cfg["development_judge"],
                                "model_digest": cfg["qwen_digest"],
                            }
                            if track == "qwen"
                            else None,
                            upstream=root / "upstream",
                            **({"cached_only": True} if cached_only or missing_key else {}),
                        )
                        if judged["track"] != actual_track:
                            raise ValueError("Judge track changed")
                        row.update(
                            score=judged["score"],
                            status="scored"
                            if judged["score"] is not None
                            else "pending_score",
                            judge_trace=judged["trace"],
                            judge_usage=judged["usage"],
                            prediction_ref=ref(answer),
                        )
                        if judged["score"] is None:
                            row["reason"] = judged.get("reason") or "Judge result pending"
                            if not judged["trace"]:
                                # A read-only cache miss and an unavailable official
                                # credential have no physical scoring attempt to charge.
                                row.pop("judge_usage")
                            if judged.get("status") == "exhausted":
                                row["status"] = "judge_error"
                            if missing_key and not judged["trace"]:
                                row["reason"] = "Official OpenAI judge credentials unavailable"
                    if prime:
                        # Stored judgments can be shared with the final scorer while
                        # workers are still filling in the rest of this panel.
                        continue
                    if split != "dev" and directory.is_dir():
                        account = native_usage(directory)
                        row["usage"] = account["usage"]
                        row["cost_audit"] = {
                            "known_subtotal": account["known_subtotal"],
                            "issues": account["issues"],
                        }
                    by_arm[arm].append(row)
        reconcile_judgments(by_arm)
        for arm, rows in by_arm.items():
            dest = (
                panel.output_root(root, split)
                / "scores"
                / actual_track
                / split
                / benchmark
                / system
                / (arm + ".json")
            )
            atomic_json(dest, rows)
            print(
                system,
                split,
                actual_track,
                arm,
                "scored",
                sum(r["score"] is not None for r in rows),
                "/",
                len(rows),
                flush=True,
            )
    return actual_track


def validation_report(root, system, destination):
    """Summarize selected and disqualified candidates against the immutable freeze evidence."""
    from .benchmark_experiment import registration
    from memory_system.frozen import export_runtime

    plan, manifest = registration(root)
    frozen = read_json(root / "frozen" / (system + ".json"))
    if frozen["plan_ref"] != ref(plan):
        raise ValueError("Unrelated validation freeze")
    export_runtime(root / "frozen/runtime" / (system + ".json"), frozen, plan["config"])
    panels = {}
    for name, check in frozen["checks"].items():
        digest = check["scores_ref"]
        snapshot = root / "validation" / system / "score-snapshots" / (digest + ".json")
        file = root / "scores/qwen_ollama/validation/longmemeval" / system / (name + ".json")
        rows = read_json(snapshot if snapshot.exists() else file)
        if ref(rows) != digest:
            raise ValueError("Cannot reconstruct the actual scores used for selection")
        bind(snapshot, rows)
        panels[name] = [dict(row, group=manifest["members"]["longmemeval"][row["id"]]["group"],
                             category=manifest["members"]["longmemeval"][row["id"]]["category"],
                             arm="A" if name == "A" else "B") for row in rows]
    result = {"system": system, "frozen": frozen, "candidates": {}}
    lines = [f"# {system} 验证集候选对照", "", f"冻结选择为 `{frozen['selected']}`。评分采用登记的 Qwen 盲评。",
             "", "|候选|完整配对 / 计划|原生正确|候选正确|错变对|对变错|都对|都错|完整配对净变化|执行失败按零分的净变化|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    seed_rows = []
    for name, panel in panels.items():
        if name == "A":
            continue
        rows = panels["A"] + panel
        stats = summarize_paired(rows, planned=rows)["systems"][0]
        result["candidates"][name] = stats
        paired, sens = stats["paired_micro"], stats["all_task_failure_sensitivity"]
        trans = paired["transitions"]
        def percentage(value):
            return "缺分" if value is None else f"{value * 100:+.2f} 个百分点"
        lines.append(f"|`{name[:12]}`|{paired['n_scored']} / {paired['n_planned']}|"
                     f"{trans['both_right'] + trans['right_to_wrong']}|{trans['both_right'] + trans['wrong_to_right']}|"
                     f"{trans['wrong_to_right']}|{trans['right_to_wrong']}|{trans['both_right']}|{trans['both_wrong']}|"
                     f"{percentage(paired['delta'])}|{percentage(sens['delta'])}|")
        variation = stats["seed_variation"]
        for seed, by_seed in stats["by_seed"].items():
            common = variation["by_seed"].get(seed, {})
            seed_rows.append(f"|`{name[:12]}`|{seed}|{by_seed['n_scored']}|{percentage(by_seed['delta'])}|"
                             f"{variation['n_common_questions']}|{percentage(common.get('delta'))}|")
    lines.extend(["", "|候选|种子|该种子有分的配对|净变化|所有种子均有分的共同题数|在共同题上净变化|",
                  "|---|---:|---:|---:|---:|---:|", *seed_rows])
    for name, check in frozen["checks"].items():
        if check.get("unavailable_pairs"):
            lines.extend(["", f"候选 `{name[:12]}` 有 {check['unavailable_pairs']} 个配对缺失，未满足登记的完整覆盖条件。"])
    lines.extend(["", "可比配对的变化描述已有两份评分的样本。冻结选择仍使用登记时的覆盖要求。"
                  "逐题得分、错误状态、分种子变化和成本见 [paired.json](paired.json)。", ""])
    atomic_json(destination / "paired.json", result)
    (destination / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def formal_report(root, track):
    from .benchmark_experiment import member_ids, registration

    plan, manifest = registration(root)
    cfg = plan["config"]
    planned, records = [], []
    freezes = {}
    execution_roots = (
        read_json(root / "execution-roots.json")
        if (root / "execution-roots.json").exists()
        else {}
    )
    scope = panel.read_scope(root, manifest)
    if scope:
        selected = panel.selection(root)
        systems = [selected["system"]] if selected else []
    else:
        systems = cfg["systems"]
    for system in systems:
        result_root = (
            root / execution_roots.get(system, {}).get("evaluation", ".")
        ).resolve()
        if not result_root.is_relative_to(root.resolve()) or ref(
            registration(result_root)[0]
        ) != ref(plan):
            raise ValueError("Evaluation source differs from the registered experiment")
        if (result_root / "frozen" / (system + ".json")).exists():
            audit = validation_report(result_root, system, root / "reports/validation" / system)
            frozen = audit["frozen"]
            freezes[system] = dict(selected=frozen["selected"], identity_control=frozen["identity_control"],
                                   freeze_ref=ref(frozen), version_ref=ref(frozen["version"]),
                                   source=str((result_root / "frozen" / (system + ".json")).relative_to(root.resolve())))
        for bench, split in (("longmemeval", "test"), ("locomo", "external")):
            name = (
                "official_locomo"
                if bench == "locomo"
                else ("qwen_ollama" if track == "qwen" else "official_openai")
            )
            for arm in ("A", "B"):
                for qid in member_ids(plan, manifest, bench, split, scope=scope):
                    member = manifest["members"][bench][qid]
                    for seed in cfg["seeds"]:
                        planned.append(
                            dict(
                                benchmark=bench,
                                id=qid,
                                system=system,
                                seed=seed,
                                arm=arm,
                                track=name,
                                **member,
                            )
                        )
                path = (
                    panel.output_root(result_root, split)
                    / "scores"
                    / name
                    / split
                    / bench
                    / system
                    / (arm + ".json")
                )
                if path.exists():
                    records.extend(read_json(path))
    destination = panel.output_root(root, "test") / "reports" / track
    panel_info = (dict(panel_ref=ref(scope), selected=selected, questions={k:len(v) for k,v in scope["ids"].items()},
                       seeds=scope["seeds"], planned_pairs=sum(map(len,scope["ids"].values()))*len(scope["seeds"]))
                  if scope else None)
    report = write_paired_report(destination, records, planned=planned, frozen_systems=freezes, formal_panel=panel_info)
    physical = judge_costs(records)
    atomic_json(destination / "judge-costs.json", physical)
    return report
