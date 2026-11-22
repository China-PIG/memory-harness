"""Summarize official A/B benchmark scores on paired questions and seeds."""

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import NamedTemporaryFile

ARM_STATES = ("completed", "not_run", "pending_score", "error")
COST_METRICS = (
    "model_calls",
    "tool_calls",
    "model_retries",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "wall_clock_ms",
    "cost_usd",
    "cost_cny",
)


def _key(row):
    arm = row["arm"]
    if arm not in ("A", "B"):
        raise ValueError(f"Unknown evaluation arm {arm!r}")
    return row["benchmark"], row["system"], str(row["id"]), row["seed"], arm


def _fields(row):
    return str(row["group"]), str(row["category"])


def _kind(benchmark):
    name = benchmark.lower().replace("-", "").replace("_", "")
    if "longmemeval" in name:
        return "binary"
    if "locomo" in name:
        return "partial"
    raise ValueError(f"Unknown official score type for benchmark {benchmark!r}")


def _arm(row, kind):
    if row is None:
        return {
            "state": "not_run",
            "status": "missing_record",
            "score": None,
            "usage": {},
        }
    status = row["status"]
    score = row.get("score")
    if status in {
        "not_run",
        "missing",
        "planned",
        "unstarted",
        "skipped",
        "blocked",
        "queued",
    }:
        state = "not_run"
    elif status in {
        "completed",
        "success",
        "scored",
        "ok",
        "predicted",
        "answered",
        "pending_score",
        "pending_scoring",
        "awaiting_score",
        "pending_official_evaluator",
    }:
        state = "pending_score" if score is None else "completed"
    else:
        state = "error"
    out = dict(row, state=state)
    if state == "completed" and (
        not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
        or (kind == "binary" and score not in (0, 1))
    ):
        out.update(state="error", error=f"Invalid official {kind} score: {score!r}")
    out["score"] = float(score) if out["state"] == "completed" else None
    if row.get("usage") is not None:
        out["usage"] = row["usage"]
    else:
        stages = [
            row[name]
            for name in ("memory_usage", "task_usage")
            if row.get(name) is not None
        ]
        out["usage"] = {
            metric: sum(stage[metric] for stage in stages)
            for metric in COST_METRICS
            if stages
            and all(isinstance(stage.get(metric), (int, float)) for stage in stages)
        }
    return out


def _means(rows, kind):
    complete = [
        (r["A"]["score"], r["B"]["score"]) for r in rows if r["state"] == "completed"
    ]
    n = len(complete)
    a = fmean(x for x, _ in complete) if n else None
    b = fmean(y for _, y in complete) if n else None
    delta = fmean(y - x for x, y in complete) if n else None
    result = dict(
        n_planned=len(rows),
        n_scored=n,
        mean_a=a,
        mean_b=b,
        delta=delta,
        complete_plan_delta=delta if n == len(rows) else None,
    )
    if kind == "binary":
        counts = Counter(complete)
        result["transitions"] = dict(
            wrong_to_right=counts[0, 1],
            right_to_wrong=counts[1, 0],
            both_right=counts[1, 1],
            both_wrong=counts[0, 0],
        )
        result["net_from_transitions"] = (
            (counts[0, 1] - counts[1, 0]) / n if n else None
        )
        if n and not math.isclose(delta, result["net_from_transitions"], abs_tol=1e-12):
            raise ValueError("Paired accuracy disagrees with transition counts")
    return result


def _groups(rows, field, kind):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row[field]].append(row)
    return {
        str(k): _means(v, kind)
        for k, v in sorted(buckets.items(), key=lambda kv: str(kv[0]))
    }


def _macro(groups):
    observed = [g for g in groups.values() if g["n_scored"]]
    return dict(
        n_groups_planned=len(groups),
        n_groups_scored=len(observed),
        **{
            key: fmean(g[key] for g in observed) if observed else None
            for key in ("mean_a", "mean_b", "delta")
        },
    )


def _question_means(questions):
    scores = [q["paired"] for q in questions if q["paired"]["n_scored"]]
    return dict(
        n_planned=len(questions),
        n_scored=len(scores),
        **{
            key: fmean(s[key] for s in scores) if scores else None
            for key in ("mean_a", "mean_b", "delta")
        },
    )


def _question_groups(questions, field):
    groups = defaultdict(list)
    for q in questions:
        groups[q[field]].append(q)
    return {k: _question_means(qs) for k, qs in sorted(groups.items())}


def _failure_sensitivity(rows):
    """Bound a secondary full-plan estimate to explicit failures before an answer."""
    failure = {
        "failed",
        "agent_error",
        "prediction_failed",
        "capture_error",
        "execution_error",
        "timeout",
        "transport_error",
    }
    sums = {"A": 0.0, "B": 0.0}
    unscored = zeroes = 0
    for row in rows:
        for arm in sums:
            slot = row[arm]
            if slot["state"] == "completed":
                sums[arm] += slot["score"]
            elif (
                slot["status"] in failure
                or (slot["status"] == "error" and bool(slot.get("error_file")))
            ) and not (slot.get("answer") or slot.get("prediction_ref")):
                zeroes += 1
            else:
                unscored += 1
    available = bool(rows) and unscored == 0
    return dict(
        n_planned=len(rows),
        n_execution_failures_as_zero=zeroes,
        n_unresolved_arm_slots=unscored,
        mean_a=sums["A"] / len(rows) if available else None,
        mean_b=sums["B"] / len(rows) if available else None,
        delta=(sums["B"] - sums["A"]) / len(rows) if available else None,
    )


def _costs(rows, arm):
    attempted = [
        r[arm]["usage"] for r in rows if r[arm]["state"] != "not_run" or r[arm]["usage"]
    ]
    result = {}
    for metric in COST_METRICS:
        available = [
            u[metric]
            for u in attempted
            if isinstance(u.get(metric), (int, float))
            and not isinstance(u[metric], bool)
            and math.isfinite(u[metric])
            and u[metric] >= 0
        ]
        result[metric] = dict(
            total=sum(available)
            if attempted and len(available) == len(attempted)
            else None,
            known_subtotal=sum(available) if available else None,
            n_reported=len(available),
            n_attempted=len(attempted),
            n_planned=len(rows),
        )
    return result


def _section(benchmark, system, rows):
    kind = _kind(benchmark)
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)
    questions = []
    for item, pairs in sorted(by_id.items()):
        if len({(p["group"], p["category"]) for p in pairs}) != 1:
            raise ValueError(f"Question metadata changed across seeds for {item!r}")
        pairs.sort(key=lambda r: str(r["seed"]))
        questions.append(
            dict(
                id=item,
                group=pairs[0]["group"],
                category=pairs[0]["category"],
                paired=_means(pairs, kind),
                runs=pairs,
            )
        )
    categories = _groups(rows, "category", kind)
    groups = _groups(rows, "group", kind)
    question_categories = _question_groups(questions, "category")
    question_groups = _question_groups(questions, "group")
    seeds = _groups(rows, "seed", kind)
    common = {
        q["id"]
        for q in questions
        if len(q["runs"]) == len(seeds)
        and all(r["state"] == "completed" for r in q["runs"])
    }
    matched_seeds = _groups([r for r in rows if r["id"] in common], "seed", kind)
    deltas = [v["delta"] for v in matched_seeds.values()]
    coverage = {
        "n_questions_planned": len(questions),
        "n_questions_with_score": sum(q["paired"]["n_scored"] > 0 for q in questions),
        "n_questions_all_seeds": sum(
            q["paired"]["n_scored"] == q["paired"]["n_planned"] for q in questions
        ),
        "pairs": {
            state: sum(r["state"] == state for r in rows) for state in ARM_STATES
        },
        "arms": {
            arm: {
                state: sum(r[arm]["state"] == state for r in rows)
                for state in ARM_STATES
            }
            for arm in ("A", "B")
        },
    }
    return dict(
        benchmark=benchmark,
        system=system,
        score_type=kind,
        coverage=coverage,
        paired_micro=_means(rows, kind),
        question_micro=_question_means(questions),
        question_by_category=question_categories,
        question_by_group=question_groups,
        all_task_failure_sensitivity=_failure_sensitivity(rows),
        by_category=categories,
        by_group=groups,
        by_seed=seeds,
        macro_category=_macro(question_categories),
        macro_group=_macro(question_groups),
        seed_variation=dict(
            n_common_questions=len(common),
            by_seed=matched_seeds,
            delta_min=min(deltas) if deltas else None,
            delta_max=max(deltas) if deltas else None,
            delta_population_sd=pstdev(deltas) if len(deltas) >= 2 else None,
        ),
        costs={arm: _costs(rows, arm) for arm in ("A", "B")},
        questions=questions,
    )


def summarize_paired(records, *, planned=None):
    """Use an explicit plan to retain wholly unobserved questions, seeds and systems."""
    observed = {}
    metadata = {}
    splits = defaultdict(set)
    tracks = defaultdict(set)
    for row in records:
        key = _key(row)
        if row.get("track"):
            tracks[key[0]].add(row["track"])
        if key in observed:
            raise ValueError(f"Duplicate evaluation record {key}")
        observed[key] = row
        if row.get("split") is not None:
            splits[key[0]].add(row["split"])
    plan = observed.values() if planned is None else planned
    slots = set()
    for row in plan:
        key = _key(row)
        if row.get("track"):
            tracks[key[0]].add(row["track"])
        if key in slots:
            raise ValueError(f"Duplicate plan slot {key}")
        slots.add(key)
        pair = key[:-1]
        fields = _fields(row)
        if pair in metadata and metadata[pair] != fields:
            raise ValueError(f"Inconsistent metadata across arms {pair}")
        metadata[pair] = fields
        if row.get("split") is not None:
            splits[key[0]].add(row["split"])
    if any(len(values) > 1 for values in tracks.values()):
        raise ValueError("Separate judge tracks for each benchmark")
    if any(len(values) > 1 for values in splits.values()):
        raise ValueError("Report one data split per benchmark at a time")
    if unexpected := set(observed) - slots:
        raise ValueError(f"Records outside plan: {sorted(map(str, unexpected))[:3]}")
    sections = defaultdict(list)
    for (benchmark, system, case_id, seed), fields in metadata.items():
        group, category = fields
        kind = _kind(benchmark)
        pair = dict(id=case_id, seed=seed, group=group, category=category)
        for arm in ("A", "B"):
            key = (benchmark, system, case_id, seed, arm)
            row = observed.get(key)
            if row is not None and _fields(row) != fields:
                raise ValueError(
                    f"Observed metadata differs from registered plan {key}"
                )
            pair[arm] = _arm(row, kind)
        states = {pair[arm]["state"] for arm in ("A", "B")}
        pair["state"] = next(
            s for s in ("error", "not_run", "pending_score", "completed") if s in states
        )
        pair["delta"] = (
            pair["B"]["score"] - pair["A"]["score"]
            if pair["state"] == "completed"
            else None
        )
        sections[benchmark, system].append(pair)
    return dict(
        tracks={bench: next(iter(values)) for bench, values in sorted(tracks.items())},
        splits={bench: next(iter(values)) for bench, values in sorted(splits.items())},
        plan_source="explicit" if planned is not None else "record_slots",
        systems=[
            _section(bench, system, rows)
            for (bench, system), rows in sorted(sections.items())
        ],
    )


def _num(value):
    return "—" if value is None else f"{value:.6g}"


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _score_table(groups, unit="配对"):
    lines = [
        f"| 分组 | 有分{unit} / 计划{unit} | A | B | B − A |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, item in groups.items():
        lines.append(
            f"| {_cell(label)} | {item['n_scored']} / {item['n_planned']} | "
            f"{_num(item['mean_a'])} | {_num(item['mean_b'])} | {_num(item['delta'])} |"
        )
    return lines


def _markdown(report):
    lines = [
        "# 记忆系统配对评估",
        "",
        "A 为原生系统，B 为冻结后的系统。两组都有同一评审口径得分的题目 × 种子进入配对均值，每个配对权重相同。分数范围为 0–1。",
    ]
    if report.get("formal_panel"):
        scope = report["formal_panel"]
        lines.extend(["", "正式小样本包括 LongMemEval 40 题和 LoCoMo 60 题，两个种子合计 200 个 A/B 配对。结果按此次固定题单统计。"])
        if not scope["selected"]:
            lines.extend(["", "当前等待在验证集通过选择标准且与原生版本不同的 B。正式配对尚未调度。"])
    if report["plan_source"] == "record_slots":
        lines.extend(
            [
                "",
                "计划槽来自输入记录。两组均无记录的整题或整次重复只有在输入中提供计划槽时才能计入。",
            ]
        )
    for section in report["systems"]:
        lines.extend(
            ["", f"## {_cell(section['system'])} · {_cell(section['benchmark'])}", ""]
        )
        coverage = section["coverage"]
        if "frozen_systems" in report:
            frozen = report["frozen_systems"].get(section["system"])
            if frozen is None:
                lines.append("该系统尚待验证冻结。")
            elif frozen["identity_control"]:
                lines.append("验证选择了原生版本。正式 A 和 B 独立运行同一版本，配对差异反映此次重复运行的变化。")
            else:
                lines.append(f"正式 B 使用验证选定的原生候选 `{frozen['selected']}`。")
        track = report["tracks"].get(section["benchmark"])
        if track:
            lines.append(
                "评分口径为 "
                + {
                    "qwen_ollama": "Qwen · LongMemEval 原版分题型提示",
                    "maas_rubric": "华为云独立盲评 · LongMemEval 原版分题型提示",
                    "official_openai": "LongMemEval 官方 GPT-4o",
                    "official_locomo": "LoCoMo 官方题型评分",
                }.get(track, track)
                + "。"
            )
        lines.append(
            f"计划 {coverage['n_questions_planned']} 题，{coverage['n_questions_with_score']} 题至少有一次双边评分，"
            f"{coverage['n_questions_all_seeds']} 题完成全部计划重复。"
        )
        lines.extend(
            [
                "",
                "| 统计单位 | 已评分 | 未完成 | 待评分 | 异常 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label, counts in [
            ("题 × 种子配对", coverage["pairs"]),
            *coverage["arms"].items(),
        ]:
            lines.append(
                f"| {label} | " + " | ".join(str(counts[s]) for s in ARM_STATES) + " |"
            )
        lines.extend(["", *_score_table({"题目 × 种子": section["paired_micro"]})])
        sensitivity = section["all_task_failure_sensitivity"]
        lines.extend(
            [
                "",
                f"全计划敏感性按 0 计入 {sensitivity['n_execution_failures_as_zero']} 个未产出答案的执行失败；"
                f"还有 {sensitivity['n_unresolved_arm_slots']} 个运行槽缺少可判定结果。该口径下 B − A 为 {_num(sensitivity['delta'])}。",
            ]
        )
        s = section["paired_micro"]
        if section["score_type"] == "binary":
            t = s["transitions"]
            pp = _num(100 * s["delta"]) if s["delta"] is not None else "—"
            lines.extend(
                [
                    "",
                    f"净变化 {pp} 个百分点。{s['n_scored']} 个已配对观测中，错→对 {t['wrong_to_right']}，"
                    f"对→错 {t['right_to_wrong']}，都对 {t['both_right']}，都错 {t['both_wrong']}。",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    "LoCoMo 先对每题的已评分种子取平均，再按题目等权计算微平均。题型和对话的宏平均分别对有分的组等权。",
                    "",
                    *_score_table(
                        {"总体（题目微平均）": section["question_micro"]}, "题目"
                    ),
                ]
            )
            lines.extend(
                [
                    "",
                    "| 等权宏平均 | 有分组 / 计划组 | A | B | B − A |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for label, item in (
                ("对话", section["macro_group"]),
                ("官方题型", section["macro_category"]),
            ):
                lines.append(
                    f"| {label} | {item['n_groups_scored']} / {item['n_groups_planned']} | "
                    f"{_num(item['mean_a'])} | {_num(item['mean_b'])} | {_num(item['delta'])} |"
                )
            lines.extend(
                [
                    "",
                    "### 按对话",
                    "",
                    *_score_table(section["question_by_group"], "题目"),
                ]
            )
        lines.extend(
            [
                "",
                "### 按题型",
                "",
                *(
                    _score_table(section["question_by_category"], "题目")
                    if section["score_type"] == "partial"
                    else _score_table(section["by_category"])
                ),
                "",
                "### 按种子",
                "",
                *_score_table(section["by_seed"]),
            ]
        )
        variation = section["seed_variation"]
        lines.extend(
            [
                "",
                f"所有种子共有 {variation['n_common_questions']} 道完成配对的题目。在这些题上，种子间的净变化范围为 "
                f"{_num(variation['delta_min'])} 至 {_num(variation['delta_max'])}，总体标准差为 {_num(variation['delta_population_sd'])}。",
            ]
        )
        lines.extend(
            [
                "",
                "### 调用与成本",
                "",
                "每项显示已知合计及覆盖的运行数。毫秒数逐次相加，并发时可超过实际经过时间。费用按已记录币种分别统计。",
                "",
                "| 指标 | A 已知合计（报告 / 尝试） | B 已知合计（报告 / 尝试） |",
                "|---|---:|---:|",
            ]
        )
        for metric in COST_METRICS:
            cells = [metric]
            for arm in ("A", "B"):
                cost = section["costs"][arm][metric]
                cells.append(
                    f"{_num(cost['known_subtotal'])}（{cost['n_reported']} / {cost['n_attempted']}）"
                )
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "逐题 JSON 保留配对分差、每个种子的两组状态，以及输入中提供的预测与轨迹引用。[逐题结果](paired.json)",
        ]
    )
    return "\n".join(lines) + "\n"


def _replace(path, content):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as dest:
        tmp = Path(dest.name)
        try:
            dest.write(content)
            dest.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_paired_report(directory, records, *, planned=None, frozen_systems=None, formal_panel=None):
    """Write paired.json and report.md atomically per file; return the JSON report."""
    report = summarize_paired(records, planned=planned)
    if frozen_systems is not None:
        report["frozen_systems"] = frozen_systems
    if formal_panel is not None:
        report["formal_panel"] = formal_panel
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _replace(
        directory / "paired.json",
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    _replace(directory / "report.md", _markdown(report))
    return report
