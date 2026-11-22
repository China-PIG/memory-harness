"""Summarize paired development outcomes; retain unscored and unexposed interventions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .benchmark_analysis import summarize_paired
from .benchmark_experiment import DEFAULT_ROOT, identifier, registration, work_directory
from .benchmark_judging import TRACKS
from .benchmark_native import read_json
from .benchmark_results import atomic_json, reconcile_judgments, score_phase
from .records import ref


def compare_policies(rows):
    """Attribute a new gain only when the matching P0 outcome is known."""
    scores = {name: row.get("score") for name, row in rows.items()}
    edit = rows["P1"].get("intervention", {})
    delivered = edit.get("delivered") is True
    gain = delivered and scores["original"] == 0 and scores["P1"] == 1
    loss = delivered and scores["original"] == 1 and scores["P1"] == 0
    return {
        "scores": scores,
        "verified_p1": delivered,
        "p1_gain": gain,
        "p1_new_gain_vs_p0": gain and scores["P0"] == 0,
        "p1_gain_p0_unscored": gain and scores["P0"] is None,
        "p1_harm": loss,
        "p1_harm_avoided_by_p0": loss and scores["P0"] == 1,
    }


def native_transfer(source, system, plan, full_panel, observations):
    """Compare the exact native and actively edited predictions on every planned development slot."""
    cohort = read_json(full_panel)
    version = full_panel.parent.name
    if (cohort["candidate"] != version or cohort["plan_ref"] != ref(plan)
            or cohort["members"] != plan["development_ids"] or cohort["seeds"] != plan["config"]["seeds"]):
        raise ValueError("Native transfer panel differs from the registered development cohort")
    rows = []
    for qid in cohort["members"]:
        for active in observations[qid]:
            seed = active["seed"]
            base = work_directory(source, "dev", "longmemeval", system, qid, seed, "discovery") / "paired/original.json"
            folder = full_panel.parent / identifier(qid) / str(seed)
            prediction = folder / "answer.json"
            row = dict(id=qid, seed=seed, active_scores=active["scores"], p1_gain=active["p1_gain"],
                       native_score=None, native_baseline=None, native_delta=None, comparison=None)
            rows.append(row)
            if not prediction.is_file():
                continue
            original = read_json(base).get("answer") if base.is_file() else None
            native = read_json(prediction)["answer"]
            for path in sorted(folder.glob("comparison-*.json")):
                record = read_json(path)
                if (record["split"], record["id"], record["seed"], record["version"]) != ("dev", qid, seed, version):
                    raise ValueError("Native comparison refers to another development slot")
                arms = record["comparison"]
                track = TRACKS[plan["config"].get("validation_track", "qwen")]
                if any(arms[name]["track"] != track for name in ("original", "candidate")):
                    raise ValueError("Native transfer requires the registered development judge")
                if (arms["original"]["answer"], arms["candidate"]["answer"]) != (original, native):
                    raise ValueError("Native comparison does not match the two saved predictions")
                scores = tuple(arms[name]["score"] for name in ("original", "candidate"))
                if None in scores:
                    if scores[0] is None and scores[1] is not None and original is None:
                        row.update(native_score=scores[1], unpaired_comparison=str(path.relative_to(source)))
                    continue
                if row["comparison"] and scores != (row["native_baseline"], row["native_score"]):
                    raise ValueError("Conflicting blind grades for the same native transfer pair")
                if active["scores"]["original"] is not None and active["scores"]["original"] != scores[0]:
                    raise ValueError("Native and active comparisons disagree on the common original")
                row.update(native_baseline=scores[0], native_score=scores[1], native_delta=scores[1] - scores[0],
                           comparison=str(path.relative_to(source)))
    return dict(version=version, plan=str(full_panel.relative_to(source)), rows=rows)


def decision_budgets(source, system, policy, policy_ref, planned):
    requested = Counter()
    counted, missing, input_total, output_total, above = 0, 0, 0, 0, []
    max_seen = None
    seen = set()
    for qid, seed in planned:
        run = work_directory(
            source, "dev", "longmemeval", system, qid, seed, "discovery"
        )
        folder = run / "paired/decision-v2/policies" / policy / policy_ref
        for path in sorted(folder.glob("decision*.json")):
            for call in read_json(path)["calls"]:
                uid = call["id"]
                if uid in seen:
                    continue
                seen.add(uid)
                limit = call["request"].get("max_tokens")
                requested[str(limit)] += 1
                input_count = call.get("input_tokens")
                if isinstance(input_count, int):
                    input_total += input_count
                count = call.get("output_tokens")
                if not isinstance(count, int):
                    missing += 1
                    continue
                counted += 1
                output_total += count
                max_seen = count if max_seen is None else max(count, max_seen)
                if isinstance(limit, int) and count > limit:
                    above.append(
                        dict(
                            id=qid,
                            seed=seed,
                            requested=limit,
                            reported=count,
                            trace=str(path.relative_to(source)),
                        )
                    )
    return dict(
        requested_limits=dict(requested),
        physical_calls=len(seen),
        counted=counted,
        missing_output=missing,
        known_input_tokens=input_total,
        known_output_tokens=output_total,
        maximum_reported_output=max_seen,
        above_requested=above,
    )


def export_observed_prompts(root, sources, destination):
    """Export the literal system messages from registered development provider requests."""
    destination.mkdir(parents=True, exist_ok=True)
    versions = {}
    for system, source in sources.items():
        folder = source / "predictions/dev/longmemeval" / system
        for path in sorted(folder.glob("*/*/discovery/paired/decision-v2/policies/*/*/decision*.json")):
            record = read_json(path)
            version, label = path.parent.name, path.parent.parent.name
            artifact = path.parent / "artifact.json"
            if ref(read_json(artifact)) != version or record["policy_ref"] != version:
                raise ValueError("Decision request and policy artifact are bound to different versions")
            for event in record["calls"]:
                messages = event["request"]["messages"]
                if [m["role"] for m in messages] != ["system", "user"]:
                    raise ValueError("Unexpected role sequence in a development decision")
                content = messages[0]["content"]
                item = versions.setdefault(label, dict(version=version, message_ref=ref(content),
                    file=label + ".md", artifact=str(artifact.relative_to(root)),
                    example_request=str(path.relative_to(root)), calls=set()))
                if (item["version"], item["message_ref"]) != (version, ref(content)):
                    raise ValueError("A named policy generated more than one system prompt")
                filename = destination / item["file"]
                if not filename.exists():
                    filename.write_text(content, encoding="utf-8")
                elif filename.read_text(encoding="utf-8") != content:
                    raise ValueError("Saved system prompt differs from the actual provider request")
                item["calls"].add(event["id"])
    for item in versions.values():
        item["verified_calls"] = len(item.pop("calls"))
    atomic_json(destination / "manifest.json", versions)
    return versions


def development_report(root, *, score=False, cached_only=False):
    plan, manifest = registration(root)
    mapping_path = root / "execution-roots.json"
    paths = read_json(mapping_path) if mapping_path.exists() else {}
    sources = {s: (root / paths.get(s, {}).get("development", ".")).resolve() for s in plan["config"]["systems"]}
    track = plan["config"].get("validation_track", "qwen")
    result = {"track": TRACKS[track], "decision_input": "decision-v2", "systems": {}}
    lines = [
        "# 开发集 P0/P1 配对结果",
        "",
        (
            "两版策略共用原样输出。每个观测单位是同一系统、题号和种子的运行。"
            "相同确定性回答可共用一次盲评；无效提案、未执行或未评分的分支单列。"
        ),
        "",
    ]
    for system in plan["config"]["systems"]:
        source = sources[system]
        if score or cached_only:
            score_phase(source, "dev", [system], track, cached_only=cached_only)
        panels = {}
        for name in ("original", "P0", "P1"):
            f = (
                source
                / "scores"
                / TRACKS[track]
                / "dev"
                / "longmemeval"
                / system
                / (name + ".json")
            )
            rows = read_json(f) if f.exists() else []
            panels[name] = {(v["id"], v["seed"]): v for v in rows}
        reconcile_judgments({name: panel.values() for name, panel in panels.items()})
        planned = [
            (qid, seed)
            for qid in plan["development_ids"]
            for seed in plan["config"]["seeds"]
        ]
        lines.extend(
            [
                f"## {system}",
                "",
                "|策略|计划|NOOP|编译成功|实际交付|可与原样配对|错变对|对变错|相同|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        section = {"arms": {}, "by_question": {}}
        direct_rows = []
        for qid, seed in planned:
            member = manifest["members"]["longmemeval"][qid]
            for policy, arm in (("P0", "A"), ("P1", "B")):
                row = panels[policy].get((qid, seed), {})
                direct_rows.append(dict(
                    id=qid, seed=seed, system=system, benchmark="longmemeval",
                    group=member["group"], category=member["category"], arm=arm,
                    score=row.get("score"), status=row.get("status", "not_run"),
                ))
        direct = summarize_paired(direct_rows)["systems"][0]
        section["p0_vs_p1"] = {key: direct[key] for key in ("paired_micro", "by_seed", "seed_variation", "coverage")}
        for name in ("P0", "P1"):
            counts = Counter(planned=len(planned))
            reasons = Counter()
            operations = Counter()
            examples = defaultdict(list)
            for key in planned:
                row = panels[name].get(key, {})
                base = panels["original"].get(key, {}).get("score")
                edit = row.get("intervention", {})
                proposal = edit.get("proposal") or {}
                if proposal.get("kind") == "context_policy_change":
                    operations["context_policy_change"] += 1
                elif proposal.get("kind") == "memory_operations":
                    for operation in proposal["operations"]:
                        operations[str(operation["kind"])] += 1
                reasons[edit.get("status", row.get("status", "not_run"))] += 1
                counts["noop"] += int(edit.get("decision") == "NOOP")
                counts["compiled"] += int(edit.get("compiled") is True)
                counts["delivered"] += int(edit.get("delivered") is True)
                value = row.get("score")
                if base is None or value is None:
                    continue
                counts["paired"] += 1
                direction = (
                    "improve" if value > base else "degrade" if value < base else "flat"
                )
                counts[direction] += 1
                if direction != "flat":
                    examples[direction].append(
                        {
                            "id": key[0],
                            "seed": key[1],
                            "actually_delivered": edit.get("delivered"),
                            "record": row.get("prediction_file"),
                        }
                    )
            section["arms"][name] = {
                "counts": dict(counts),
                "status": dict(reasons),
                "proposed_operations": dict(operations),
                "examples": dict(examples),
                "decision_budget": decision_budgets(
                    source, system, name, plan["initial_policy_refs"][name], planned
                ),
            }
            lines.append(
                "| "
                + name
                + " | "
                + " | ".join(
                    str(counts[k])
                    for k in (
                        "planned",
                        "noop",
                        "compiled",
                        "delivered",
                        "paired",
                        "improve",
                        "degrade",
                        "flat",
                    )
                )
                + " |"
            )
        lines.extend(["", "在两版都有评分的相同快照上直接比较 P0 和 P1。", "",
                      "|种子|双方有分 / 计划|P0 正确|P1 正确|净变化|",
                      "|---|---:|---:|---:|---:|"])
        for label, stats in [*direct["by_seed"].items(), ("合计", direct["paired_micro"])]:
            n = stats["n_scored"]
            transitions = stats["transitions"]
            a = transitions["both_right"] + transitions["right_to_wrong"]
            b = transitions["both_right"] + transitions["wrong_to_right"]
            delta = f"{100 * stats['delta']:+.2f} 个百分点" if n else "缺分"
            lines.append(f"|{label}|{n} / {stats['n_planned']}|{a} / {n}|{b} / {n}|{delta}|")
        lines.extend(
            [
                "",
                "|决策策略|请求的输出上限|实际调用|有输出计数|超过请求上限|已知输出 tokens|",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for name, data in section["arms"].items():
            budget = data["decision_budget"]
            limits = ", ".join(budget["requested_limits"]) or "—"
            lines.append(
                f"|{name}|{limits}|{budget['physical_calls']}|{budget['counted']}|"
                f"{len(budget['above_requested'])}|{budget['known_output_tokens']}|"
            )
        flags = (
            "p1_gain",
            "p1_new_gain_vs_p0",
            "p1_gain_p0_unscored",
            "p1_harm",
            "p1_harm_avoided_by_p0",
        )
        observed = {flag: [] for flag in flags}
        repeated = {flag: [] for flag in flags}
        for q in plan["development_ids"]:
            observations = []
            for seed in plan["config"]["seeds"]:
                key = (q, seed)
                rows = {name: p.get(key, {}) for name, p in panels.items()}
                observation = dict(seed=seed, **compare_policies(rows))
                observations.append(observation)
                for flag in flags:
                    if observation[flag]:
                        observed[flag].append(
                            {
                                "id": q,
                                "seed": seed,
                                "record": rows["P1"].get("prediction_file"),
                            }
                        )
            for flag in flags:
                if observations and all(o[flag] for o in observations):
                    repeated[flag].append(q)
            section["by_question"][q] = observations
        section["p1_repeatable_gains_vs_original"] = repeated["p1_gain"]
        section["paired_diagnostics"] = {
            "by_seed": observed,
            "across_all_seeds": repeated,
        }
        lines.extend(
            [
                "",
                "以下按已核实交付的 P1 干预计数。第二列按题目和种子计，第三列要求同一题的全部登记种子均满足条件。",
                "",
                "|结果|题目 × 种子|全部种子复现的题数|",
                "|---|---:|---:|",
                *[
                    f"|{label}|{len(observed[flag])}|{len(repeated[flag])}|"
                    for flag, label in (
                        ("p1_gain", "原样错，P1 对"),
                        ("p1_new_gain_vs_p0", "原样与 P0 均错，P1 对"),
                        ("p1_gain_p0_unscored", "原样错，P1 对，P0 缺分"),
                        ("p1_harm", "原样对，P1 错"),
                        ("p1_harm_avoided_by_p0", "原样与 P0 均对，P1 错"),
                    )
                ],
                "",
            ]
        )
        for full_panel in sorted((source / "candidate-dev" / system).glob("*/full-panel.json")):
            transfer = native_transfer(source, system, plan, full_panel, section["by_question"])
            section.setdefault("native_transfer", []).append(transfer)
            complete = [r for r in transfer["rows"] if r["native_delta"] is not None]
            p1_gains = [r for r in complete if r["p1_gain"]]
            gains = sum(r["native_delta"] > 0 for r in complete)
            harms = sum(r["native_delta"] < 0 for r in complete)
            reproduced = sum(r["native_delta"] > 0 for r in p1_gains)
            lines.extend([f"原生候选 `{transfer['version'][:12]}` 在同一开发面板已有 "
                          f"{len(complete)} / {len(transfer['rows'])} 个配对评分，"
                          f"{gains} 次错变对，{harms} 次对变错。"
                          f"P1 实际改善且同时有原生评分的 {len(p1_gains)} 个槽中，"
                          f"{reproduced} 个在关闭主动干预后也获得改善。", ""])
        result["systems"][system] = section
    out = root / "reports" / "development"
    result["observed_system_prompts"] = export_observed_prompts(root.resolve(), sources, out / "prompts")
    if result["observed_system_prompts"]:
        links = " · ".join(f"[{label}](prompts/{entry['file']})" for label, entry in sorted(result["observed_system_prompts"].items()))
        lines.extend(["## 实际发送的完整系统提示词", "", links, ""])
    atomic_json(out / "paired.json", result)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--score",
        action="store_true",
        help="Score available predictions before reporting",
    )
    modes.add_argument("--cached-only", action="store_true", help="Refresh from exact saved judgments without making model calls")
    args = p.parse_args()
    development_report(args.root.resolve(), score=args.score, cached_only=args.cached_only)
