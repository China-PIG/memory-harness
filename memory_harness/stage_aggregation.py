"""Summarize stage observations and revise a rule set from registered development runs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .evidence import VERSION
from .evaluation import SplitPlan, validate_split
from .records import canonical, plain, publish_json, ref
from .stage_analysis import rule_outcome
from .stage_replay import StagePatch


def replay_events(report):
    stage = report.get("stage_replay", {})
    for event in stage.get("events", [dict(event_id=None, replay=stage)]):
        yield event["event_id"], event["replay"]


def delivery_stats(arm):
    prep = arm["context_observation"]["prepared"]
    return dict(
        payload_chars=len(canonical(prep["payload"])),
        spans=len(prep["spans"]),
        memory_chars=sum(s["end"] - s["start"] for s in prep["spans"]),
        units=len(prep["visible"]["U"]),
        truncations=len(prep["truncations"]),
    )


def count_comparison(stats, per_evidence, system, version, comp):
    checks = comp["stage_effect_checks"]
    group = stats["stages"].setdefault(str(version), {})
    strategies = {p["stage"]: p["strategy"] for p in comp.get("patches", [[], []])[1]}
    for check in checks:
        group.setdefault(check["stage"], Counter())[check["status"]] += 1
        probe = check.get("probe", {}).get("feasible")
        label = "unknown" if probe is None else "feasible" if probe else "infeasible"
        probes = (
            stats["probes"].setdefault(str(version), {}).setdefault(check["stage"], {})
        )
        probe = probes.setdefault(
            strategies.get(check["stage"], comp["comparison_id"]),
            dict(feasibility=Counter(), outcomes=Counter()),
        )
        probe["feasibility"][label] += 1
        probe["outcomes"][check["status"]] += 1
    for c in comp["checks"]:
        group_key = ref([system, version, c["expectation"]])
        by_spec = per_evidence.setdefault(
            group_key,
            dict(
                system=system,
                version=version,
                expectation=c["expectation"],
                statuses=Counter(),
                stages={},
            ),
        )
        by_spec["statuses"][c["status"]] += 1
    for finding in comp.get("diagnosis", []):
        group_key = ref([system, version, finding["expectation"]])
        counts = per_evidence[group_key]["stages"]
        for hop in finding["stages"]:
            observed = hop["observed"]
            label = (
                "unknown" if observed is None else "present" if observed else "absent"
            )
            counts.setdefault(hop["stage"], Counter())[label] += 1
    reproduced = comp["baseline_reproduced"]
    stats["reproduction"][
        "unknown" if reproduced is None else str(reproduced).lower()
    ] += 1
    for name, changes in comp.get("unexpected_changes", {}).items():
        stats["unexpected"][name] += (
            sum(map(len, changes.values()))
            if isinstance(changes, dict)
            else len(changes)
        )


def aggregate_reports(sources):
    """Consume (source name, report) pairs. Keep recorded and derived semantics distinct."""
    tasks, events, legacy_files = set(), set(), set()
    comparisons, systems, origins = {}, {}, {}
    rule_counts, trials, per_evidence = {}, set(), {}
    scans = {}
    files = files_read = 0
    for source, raw in sources:
        source = str(source)
        files_read += 1
        report = plain(raw)
        if not isinstance(report, dict) or "stage_replay" not in report:
            continue
        files += 1
        system = report["system"]
        task = report["case"]["id"]
        tasks.add(task)
        stats = systems.setdefault(
            system,
            dict(
                stages={},
                probes={},
                reproduction=Counter(),
                delivery={},
                statuses=Counter(),
                unexpected=Counter(),
            ),
        )
        recorded_inputs = {e["event_id"]: e for e in report.get("retrieval_events", [])}
        for event_id, stage in replay_events(report):
            version = stage.get("evidence_version", 1)
            if version == 1:
                legacy_files.add(source)
            arms = stage.get("arm_reports", {})
            base = arms.get("baseline", {})
            capture_ref = stage.get("capture_ref")
            if not capture_ref:
                capture = recorded_inputs.get(event_id, report)
                snapshot = capture.get("snapshot") or capture.get(
                    "post_retrieval", {}
                ).get("snapshot")
                if snapshot:
                    capture_ref = ref({"decision_point": None, **snapshot})
            identity = (
                system,
                task,
                stage.get("checkpoint_ref"),
                event_id,
                stage.get("repeat_id", report.get("repeat_id")),
                capture_ref,
            )
            event_key = ref(identity)
            events.add(event_key)
            if base:
                stats["delivery"][event_key] = delivery_stats(base)
            if "sensitivity" in stage:
                scan = stage["sensitivity"]
                scans[ref([event_key, version, scan])] = dict(
                    system=system,
                    event=event_key,
                    status=scan.get(
                        "status", "completed" if scan["tested"] else "not_applicable"
                    ),
                    tested=scan["tested"],
                    min_k=scan["min_k"],
                )
            policy = stage.get("rule_version")
            trial = ref(
                [
                    event_key,
                    policy,
                    version,
                    stage.get("diagnosis_ref"),
                    stage.get("unavailable_proposals", []),
                    stage.get("status"),
                ]
            )
            if trial not in trials:
                trials.add(trial)
                stats["statuses"][stage.get("status", "unknown")] += 1
                for key in stage.get("untriggered_rules", []):
                    rule_counts.setdefault(key, Counter())["untriggered"] += 1
                for p in stage.get("unavailable_proposals", []):
                    rule_counts.setdefault(p["rule_ref"], Counter())["unavailable"] += 1
            records = {
                r["delivery_feedback_ref"]: r for r in stage.get("learning_records", [])
            }
            for comp in stage.get("comparisons", []):
                record = records.get(ref(comp), {})
                checks = comp["stage_effect_checks"]
                # In old reports arm labels can be arbitrary; bind to the actual stage outputs.
                key = ref(
                    [
                        event_key,
                        version,
                        policy,
                        record.get("proposal_ref"),
                        stage.get("origin", "legacy"),
                        comp.get("patches", comp["comparison_id"]),
                        [
                            (
                                c.get("input_refs"),
                                c.get("output_refs"),
                                c.get("expected_change"),
                                c["status"],
                            )
                            for c in checks
                        ],
                        comp["baseline_checks"],
                        comp["checks"],
                        comp["baseline_reproduced"],
                    ]
                )
                if key in comparisons:
                    if source not in origins[key]:
                        origins[key].append(source)
                    continue
                origins[key] = [source]
                comparisons[key] = dict(
                    system=system,
                    task=task,
                    event=event_key,
                    version=version,
                    comparison=comp["comparison_id"],
                    feedback_ref=ref(comp),
                )
                count_comparison(stats, per_evidence, system, version, comp)
                for rule in record.get("rule_refs", []):
                    rule_counts.setdefault(rule, Counter())[
                        record.get("rule_outcome", "unknown")
                    ] += 1
    for row in per_evidence.values():
        counts = row["statuses"]
        row["decidable"] = counts["pass"] + counts["fail"]
    return dict(
        files=files,
        files_read=files_read,
        legacy_files=len(legacy_files),
        independent_tasks=len(tasks),
        events=len(events),
        comparisons=len(comparisons),
        by_system=systems,
        observations=comparisons,
        sources=origins,
        evidence=per_evidence,
        sensitivity=scans,
        rule_outcomes=rule_counts,
    )


def revision_rules(artifact):
    rules = artifact.get("rules")
    if (
        artifact.get("kind") != "stage_rule_revision"
        or not isinstance(rules, list)
        or artifact.get("version") != ref(rules)
    ):
        raise ValueError("Invalid stage rule revision")
    return rules


def revise_stage_rules(parent, revised, reports, manifest):
    """Bind an explicit candidate revision to the executed rule and its dev evidence."""
    split = SplitPlan(**manifest["plan"])
    cases = manifest["cases"]
    if validate_split(split, cases)["status"] != "pass":
        raise ValueError("Invalid development split")
    if not isinstance(parent, list) or not isinstance(revised, list):
        raise ValueError("Expected stage rule arrays")
    from .policies import StageProposalPolicy

    for rule in revised:
        if (
            not isinstance(rule, dict)
            or not {"stage", "observed", "context_status", "strategy"} <= rule.keys()
        ):
            raise ValueError("Incomplete stage rule")
    StageProposalPolicy(revised).propose([])
    version = ref(parent)
    evidence = {}
    sources = []
    for raw in reports:
        report = plain(raw)
        case = report["case"]
        binding = dict(member=case["id"], split="dev", plan_ref=ref(split))
        if (
            case not in cases
            or split.members.get(case["id"]) != "dev"
            or report.get("split_ref") != binding
        ):
            raise ValueError("Held-out or unbound stage feedback")
        for _, stage in replay_events(report):
            if (
                stage.get("rule_version") != version
                or stage.get("evidence_version") != VERSION
            ):
                raise ValueError("Stage feedback version mismatch")
            if ref(stage["diagnosis"]) != stage.get("diagnosis_ref"):
                raise ValueError("Stage diagnosis reference mismatch")
            permitted = {
                ref(p) for p in StageProposalPolicy(parent).propose(stage["diagnosis"])
            }
            pairs = {ref(c): c for c in stage["comparisons"]}
            proposals = {ref(p): p for p in stage["proposals"]}
            for record in stage["learning_records"]:
                p = proposals.get(record.get("proposal_ref"))
                c = pairs.get(record.get("delivery_feedback_ref"))
                if (
                    not p
                    or not c
                    or record.get("split_ref") != binding
                    or record.get("policy_ref") != version
                    or ref(p) not in permitted
                    or record.get("rule_refs") != [p["rule_ref"]]
                    or c["patches"][1] != [p["patch"]]
                    or record["subject_ref"] != ref(c["patches"][1])
                ):
                    raise ValueError("Unbound stage rule evidence")
                outcome = rule_outcome(dict(p, patch=StagePatch(**p["patch"])), c)
                if record.get("rule_outcome") != outcome:
                    raise ValueError("Stage rule outcome mismatch")
                evidence[ref(record)] = dict(
                    member=case["id"],
                    rule_ref=p["rule_ref"],
                    outcome=outcome,
                    delivery_feedback_ref=ref(c),
                    proposal_ref=ref(p),
                )
        sources.append((ref(report), report))
    if not evidence:
        raise ValueError("Revision needs executed development rule feedback")
    return dict(
        kind="stage_rule_revision",
        parent=version,
        version=ref(revised),
        rules=revised,
        plan_ref=ref(split),
        evidence=evidence,
        rule_outcomes=aggregate_reports(sources)["rule_outcomes"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-dir", type=Path)
    group.add_argument("--feedback", type=Path, nargs="+")
    p.add_argument("--parent", type=Path)
    p.add_argument("--revised", type=Path)
    p.add_argument("--manifest", type=Path)
    args = p.parse_args()

    def read(path):
        return json.loads(path.read_text())

    if args.from_dir:
        if (
            any((args.parent, args.revised, args.manifest))
            or not args.from_dir.is_dir()
        ):
            p.error("Provide a report directory for aggregation")
        result = aggregate_reports(
            (str(path), read(path)) for path in sorted(args.from_dir.rglob("*.json"))
        )
    else:
        if not all((args.parent, args.revised, args.manifest)):
            p.error("Rule revision needs --parent, --revised, and --manifest")
        parent = read(args.parent)
        if isinstance(parent, dict):
            parent = revision_rules(parent)
        result = revise_stage_rules(
            parent, read(args.revised), map(read, args.feedback), read(args.manifest)
        )
    publish_json(args.output, result)


if __name__ == "__main__":
    main()
