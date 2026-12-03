"""Offline experiments and evidence-based outcomes on captured retrieval inputs."""

from itertools import product

from .checks import verify
from .records import ref
from .stage_replay import StagePatch
from .stages import retrieve_snapshot


def sweep_top_n(checkpoint, snapshot, harness, expectations, requested):
    values = list(requested)
    if not values or any(type(k) is not int or k < 1 for k in values):
        raise ValueError("top_n sweep requires positive integers")
    batch = getattr(checkpoint, "candidates", None)
    if batch is None:
        return dict(
            status="unsupported",
            reason="top_n sweep needs recorded candidates",
            requested=values,
            tested=[],
            min_k={},
            sweep=[],
        )

    bound = min(checkpoint.top_n, len(batch.units))
    tested = sorted({k for k in values if k <= bound})
    original = snapshot.original_observation.prepared
    rows = []
    payload_kinds = {"budget_respected", "baseline_preserved"}
    minima = {
        ref(e): dict.fromkeys(harness.rankers)
        for e in expectations
        if e["kind"] not in payload_kinds
    }
    for k in tested:
        native = harness.rankers["native"](batch, k)
        for strategy, rank in harness.rankers.items():
            units = rank(batch, k)
            retrieval = retrieve_snapshot(batch, units, k)
            prepared = harness.contexts.prepare_retrieval(
                retrieval, snapshot.context_seed, original.policy
            )
            checks, payload_checks = [], []
            for check in verify(prepared, expectations, original):
                if check["expectation"]["kind"] in payload_kinds:
                    payload_checks.append(check)
                    continue
                checks.append(check)
                by_strategy = minima[ref(check["expectation"])]
                if check["status"] == "pass" and by_strategy[strategy] is None:
                    by_strategy[strategy] = k
            rows.append(
                dict(
                    k=k,
                    strategy=strategy,
                    hits=[u.id for u in units],
                    reorders=units != native,
                    checks=checks,
                    payload_checks=payload_checks,
                )
            )
    return dict(
        status="completed" if tested else "not_applicable",
        top_n=checkpoint.top_n,
        requested=values,
        tested=tested,
        min_k=minima,
        sweep=rows,
    )


def search_arms(capabilities):
    supported = capabilities["strategies"]

    def patches(stage):
        return [
            StagePatch(stage, name)
            for name in supported.get(stage, ())
            if stage not in capabilities["fused"]
            and name not in capabilities["disabled"]
            and (name != capabilities.get("current_delivery") if stage == "delivery"
                 else name not in ("native", "rerun-native-v1"))
        ]

    recall, rank = patches("recall"), patches("rank")
    groups = [[p] for p in recall + rank + patches("delivery")] + [
        list(pair) for pair in product(recall, rank)
    ]
    return {
        "+".join(f"{p.stage}/{p.strategy}" for p in group): group for group in groups
    }


def transitions(comparison):
    rows = {}
    for a, b in zip(comparison["baseline_checks"], comparison["checks"], strict=True):
        key = ref(a["expectation"])
        if key != ref(b["expectation"]):
            raise ValueError("Mismatched delivery checks")
        rows[key] = dict(before=a["status"], after=b["status"], required=b["required"])
    return rows


def search_results(report):
    candidates = []
    for comp in report["comparisons"]:
        changes_by_expectation = transitions(comp)
        rows = changes_by_expectation.values()
        gain = sum(r["before"] == "fail" and r["after"] == "pass" for r in rows)
        regressions = sum(r["before"] == "pass" and r["after"] == "fail" for r in rows)
        required_failed = any(r["required"] and r["after"] == "fail" for r in rows)
        unknown = [
            key for key, r in changes_by_expectation.items() if r["after"] == "unknown"
        ]
        pending = any(r["required"] and r["after"] == "unknown" for r in rows)
        changes = comp["unexpected_changes"]
        loss = (
            len(changes["removed_visible_units"])
            + sum(map(len, changes["lost_fields"].values()))
            + len(changes["changed_fields"])
            + len(changes["removed_R"])
            + len(changes["removed_P"])
        )
        arm = comp["arms"][1]
        rank_check = next(
            c for c in comp["stage_effect_checks"] if c["stage"] == "rank"
        )
        candidates.append(
            dict(
                arm=arm,
                patches=comp["patches"][1],
                coverage_gain=gain,
                regressions=regressions,
                unknown=unknown,
                loss=loss,
                reorders=rank_check["order_changed"],
                same_rank_input=rank_check["same_input"],
                unexpected_changes=changes,
                eligible=bool(
                    comp["baseline_reproduced"]
                    and gain
                    and not required_failed
                    and not pending
                ),
                costs=[r["cost"] for r in report["arm_reports"][arm]["stage_records"]],
            )
        )
    candidates.sort(
        key=lambda r: (len(r["patches"]), -r["coverage_gain"], r["loss"], r["arm"])
    )
    return dict(
        candidates=candidates,
        top=[r["arm"] for r in candidates if r["eligible"]],
        task_effect="not_evaluated",
    )


def rule_outcome(proposal, comparison):
    """Only executed, attributable rule proposals can support or contradict a claim."""
    expected = next(
        c
        for c in comparison["stage_effect_checks"]
        if c["stage"] == proposal["patch"].stage
    )
    if comparison["baseline_reproduced"] is not True or expected["status"] in (
        "unknown",
        "not_applicable",
    ):
        return (
            expected["status"] if expected["status"] == "not_applicable" else "unknown"
        )
    rows = transitions(comparison)
    target = rows[ref(proposal["expectation"])]
    if target["after"] in ("unknown", "not_applicable"):
        return target["after"]
    if any(r["required"] and r["after"] == "unknown" for r in rows.values()):
        return "unknown"
    if expected["status"] == "fail" or any(
        r["required"] and r["before"] == "pass" and r["after"] == "fail"
        for r in rows.values()
    ):
        return "contradicted"
    if proposal["goal"] == "reproduce":
        return "supported"
    if target["after"] == "fail":
        return "contradicted"
    return {"fail": "supported", "pass": "flat", "unknown": "newly_observable"}.get(
        target["before"], "unknown"
    )


def regression_check(stage):
    failures = []
    counts = {}
    events = stage.get("events", [dict(event_id=None, replay=stage)])
    comparisons = 0
    for event in events:
        replay = event["replay"]
        if replay.get("status") not in ("completed", "no_proposal"):
            failures.append(
                dict(event_id=event["event_id"], execution_status=replay.get("status"))
            )
        comparisons += len(replay.get("comparisons", []))
        for comp in replay.get("comparisons", []):
            checks = [
                (
                    "baseline",
                    "fail"
                    if comp["baseline_reproduced"] is False
                    else "pass"
                    if comp["baseline_reproduced"]
                    else "unknown",
                )
            ]
            checks += [(c["stage"], c["status"]) for c in comp["stage_effect_checks"]]
            checks += [
                (c["expectation"], c["status"]) for c in comp["checks"] if c["required"]
            ]
            for name, status in checks:
                counts[status] = counts.get(status, 0) + 1
                if status == "fail":
                    if isinstance(name, dict):
                        name = dict(kind=name["kind"], expectation_ref=ref(name))
                    failures.append(
                        dict(
                            event_id=event["event_id"],
                            comparison=comp["comparison_id"],
                            check=name,
                        )
                    )
    status = "fail" if failures else "pass" if counts.get("pass") else "not_evaluated"
    return dict(
        status=status,
        failures=failures,
        counts=counts,
        comparisons=comparisons,
        passed=None if status == "not_evaluated" else not failures,
    )
