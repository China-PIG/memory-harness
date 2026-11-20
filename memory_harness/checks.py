"""Evidence checks use final offsets. Semantic claims need an explicit checker."""

from difflib import SequenceMatcher
from .records import canonical


def aggregate_checks(checks):
    states = {c["status"] for c in checks if c.get("required", True)}
    return next(
        (x for x in ("fail", "unknown", "pass") if x in states), "not_applicable"
    )


def verify(prepared, expectations, baseline=None):
    results = []
    msgs = prepared.payload["messages"]
    spans = prepared.spans
    for spec in expectations:
        kind = spec["kind"]
        applicable = spec.get("applicable", True)
        matches = [
            s
            for s in spans
            if all(s.get(k) == v for k, v in spec.get("where", {}).items())
        ]
        texts = [
            msgs[s["message_index"]]["content"][s["start"] : s["end"]] for s in matches
        ]
        observed = None
        if applicable is True:
            if kind in (
                "evidence_present",
                "evidence_absent",
                "field_visible",
                "relation_visible",
            ):
                if kind == "relation_visible":
                    texts = [
                        msg["content"][s["start"] : s["end"]]
                        for s in matches
                        if s["field"] == "Relation"
                        for msg in [msgs[s["message_index"]]]
                    ]
                found = any(spec["text"] in t for t in texts)
                if found or spec.get("match", "literal") == "literal":
                    observed = found != (kind == "evidence_absent")
            elif kind == "relative_order":
                joined = "\n".join(texts)
                offset = 0
                observed = True
                for target in spec["texts"]:
                    pos = joined.find(target, offset)
                    if pos < 0:
                        observed = False
                        break
                    offset = pos + len(target)
            elif kind == "budget_respected":
                observed = len(canonical(prepared.payload)) <= spec["max_payload_chars"]
            elif kind == "baseline_preserved" and baseline is not None:
                observed = prepared.payload == baseline.payload
        status = (
            "not_applicable"
            if applicable is False
            else ("unknown" if observed is None else "pass" if observed else "fail")
        )
        results.append(
            dict(
                expectation=spec,
                status=status,
                required=spec.get("required", True),
                observed_refs=[s["subject"] for s in matches],
            )
        )
    return results


def compare_runs(runs, scores, *, normal=False, primary_costs=None):
    feedback = dict(
        run_refs=[r["trace_id"] for r in runs],
        scores=scores,
        status="single_run",
        result_change="unknown",
        trajectory_change="unknown",
        trajectory_diff=None,
        quality_change="unknown",
        efficiency_change="unknown",
        outcome="unknown",
        exposure="not_applicable",
        attribution_status="not_applicable",
        cost_change={},
    )
    if len(runs) != 2:
        return feedback
    a, b = runs
    if (a["execution_config"], a["pair_key"], a["max_calls"]) != (
        b["execution_config"],
        b["pair_key"],
        b["max_calls"],
    ):
        return dict(feedback, status="incomparable")

    for field in ("initial_state_ref", "task_id", "budgets", "criteria_ref"):
        if a.get(field) != b.get(field):
            return dict(
                feedback, status="incomparable", limitations=[f"Mismatched {field}"]
            )

    def sequence(run):
        return [
            canonical({k: v for k, v in e.items() if k not in {"sequence", "time_ms"}})
            for e in run["events"]
            if e["type"] in {"tool_call", "tool_result", "completed", "failed"}
        ]

    x, y = map(sequence, runs)
    edits = [
        (tag, i, j, k, l)
        for tag, i, j, k, l in SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
        if tag != "equal"
    ]

    def metrics(run):
        calls = run["calls"]
        m = {
            k: sum(c[k] for c in calls)
            if calls and all(c.get(k) is not None for c in calls)
            else None
            for k in ("input_tokens", "output_tokens", "total_tokens")
        }
        m.update(
            model_calls=len(calls) if calls else None,
            model_retries=0 if calls else None,
            tool_errors=sum(e["type"] == "tool_error" for e in run["events"]),
            tool_calls=sum(e["type"] == "tool_call" for e in run["events"]),
            wall_clock_ms=run["wall_clock_ms"],
        )
        return m

    ma, mb = map(metrics, runs)
    costs = {
        k: dict(
            before=v,
            after=mb[k],
            delta=None if None in (v, mb[k]) else mb[k] - v,
            status="unknown" if None in (v, mb[k]) else "observed",
            relative=(mb[k] - v) / v if v and mb[k] is not None else None,
            source_refs=[a["trace_id"], b["trace_id"]],
            unit="ms"
            if k == "wall_clock_ms"
            else "tokens"
            if k.endswith("tokens")
            else "calls",
        )
        for k, v in ma.items()
    }
    delta = None if None in scores else scores[1] - scores[0]
    quality = (
        "unknown"
        if delta is None
        else "improved"
        if delta > 0
        else "degraded"
        if delta < 0
        else "flat"
    )
    # The default criterion is correctness, then total task tokens for successful ties.
    primary_costs = {"total_tokens": 0} if primary_costs is None else primary_costs
    efficiency = "not_applicable"
    if scores == [1, 1] and primary_costs:
        directions = set()
        for metric, tolerance in primary_costs.items():
            cost = costs[metric]["delta"]
            directions.add(
                "unknown"
                if cost is None
                else "improved"
                if cost < -tolerance
                else "degraded"
                if cost > tolerance
                else "flat"
            )
        if "unknown" in directions:
            efficiency = "unknown"
        else:
            moving = directions - {"flat"}
            efficiency = "tradeoff" if len(moving) > 1 else next(iter(moving), "flat")
    observed = all(r["calls"] and "response" in r["calls"][0] for r in runs)
    changed = (
        observed
        and a["calls"][0]["request"].get("messages")
        != b["calls"][0]["request"].get("messages")
        or (
            observed
            and a["calls"][0]["request"].get("tools")
            != b["calls"][0]["request"].get("tools")
        )
    )
    mismatch = any(
        r.get("expected_payload") is not None
        and r["calls"]
        and any(
            r["calls"][0]["request"].get(k) != v
            for k, v in r["expected_payload"].items()
        )
        for r in runs
    )
    if mismatch and changed:
        observed = changed = False

    def behavioral(run):
        return [
            e
            for e in run["events"]
            if e["type"] in {"tool_call", "tool_result", "completed", "failed"}
        ]

    first = None
    if edits:
        tag, i, j, k, l = edits[0]
        left = behavioral(a)[i] if i < j else None
        right = behavioral(b)[k] if k < l else None
        kind = "termination"
        if left and right and left["type"] == right["type"]:
            kind = {
                "tool_result": "tool_result",
                "completed": "model_output",
                "failed": "termination",
                "tool_call": "tool_name"
                if left.get("name") != right.get("name")
                else "argument",
            }[left["type"]]
        first = dict(kind=kind, before=left, after=right)
    eligible = normal or changed
    outcome = quality
    if quality == "flat" and efficiency != "not_applicable":
        outcome = efficiency
    complete = all(r["status"] == "completed" for r in runs)
    return dict(
        feedback,
        status="paired",
        cost_change=costs,
        quality_change=quality,
        efficiency_change=efficiency,
        result_change=(
            "changed"
            if (a.get("answer"), a["business_state"])
            != (b.get("answer"), b["business_state"])
            else "unchanged"
        )
        if complete
        else "unknown",
        trajectory_change="changed"
        if edits
        else "unchanged"
        if complete
        else "unknown",
        trajectory_diff=dict(
            first_divergence=first,
            argument_diffs=[
                (left["arguments"], right["arguments"])
                for left, right in zip(behavioral(a), behavioral(b))
                if left["type"] == right["type"] == "tool_call"
                and left["name"] == right["name"]
                and left["arguments"] != right["arguments"]
            ]
            if not edits
            or len(edits) == 1
            and edits[0][0] == "replace"
            and (edits[0][2] - edits[0][1]) == (edits[0][4] - edits[0][3])
            else None,
            tool_step_delta=costs["tool_calls"]["delta"],
            recovery_action_delta=None,
            sequence_edits=edits,
            baseline_events=x,
            modified_events=y,
        ),
        exposure="not_applicable"
        if normal
        else "unknown"
        if not observed
        else "verified"
        if changed
        else "absent",
        attribution_status="eligible" if eligible else "unsupported",
        outcome=outcome if eligible else "unknown",
    )


def trajectory_checks(run, expectations):
    """Observed business events are selected by explicit, independently sourced criteria."""
    events = [e for e in run["events"] if e["type"] == "tool_call"]
    checks = []
    for spec in expectations:
        observed = None
        refs = []
        kind = spec["kind"]
        if spec.get("applicable", True) is True:
            if kind in (
                "first_write_parameter",
                "exception_handling",
                "version_chosen",
            ):
                match = next((e for e in events if e["name"] == spec["tool"]), None)
                if match:
                    observed = (
                        match["arguments"].get(spec["parameter"]) == spec["expected"]
                    )
                    refs = [match["sequence"]]
            elif kind in ("call_order", "lookup_before_write"):
                first = next((e for e in events if e["name"] == spec["before"]), None)
                second = next((e for e in events if e["name"] == spec["after"]), None)
                if second:
                    observed = (
                        first is not None and first["sequence"] < second["sequence"]
                    )
                    refs = [e["sequence"] for e in (first, second) if e]
        status = (
            "not_applicable"
            if spec.get("applicable") is False
            else "unknown"
            if observed is None
            else "pass"
            if observed
            else "fail"
        )
        checks.append(dict(expectation=spec, status=status, observed_refs=refs))
    return checks


def diagnose(records, prepared, expectations):
    """Find the last literal evidence observation. Missing stages remain unknown."""
    findings = []
    for spec in expectations:
        text = spec.get("text")
        observations = []
        for rec in records:
            output = rec.get("output")
            observed = None
            if text and hasattr(output, "units"):
                observed = any(
                    text in str(v) for u in output.units for v in u.fields.values()
                )
            elif text and hasattr(output, "view"):
                observed = any(
                    text in str(v) for u in output.view.U for v in u.fields.values()
                )
            elif text and hasattr(output, "U"):
                observed = any(
                    text in str(v) for u in output.U for v in u.fields.values()
                )
            observations.append(
                dict(
                    stage=rec["stage"],
                    observed=observed,
                    source_ref=rec.get("output_ref"),
                )
            )
        findings.append(
            dict(
                expectation=spec,
                stages=observations,
                context=verify(prepared, [spec])[0],
            )
        )
    return findings
