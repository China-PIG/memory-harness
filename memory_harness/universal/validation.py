"""Gold-free checks over paired, independently executed runtime observations."""

from ..core import Kind, Status
from ..records import ref
from .traces import behavior_check, events_at, verified_delivery


def _observed_ids(trace, kind, field):
    events = events_at(trace, "memory", kind)
    if events:
        return set(events[-1][field])
    return None


def fault_at_boundary(trace, route, targets):
    """Return True for the specified fault, or None for an unobserved boundary."""
    ids = {e["id"] for e in targets}
    recalled = _observed_ids(trace, "retrieval_result", "candidate_ids")
    if not ids or recalled is None:
        return None
    if route == "recall":
        return ids.isdisjoint(recalled)
    order_input = _observed_ids(trace, "ranking_result", "candidate_ids")
    ranked = _observed_ids(trace, "ranking_result", "selected_ids")
    filter_input = _observed_ids(trace, "filtering_result", "candidate_ids")
    admitted = _observed_ids(trace, "filtering_result", "selected_ids")
    shown = verified_delivery(trace)
    if order_input is None or ranked is None or filter_input is None or admitted is None or shown is None:
        return None
    if (order_input != recalled or filter_input != ranked or not admitted <= ranked <= recalled
            or not shown.keys() <= admitted):
        return None
    if route == "ranking":
        return ids <= recalled and ids.isdisjoint(ranked)
    records = {r["id"]: r["fields"]["Content"] for r in trace.get("candidates", [])}
    cuts = (events_at(trace, "memory", "filtering_result")[-1].get("output") or {}).get("cuts", [])

    def lost(key):
        original, visible = records.get(key), shown.get(key)
        if original is None or visible == original:
            return False
        if key not in admitted or visible is None:
            return True
        return original.startswith(visible) and any(
            cut.get("subject") == key and cut.get("field") == "Content"
            and cut.get("visible_chars") == len(visible) and cut.get("original_chars") == len(original)
            for cut in cuts
        )
    return ids <= ranked and all(lost(key) for key in ids)


def verify_operation(backend, baseline, candidate, operation):
    """Verify the applied target and that the remaining logical contents survived."""
    native = operation.get("operation_result")
    if native is None:
        return None
    if native["status"] != Status.APPLIED:
        return False
    if operation["type"] == "system-operation":
        request = native["operation"]
        return (request["base_ref"] == ref(baseline)
                and native["native"]["configuration_ref"] == ref(candidate.configuration)
                and candidate.configuration.get(request["parameter"]) == request["value"]
                and backend.read_state(candidate) == backend.read_state(baseline))
    receipt = native["native"]
    left, right = backend.read_state(baseline), backend.read_state(candidate)
    key = receipt["target"]
    old = {u.id: u for u in left.U}
    new = {u.id: u for u in right.U}
    before, after = old.pop(key, None), new.pop(key, None)
    request = native["operation"]
    if request["kind"] == Kind.ADD and (before is not None or after is None
            or receipt["after"] != request["values"]["Content"]):
        return False
    return (old == new and left.R == right.R and left.P == right.P and left.native == right.native
            and (before.fields["Content"] if before else None) == receipt["before"]
            and (after.fields["Content"] if after else None) == receipt["after"])


def repair_pair(finding, baseline, candidate, operation, integrity):
    """Confirm the same fault was reproduced and changed at its own boundary."""
    route = finding["route"]
    targets = finding["evidence"]
    checks = {}
    if integrity is not None:
        checks["operation_readback_verified"] = integrity
    native = operation.get("operation_result")
    if native and operation["type"] == "system-operation":
        setting = native["operation"]
        checks["native_parameter_observed"] = any(
            e.get("status") == "observed" and e.get("native_settings", {}).get(setting["parameter"]) == setting["value"]
            for e in candidate.get("observation", []))
    left, right = verified_delivery(baseline), verified_delivery(candidate)
    if route == "recall":
        after = _observed_ids(candidate, "retrieval_result", "candidate_ids")
        ids = {e["id"] for e in targets}
        original_fault = fault_at_boundary(baseline, route, targets)
        expected = {row["id"]: row["record"]["fields"]["Content"]
                    for row in (baseline.get("recall_audit") or {}).get("omissions", [])}
        recovered = {r["id"]: r["fields"]["Content"] for r in candidate.get("candidates", [])}
        expected_observed = ids <= expected.keys() and all(e["quote"] in expected[e["id"]] for e in targets)
        checks["target_evidence_recovered"] = (ids <= after and all(
            recovered.get(key) == expected[key] for key in ids)) if after is not None and expected_observed else None
        ranked = _observed_ids(candidate, "ranking_result", "selected_ids")
        order_input = _observed_ids(candidate, "ranking_result", "candidate_ids")
        filtered = _observed_ids(candidate, "filtering_result", "selected_ids")
        filter_input = _observed_ids(candidate, "filtering_result", "candidate_ids")
        checks["target_survives_filtering"] = (
            order_input == after and filter_input == ranked and ids <= filtered <= ranked <= after
        ) if None not in (after, order_input, ranked, filtered, filter_input) else None
        checks["full_evidence_at_agent_input"] = all(
            right.get(key) == expected[key] for key in ids
        ) if right is not None and expected_observed else None
    elif route in {"delivery", "ranking"}:
        original_fault = fault_at_boundary(baseline, route, targets)
        expected = {r["id"]: r["fields"]["Content"] for r in baseline.get("candidates", [])}
        checks["target_evidence_delivered"] = all(
            e["id"] in expected and right.get(e["id"]) == expected[e["id"]] for e in targets
        ) if right is not None else None
        if route == "ranking":
            ordered = _observed_ids(candidate, "ranking_result", "selected_ids")
            admitted = _observed_ids(candidate, "filtering_result", "selected_ids")
            ids = {e["id"] for e in targets}
            checks["target_admitted_after_ranking"] = ids <= (ordered & admitted) if ordered is not None and admitted is not None else None
    elif route == "content" and native:
        receipt = native["native"]
        key, old, new = receipt["target"], receipt["before"], receipt["after"]
        if native["operation"]["kind"] == Kind.ADD:
            checks["operation_readback_verified"] = integrity
            check_id = finding.get("behavior_check_id")
            before = behavior_check(baseline, check_id)
            after = behavior_check(candidate, check_id)
            original_fault = not before["output"]["passed"] if before else None
            checks["expected_behavior_observed"] = after["output"]["passed"] if before and after and (
                before["provenance"]["source"] == after["provenance"]["source"]
            ) else None
        else:
            original_fault = left.get(key) == old if left is not None else None
        checks["changed_content_at_delivery"] = (key not in right if new is None else right.get(key) == new) if right is not None else None
    elif route == "system" and native and operation["type"] == "system-operation":
        errors = events_at(baseline, "memory", "system_error", status="failed")
        stage = finding.get("failure_stage")
        original_fault = any(e["output"].get("stage") == stage for e in errors) if stage else None
        active_errors = events_at(candidate, "memory", "system_error", status="failed")
        observed_boundary = {"storage": "storage_read", "index": "index_update",
                             "retrieval": "retrieval_result"}.get(stage)
        checks["original_system_boundary_clear"] = False if active_errors else (
            True if observed_boundary and events_at(candidate, "memory", observed_boundary) else None)
    else:
        original_fault = None
    checks["baseline_fault_reproduced"] = original_fault
    checks["candidate_execution_completed"] = candidate["status"] == "completed"
    status = "repaired" if all(v is True for v in checks.values()) else (
        "inconclusive" if original_fault is not True or any(v is None for v in checks.values()) else "failed")
    return dict(status=status, repair_checks=checks, baseline_failure_observed=original_fault,
                candidate_failure_observed=False if status == "repaired" else None)


def guard_observation(trace):
    """A fixed factual shortlist makes the two variants comparable."""
    audit = (trace.get("recall_audit") or {}).get("factual") or {}
    retrieved = _observed_ids(trace, "retrieval_result", "candidate_ids")
    delivered = verified_delivery(trace)
    shortlist = audit.get("candidates", [])
    scores = trace.get("trajectory_scores", {})
    metrics = {
        key: scores[key] for key in ("memory_utilization", "evidence_groundedness",
                                     "decision_consistency", "action_consistency", "execution_efficiency")
        if key in scores
    }
    eligible = trace["status"] == "completed" and audit.get("status") == "observed" and bool(shortlist)
    ids = [row["id"] for row in shortlist] if eligible else []
    hits = sorted(set(ids) & retrieved) if eligible and retrieved is not None else None
    shown = sorted(row["id"] for row in shortlist
                   if delivered.get(row["id"]) == row["record"]["fields"]["Content"]
                   and row["id"] in delivered) if eligible and delivered is not None else None
    for name, covered, basis in (
        ("retrieval_coverage", hits, "native retrieval IDs against the factual audit shortlist"),
        ("delivery_coverage", shown, "intact audit records at the verified Agent input boundary"),
    ):
        status = "observed" if covered is not None else (
            "failed" if trace["status"] != "completed" or audit.get("status") == "failed" else "unavailable")
        metrics[name] = dict(status=status,
                             value=len(covered) / len(ids) if covered is not None else None,
                             covered_ids=covered, basis=basis)
    return dict(execution=trace["status"], source_ref=audit.get("source_ref"), shortlist=ids, metrics=metrics)


def guard_pair(left, right):
    checks = {}
    if left["execution"] == "completed" and right["execution"] != "completed":
        return dict(status="regressed", checks={"execution": "regressed"})
    if (left["execution"] != "completed" or left["source_ref"] != right["source_ref"]
            or left["shortlist"] != right["shortlist"]):
        return dict(status="inconclusive", checks={"paired_observation": "unavailable"},
                    reason="Execution or factual audit inputs could not be matched")
    for key in ("retrieval_coverage", "delivery_coverage"):
        old, new = (side["metrics"][key]["covered_ids"] for side in (left, right))
        checks[key] = ("unavailable" if old is None or new is None else
                       "pass" if set(old) <= set(new) else "regressed")
    # Check independent executor assertions when the executor supplies booleans.
    # References and efficiency have no calibrated cross-policy threshold.
    for key in ("evidence_groundedness", "decision_consistency", "action_consistency"):
        old, new = (side["metrics"].get(key, {}).get("value") for side in (left, right))
        if type(old) is bool:
            checks[key] = ("unavailable" if type(new) is not bool else
                           "regressed" if old and not new else "pass")
    return dict(status="regressed" if "regressed" in checks.values() else
                "inconclusive" if "unavailable" in checks.values() else "pass", checks=checks)
