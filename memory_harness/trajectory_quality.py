"""Public trajectory projection and strict JSON parsing shared with native memory writers."""

import json
from copy import deepcopy


def public_trajectory(question, trace):
    """Exclude evaluator ground truth, business-state internals and hidden reasoning."""
    kinds = {"context_accepted", "model_input", "tool_call", "tool_result", "tool_error", "completed", "failed"}
    return dict(question=question, status=trace.get("status"), answer=trace.get("answer"),
                events=[deepcopy(e) for e in trace.get("events", []) if e.get("type") in kinds])


def json_object(raw, *, allow_unescaped_controls=False):
    if isinstance(raw, str):
        raw = raw.strip()
        if raw.startswith("```json") and raw.endswith("```"):
            raw = raw[7:-3]
        raw = json.loads(raw, strict=not allow_unescaped_controls)
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object")
    return raw


def score_trajectory(trace, outcome=None):
    """Measure only evidence with an explicit observation or external label."""
    def metric(value=None, basis="unavailable"):
        return dict(value=value, basis=basis)

    audit = trace.get("recall_audit") or {}
    shortlist = audit.get("candidates", [])
    words = trace.get("delivered", {})
    reported = trace.get("memory_use")
    relevance = (len(shortlist) - len(audit["omissions"])) / len(shortlist) if shortlist else None
    observed = trace.get("agent_trajectory", {}).get("events", [])
    grounded = trace.get("grounding_checks")
    checks = trace.get("consistency_checks", {})
    return dict(
        retrieval_relevance=metric(relevance, "audit-shortlist recall proxy" if shortlist else "unavailable"),
        memory_utilization=metric(reported, "executor-reported references" if reported is not None else "unavailable"),
        evidence_groundedness=metric(grounded, "externally verified evidence checks" if grounded is not None else "unavailable"),
        decision_consistency=metric(checks.get("decision"), "executor checks" if "decision" in checks else "unavailable"),
        action_consistency=metric(checks.get("action"), "executor checks" if "action" in checks else "unavailable"),
        execution_efficiency=metric(
            dict(latency_ms=trace.get("elapsed_ms"), decisions=sum(e["event_type"] == "agent_decision" for e in observed),
                 delivered_chars=sum(map(len, words.values()))),
            "wall-clock and recorded event counts") if "elapsed_ms" in trace else metric(),
        task_outcome=metric(outcome, "external binary score" if outcome is not None else "unavailable"),
    )
