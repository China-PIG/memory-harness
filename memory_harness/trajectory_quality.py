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
