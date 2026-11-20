"""Serializable evidence at retrieval, delivery and execution boundaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from hashlib import sha256
import json

from .core import MemoryState


def plain(obj):
    if is_dataclass(obj):
        return plain(asdict(obj))
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [plain(v) for v in obj]
    return obj


def canonical(obj):
    return json.dumps(plain(obj), ensure_ascii=False, sort_keys=True, allow_nan=False)


def ref(obj):
    return sha256(canonical(obj).encode()).hexdigest()


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    as_of: str | None = None
    filters: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalHit:
    hit_id: str
    unit_ids: tuple[str, ...]
    rank: int
    score: float | None
    native: dict


@dataclass(frozen=True)
class RetrievalSnapshot:
    query: Query
    view: MemoryState
    hits: tuple[RetrievalHit, ...]
    top_n: int
    source_ref: str


@dataclass(frozen=True)
class ContextSeed:
    prefix: str
    suffix: str
    messages: tuple = ()
    tools: tuple = ()
    insert_at: int | None = None


@dataclass(frozen=True)
class ContextPolicy:
    version: str = "plain-fields-v1"
    memory_chars: int = 12000


@dataclass(frozen=True)
class PreparedContext:
    payload: dict
    spans: tuple
    truncations: tuple
    visible: MemoryState
    policy: ContextPolicy


@dataclass(frozen=True)
class ContextObservation:
    prepared: PreparedContext
    point: str = "agent_input_boundary"
    agent_api_called: bool = False
    boundary_verified: str = "verified"


@dataclass(frozen=True)
class DecisionSnapshot:
    retrieval: RetrievalSnapshot
    memory: MemoryState
    original_observation: ContextObservation
    context_seed: ContextSeed
    decision_point: dict | None = None


def restore_state(raw):
    from .core import Organization, Relation, Unit

    return MemoryState(
        tuple(Unit(**v) for v in raw["U"]),
        tuple(Relation(**v) for v in raw["R"]),
        tuple(Organization(**dict(v, members=tuple(v["members"]))) for v in raw["P"]),
        raw["native"],
    )


def restore_decision(raw):
    r = raw["retrieval"]
    retrieval = RetrievalSnapshot(
        Query(**r["query"]),
        restore_state(r["view"]),
        tuple(
            RetrievalHit(**dict(h, unit_ids=tuple(h["unit_ids"]))) for h in r["hits"]
        ),
        r["top_n"],
        r["source_ref"],
    )
    o = raw["original_observation"]
    ctx = o["prepared"]
    original = PreparedContext(
        ctx["payload"],
        tuple(ctx["spans"]),
        tuple(ctx["truncations"]),
        restore_state(ctx["visible"]),
        ContextPolicy(**ctx["policy"]),
    )
    return DecisionSnapshot(
        retrieval,
        restore_state(raw["memory"]),
        ContextObservation(**dict(o, prepared=original)),
        ContextSeed(**raw["context_seed"]),
        raw.get("decision_point"),
    )


@dataclass(frozen=True)
class TaskCriteria:
    scoring_rule: str
    ground_truth: object
    primary_costs: dict = field(default_factory=lambda: {"total_tokens": 0})


def criteria_binding(task):
    criteria = getattr(task, "criteria", None)
    return dict(
        criteria=plain(criteria),
        criteria_ref=ref(criteria) if criteria is not None else None,
    )


def usage(calls, events=None, *, wall_clock_ms=None):
    """Aggregate one role only, preserving partial coverage and provider token counts."""
    names = {}
    errors = None
    if events is not None:
        errors = 0
        for event in events:
            if event["type"] == "tool_call":
                name = event["name"]
                names[name] = names.get(name, 0) + 1
            errors += event["type"] == "tool_error"
    tokens = {}
    for k in ("input_tokens", "output_tokens", "total_tokens"):
        tokens[k] = (
            sum(c[k] for c in calls)
            if all(c.get(k) is not None for c in calls)
            else None
        )
    return dict(
        **tokens,
        model_calls=len(calls),
        model_retries=sum(c.get("model_retries", 0) for c in calls),
        tool_calls=sum(names.values()) if events is not None else None,
        tool_calls_by_name=names if events is not None else None,
        tool_errors=errors,
        tool_retries=0 if events is not None else None,
        wall_clock_ms=wall_clock_ms,
        source_refs=[c.get("id") for c in calls],
        coverage="complete" if None not in tokens.values() else "partial",
    )


def publish_json(path, value):
    """Publish a complete new report without overwriting concurrent or historic runs."""
    import os
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        name = f.name
        try:
            json.dump(plain(value), f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.link(name, path)
        finally:
            os.unlink(name)
