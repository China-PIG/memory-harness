"""Evidence at observable boundaries and independent recall auditing."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from math import log
import re
from uuid import uuid4

from ..records import plain, ref


MEMORY_EVENTS = (
    "memory_query", "storage_read", "candidate_generation", "retrieval_result",
    "ranking_result", "filtering_result", "memory_delivery", "memory_write",
    "memory_update", "index_update", "system_error", "native_operation_receipt",
)
AGENT_EVENTS = (
    "task_input", "memory_recall", "memory_context", "agent_decision", "agent_action",
    "tool_call", "tool_result", "memory_write", "agent_retry", "task_completion",
)


@dataclass(frozen=True)
class TraceEvent:
    event_id: str
    event_type: str
    backend_id: str
    native_version: dict | None
    timestamp: str
    status: str
    provenance: dict
    input: object = None
    output: object = None
    candidate_ids: tuple[str, ...] = ()
    ranking_scores: dict = field(default_factory=dict)
    selected_ids: tuple[str, ...] = ()
    operation: dict | None = None
    latency_ms: float | None = None


class TraceCollector:
    def __init__(self, stream, backend, version, task_id, *, mode="single-turn-qa"):
        self.id = uuid4().hex
        self.stream, self.backend, self.version, self.task_id = stream, backend, version, task_id
        self.mode, self.events = mode, []

    def add(self, kind, *, source, status="observed", native=None, **fields):
        allowed = MEMORY_EVENTS if self.stream == "memory" else AGENT_EVENTS
        if kind not in allowed or status not in {"observed", "unavailable", "failed"}:
            raise ValueError("Unknown trace event or status")
        event = TraceEvent(f"{self.id}:{len(self.events)}", kind, self.backend,
            native if native is not None else self.version.native_snapshot,
            datetime.now(timezone.utc).isoformat(), status, dict(source=source, task_id=self.task_id,
            version_ref=ref(self.version)), **fields)
        self.events.append(asdict(event))
        return event.event_id

    def export(self):
        allowed = MEMORY_EVENTS if self.stream == "memory" else AGENT_EVENTS
        coverage = {kind: "unavailable" for kind in allowed}
        coverage.update({e["event_type"]: e["status"] for e in self.events})
        return dict(schema=f"umh.{self.stream}.v1", id=self.id, mode=self.mode,
                    coverage=coverage, events=self.events)


def tokenize(text):
    return set(re.findall(r"\w+", text.casefold())) - {
        "the", "and", "did", "does", "was", "were", "what", "when", "which", "who",
        "this", "that", "from", "with", "have", "has", "how", "user", "session", "assistant",
    }


def recall_audit(query, inventory, candidate_ids, *, coverage, top=5):
    """Answer-blind lexical ranking over records independently of the native index."""
    terms = tokenize(query)
    tokens = [tokenize(item.fields.get("Content", "")) for item in inventory]
    frequencies = {term: sum(term in row for row in tokens) for term in terms}
    candidates = set(candidate_ids)
    scored = []
    for item, row in zip(inventory, tokens, strict=True):
        matches = sorted(row & terms)
        if len(matches) < 2 and (not matches or len(terms) > 1):
            continue
        score = sum(log(1 + (len(inventory) + 1) / (frequencies[t] + 1)) for t in matches)
        scored.append(dict(id=item.id, score=round(score, 6), terms=matches, record=plain(item)))
    shortlist = sorted(scored, key=lambda item: (-item["score"], item["id"]))[:top]
    return dict(method="answer-blind inverse-document-frequency overlap", coverage=coverage,
                enumerated=len(inventory), native_ids=list(candidate_ids), candidates=shortlist,
                omissions=[item for item in shortlist if item["id"] not in candidates],
                status="observed" if shortlist else "unknown")


def diagnosis_record(finding, trace):
    """Map checked evidence to a root-cause hypothesis at the nearest observed boundary."""
    route = finding["route"]
    audit = trace.get("recall_audit") or {}
    omitted = {row["id"] for row in audit.get("omissions", [])}
    ids = [item["id"] for item in finding["evidence"]]
    failure = {"delivery": "Delivery Failure", "ranking": "Ranking Failure",
               "content": "Content Failure", "unknown": "Unknown"}.get(route, "Unknown")
    if route == "recall" and omitted.intersection(ids):
        failure = "Retrieval Failure"
    memory_events = trace.get("memory_trace", {}).get("events", [])
    agent_events = trace.get("agent_trajectory", {}).get("events", [])
    errors = [event for event in memory_events if event["event_type"] == "system_error"]
    if trace["status"] != "completed":
        stage = errors[-1]["output"].get("stage") if errors else "execution"
        failure = {"storage": "Storage Failure", "index": "Indexing Failure",
                   "configuration": "System Configuration Failure",
                   "execution": "Agent Execution Failure"}.get(stage, "Unknown")
    related = {
        "Retrieval Failure": {"retrieval_result", "storage_read"},
        "Ranking Failure": {"ranking_result", "filtering_result"},
        "Delivery Failure": {"memory_delivery", "filtering_result", "retrieval_result"},
        "Content Failure": {"memory_delivery", "storage_read"},
        "Storage Failure": {"system_error"}, "Indexing Failure": {"system_error"},
        "System Configuration Failure": {"system_error"}, "Agent Execution Failure": {"task_completion"},
    }.get(failure, {"system_error"} if errors else set())
    return dict(failure_type=failure, root_cause=finding["reason"], affected_memory_ids=ids,
                related_trace_events=[event["event_id"] for event in (*memory_events, *agent_events)
                                      if event["event_type"] in related],
                suggested_operation=(finding.get("change") or {
                    "Retrieval Failure": "test native retrieval configuration",
                    "Ranking Failure": "test observed ranking boundary",
                    "Delivery Failure": "test context delivery policy",
                }.get(failure)),
                expected_effect={
                    "Retrieval Failure": "recover independently surfaced candidate",
                    "Ranking Failure": "retain relevant candidates above selection cut",
                    "Delivery Failure": "deliver cited evidence",
                    "Content Failure": "correct cited procedural experience",
                }.get(failure),
                confidence="unknown" if failure == "Unknown" else "hypothesis" if failure in
                {"Retrieval Failure", "Ranking Failure", "Content Failure"} else "observed-boundary")
