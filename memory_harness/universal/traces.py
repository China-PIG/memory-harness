"""Evidence at observable boundaries and independent recall auditing."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from math import log
import re
from uuid import uuid4

from ..records import canonical, plain, ref


MEMORY_EVENTS = (
    "memory_query", "storage_read", "candidate_generation", "retrieval_result",
    "ranking_result", "filtering_result", "memory_delivery", "memory_write",
    "memory_update", "index_update", "system_error", "native_operation_receipt",
)
AGENT_EVENTS = (
    "task_input", "memory_recall", "memory_context", "agent_decision", "agent_action",
    "tool_call", "tool_result", "memory_write", "agent_retry", "task_completion", "behavior_check",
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


STREAMS = {"memory": ("memory_trace", MEMORY_EVENTS), "agent": ("agent_trajectory", AGENT_EVENTS)}


def diagnostic_view(trace):
    """Keep ordered events and links. Mark long free text at the leaves."""
    def shorten(value):
        if isinstance(value, str) and len(value) > 2400:
            return dict(prefix=value[:1600], suffix=value[-800:], original_chars=len(value), truncated=True)
        if isinstance(value, dict):
            return {key: shorten(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [shorten(item) for item in value]
        return value

    keys = ("task_id", "seed", "version_ref", "status", "error", "answer", "candidates", "ranked",
            "delivered", "spans", "cuts", "recall_audit", "trajectory_scores")
    view = {key: trace[key] for key in keys if key in trace}
    view["task"] = {"id": trace.get("task_id")}
    for field, kinds in STREAMS.values():
        stream = trace.get(field) or {}
        view[field] = {**stream, "events": stream.get("events", []),
                       "coverage": dict.fromkeys(kinds, "unavailable") | stream.get("coverage", {})}
    task_inputs = events_at(trace, "agent", "task_input")
    if task_inputs:
        view["task"].update(task_inputs[0]["input"])
    return shorten(view)


def event_index(trace):
    return {(stream, event["event_id"]): event for stream, (field, _) in STREAMS.items()
            for event in trace.get(field, {}).get("events", [])}


def events_at(trace, stream, kind, *, status="observed"):
    return [event for event in trace.get(STREAMS[stream][0], {}).get("events", [])
            if event["event_type"] == kind and event["status"] == status]


def event_evidence(stream, event, field):
    return dict(stream=stream, event_id=event["event_id"], event_type=event["event_type"],
                field=field, value=event[field])


def validate_trace_evidence(citations, trace):
    if not isinstance(citations, list) or len(citations) > 12:
        raise ValueError("Invalid trace evidence list")
    raw = event_index(trace)
    shown = event_index(diagnostic_view(trace)) if citations else {}
    bound = []
    for citation in citations:
        keys = {"stream", "event_id", "event_type", "field", "value"}
        if not isinstance(citation, dict) or citation.keys() != keys or any(
            not isinstance(citation[key], str) for key in keys - {"value"}
        ):
            raise ValueError("Invalid trace citation")
        key = citation["stream"], citation["event_id"]
        event, field = raw.get(key), citation["field"]
        if (event is None or event["status"] not in {"observed", "failed"}
                or event["event_type"] != citation["event_type"] or field not in event or event[field] is None
                or canonical(event[field]) != canonical(shown[key][field])
                or canonical(event[field]) != canonical(citation["value"])):
            raise ValueError("Trace citation does not match available event data")
        bound.append(event)
    return bound


def record_agent_input(prepared, messages, memory, agent, *, call_id=None):
    """Record the actual input supplied by the model transport or executor."""
    if messages != prepared.payload["messages"]:
        raise ValueError("Agent input does not bind to the prepared memory")
    ids = [unit.id for unit in prepared.visible.U]
    payload = {"messages": messages}
    delivery = memory.add("memory_delivery", source="Agent input payload", input=payload,
                          selected_ids=ids, output=dict(spans=plain(prepared.spans),
                          payload_ref=ref(payload), call_id=call_id))
    agent.add("memory_context", source="Agent input payload", selected_ids=ids,
              output=dict(memory_event=delivery))
    return delivery


def verified_delivery(trace):
    """Return text actually passed across an observed Agent input boundary."""
    deliveries = {event["event_id"]: event for event in events_at(trace, "memory", "memory_delivery")}
    result = None
    for event in events_at(trace, "agent", "memory_context"):
        delivery = deliveries.get((event.get("output") or {}).get("memory_event"))
        if delivery is None or set(event["selected_ids"]) != set(delivery["selected_ids"]):
            continue
        payload, output = delivery.get("input"), delivery.get("output") or {}
        # Historical model traces may store the actual request separately.
        if payload is None and output.get("call_id") == trace.get("model_call_ref") and output.get("call_id"):
            model_input = [e for e in trace.get("events", []) if e.get("type") == "model_input"]
            if len(model_input) == 1:
                payload = {"messages": model_input[0]["messages"]}
        spans = output.get("spans")
        if (not isinstance(payload, dict) or not isinstance(payload.get("messages"), list)
                or output.get("payload_ref") != ref(payload) or not isinstance(spans, list)):
            continue
        try:
            shown = {}
            for span in spans:
                if span["field"] != "Content":
                    continue
                idx, start, end = (span[k] for k in ("message_index", "start", "end"))
                message = payload["messages"][idx]["content"]
                if not 0 <= idx < len(payload["messages"]) or not 0 <= start < end <= len(message):
                    raise ValueError("Invalid Agent input span")
                shown[span["subject"]] = message[start:end]
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if shown.keys() != set(event["selected_ids"]) or any(
            trace.get("delivered", {}).get(key) != value for key, value in shown.items()
        ):
            continue
        result = (result or {}) | shown
    return result


def behavior_check(trace, check_id):
    """Return one observed, executor-checked result tied to an earlier action."""
    if not check_id:
        return None
    actions, checks = set(), []
    for event in trace.get("agent_trajectory", {}).get("events", []):
        if event["status"] != "observed":
            continue
        output = event.get("output")
        if event["event_type"] == "behavior_check" and isinstance(output, dict) and output.get("check_id") == check_id:
            if output.get("action_event") in actions and type(output.get("passed")) is bool:
                checks.append(event)
        elif event["event_type"] in {"agent_action", "tool_result"} and (event.get("input") is not None or output is not None):
            actions.add(event["event_id"])
    return checks[0] if len(checks) == 1 else None


def with_learning_trace(trace, learning):
    """Join recorded post-answer events to the task without renumbering them."""
    result = dict(trace)
    for field, _ in STREAMS.values():
        follow_up = learning.get(field, {}).get("events", [])
        if follow_up:
            stream = trace[field]
            result[field] = {**stream, "events": [*stream["events"], *follow_up],
                             "coverage": {**stream["coverage"], **{
                                 event["event_type"]: event["status"] for event in follow_up
                             }}}
    return result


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
               "content": "Content Failure", "system": "System Failure",
               "agent": "Agent Execution Failure"}.get(route, "Unknown")
    if route == "recall" and omitted.intersection(ids):
        failure = "Retrieval Failure"
    memory_events = trace.get("memory_trace", {}).get("events", [])
    agent_events = trace.get("agent_trajectory", {}).get("events", [])
    errors = events_at(trace, "memory", "system_error", status="failed")
    stage = errors[-1]["output"].get("stage") if errors else None
    if errors:
        failure = {"storage": "Storage Failure", "index": "Indexing Failure",
                   "configuration": "System Configuration Failure",
                   }.get(stage, "System Failure" if errors else failure)
    related = {
        "Retrieval Failure": {"retrieval_result", "storage_read"},
        "Ranking Failure": {"ranking_result", "filtering_result"},
        "Delivery Failure": {"memory_delivery", "filtering_result", "retrieval_result"},
        "Content Failure": {"memory_delivery", "storage_read"},
        "Storage Failure": {"system_error"}, "Indexing Failure": {"system_error"},
        "System Configuration Failure": {"system_error"}, "System Failure": {"system_error"},
        "Agent Execution Failure": {"tool_call", "tool_result", "task_completion"},
    }.get(failure, {"system_error"} if errors else set())
    citations = finding.get("trace_evidence", [])
    return dict(failure_type=failure, root_cause=finding["reason"], affected_memory_ids=ids,
                failure_stage=stage,
                related_trace_events=list(dict.fromkeys(c["event_id"] for c in citations)) if citations else [
                    event["event_id"] for event in (*memory_events, *agent_events)
                    if event["event_type"] in related and event["status"] in {"observed", "failed"}],
                suggested_operation=(finding.get("change") if failure == "Content Failure" else {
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
