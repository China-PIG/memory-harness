"""Immutable artifacts, independent snapshots, policy versions and append-only traces."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def new_id():
    return uuid.uuid4().hex


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def publish(path, obj):
    """No overwrite; atomic publication on local POSIX filesystems."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(canonical(obj) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            if digest(read(path)) != digest(obj):
                raise ValueError(f"Immutable artifact conflict: {path}")
        if os.name != "nt":
            dfd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
    finally:
        os.unlink(tmp)


class Artifacts:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, kind, obj):
        key = digest(obj)
        publish(self.root / kind / (key + ".json"), obj)
        return f"{kind}/{key}"

    def get(self, ref):
        if not isinstance(ref, str) or len(ref.split("/")) != 2:
            raise ValueError("invalid artifact reference")
        kind, key = ref.split("/")
        if (
            not kind.replace("_", "").isalnum()
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("invalid artifact reference")
        obj = read(self.root / kind / (key + ".json"))
        if digest(obj) != key:
            raise ValueError("artifact hash mismatch")
        return obj


@dataclass(frozen=True)
class TaskInput:
    task_id: str
    task_index: int
    scope_id: str
    split: str
    description: str
    observation: str
    dataset_revision: str
    case_fingerprint: str


@dataclass(frozen=True)
class MemorySnapshot:
    scope_id: str
    generation: int
    parent_ref: str | None
    experience_refs: tuple[str, ...]
    commit_id: str | None = None


@dataclass(frozen=True)
class PolicyBundle:
    agent_prompt_ref: str
    fewshot_ref: str
    extraction_prompt_ref: str
    write_policy_ref: str
    retrieval_policy_ref: str
    ranking_policy_ref: str
    delivery_policy_ref: str
    embedding_profile_ref: str
    feedback_policy_ref: str
    model_profile_ref: str
    execution_policy_ref: str
    schema_version: str = "1"


class TraceRecorder:
    def __init__(self, path, binding, kind, artifacts):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.binding = dict(binding)
        self.kind = kind
        self.artifacts = artifacts
        self.trace_id = new_id()
        self.events = []
        self.sealed = False
        self.file = self.path.open("x", encoding="utf-8")

    def emit(self, event_type, **data):
        if self.sealed:
            raise RuntimeError("trace sealed")
        event = dict(
            self.binding,
            trace_id=self.trace_id,
            trace_kind=self.kind,
            schema_version="1",
            sequence=len(self.events),
            event_id=new_id(),
            timestamp_ns=time.time_ns(),
            event_type=event_type,
            **data,
        )
        return self._append(event)

    def _append(self, event):
        self.file.write(canonical(event).decode() + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.events.append(event)
        return event

    def seal(self):
        if self.sealed:
            raise RuntimeError("trace sealed")
        self.file.close()
        self.sealed = True
        return self.artifacts.put(
            self.kind, dict(trace_id=self.trace_id, binding=self.binding, events=self.events)
        )

    def close(self):
        if not self.file.closed:
            self.file.close()


class AgentTraceRecorder(TraceRecorder):
    def __init__(self, path, binding, artifacts):
        super().__init__(path, binding, "agent_trace", artifacts)


class SystemTraceRecorder(TraceRecorder):
    def __init__(self, path, binding, artifacts):
        super().__init__(path, binding, "system_trace", artifacts)

    def import_prefix(self, trace_ref, count):
        """Retain the original event IDs and times up to the successful response."""
        old = self.artifacts.get(trace_ref)
        if self.events or self.sealed or old["binding"] != self.binding or not 0 < count < len(old["events"]):
            raise ValueError("invalid system trace prefix")
        for index, event in enumerate(old["events"][:count]):
            if event["sequence"] != index or event["trace_id"] != old["trace_id"]:
                raise ValueError("inconsistent system trace")
            self._append(dict(event, trace_id=self.trace_id))
        self.emit("recovered_response", source_system_trace_ref=trace_ref, imported_events=count, api_calls=0)

    def stage(self, name, input_obj, output_obj, policy_ref, **extra):
        return self.emit(
            "stage",
            stage=name,
            input_ref=self.artifacts.put("stage_input", input_obj),
            output_ref=self.artifacts.put("stage_output", output_obj),
            policy_ref=policy_ref,
            status="ok",
            **extra,
        )


class TrajectoryCollector:
    def __init__(self, artifacts):
        self.a = artifacts

    def collect(self, task, binding, agent_trace_ref, outcome, feedback_ref, initial_ref):
        trace = self.a.get(agent_trace_ref)
        if trace["binding"] != binding:
            raise ValueError("trace binding mismatch")
        events = []
        # Explicit projection: no model request, private evaluator fields, hidden state, or credentials.
        fields = {
            "initial_observation": ("observation",),
            "action": ("action",),
            "observation": ("observation", "done"),
            "terminal": ("status", "steps"),
            "invalid_output": (),
            "error": ("error_type",),
        }
        for e in trace["events"]:
            typ = e["event_type"]
            if typ in fields:
                events.append(
                    dict(sequence=e["sequence"], event_type=typ, **{k: e[k] for k in fields[typ] if k in e})
                )
        raw = dict(
            binding,
            schema_version="1",
            task=asdict(task),
            initial_state_ref=initial_ref,
            events=events,
            outcome=outcome,
            feedback_ref=feedback_ref,
            agent_trace_ref=agent_trace_ref,
        )
        ref = self.a.put("raw_trajectory", raw)
        publish(self.a.root / "trajectory_index" / (binding["trajectory_id"] + ".json"), {"ref": ref})
        return ref


class MemoryStore:
    def __init__(self, artifacts, scope_id):
        self.a = artifacts
        self.scope = scope_id

    def empty(self):
        return self.a.put("bank", asdict(MemorySnapshot(self.scope, 0, None, ())))

    def open(self, ref):
        if not ref.startswith("bank/"):
            raise ValueError("wrong artifact kind")
        s = self.a.get(ref)
        if s["scope_id"] != self.scope:
            raise ValueError("scope mismatch")
        return s

    def items(self, ref):
        rows = [self.a.get(r) for r in self.open(ref)["experience_refs"]]
        if len({r["experience_id"] for r in rows}) != len(rows):
            raise ValueError("duplicate experience ID")
        return rows

    def validate_source(self, parent, items, raw_ref, extraction_ref):
        old = self.open(parent)
        if not raw_ref.startswith("raw_trajectory/") or not extraction_ref.startswith("extraction/"):
            raise ValueError("wrong artifact type")
        raw = self.a.get(raw_ref)
        receipt = self.a.get(extraction_ref)
        if raw["bank_snapshot_ref"] != parent:
            raise ValueError("source parent mismatch")
        if raw["phase"] not in ("smoke", "learn"):
            raise ValueError("nonlearning trajectory")
        if raw["task"]["scope_id"] != self.scope or raw["task"]["split"] != "train":
            raise ValueError("unauthorized source")
        if receipt["raw_ref"] != raw_ref:
            raise ValueError("extraction source mismatch")
        if receipt.get("items") != items:
            raise ValueError("extraction receipt mismatch")
        return old, raw, receipt

    def commit(self, parent, items, raw_ref, extraction_ref, commit_id):
        old, raw, _ = self.validate_source(parent, items, raw_ref, extraction_ref)
        prior = self.items(parent)
        seen = {r["experience_id"] for r in prior}
        refs = []
        valid_events = {
            e["sequence"]
            for e in raw["events"]
            if e["event_type"] in ("action", "observation", "initial_observation")
        }
        for item in items:
            if (
                item["scope_id"] != self.scope
                or item["source_trajectory_ids"] != [raw["trajectory_id"]]
                or item["source_refs"] != [raw_ref]
            ):
                raise ValueError("bad provenance")
            if (
                item["created_task_index"] != raw["task"]["task_index"]
                or item["available_from_task_index"] != raw["task"]["task_index"] + 1
            ):
                raise ValueError("bad availability")
            if (
                item["source_task_id"] != raw["task"]["task_id"]
                or item["source_case_fingerprint"] != raw["task"]["case_fingerprint"]
            ):
                raise ValueError("bad source task")
            if not item["source_event_sequences"] or not set(item["source_event_sequences"]) <= valid_events:
                raise ValueError("bad evidence")
            if item["version"] != 1 or item["experience_id"] in seen:
                raise ValueError("not append-only")
            seen.add(item["experience_id"])
            refs.append(self.a.put("experience", item))
        if not refs:
            return parent
        return self.a.put(
            "bank",
            asdict(
                MemorySnapshot(
                    self.scope, old["generation"] + 1, parent, tuple(old["experience_refs"] + refs), commit_id
                )
            ),
        )
