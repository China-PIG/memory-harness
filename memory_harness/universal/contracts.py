"""Shared observations, typed proposals and optional native operations."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..core import Unit
from ..maintenance_memory import MemoryVersion
from ..records import Query


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    history: tuple[str, ...]
    history_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class Capabilities:
    system: str
    version: str
    native_content: tuple[str, ...]
    system_strategies: tuple[str, ...]
    replay_scope: str
    online_feedback: str


@dataclass(frozen=True)
class Observation:
    units: tuple[Unit, ...]
    events: tuple[dict, ...]


@dataclass(frozen=True)
class ContentChange:
    action: str
    text: str
    evidence_ids: tuple[str, ...]
    rationale: str
    base_ref: str
    target: str | None = None


class ObservableMemory(Protocol):
    capabilities: Capabilities

    def observe(self, version: MemoryVersion, task: Task, query: Query) -> Observation: ...


@runtime_checkable
class EditableMemory(ObservableMemory, Protocol):
    def change(self, version: MemoryVersion, task: Task, change: ContentChange) -> tuple[MemoryVersion, dict]: ...
