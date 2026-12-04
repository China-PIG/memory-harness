"""Wire formats for the native adapter contract in memory_harness.core."""

from dataclasses import dataclass, field
from enum import StrEnum

from ..core import Operation, Status, Unit


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    history: tuple[str, ...]
    history_keys: tuple[str, ...] = ()


class Support(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class Feature:
    status: Support
    api: str
    source: str = "adapter"
    constraints: str = ""
    verification: str = ""


@dataclass(frozen=True)
class Manifest:
    identity: dict
    features: dict[str, Feature]

    def supports(self, feature):
        return self.features.get(feature, Feature(Support.UNSUPPORTED, "")).status == Support.SUPPORTED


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


class NativeBoundaryError(RuntimeError):
    def __init__(self, stage, detail):
        super().__init__(detail)
        self.stage = stage


@dataclass(frozen=True)
class OperationProposal:
    operation: Operation
    evidence_ids: tuple[str, ...]
    rationale: str
    base_ref: str
    isolation_key: str = ""


@dataclass(frozen=True)
class SystemOperation:
    category: str
    parameter: str
    value: object
    base_ref: str
    isolation_key: str = ""


@dataclass(frozen=True)
class SystemResult:
    status: Status
    operation: SystemOperation
    before: object = None
    after: object = None
    native: dict = field(default_factory=dict)
    detail: str = ""


@dataclass(frozen=True)
class ContentChange:
    """Compatibility input for callers of the previous change() entry point."""

    action: str
    text: str
    evidence_ids: tuple[str, ...]
    rationale: str
    base_ref: str
    target: str | None = None
