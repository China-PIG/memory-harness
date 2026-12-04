"""Unified Memory representation and adapter contract; no backend imports."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import StrEnum
import json
from typing import Protocol, runtime_checkable


class Kind(StrEnum):
    ADD = "ADD"
    DELETE = "DELETE"
    UPDATE = "UPDATE"
    LINK = "LINK"
    UNLINK = "UNLINK"
    SPLIT = "SPLIT"
    MERGE = "MERGE"


class Control(StrEnum):
    READ = "READ"
    NOOP = "NOOP"


class Scope(StrEnum):
    UNIT = "U"
    RELATION = "R"
    ORGANIZATION = "P"


class Attribute(StrEnum):
    CONTENT = "Content"
    CONDITION = "Condition"
    VALIDITY = "Validity"
    STRUCTURE = "Structure"
    RELATION = "Relation"
    PROVENANCE = "Provenance"
    ASSESSMENT = "Assessment"


UNIT_FIELDS = frozenset(Attribute) - {Attribute.STRUCTURE, Attribute.RELATION}


class SemanticChange(StrEnum):
    EQUIVALENT = "Equivalent"
    EXTENDED = "Extended"
    REDUCED = "Reduced"
    MIXED = "Mixed"
    UNDETERMINED = "Undetermined"


class Conflict(StrEnum):
    NON_CONFLICTING = "Non-conflicting"
    CONFLICTING = "Conflicting"
    UNDETERMINED = "Undetermined"


class Status(StrEnum):
    APPLIED = "applied"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


@dataclass(frozen=True)
class Unit:
    id: str
    # Keys omitted here are unknown/unmapped. A present key may hold JSON null.
    fields: dict[Attribute, object] = field(default_factory=dict)
    native: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("A unit requires a nonempty stable ID")
        if not self.fields.keys() <= UNIT_FIELDS:
            raise ValueError("Unit fields do not include relations or organization")


@dataclass(frozen=True)
class Relation:
    source: str
    kind: str
    target: str
    fields: dict = field(default_factory=dict)
    native: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Organization:
    id: str
    kind: str
    members: tuple[str, ...] = ()
    parent: str | None = None
    ordered: bool = False
    native: dict = field(default_factory=dict)


def _json(value):
    # Compare JSON types as stored, e.g. true is not the number 1.
    return json.dumps(value, sort_keys=True, allow_nan=False)


@dataclass(frozen=True, eq=False)
class MemoryState:
    U: tuple[Unit, ...] = ()
    R: tuple[Relation, ...] = ()
    P: tuple[Organization, ...] = ()
    native: dict = field(default_factory=dict)

    def __post_init__(self):
        if len({u.id for u in self.U}) != len(self.U):
            raise ValueError("Unit IDs must be unique within a state")

    def to_dict(self):
        return asdict(self)

    def __eq__(self, other):
        if not isinstance(other, MemoryState):
            return NotImplemented
        return _json(self.to_dict()) == _json(other.to_dict())


@dataclass(frozen=True)
class Operation:
    kind: Kind
    scope: Scope
    targets: tuple[str, ...]
    values: dict = field(default_factory=dict)

    def __post_init__(self):
        # In particular, READ and NOOP cannot be constructed as modifications.
        object.__setattr__(self, "kind", Kind(self.kind))
        object.__setattr__(self, "scope", Scope(self.scope))
        if isinstance(self.targets, str) or not self.targets or any(
            not isinstance(target, str) or not target.strip() for target in self.targets
        ):
            raise ValueError("Expected one or more target IDs")
        if not isinstance(self.values, dict):
            raise ValueError("Operation values must be a dictionary")
        object.__setattr__(self, "targets", tuple(self.targets))
        object.__setattr__(self, "values", deepcopy(self.values))


@dataclass(frozen=True)
class Capability:
    kind: Kind
    scope: Scope
    fields: tuple[Attribute, ...] = ()


@dataclass(frozen=True)
class Labels:
    operation: Kind
    attributes: tuple[Attribute, ...]
    semantic_change: SemanticChange = SemanticChange.UNDETERMINED
    conflict: Conflict = Conflict.UNDETERMINED

    def to_dict(self):
        return {"Operation": self.operation, "Attribute": self.attributes,
                "Semantic Change": self.semantic_change, "Conflict": self.conflict}


@dataclass(frozen=True)
class OperationResult:
    status: Status
    operation: Operation
    before: MemoryState | None = None
    after: MemoryState | None = None
    labels: Labels | None = None
    detail: str = ""
    native: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status == Status.APPLIED and (
            self.before is None or self.after is None or self.before == self.after
            or self.labels is None or self.labels.operation != self.operation.kind
        ):
            raise ValueError("An applied operation requires a real state delta and all labels")


@runtime_checkable
class Adapter(Protocol):
    """Shared native adapter surface. Discovery gates optional operations."""

    def discover_capabilities(self): ...
    def read_state(self, *args, **kwargs) -> MemoryState: ...
    def apply_operation(self, *args, **kwargs): ...

    def observe(self, version, task, query):
        raise NotImplementedError("Observation is unavailable")

    def snapshot(self, version):
        raise NotImplementedError("Snapshot is unavailable")

    def restore(self, version):
        raise NotImplementedError("Restore is unavailable")

    def apply_system_operation(self, version, operation, task=None):
        raise NotImplementedError("System operations are unavailable")

    def commit(self, candidate):
        raise NotImplementedError("Commit is unavailable")

    def rollback(self, previous, candidate):
        raise NotImplementedError("Rollback is unavailable")


def observed_labels(operation: Operation, before: MemoryState, after: MemoryState) -> Labels:
    """Describe mapped deltas only. No conclusions about meaning or conflict."""
    old, new = ({u.id: u.fields for u in state.U} for state in (before, after))
    attributes = set()
    for key in old.keys() | new.keys():
        a, b = old.get(key, {}), new.get(key, {})
        attributes.update(attr for attr in a.keys() | b.keys()
                          if attr not in a or attr not in b or _json(a[attr]) != _json(b[attr]))
    if before.R != after.R:
        attributes.add(Attribute.RELATION)
    if before.P != after.P:
        attributes.add(Attribute.STRUCTURE)
    return Labels(operation.kind, tuple(attr for attr in Attribute if attr in attributes))
