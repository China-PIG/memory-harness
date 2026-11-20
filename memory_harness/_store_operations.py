"""Shared validation and receipts for native unit-store operations."""

from .core import Attribute, Capability, Kind, OperationResult, Scope, Status, observed_labels


UNIT_OPERATIONS = (
    Capability(Kind.ADD, Scope.UNIT, (Attribute.CONTENT,)),
    Capability(Kind.UPDATE, Scope.UNIT, (Attribute.CONTENT,)),
    Capability(Kind.DELETE, Scope.UNIT),
)


def _unit_capability(operation):
    return next((cap for cap in UNIT_OPERATIONS
                 if (cap.kind, cap.scope) == (operation.kind, operation.scope)), None)


def _check_unit_change(operation, capability, before, existing):
    if len(operation.targets) != 1:
        raise ValueError("This backend changes one unit per request")
    if (operation.kind == Kind.ADD) == existing:
        raise ValueError("ADD needs an unused ID; UPDATE and DELETE need an existing ID")
    required = set(capability.fields)
    if operation.values.keys() != required:
        fields = ", ".join(sorted(required)) or "no fields"
        return OperationResult(Status.UNSUPPORTED, operation, before, before, detail=f"Expected exactly {fields}")
    return None


def _applied(operation, before, after):
    return OperationResult(Status.APPLIED, operation, before, after, observed_labels(operation, before, after))
