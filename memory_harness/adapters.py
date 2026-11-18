"""Adapters for real native stores. Use dedicated banks/namespaces with one writer."""

from copy import deepcopy
import json
from pathlib import Path
import sqlite3

from .core import (
    Attribute, Capability, Kind, MemoryState, OperationResult, Organization,
    Scope, Status, Unit, observed_labels,
)


UNIT_OPERATIONS = (
    Capability(Kind.ADD, Scope.UNIT, (Attribute.CONTENT,)),
    Capability(Kind.UPDATE, Scope.UNIT, (Attribute.CONTENT,)),
    Capability(Kind.DELETE, Scope.UNIT),
)


def _unit_capability(operation):
    return next((cap for cap in UNIT_OPERATIONS
                 if (cap.kind, cap.scope) == (operation.kind, operation.scope)), None)


def _check_unit_change(operation, capability, before, existing, *, add_fields=()):
    if len(operation.targets) != 1:
        raise ValueError("This backend changes one unit per request")
    if (operation.kind == Kind.ADD) == existing:
        raise ValueError("ADD needs an unused ID; UPDATE and DELETE need an existing ID")
    required = set(capability.fields)
    if operation.kind == Kind.ADD:
        required.update(add_fields)
    if operation.values.keys() != required:
        fields = ", ".join(sorted(required)) or "no fields"
        return OperationResult(Status.UNSUPPORTED, operation, before, before, detail=f"Expected exactly {fields}")
    return None


def _applied(operation, before, after):
    return OperationResult(Status.APPLIED, operation, before, after, observed_labels(operation, before, after))


class ReasoningBankAdapter:
    """The trajectory project's ReasoningBank, one retrieved record per unit."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _open(self):
        from agent_memory_trajectory.memory.reasoningbank import ReasoningBank

        return ReasoningBank(self.root, client=None)

    @staticmethod
    def _state(snapshot):
        rows = snapshot["records"]
        units = tuple(Unit(row["task_id"], {Attribute.CONTENT: "\n\n".join(row["memory_items"])},
                           deepcopy(row)) for row in rows)
        bank = Organization("bank", "bank", tuple(u.id for u in units), ordered=True,
                            native={"block_counts": {r["task_id"]: len(r["memory_items"]) for r in rows}})
        return MemoryState(units, P=(bank,), native={k: v for k, v in snapshot.items() if k != "records"})

    def read_state(self):
        return self._state(self._open().snapshot())

    def capabilities(self):
        return UNIT_OPERATIONS

    def apply_operation(self, operation):
        capability = _unit_capability(operation)
        if capability is None:
            return OperationResult(Status.UNSUPPORTED, operation, detail="Only ADD/UPDATE/DELETE on U")

        before = after = None
        try:
            from agent_memory_trajectory.memory.reasoningbank import parse_memory_items

            bank = self._open()
            snapshot = bank.snapshot()
            before = after = self._state(snapshot)
            rows = snapshot["records"]
            key = operation.targets[0]
            index = next((i for i, row in enumerate(rows) if row["task_id"] == key), None)
            rejected = _check_unit_change(operation, capability, before, index is not None,
                                          add_fields=("query", "status"))
            if rejected is not None:
                return rejected
            values = operation.values
            if operation.kind == Kind.DELETE:
                del rows[index]
            else:
                blocks = parse_memory_items(values[Attribute.CONTENT])
                if "\n\n".join(blocks) != values[Attribute.CONTENT]:
                    raise ValueError("Content must be in native block format without whitespace normalization")
                if operation.kind == Kind.ADD:
                    rows.append({"task_id": key, "memory_items": blocks, "query": values["query"],
                                 "status": values["status"]})
                else:
                    if before.U[index].fields[Attribute.CONTENT] == values[Attribute.CONTENT]:
                        raise ValueError("No change")
                    rows[index]["memory_items"] = blocks
            # The existing bridge validates the native format and persists it atomically.
            after = None
            try:
                bank.restore(snapshot)
            finally:
                actual = self._open().snapshot()
                after = self._state(actual)
            if actual != snapshot:
                raise ValueError("ReasoningBank readback differs from the requested native state")
            return _applied(operation, before, after)
        except (ImportError, OSError, TypeError, ValueError) as exc:
            return OperationResult(Status.FAILED, operation, before, after, detail=str(exc))


class LangGraphSQLiteAdapter:
    """LangGraph long-term SqliteStore, one exact namespace without index or TTL."""

    def __init__(self, path: Path, namespace: tuple[str, ...]):
        self.path = Path(path)
        self.namespace = tuple(namespace)
        if isinstance(namespace, str) or not self.namespace or any(
            not isinstance(part, str) or not part for part in self.namespace
        ):
            raise ValueError("Expected a nonempty namespace path")

    def _open(self):
        from langgraph.store.sqlite import SqliteStore

        return SqliteStore.from_conn_string(str(self.path))

    def read_state(self):
        units = []
        with self._open() as store:
            for offset in range(0, 2**63 - 1, 100):
                page = store.search(self.namespace, limit=100, offset=offset, refresh_ttl=False)
                for item in page:
                    if item.namespace != self.namespace:
                        continue
                    fields = {Attribute.CONTENT: item.value["content"]} if "content" in item.value else {}
                    native = item.dict()
                    del native["score"]  # Query result metadata, not stored memory.
                    units.append(Unit(item.key, fields, native))
                if len(page) < 100:
                    break
        units.sort(key=lambda unit: unit.id)
        group = Organization("namespace", "namespace", tuple(u.id for u in units),
                             native={"path": list(self.namespace)})
        return MemoryState(tuple(units), P=(group,), native={"backend": "langgraph-sqlite"})

    def capabilities(self):
        return UNIT_OPERATIONS

    def apply_operation(self, operation):
        capability = _unit_capability(operation)
        if capability is None:
            return OperationResult(Status.UNSUPPORTED, operation, detail="Only ADD/UPDATE/DELETE on U")

        before = after = None
        try:
            before = after = self.read_state()
            key = operation.targets[0]
            old = {u.id: u for u in before.U}
            rejected = _check_unit_change(operation, capability, before, key in old)
            if rejected is not None:
                return rejected

            prior = old.get(key)
            value = None
            if operation.kind != Kind.DELETE:
                value = {**(prior.native["value"] if prior else {}), "content": operation.values[Attribute.CONTENT]}
                encoded = json.dumps(value, allow_nan=False, sort_keys=True)
                if json.loads(encoded) != value:
                    raise ValueError("Content must be a JSON value without lossy coercions")
                if prior and encoded == json.dumps(prior.native["value"], sort_keys=True):
                    raise ValueError("No change")

            after = None
            try:
                with self._open() as store:
                    if operation.kind == Kind.DELETE:
                        store.delete(self.namespace, key)
                    else:
                        store.put(self.namespace, key, value, index=False)
            finally:
                after = self.read_state()
            current = {u.id: u for u in after.U}
            actual = current.pop(key, None)
            old.pop(key, None)
            if value is None:
                verified = actual is None
            else:
                # Native put replaces the SQLite row, regenerating its timestamps.
                # The stable Memory identity is the unchanged namespace and key.
                verified = actual is not None and json.dumps(actual.native["value"], sort_keys=True) == encoded
            if old != current or not verified:
                raise ValueError("SqliteStore readback differs from the requested native change")
            return _applied(operation, before, after)
        except (ImportError, OSError, sqlite3.Error, RuntimeError, TypeError, ValueError, OverflowError) as exc:
            return OperationResult(Status.FAILED, operation, before, after, detail=str(exc))
