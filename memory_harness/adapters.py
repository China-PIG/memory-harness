"""LangGraph SQLite storage adapter for a dedicated namespace with one writer."""

import json
from pathlib import Path
import sqlite3

from ._store_operations import UNIT_OPERATIONS, _applied, _check_unit_change, _unit_capability
from .core import Adapter, Attribute, Kind, MemoryState, OperationResult, Organization, Status, Unit


class LangGraphSQLiteAdapter(Adapter):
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

    def discover_capabilities(self):
        from .universal.contracts import Feature, Manifest, Support

        return Manifest({"system": "langgraph-sqlite"}, {
            f"content.{item.kind}": Feature(Support.UNVERIFIED, "SqliteStore", constraints="one namespace")
            for item in self.capabilities()
        })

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
