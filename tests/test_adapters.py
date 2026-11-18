from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import unittest

from memory_harness.adapters import LangGraphSQLiteAdapter, ReasoningBankAdapter
from memory_harness.core import Attribute, Kind, Operation, Scope, Status


def block(text):
    return f"# Memory Item 1\n## Title: Rule\n## Description: Test\n## Content: {text}"


def check_update(test, adapter, key, content):
    before = adapter.read_state()
    operation = Operation(Kind.UPDATE, Scope.UNIT, (key,), {Attribute.CONTENT: content})
    receipt = adapter.apply_operation(operation)
    test.assertEqual(receipt.status, Status.APPLIED, receipt.detail)
    test.assertEqual(receipt.before, before)
    test.assertEqual(receipt.after, adapter.read_state())
    test.assertEqual(receipt.labels.attributes, (Attribute.CONTENT,))
    test.assertEqual(next(u for u in receipt.after.U if u.id == key).fields[Attribute.CONTENT], content)
    test.assertEqual(before.P, receipt.after.P)
    test.assertEqual(before.R, receipt.after.R)
    test.assertEqual(adapter.apply_operation(operation).status, Status.FAILED)
    link = Operation(Kind.LINK, Scope.RELATION, (key, "other"))
    test.assertEqual(adapter.apply_operation(link).status, Status.UNSUPPORTED)
    bad_field = Operation(Kind.UPDATE, Scope.UNIT, (key,), {Attribute.ASSESSMENT: None})
    test.assertEqual(adapter.apply_operation(bad_field).status, Status.UNSUPPORTED)
    test.assertEqual(adapter.read_state(), receipt.after)
    return next(u for u in receipt.after.U if u.id == key)


class AdaptersTest(unittest.TestCase):
    def test_reasoningbank_persisted_round_trip(self):
        from agent_memory_trajectory.memory.reasoningbank import ReasoningBank

        with TemporaryDirectory() as root:
            bank = ReasoningBank(Path(root), client=None)
            snapshot = bank.snapshot()
            snapshot["records"] = [{"task_id": "rule", "query": "checkout", "status": "success",
                                    "memory_items": [block("8%")], "unmapped": None}]
            bank.restore(snapshot)
            adapter = ReasoningBankAdapter(Path(root))
            unit = check_update(self, adapter, "rule", block("10%"))
            self.assertEqual(unit.native, {**snapshot["records"][0], "memory_items": [block("10%")]})
            self.assertNotIn(Attribute.VALIDITY, unit.fields)
            self.assertEqual(ReasoningBank(Path(root), client=None).retrieve("checkout")[0].content, block("10%"))
            incomplete = Operation(Kind.ADD, Scope.UNIT, ("new",), {Attribute.CONTENT: block("2%")})
            rejected = adapter.apply_operation(incomplete)
            self.assertEqual(rejected.status, Status.UNSUPPORTED)
            self.assertEqual(rejected.before, rejected.after)
            self.assertEqual(adapter.read_state(), rejected.before)
            added = Operation(Kind.ADD, Scope.UNIT, ("new",),
                              {Attribute.CONTENT: block("2%"), "query": "return", "status": "success"})
            self.assertEqual(adapter.apply_operation(added).status, Status.APPLIED)
            delete = Operation(Kind.DELETE, Scope.UNIT, ("new",))
            self.assertEqual(adapter.apply_operation(delete).status, Status.APPLIED)
            self.assertEqual([u.id for u in adapter.read_state().U], ["rule"])

    def test_sqlite_store_persisted_round_trip(self):
        from langgraph.store.sqlite import SqliteStore

        with TemporaryDirectory() as root:
            path = Path(root) / "memories.sqlite"
            namespace = ("experiment", "test")
            with SqliteStore.from_conn_string(str(path)) as store:
                store.put(namespace, "rule", {"content": "8%", "opaque": None})
                store.put(namespace, "missing", {"opaque": 7})
                store.put((*namespace, "child"), "rule", {"content": "child"})
            adapter = LangGraphSQLiteAdapter(path, namespace)
            state = adapter.read_state()
            self.assertEqual(state.R, ())
            self.assertEqual(state.P[0].members, ("missing", "rule"))
            self.assertNotIn(Attribute.CONTENT, state.U[0].fields)
            sleep(1.05)  # Native timestamp precision is one second.
            unit = check_update(self, adapter, "rule", None)
            self.assertEqual(unit.native["value"], {"content": None, "opaque": None})
            with SqliteStore.from_conn_string(str(path)) as store:
                self.assertEqual(store.get(namespace, "rule").value, unit.native["value"])
                self.assertEqual(store.get((*namespace, "child"), "rule").value, {"content": "child"})
            add = Operation(Kind.ADD, Scope.UNIT, ("new",), {Attribute.CONTENT: "2%"})
            self.assertEqual(adapter.apply_operation(add).status, Status.APPLIED)
            delete = Operation(Kind.DELETE, Scope.UNIT, ("new",))
            self.assertEqual(adapter.apply_operation(delete).status, Status.APPLIED)
            self.assertEqual(adapter.read_state().P[0].members, ("missing", "rule"))
