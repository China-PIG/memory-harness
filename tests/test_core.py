import json
import unittest

from memory_harness.core import (
    Attribute, Conflict, Control, Kind, MemoryState, Operation, OperationResult,
    Organization, Relation, Scope, SemanticChange, Status, Unit, observed_labels,
)


class CoreTest(unittest.TestCase):
    def test_state_keeps_relation_organization_and_explicit_null_separate(self):
        a = Unit("a", {Attribute.CONTENT: "rule", Attribute.ASSESSMENT: None})
        b = Unit("b", {Attribute.CONTENT: "rule"})
        state = MemoryState((a, b), (Relation("a", "DEPENDS_ON", "b"),),
                            (Organization("group", "group", ("a", "b")),))
        data = json.loads(json.dumps(state.to_dict()))
        self.assertIsNone(data["U"][0]["fields"]["Assessment"])
        self.assertNotIn("Assessment", data["U"][1]["fields"])
        self.assertEqual(data["R"][0]["kind"], "DEPENDS_ON")
        self.assertEqual(data["P"][0]["members"], ["a", "b"])
        before = MemoryState((Unit("flag", {Attribute.CONTENT: True}),))
        after = MemoryState((Unit("flag", {Attribute.CONTENT: 1}),))
        op = Operation(Kind.UPDATE, Scope.UNIT, ("flag",))
        self.assertNotEqual(before, after)
        self.assertEqual(observed_labels(op, before, after).attributes, (Attribute.CONTENT,))

    def test_controls_and_association_labels(self):
        for control in Control:
            with self.assertRaises(ValueError):
                Operation(control, Scope.UNIT, ("a",))
        self.assertEqual({k.value for k in Kind},
                         {"ADD", "DELETE", "UPDATE", "LINK", "UNLINK", "SPLIT", "MERGE"})
        units = (Unit("a"), Unit("b"))
        before = MemoryState(units, P=(Organization("g", "group"),))
        cases = [
            (Scope.RELATION, MemoryState(units, (Relation("a", "SUPPORTS", "b"),), before.P), Attribute.RELATION),
            (Scope.ORGANIZATION, MemoryState(units, P=(Organization("g", "group", ("a",)),)), Attribute.STRUCTURE),
        ]
        for scope, after, attr in cases:
            op = Operation(Kind.LINK, scope, ("a", "b" if scope == Scope.RELATION else "g"))
            labels = observed_labels(op, before, after)
            self.assertEqual(labels.to_dict(), {"Operation": Kind.LINK, "Attribute": (attr,),
                "Semantic Change": SemanticChange.UNDETERMINED, "Conflict": Conflict.UNDETERMINED})
            with self.assertRaises(ValueError):
                OperationResult(Status.APPLIED, op, before, after)
