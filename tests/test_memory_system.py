from tempfile import TemporaryDirectory
from unittest import TestCase
from memory_harness.context import ContextPipeline
from memory_harness.core import MemoryState, Unit
from memory_harness.experiment import _delivered_records
from memory_harness.records import (
    ContextPolicy,
    ContextSeed,
    Query,
    RetrievalHit,
    RetrievalSnapshot,
)
from memory_system import MemoChatSystem, MemAgent


class Replies:
    available = True

    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def complete(self, messages, **opts):
        self.messages.append(messages)
        return next(self.responses)


class MemoryIntegrationTests(TestCase):
    def test_memagent_folds_each_chunk_and_resets_on_new_query(self):
        with TemporaryDirectory() as root:
            model = Replies(["m1", "m2", "n1", "n2"])
            sys = MemAgent(root, model)
            sys.write(["first", "second"])
            self.assertEqual(sys.recall(Query("q", "read"))[0].fields["Content"], "m2")
            self.assertIn("m1", model.messages[1][0]["content"])
            self.assertEqual(sys.recall(Query("n", "next"))[0].fields["Content"], "n2")
            self.assertNotIn("m2", model.messages[2][0]["content"])
            self.assertIn("No previous memory", model.messages[2][0]["content"])

    def test_native_store_reload_and_noto_and_invalid_selection(self):
        with TemporaryDirectory() as root:
            sys = MemoChatSystem(
                root, Replies(['[{"topic":"gate","summary":"Open","start":1,"end":1}]'])
            )
            sys.write(["Open"])
            reader = MemoChatSystem(root, Replies(["2", "1", "not an option"]))
            query = Query("q", "Gate?")
            self.assertIn("[topic-summary]", reader.recall(query)[0].fields["Content"])
            self.assertTrue(
                all(
                    "[recent-dialog]" in u.fields["Content"]
                    for u in reader.recall(query)
                )
            )
            with self.assertRaises(ValueError):
                reader.recall(query)

    def test_context_uses_hit_rank_and_preserves_multiple_subjects(self):
        a, b = (Unit(k, {"Content": k}) for k in ("a", "b"))
        r = RetrievalSnapshot(
            Query("q", "q"),
            MemoryState((a, b)),
            (
                RetrievalHit("hit2", ("a",), 2, None, {}),
                RetrievalHit("hit1", ("b", "a"), 1, None, {}),
            ),
            2,
            "reader",
        )
        snap = ContextPipeline().capture(r, ContextSeed("", ""), ContextPolicy())
        self.assertEqual(
            snap.original_observation.prepared.payload["messages"][0]["content"],
            "b\na\na",
        )

    def test_legacy_capture_uses_structured_tail(self):
        payload = '{"records":{"x":"has { text"},"relations":{}}'
        self.assertEqual(
            _delivered_records([dict(role="user", content="a new prefix\n" + payload)]),
            payload,
        )
        self.assertIsNone(
            _delivered_records(
                [dict(role="user", content=payload + " only an example")]
            )
        )
