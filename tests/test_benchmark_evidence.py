from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness import benchmark_evidence as evidence, benchmark_multi_passages as multi
from memory_harness.benchmark_data import _longmem_history
from memory_harness.context import ContextPipeline
from memory_harness.core import Attribute, Unit
from memory_harness.records import ContextPolicy, ContextSeed, Query
from memory_harness.stages import CandidateBatch, native_rank, retrieve_snapshot


class EvidenceTests(TestCase):
    def batch(self, history, question):
        return CandidateBatch(
            Query("example", question),
            tuple(Unit(f"history-{i}", {Attribute.CONTENT: text}) for i, text in enumerate(history, 1)),
            "store",
        )

    def test_original_cut_and_replayed_delivery_are_measured_against_the_same_sources(self):
        raw = {
            "haystack_dates": ["Monday", "Tuesday"],
            "haystack_session_ids": ["one", "two"],
            "answer_session_ids": ["one", "two"],
            "haystack_sessions": [
                [
                    dict(role="user", content="I paid $80 at Trader Joe’s.", has_answer=True),
                    dict(role="assistant", content="Unrelated explanation. " * 120),
                ],
                [dict(role="user", content="I paid $150 at Thrive Market.", has_answer=True)],
            ],
        }
        history = _longmem_history(raw)
        sessions, turns = evidence.annotations(raw, history)
        batch = self.batch(history, "Where did I spend the most money? I paid $150 at Thrive Market.")
        retrieval = retrieve_snapshot(batch, native_rank(batch, 2), 2)
        snapshot = ContextPipeline().capture(retrieval, ContextSeed("History\n", batch.query.text), ContextPolicy(memory_chars=320))
        originals = {u.id: text for u, text in zip(batch.units, history, strict=True)}
        original, prefix, changed = evidence.compare(snapshot, batch, True, originals, sessions, turns, False, True)
        self.assertEqual([s["rank"] for s in original["evidence"]], [1, 2])
        self.assertEqual([s["stage"] for s in original["evidence"]], ["partial", "not_delivered"])
        self.assertTrue(all(s["turns"][0]["visibility"] == "complete" for s in changed["evidence"]))
        self.assertLessEqual(changed["memory_chars"], 320)
        self.assertEqual(changed["gained_turns"], [("history-2", 1)])
        self.assertIsNone(changed["score"])
        self.assertEqual(prefix["status"], "replay")

    def test_audit_uses_exact_source_and_clips_rendered_offsets(self):
        text = "Same evidence repeated in both sources."
        units = (
            Unit("history-1", {Attribute.CONTENT: text}),
            Unit("history-2", {Attribute.CONTENT: text}),
        )
        batch = CandidateBatch(Query("q", text), units, "store")
        originals = {u.id: text for u in units}
        retrieval = retrieve_snapshot(batch, units, 2)
        prepared = ContextPipeline().prepare_retrieval(retrieval, ContextSeed("", text), ContextPolicy(memory_chars=10))
        ranges, _ = evidence._visible_ranges(retrieval, prepared, originals)
        self.assertEqual(evidence._coverage(ranges["history-1"], 0, len(text)), "partial")
        self.assertEqual(evidence._coverage(ranges["history-2"], 0, len(text)), "absent")
        self.assertEqual(evidence._coverage([(0, 5), (5, 12)], 0, 12), "complete")
        self.assertEqual(evidence._coverage([(0, 5), (6, 12)], 0, 12), "partial")

    def test_multiple_passages_are_stable_and_preserve_distinct_source_offsets(self):
        history = [
            "Session 1 | Monday\nuser: The company has 100 leadership positions.\nassistant: "
            + ("Unrelated text. " * 50)
            + "\nuser: Women occupy 20 company leadership positions.",
            "Session 2 | Tuesday\nuser: We filled four leadership positions.",
        ]
        batch = self.batch(history, "What percentage of company leadership positions do women hold?")
        selected = multi.select_passages(batch, 2, 340)
        self.assertEqual(multi.select_passages(batch, 2, 340), selected)
        self.assertEqual([u.id for u in selected.units], [u.id for u in batch.units])
        rendered = selected.units[0].fields[Attribute.CONTENT]
        self.assertIn("100 leadership positions", rendered)
        self.assertIn("20 company leadership positions", rendered)
        self.assertGreater(len(selected.units[0].native["source_spans"]), 1)
        for unit, original in zip(selected.units, history, strict=True):
            rendered = unit.fields[Attribute.CONTENT]
            for span in unit.native["source_spans"]:
                self.assertEqual(rendered[span["start"]:span["end"]],
                                 original[span["source_start"]:span["source_end"]])

    def test_missing_local_gold_keeps_planned_slots_and_abstention(self):
        plan = {"development_ids": ["q_abs"], "config": {"seeds": [42, 43]}}
        manifest = {"members": {"longmemeval": {"q_abs": {"category": "multi-session"}}}}
        with TemporaryDirectory() as directory, mock.patch.object(evidence, "registration", return_value=(plan, manifest)):
            root = Path(directory)
            result = evidence.audit(root, root, True)
        self.assertEqual(len(result["rows"]), 6)
        self.assertTrue(all(r["abstention"] and r["reason"] == "missing_gold" and r["score"] is None
                            for r in result["rows"]))
