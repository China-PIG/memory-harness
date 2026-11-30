from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from memory_harness.longitudinal import (ExperienceWriter, LongitudinalHarness, OfflineOperationPolicy,
                                         ReasoningBankRuntime, summarize)
from memory_harness.maintenance_demo import DemoModel, DeliveryTask, demo_study
from memory_harness.maintenance_memory import (MemoryArchive, apply_decision, append_experience,
                                               from_bank, transplant)
from memory_harness.records import ContextPolicy, plain, ref
from memory_harness.trajectory_quality import (DIMENSIONS, TrajectoryQualityScorer,
                                               public_trajectory, repairable, validate_diagnosis)


def components(root, **options):
    runtime = ReasoningBankRuntime(None, DemoModel(), DeliveryTask, recall="query-overlap-v1")
    return LongitudinalHarness(runtime, TrajectoryQualityScorer(DemoModel("diagnosis")),
        OfflineOperationPolicy(DemoModel("decision")), ExperienceWriter(DemoModel("writer")), root, **options)


class QualityTests(TestCase):
    def diagnosis(self):
        return dict(objective_quality=dict(score=4, justification="Clear goal", evidence=[]),
            process={name: dict(score=2, justification="Missed check", evidence=[0]) for name in DIMENSIONS},
            memory_related=True, memory_diagnosis="Rule omitted the required check")

    def test_objective_quality_is_not_success_and_na_is_excluded(self):
        raw = self.diagnosis()
        raw["process"]["backtrack_and_explore"]["score"] = None
        result = validate_diagnosis(raw, 1)
        self.assertEqual(result["quality"], 0.5)
        self.assertTrue(repairable(result))
        raw["objective_quality"]["score"] = 1
        self.assertFalse(repairable(validate_diagnosis(raw, 1)))
        raw["objective_quality"]["score"] = 4
        raw["memory_related"] = False
        self.assertFalse(repairable(validate_diagnosis(raw, 1)))

    def test_unobserved_process_is_unknown(self):
        raw = self.diagnosis()
        for value in raw["process"].values():
            value["score"] = None
        self.assertIsNone(validate_diagnosis(raw, 1)["quality"])
        self.assertFalse(repairable(validate_diagnosis(raw, 1)))

    def test_bad_evidence_or_score_is_rejected(self):
        for bad in (True, 0, 5, float("nan"), "2"):
            raw = self.diagnosis()
            raw["process"]["self_verification"]["score"] = bad
            with self.assertRaises(ValueError):
                validate_diagnosis(raw, 1)
        raw = self.diagnosis()
        raw["process"]["self_verification"]["evidence"] = [1]
        with self.assertRaises(ValueError):
            validate_diagnosis(raw, 1)

    def test_judge_errors_are_unknown_and_no_ground_truth_is_sent(self):
        model = DemoModel("diagnosis")
        model.complete = lambda messages: "not json"
        result = TrajectoryQualityScorer(model).score("task", dict(status="completed", events=[]))
        self.assertEqual(result["status"], "judge_error")
        self.assertIsNone(result["quality"])
        self.assertFalse(repairable(result))
        public = public_trajectory("question", dict(events=[dict(type="tool_result", result="observed")],
            criteria=dict(ground_truth="secret"), business_state=dict(secret="secret")))
        self.assertNotIn("secret", json.dumps(public))
        self.assertIn("observed", json.dumps(public))


class MemoryTests(TestCase):
    def setUp(self):
        self.initial, self.learning, self.future = demo_study()
        self.runtime = ReasoningBankRuntime(None, DemoModel(), DeliveryTask, recall="query-overlap-v1")
        self.capture = self.runtime.run(self.initial, self.learning[0], 42)
        self.decision = json.loads(OfflineOperationPolicy(DemoModel("decision")).decide(
            self.capture["snapshot"], {}, {}))

    def test_patch_persists_without_overwriting_newer_unrelated_experience(self):
        candidate = apply_decision(self.initial, self.capture["snapshot"], self.decision)
        current = append_experience(self.initial, "other", "other question", ["Other lesson"], "trace-ref")
        committed = transplant(self.initial, candidate, current)
        self.assertEqual(len(committed.state.U), 2)
        self.assertIn("lookup_delivery first", committed.state.U[0].fields["Content"])
        self.assertEqual(committed.state.U[1], current.state.U[1])
        self.assertNotEqual(self.initial.state.U[0], committed.state.U[0])
        with TemporaryDirectory() as tmp:
            archive = MemoryArchive(tmp)
            key = archive.save(committed)
            self.assertEqual(archive.read(key), committed)
            self.assertEqual(archive.save(committed), key)
            path = Path(tmp) / (key + ".json")
            path.write_text("{}")
            with self.assertRaises(ValueError):
                archive.read(key)

    def test_conflicting_edit_is_rejected(self):
        candidate = apply_decision(self.initial, self.capture["snapshot"], self.decision)
        with self.assertRaisesRegex(ValueError, "changed since"):
            transplant(self.initial, candidate, candidate)

    def test_truncated_record_cannot_be_destructively_replaced(self):
        limited = replace(self.initial, policy=ContextPolicy(memory_chars=10))
        snapshot = self.runtime.run(limited, self.learning[0], 42)["snapshot"]
        with self.assertRaisesRegex(ValueError, "truncated"):
            apply_decision(limited, snapshot, self.decision)

    def test_context_budget_change_is_persistent(self):
        decision = dict(decision="operate", rationale="expand", must_preserve=[],
                        proposal=dict(kind="context_policy_change", memory_chars=20000))
        changed = apply_decision(self.initial, self.capture["snapshot"], decision)
        self.assertEqual(changed.policy.memory_chars, 20000)

    def test_add_position_survives_commit_to_an_expanded_bank(self):
        current = append_experience(self.initial, "other", "other question", ["Other lesson"], "trace-ref")
        decision = dict(decision="operate", rationale="Add source", must_preserve=[],
            proposal=dict(kind="memory_operations", operations=[dict(kind="ADD", scope="U", targets=["new-rule"],
                values=dict(position=0, fields=dict(Content="Call lookup_delivery first", Provenance="observation")))]))
        candidate = apply_decision(self.initial, self.capture["snapshot"], decision)
        result = transplant(self.initial, candidate, current)
        self.assertEqual([u.id for u in result.state.U], ["new-rule", "route-rule", "episode:other"])


class LifecycleTests(TestCase):
    def test_end_to_end_replay_writeback_future_isolation_and_resume(self):
        initial, learning, future = demo_study()
        original = deepcopy(initial)
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            report = harness.run(learning, future, initial)
            self.assertEqual(initial, original)
            self.assertEqual(report["summary"]["arms"]["harness"]["accuracy"], 1)
            self.assertEqual(report["summary"]["arms"]["native"]["accuracy"], 0)
            self.assertEqual(report["summary"]["arms"]["replay"]["accuracy"], 0)
            for cycle in report["cycles"]:
                repair, = cycle["repairs"]
                self.assertEqual(repair["status"], "accepted")
                self.assertTrue(all(p["baseline_reproduced"] and p["initial_state_equal"] for p in repair["pairs"]))
                committed = harness.archive.read(cycle["frozen"]["harness"])
                self.assertIn("maintenance", committed.state.U[0].native)
                # The held-out task's gate was never learned or proposed during maintenance.
                self.assertNotIn("East Gate", json.dumps(plain(committed)))
                replay_runs = list((Path(tmp) / f"seed-{cycle['seed']}/replay-control").rglob("run.json"))
                self.assertEqual(len(replay_runs), len(repair["pairs"]) * 2)
            count = len(harness.runtime.task_model.calls)
            self.assertEqual(harness.run(learning, future, initial), report)
            self.assertEqual(len(harness.runtime.task_model.calls), count)
            future[0]["question"] = "changed input"
            with self.assertRaisesRegex(ValueError, "binding differs"):
                harness.run(learning, future, initial)

    def test_successful_original_does_not_get_committed_on_quality_alone(self):
        initial, learning, future = demo_study()
        learning[0]["gate"] = "North Gate"
        with TemporaryDirectory() as tmp:
            report = components(tmp).run(learning, future, initial, seeds=(42,))
            self.assertEqual(report["cycles"][0]["repairs"][0]["status"], "rejected")
            self.assertEqual(report["cycles"][0]["frozen"]["native"], report["cycles"][0]["frozen"]["harness"])

    def test_judge_failure_skips_repair_and_is_preserved(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            harness.scorer.model.complete = lambda messages: "invalid"
            report = harness.run(learning, future, initial, seeds=(42,))
            repair = report["cycles"][0]["repairs"][0]
            self.assertEqual(repair["status"], "skipped")
            self.assertEqual(repair["diagnosis"]["status"], "judge_error")
            self.assertEqual(len(harness.policy.model.calls), 0)

    def test_future_group_overlap_rejected_before_execution(self):
        initial, learning, future = demo_study()
        future[0]["group"] = learning[0]["group"]
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            with self.assertRaisesRegex(ValueError, "groups overlap"):
                harness.run(learning, future, initial)
            self.assertEqual(harness.runtime.task_model.calls, [])

    def test_noop_is_not_written(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            harness.policy.decide = lambda *args: dict(decision="NOOP", rationale="No grounded repair", must_preserve=[])
            report = harness.run(learning, future, initial, seeds=(42,))
            self.assertEqual(report["cycles"][0]["repairs"][0]["status"], "noop")

    def test_cross_seed_regression_prevents_writeback(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            original = harness.runtime.run
            def run(version, task, seed):
                result = original(version, task, seed)
                modified = "Call lookup_delivery first" in version.state.U[0].fields["Content"]
                if not modified and seed == 43:
                    result["score"] = 1
                if modified and seed == 43:
                    result["score"] = 0
                return result
            harness.runtime.run = run
            report = harness.run(learning, future, initial, seeds=(42,))
            receipt = report["cycles"][0]["repairs"][0]
            self.assertEqual(receipt["status"], "rejected")
            self.assertEqual([p["modified"] - p["original"] for p in receipt["pairs"]], [1, -1])

    def test_retrieval_mismatch_rejects_an_apparent_gain(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            original = harness.runtime.run
            counts = {}
            def run(version, task, seed):
                result = original(version, task, seed)
                counts[task["id"]] = counts.get(task["id"], 0) + 1
                if task["id"] == learning[0]["id"] and counts[task["id"]] > 1:
                    snapshot = result["snapshot"]
                    prepared = snapshot.original_observation.prepared
                    payload = deepcopy(prepared.payload)
                    payload["messages"][0]["content"] += "changed environment instruction"
                    result["snapshot"] = replace(snapshot, original_observation=replace(
                        snapshot.original_observation, prepared=replace(prepared, payload=payload)))
                return result
            harness.runtime.run = run
            report = harness.run(learning, future, initial, seeds=(42,))
            receipt = report["cycles"][0]["repairs"][0]
            self.assertEqual(receipt["status"], "rejected")
            self.assertFalse(receipt["pairs"][0]["baseline_reproduced"])

    def test_writer_failure_receipt_is_terminal_and_retains_call(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            model = harness.writer.model
            def fail(messages):
                model.record(messages, "invalid response")
                return "invalid response"
            model.complete = fail
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    harness.run(learning, future, initial, seeds=(42,))
            self.assertEqual(len(model.calls), 1)
            receipt = json.loads((Path(tmp) / "seed-42/learning/0000/experience.json").read_text())
            self.assertEqual(receipt["status"], "writer_error")
            self.assertEqual(len(receipt["calls"]), 1)

    def test_runtime_closes_every_environment(self):
        initial, learning, _ = demo_study()
        closed = []
        class ClosingTask(DeliveryTask):
            def restore(self):
                session = super().restore()
                session.close = lambda: closed.append(True)
                return session
        runtime = ReasoningBankRuntime(None, DemoModel(), ClosingTask, recall="query-overlap-v1")
        runtime.run(initial, learning[0], 42)
        self.assertEqual(closed, [True])

    def test_future_infrastructure_errors_preserve_denominator(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            original = harness.runtime.run
            def run(version, task, seed):
                if task["id"] == future[0]["id"]:
                    raise RuntimeError("environment unavailable")
                return original(version, task, seed)
            harness.runtime.run = run
            report = harness.run(learning, future, initial, seeds=(42,))
            self.assertEqual(report["status"], "completed_with_errors")
            self.assertEqual(len(report["future"]), 3)
            for arm in report["summary"]["arms"].values():
                self.assertEqual((arm["planned"], arm["errors"]), (1, 1))
                self.assertIsNone(arm["accuracy"])
                self.assertEqual(arm["zero_for_failure"], 0)

    def test_failures_are_missing_not_inflated_into_accuracy(self):
        rows = [dict(id="q", seed=42, arm=arm, score=score) for arm, score in
                (("native", None), ("replay", 0), ("harness", 1))]
        result = summarize(rows)
        self.assertIsNone(result["arms"]["native"]["accuracy"])
        self.assertEqual(result["arms"]["native"]["zero_for_failure"], 0)
        self.assertEqual(result["harness_vs"]["native"]["paired"], 0)
        self.assertEqual(result["harness_vs"]["replay"]["delta"], 1)
