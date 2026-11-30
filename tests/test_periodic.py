from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from memory_harness.periodic import run_periodic
from memory_harness.maintenance_demo import demo_study
from tests.test_offline_maintenance import components


def task_stream():
    initial, learning, _ = demo_study()
    tasks = [dict(learning[0], id=f"task-{i}", gate="Cedar Gate") for i in range(1, 6)]
    return initial, tasks


class PeriodicTests(TestCase):
    def test_diagnosis_failures_are_visible_in_funnel_and_overall_status(self):
        initial, tasks = task_stream()
        with TemporaryDirectory() as tmp:
            harness = components(tmp, replay_seeds=(42,))
            harness.scorer.model.complete = lambda messages: "invalid JSON"
            report = run_periodic(harness, tasks[:2], initial, every=2, seeds=(42,))
            self.assertEqual(report["status"], "completed_with_errors")
            stats = report["maintenance_summary"]
            self.assertEqual(stats["diagnoses"], dict(judge_error=2))
            self.assertEqual(stats["candidate_attempts"], 0)
            self.assertEqual(stats["replayed_candidates"], 0)
            self.assertEqual(stats["skip_reasons"], dict(diagnosis_error=2))

    def test_two_maintenance_boundaries_continuous_learning_and_tail(self):
        initial, tasks = task_stream()
        with TemporaryDirectory() as tmp:
            harness = components(tmp, replay_seeds=(42,))
            windows = []
            original = harness.maintain
            def maintain(episodes, current, directory):
                windows.append([e["task"]["id"] for e in episodes])
                return original(episodes, current, directory)
            harness.maintain = maintain
            report = run_periodic(harness, tasks, initial, every=2, seeds=(42,))
            self.assertEqual(windows, [["task-1", "task-2"], ["task-3", "task-4"]])
            self.assertEqual([c["end"] for c in report["cycles"] if c["maintenance"]], [2, 4])
            self.assertFalse(report["cycles"][-1]["maintenance"])
            self.assertEqual(len(report["rows"]), 15)
            self.assertEqual(report["summary"]["arms"]["native"]["planned"], 5)
            self.assertEqual(report["after_first_maintenance"]["arms"]["harness"]["planned"], 3)
            rows = {(r["ordinal"], r["arm"]): r for r in report["rows"]}
            for ordinal in (1, 2):
                self.assertEqual(rows[ordinal, "native"]["artifact"], rows[ordinal, "harness"]["artifact"])
                self.assertEqual(rows[ordinal, "harness"]["score"], 0)
            self.assertEqual(rows[3, "harness"]["score"], 1)
            self.assertEqual(rows[3, "native"]["score"], 0)
            self.assertEqual(rows[3, "harness"]["memory_before_ref"], report["cycles"][0]["after"]["harness"])
            self.assertEqual(rows[5, "harness"]["memory_before_ref"], report["cycles"][1]["after"]["harness"])
            for arm in ("native", "replay", "harness"):
                final = harness.archive.read(report["final_heads"]["42"][arm])
                for i in range(1, 6):
                    self.assertIn(f"episode:task-{i}", {u.id for u in final.state.U})
            self.assertNotEqual(rows[3, "native"]["memory_after_ref"], rows[3, "native"]["memory_before_ref"])

    def test_resume_reuses_every_batch_and_does_not_repeat_calls(self):
        initial, tasks = task_stream()
        with TemporaryDirectory() as tmp:
            harness = components(tmp, replay_seeds=(42,))
            report = run_periodic(harness, tasks, initial, every=2, seeds=(42,))
            count = len(harness.runtime.task_model.calls), len(harness.writer.model.calls)
            again = run_periodic(harness, tasks, initial, every=2, seeds=(42,))
            self.assertEqual(again, report)
            self.assertEqual(count, (len(harness.runtime.task_model.calls), len(harness.writer.model.calls)))
            with self.assertRaisesRegex(ValueError, "binding differs"):
                run_periodic(harness, tasks, initial, every=3, seeds=(42,))

    def test_last_full_batch_is_maintained_but_not_counted_as_future_gain(self):
        initial, tasks = task_stream()
        with TemporaryDirectory() as tmp:
            report = run_periodic(components(tmp, replay_seeds=(42,)), tasks[:4], initial, every=2, seeds=(42,))
            self.assertEqual([c["end"] for c in report["cycles"] if c["maintenance"]], [2, 4])
            self.assertFalse(report["cycles"][-1]["affects_later_scored_tasks"])
            self.assertEqual(report["after_first_maintenance"]["arms"]["native"]["planned"], 2)

    def test_invalid_interval_is_rejected_before_execution(self):
        initial, tasks = task_stream()
        with TemporaryDirectory() as tmp:
            harness = components(tmp)
            with self.assertRaises(ValueError):
                run_periodic(harness, tasks, initial, every=0)
            self.assertEqual(harness.runtime.task_model.calls, [])

    def test_interrupted_stream_resumes_after_completed_maintenance(self):
        initial, tasks = task_stream()
        with TemporaryDirectory() as tmp:
            harness = components(tmp, replay_seeds=(42,))
            original = harness.runtime.run
            seen = []
            interrupted = [False]
            def run(version, task, seed):
                if task["id"] == "task-3" and not interrupted[0]:
                    interrupted[0] = True
                    raise KeyboardInterrupt("simulated process interruption")
                seen.append(task["id"])
                return original(version, task, seed)
            harness.runtime.run = run
            with self.assertRaises(KeyboardInterrupt):
                run_periodic(harness, tasks, initial, every=2, seeds=(42,))
            self.assertTrue((Path(tmp) / "seed-42/batches/0001/checkpoint.json").exists())
            count = seen.count("task-1")
            report = run_periodic(harness, tasks, initial, every=2, seeds=(42,))
            self.assertEqual(report["task_count"], 5)
            self.assertEqual(seen.count("task-1"), count)
            self.assertEqual(len(report["cycles"]), 3)
