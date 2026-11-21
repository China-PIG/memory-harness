import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from memory_harness.benchmark_analysis import summarize_paired, write_paired_report


def records(bench, question, scores, *, seed=9, group="c1", category=1):
    return [
        dict(
            benchmark=bench,
            system="MemAgent",
            id=question,
            group=group,
            category=category,
            seed=seed,
            arm=arm,
            status="completed",
            score=score,
            usage={"model_calls": 1, "total_tokens": 8, "wall_clock_ms": 12},
        )
        for arm, score in zip(("A", "B"), scores, strict=True)
    ]


class BenchmarkAnalysisTests(TestCase):
    def test_sensitivity_recognizes_runner_terminal_error_but_not_a_missing_grade(self):
        from memory_harness.benchmark_analysis import _failure_sensitivity

        failed = dict(state="error", status="error", error_file="error-2.json", score=None)
        right = dict(state="completed", status="scored", score=1)
        sample = [{"A": failed, "B": right}]
        self.assertEqual(_failure_sensitivity(sample)["delta"], 1)
        failed["prediction_ref"] = "actual predicted answer"
        self.assertIsNone(_failure_sensitivity(sample)["delta"])

    def test_binary_transitions_and_incomplete_plan_coverage(self):
        bench = "LongMemEval-S cleaned"
        observed = []
        for i, scores in enumerate(((0, 1), (1, 0), (1, 1), (0, 0), (0, 1))):
            observed.extend(records(bench, str(i), scores))
        pending = records(bench, "pending", (1, None))
        error = records(bench, "error", (0, None))
        error[1].update(status="score_error", error="judge transport failure", usage={})
        observed.extend(pending + error)
        missing = records(bench, "absent", (None, None))
        with TemporaryDirectory() as root:
            report = write_paired_report(root, observed, planned=observed + missing)
            self.assertEqual(
                json.loads((Path(root) / "paired.json").read_text()), report
            )
            markdown = (Path(root) / "report.md").read_text()
            self.assertIn("净变化 20 个百分点", markdown)
            self.assertIn("记录币种", markdown)
        summary = report["systems"][0]
        micro = summary["paired_micro"]
        self.assertEqual((micro["n_planned"], micro["n_scored"]), (8, 5))
        self.assertEqual(micro["delta"], micro["net_from_transitions"])
        self.assertIsNone(micro["complete_plan_delta"])
        self.assertEqual(
            micro["transitions"],
            dict(wrong_to_right=2, right_to_wrong=1, both_right=1, both_wrong=1),
        )
        self.assertEqual(
            summary["coverage"]["pairs"],
            dict(completed=5, not_run=1, pending_score=1, error=1),
        )
        reported = summary["costs"]["B"]["total_tokens"]
        self.assertEqual(
            (
                reported["n_reported"],
                reported["n_attempted"],
                reported["known_subtotal"],
            ),
            (6, 7, 48),
        )
        self.assertIsNone(reported["total"])

    def test_locomo_micro_macro_repeats_and_partial_scores(self):
        observed = records("locomo", "1", (0, 0.25)) + records("locomo", "2", (0, 0.75))
        observed += records("locomo", "3", (1, 0), group="c2", category=3)
        observed += records("locomo", "1", (0, 0.5), seed=17)
        observed += records("locomo", "2", (0, 0.25), seed=17)
        observed += records(
            "locomo", "3", (None, None), group="c2", category=3, seed=17
        )
        section = summarize_paired(observed)["systems"][0]
        self.assertEqual(section["paired_micro"]["delta"], 0.15)
        self.assertAlmostEqual(
            section["question_micro"]["delta"], (0.375 + 0.5 - 1) / 3
        )
        self.assertAlmostEqual(section["macro_group"]["delta"], (0.4375 - 1) / 2)
        self.assertEqual(section["by_category"]["3"]["n_scored"], 1)
        self.assertEqual(section["by_seed"]["17"]["n_scored"], 2)
        self.assertEqual(section["seed_variation"]["n_common_questions"], 2)
        self.assertEqual(section["seed_variation"]["delta_population_sd"], 0.0625)
        self.assertAlmostEqual(section["questions"][0]["paired"]["delta"], 0.375)

    def test_invalid_scores_and_plan_membership(self):
        rows = records("longmemeval", "a", (0.8, 1))
        summary = summarize_paired(rows)["systems"][0]
        self.assertEqual(summary["coverage"]["pairs"]["error"], 1)
        with self.assertRaisesRegex(ValueError, "outside plan"):
            summarize_paired(rows, planned=[])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize_paired(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "one data split"):
            summarize_paired(
                [dict(rows[0], split="validation"), dict(rows[1], split="test")]
            )

    def test_native_role_costs_and_separate_test_and_external_splits(self):
        cells = records("longmemeval", "x", (1, None))
        for c in cells:
            c.pop("usage")
            c.update(
                split="test",
                memory_usage={"model_calls": 7},
                task_usage={"model_calls": 1},
            )
        cells[1].update(status="execution_error", error="unable to generate answer")
        external = [
            dict(c, split="external") for c in records("locomo", "y", (0.3, None))
        ]
        report = summarize_paired(cells + external)
        self.assertEqual(
            report["splits"], {"longmemeval": "test", "locomo": "external"}
        )
        binary = next(s for s in report["systems"] if s["score_type"] == "binary")
        self.assertEqual(binary["all_task_failure_sensitivity"]["delta"], -1)
        self.assertEqual(binary["costs"]["A"]["model_calls"]["total"], 8)
        partial = next(s for s in report["systems"] if s["score_type"] == "partial")
        self.assertIsNone(partial["all_task_failure_sensitivity"]["delta"])
