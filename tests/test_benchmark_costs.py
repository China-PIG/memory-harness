import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_harness.benchmark_costs import judge_costs, native_usage


def save(path, record):
    with gzip.open(path, "wt") as output:
        json.dump(record, output)


def event(cid, tokens=None):
    row = dict(id=cid, model_calls=1, model_retries=0)
    if tokens is not None:
        row.update(input_tokens=tokens, output_tokens=1, total_tokens=tokens + 1)
    return row


class CostTests(unittest.TestCase):
    def test_failed_attempts_cache_hits_and_unknown_billable_counts(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            save(p / "memory-attempt-1.json.gz", dict(calls=[event("a", 5), event("b")],
                                                      usage=dict(wall_clock_ms=800), error="HTTP"))
            save(p / "memory-success-2.json.gz", dict(
                calls=[event("c", 7)], process=dict(usage=dict(wall_clock_ms=200),
                history_cache=dict(hit=True, saved_model_calls=43))))
            save(p / "task-attempt-1.json.gz", dict(calls=[event("d", 3)], status="completed",
                                                    usage=dict(tool_calls=0, wall_clock_ms=100)))
            (p / "capture.json").write_text(json.dumps(dict(trace="memory-success-2.json.gz")))
            result = dict(task_trace="task-attempt-1.json.gz")
            first = native_usage(p, result)
            self.assertEqual(first, native_usage(p, result))  # replay causes no added charge
            self.assertEqual(first["usage"]["model_calls"], 4)
            self.assertEqual(first["usage"]["wall_clock_ms"], 1100)
            self.assertIsNone(first["usage"]["total_tokens"])
            self.assertEqual(first["known_subtotal"]["total_tokens"], 18)
            self.assertEqual(first["known_subtotal"]["input_tokens"], 15)
            self.assertIsNone(first["usage"]["cost_usd"])
            self.assertEqual(first["failed_attempt_costs"]["usage"]["model_calls"], 2)
            self.assertEqual(first["history_cache"]["saved_model_calls"], 43)
            self.assertEqual(first["stage_replays"]["memory"], 1)

    def test_unknown_missing_trace_and_attempt_sequence_gap(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            save(p / "memory-success-2.json.gz", dict(calls=[], process=dict(usage=dict(wall_clock_ms=6))))
            observed = native_usage(p, dict(task_trace="task-attempt-1.json.gz"))
            self.assertIsNone(observed["usage"]["model_calls"])
            self.assertIsNone(observed["memory_usage"]["wall_clock_ms"])
            self.assertEqual(observed["known_subtotal"]["wall_clock_ms"], 6)
            self.assertTrue(observed["issues"])

    def test_cross_system_judge_receipt_is_paid_once_even_after_cache_replay(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            attempts = p / "attempts"
            attempts.mkdir()
            usage = dict(model_calls=1, model_retries=0, tool_calls=0, input_tokens=3,
                         output_tokens=1, total_tokens=4, wall_clock_ms=150, cost_usd=None, cost_cny=None)
            for i in (1, 2):
                (attempts / f"{i:06d}.json").write_text(json.dumps(dict(usage=usage)))
            common = dict(id="q", seed=42, judge_trace=str(p), judge_usage={"model_calls": 0},
                          status="scored", score=1)
            a = dict(common, arm="A", system="reasoningbank")
            b = dict(common, arm="B", system="memochat")
            report = judge_costs([a, b, a])
            self.assertEqual(report["unique_traces"], 1)
            self.assertEqual(report["shared_traces"], 1)
            self.assertEqual(len(report["entries"][0]["consumers"]), 2)
            self.assertEqual(report["usage"]["model_calls"], 2)
            self.assertEqual(report["usage"]["total_tokens"], 8)
            self.assertIsNone(report["usage"]["cost_cny"])
            incomplete = judge_costs([a, dict(b, judge_trace=None)])
            self.assertIsNone(incomplete["usage"]["total_tokens"])
            self.assertEqual(incomplete["known_subtotal"]["total_tokens"], 8)
            # A historical model-tag timeout consumed wall time but no generation.
            journal = [
                dict(judge_track="qwen_ollama", status="error", error_type="CalledProcessError"),
                dict(judge_track="qwen_ollama", status="ok", usage=dict(total_tokens=4)),
            ]
            (p / "judge-journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
            corrected = judge_costs([a, b])
            self.assertEqual(corrected["usage"]["model_calls"], 1)
            self.assertEqual(corrected["usage"]["total_tokens"], 4)
            self.assertEqual(corrected["usage"]["wall_clock_ms"], 300)
