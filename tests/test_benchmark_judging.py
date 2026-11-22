from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from time import sleep
import unittest
from unittest.mock import patch

from memory_harness import benchmark_judging as judges


class BlindJudgingTest(unittest.TestCase):
    def test_maas_rubric_has_a_distinct_cache_and_requires_a_binary_reply(self):
        gold = dict(id="one", raw=dict(question_id="one", question_type="knowledge-update",
                                       question="What changed?", answer="Friday"))
        cfg = dict(model="deepseek-fixture", endpoint="https://api.modelarts-maas.com/v2/chat/completions",
                   protocol="openai", temperature=0, max_tokens=768, seed=0)
        request = judges._request(gold, "longmemeval", "Friday", cfg)
        self.assertEqual(request["track"], "maas_rubric")
        self.assertNotEqual(judges._fingerprint(request),
                            judges._fingerprint(judges._request(gold, "longmemeval", "Friday", None)))
        with patch("memory_harness.benchmark_native.read_key", return_value="fixture"), patch(
            "memory_harness.agents.post_json",
            return_value=dict(model=cfg["model"], choices=[dict(message={"content": "yes"})]),
        ) as call:
            judge = judges.scorer._MaaSJudge(request["judge"])
            self.assertEqual(judge.request({"messages": []})["judge_response"], "yes")
            self.assertEqual(call.call_args.kwargs["credential"], "fixture")
            call.return_value["choices"][0]["message"]["content"] = "not yes"
            with self.assertRaisesRegex(ValueError, "exactly yes or no"):
                judge.request({"messages": []})

    def test_cached_only_scoring_does_not_launch_or_create_a_judge(self):
        gold = dict(id="one", raw=dict(question_id="one", question_type="knowledge-update",
                                       question="What changed?", answer="Friday"))
        with TemporaryDirectory() as tmp, patch.object(judges.subprocess, "run", side_effect=AssertionError):
            pending = judges.judge_answer(tmp, gold, "longmemeval", "Wednesday", cached_only=True)
            self.assertEqual((pending["score"], pending["trace"], list(Path(tmp).iterdir())), (None, None, []))
            request = judges._request(gold, "longmemeval", "Wednesday", None)
            folder = Path(tmp) / "longmemeval" / judges._fingerprint(request)
            folder.mkdir(parents=True)
            (folder / "input.json").write_text(json.dumps(request))
            (folder / "complete.json").write_text(json.dumps(dict(score=0, status="complete", track="official_openai")))
            existing = judges.judge_answer(tmp, gold, "longmemeval", "Wednesday", cached_only=True)
            self.assertEqual((existing["score"], existing["cached"], existing["usage"]["model_calls"]), (0, True, 0))

    def test_digest_lookup_failure_is_not_a_generation(self):
        current = {"judge_track": "qwen_ollama", "status": "error", "generation_dispatched": False}
        historical = {"judge_track": "qwen_ollama", "status": "error", "error_type": "CalledProcessError"}
        actual = {"judge_track": "qwen_ollama", "status": "ok",
                  "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}}
        cost = judges._usage([current, historical, actual], 2)
        self.assertEqual((cost["preflight_failures"], cost["model_calls"], cost["total_tokens"]), (2, 1, 5))
    def test_concurrent_identical_inputs_share_one_blind_score(self):
        raw = dict(category=4, question="Who?", answer="Alex", evidence=["PRIVATE"])
        gold = dict(id="group:0", raw=raw, choice_map=None)
        with TemporaryDirectory() as tmp, patch.object(judges.scorer, "score_locomo") as score:
            def stub(*args, **kwargs):
                sleep(0.05)
                return 0.625
            score.side_effect = stub
            with ThreadPoolExecutor(max_workers=2) as workers:
                a, b = list(workers.map(
                    lambda arm: judges.judge_answer(tmp, dict(gold, arm=arm), "locomo", "Alex B"),
                    ("secret-arm-one", "secret-arm-two"),
                ))
            self.assertEqual(score.call_count, 1)
            self.assertEqual(a["trace"], b["trace"])
            self.assertEqual({a["cached"], b["cached"]}, {True, False})
            self.assertEqual((a["score"], b["score"]), (0.625, 0.625))
            self.assertEqual((a["status"], a["track"]), ("complete", "official_locomo"))
            entry = Path(a["trace"]) / "input.json"
            self.assertNotIn("secret-arm", entry.read_text())
            self.assertNotIn("PRIVATE", entry.read_text())
            c = judges.judge_answer(tmp, gold, "locomo", "Alex")
            self.assertNotEqual(a["trace"], c["trace"])
            self.assertEqual(score.call_count, 2)

    def test_pending_longmem_judge_resumes_without_full_history_and_records_only_new_usage(self):
        raw = dict(question_id="i1", question_type="single-session-user", question="Who?",
                   answer="Alex", haystack_sessions=[["very large private history"]])
        gold = dict(id="i1", raw=raw, choice_map=None)
        with TemporaryDirectory() as tmp, patch.object(judges.subprocess, "run") as worker:
            def run(args, **kwargs):
                work = Path(args[args.index("--out-dir") + 1])
                work.mkdir(exist_ok=True)
                journal = work / "judge-journal.jsonl"
                if not journal.exists():
                    journal.write_text('{"status":"error"}\n')
                    return CompletedProcess(args, 2, '{"status":"pending","reason":"unavailable"}', "")
                with journal.open("a") as log:
                    log.write('{"status":"ok","usage":{"prompt_tokens":13,"completion_tokens":1,"total_tokens":14}}\n')
                (work / "official-results.jsonl").write_text(json.dumps(
                    dict(question_id="i1", hypothesis="Alex", autoeval_label={"label": True})))
                return CompletedProcess(args, 0, json.dumps(dict(status="complete", output_dir=str(work))), "")
            worker.side_effect = run
            pending = judges.judge_answer(tmp, gold, "longmemeval", "Alex")
            self.assertIsNone(pending["score"])
            self.assertEqual(pending["status"], "pending")
            self.assertIsNone(pending["usage"]["total_tokens"])
            result = judges.judge_answer(tmp, gold, "longmemeval", "Alex")
            cached = judges.judge_answer(tmp, gold, "longmemeval", "Alex")
            self.assertEqual(result["score"], 1.0)
            self.assertEqual(result["track"], "official_openai")
            self.assertEqual(result["usage"]["total_tokens"], 14)
            self.assertEqual(cached["usage"]["total_tokens"], 0)
            self.assertEqual(cached["trace"], pending["trace"])
            self.assertEqual(cached["status"], "complete")
            self.assertEqual(worker.call_count, 2)
            for p in Path(tmp).rglob("*.json"):
                self.assertNotIn("very large private history", p.read_text())

    def test_choice_map_and_judge_configuration_separate_inputs(self):
        raw = dict(category=5, question="Who?", adversarial_answer="Alex")
        gold = dict(id="c:0", raw=raw, choice_map={"a": "Alex", "b": "Not mentioned"})
        a = judges._request(gold, "locomo", "(a)", None)
        b = judges._request(dict(gold, choice_map={"b": "Alex", "a": "Not mentioned"}), "locomo", "(a)", None)
        self.assertNotEqual(judges._fingerprint(a), judges._fingerprint(b))
        raw = dict(question_id="q", question_type="knowledge-update", question="Who?", answer="Alex")
        gold = dict(id="q", raw=raw)
        cfg = dict(model="qwen", protocol="ollama", endpoint="http://localhost:11434/api/chat")
        primary = judges._request(gold, "longmemeval", "Alex", None)
        qwen = judges._request(gold, "longmemeval", "Alex", cfg)
        updated = judges._request(gold, "longmemeval", "Alex", dict(cfg, model_digest="changed"))
        self.assertEqual(len({judges._fingerprint(r) for r in (primary, qwen, updated)}), 3)
