"""Offline integration parity using synthetic predictions and the pinned upstream scripts."""

from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless

from memory_harness import benchmark_scoring as scoring


HAVE_SOURCES = all((scoring.UPSTREAM / path).is_file() for path in scoring.HASHES)
HAVE_DEPS = all(
    importlib.util.find_spec(name) for name in ("openai", "backoff", "bert_score", "nltk", "numpy")
)
FIXTURE_REASON = (
    "run benchmark_scoring prepare and install requirements-benchmark-scoring.txt to test official parity"
)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def put(path, obj):
    path.write_text(json.dumps(obj))
    return path


def completion(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        model=scoring.JUDGE,
        id="synthetic",
        usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 10}),
    )


@skipUnless(HAVE_SOURCES and HAVE_DEPS, FIXTURE_REASON)
class OfficialScoringTests(TestCase):
    def test_qwen_transport_stops_after_two_actual_failed_generations(self):
        judge = scoring._QwenJudge(dict(model="qwen:fixture", endpoint="http://localhost:12345/api/chat",
                                        protocol="ollama"))
        judge.generation_dispatched = True
        with TemporaryDirectory() as tmp, mock.patch.object(judge, "request", side_effect=RuntimeError("timeout")) as send:
            for _ in range(3):
                transport = scoring._JudgeTransport(["q"], Path(tmp), judge)
                with self.assertRaises(scoring._JudgePending):
                    transport.create(model=judge.model, messages=[])
            self.assertEqual(send.call_count, 2)
            self.assertEqual(len((Path(tmp) / "judge-journal.jsonl").read_text().splitlines()), 2)

    def test_qwen_evaluators_on_one_server_admit_one_request_at_a_time(self):
        cfg = dict(model="qwen:fixture", endpoint="http://localhost:12345/api/chat", protocol="ollama")
        first_active, second_active, release = Event(), Event(), Event()
        with TemporaryDirectory() as tmp, mock.patch.object(Path, "home", return_value=Path(tmp)):
            first, second = scoring._QwenJudge(cfg), scoring._QwenJudge(cfg)
            self.assertEqual(first.dispatch_lock, second.dispatch_lock)

            def fail(_):
                first_active.set()
                release.wait(3)
                raise RuntimeError("synthetic timeout")

            with mock.patch.object(first, "_request", side_effect=fail), mock.patch.object(
                second, "_request", side_effect=lambda _: second_active.set()
            ), ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(first.request, {})
                self.assertTrue(first_active.wait(2))
                b = pool.submit(second.request, {})
                try:
                    self.assertFalse(second_active.wait(0.1))
                finally:
                    release.set()
                with self.assertRaisesRegex(RuntimeError, "synthetic timeout"):
                    a.result(2)
                b.result(2)
                self.assertTrue(second_active.is_set())

    def test_locomo_all_categories_vs_unmodified_driver_with_fixed_task_replies(self):
        scoring._locomo_evaluator(scoring.UPSTREAM)
        cases = [
            {"category": 1, "answer": "tennis, golf"},
            {"category": 2, "answer": "blue bicycle"},
            {"category": 3, "answer": "dog; also cat"},
            {"category": 4, "answer": 19},
            {"category": 5, "adversarial_answer": "red"},
            {"category": 5, "answer": "yellow", "adversarial_answer": "purple"},
            {"category": 5, "adversarial_answer": "indigo"},
        ]
        for i, qa in enumerate(cases):
            qa.update(question=f"Question {i}?", evidence=[])
        prompts, maps = zip(*(scoring.locomo_question(qa, f"c:{i}") for i, qa in enumerate(cases)))
        abstain = next(k for k, opt in maps[4].items() if opt == scoring.ABSTENTION)
        wrong = next(k for k, opt in maps[5].items() if opt == "yellow")
        predictions = ["tennis", "bicycle", "dogs", "19", f"({abstain})", wrong, "No information available."]
        # Bridge the released schema only where upstream expects the absent answer key.
        native = deepcopy(cases)
        for qa in native:
            if "answer" not in qa:
                qa["answer"] = qa["adversarial_answer"]
        conversation = {
            "session_1_date_time": "today",
            "session_1": [
                {"speaker": "A", "text": "Hello.", "dia_id": "D1:1"},
                {"speaker": "B", "text": "Hi.", "dia_id": "D1:2"},
            ],
        }
        sample = {"sample_id": "c", "qa": native, "conversation": conversation}
        from memory_harness.benchmark_locomo_replay import run_driver

        for idx, question in enumerate(native):
            question["replay_id"] = f"c:{idx}"
        entries = [dict(id=f"c:{idx}", prompt=prompt, choices=choice, answer=prediction)
                   for idx, (prompt, choice, prediction) in enumerate(zip(prompts, maps, predictions, strict=True))]
        verified, stats = run_driver(scoring.UPSTREAM, [sample], entries)
        official = [row["score"] for row in verified]
        adapter = [scoring.score_locomo(qa, pred, labels) for qa, pred, labels in zip(cases, predictions, maps)]
        self.assertEqual(official, adapter)
        self.assertEqual(adapter, [0.5, 0.667, 1, 1, 1, 0, 1])
        self.assertEqual(sum(stats["category_counts"].values()), 7)
        self.assertEqual([r["id"] for r in verified], [e["id"] for e in entries])
        with self.assertRaisesRegex(ValueError, "prompt differs"):
            run_driver(scoring.UPSTREAM, [sample], [dict(entries[0], prompt="a different QA prompt"), *entries[1:]])
        with self.assertRaisesRegex(ValueError, "choice map"):
            scoring.score_locomo(cases[4], "a")

    def test_longmemeval_official_script_parity_resumption_and_pending(self):
        import openai

        tasks = [
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
            "multi-session",
        ]
        refs = [
            {
                "question_id": f"q{i}" if i != 6 else "q6_abs",
                "question_type": kind,
                "question": "Which value applies?",
                "answer": f"value{i}",
            }
            for i, kind in enumerate(tasks)
        ]
        hyps = [
            {"question_id": ref["question_id"], "hypothesis": "Fixed response", "arm": "MUST_NOT_LEAK"}
            for ref in refs
        ]
        replies = ["yes", "no", "Yes.", "NO", "Yes", "no", "yes"]
        driver = scoring.UPSTREAM / "LongMemEval/src/evaluation/evaluate_qa.py"
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(temp)
            prediction_file = root / "predictions.jsonl"
            prediction_file.write_text("".join(json.dumps(h) + "\n" for h in hyps))
            ref_file = put(root / "refs.json", refs)
            directory = root / "scores"
            direct = mock.Mock()
            direct.chat.completions.create.side_effect = list(map(completion, replies))
            with mock.patch.object(openai, "OpenAI", return_value=direct):
                scoring._run_script(driver, ["gpt-4o", prediction_file, ref_file], io.StringIO())
            expected = jsonl(Path(str(prediction_file) + ".eval-results-gpt-4o"))
            real = mock.Mock()
            real.chat.completions.create.side_effect = [
                completion(replies[0]),
                RuntimeError("fake network error"),
            ]
            with (
                mock.patch.object(openai, "OpenAI", return_value=real),
                mock.patch.dict(os.environ, OPENAI_API_KEY="synthetic-local-fixture"),
            ):
                partial = scoring.score_longmemeval(prediction_file, ref_file, directory)
                self.assertEqual(
                    (partial["completed"], partial["failed_calls"], partial["pending"]), (1, 1, 6)
                )
                real.chat.completions.create.side_effect = list(map(completion, replies[1:]))
                status = scoring.score_longmemeval(prediction_file, ref_file, directory)
            self.assertEqual(
                (status["completed"], status["replayed"], status["usage"]["total_tokens"]), (7, 1, 70)
            )
            actual = jsonl(directory / "official-results.jsonl")
            self.assertEqual(
                [(r["question_id"], r["autoeval_label"]) for r in expected],
                [(r["question_id"], r["autoeval_label"]) for r in actual],
            )
            self.assertEqual(
                direct.chat.completions.create.call_args_list,
                real.chat.completions.create.call_args_list[:1]
                + real.chat.completions.create.call_args_list[2:],
            )
            self.assertNotIn("MUST_NOT_LEAK", repr(real.chat.completions.create.call_args_list))
            self.assertTrue((directory / "official-metrics.txt").is_file())
            with (
                mock.patch.dict(os.environ, OPENAI_API_KEY=""),
                mock.patch.object(openai, "OpenAI", side_effect=AssertionError),
            ):
                self.assertEqual(
                    scoring.score_longmemeval(prediction_file, ref_file, directory)["replayed"], 7
                )
                pending = scoring.score_longmemeval(prediction_file, ref_file, root / "without-key")
                self.assertEqual(
                    (pending["status"], pending["completed"], pending["pending"]), ("pending", 0, 7)
                )
            with self.assertRaisesRegex(ValueError, "different inputs"):
                scoring.score_longmemeval(
                    put(root / "changed", [dict(hyps[0], hypothesis="different")]), ref_file, directory
                )

    def test_qwen_track_never_creates_official_labels(self):
        config = dict(
            model="qwen:fixture", endpoint="http://localhost:12345/api/chat", protocol="ollama", seed=42
        )
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            hyps = put(folder / "hyp", [{"question_id": "q0", "hypothesis": "hi", "system": "HIDDEN"}])
            refs = put(
                folder / "ref",
                [
                    {
                        "question_id": "q0",
                        "question": "Greetings?",
                        "answer": "hi",
                        "question_type": "single-session-user",
                    }
                ],
            )
            reply = dict(
                model="qwen:fixture",
                message={"role": "assistant", "content": "Yes"},
                prompt_eval_count=10,
                eval_count=1,
                done_reason="stop",
            )
            with (
                mock.patch(
                    "subprocess.check_output",
                    return_value=json.dumps({"models": [{"name": "qwen:fixture", "digest": "synthetic"}]}),
                ),
                mock.patch("memory_harness.agents.post_json", return_value=reply) as post,
            ):
                status = scoring.score_longmemeval(hyps, refs, folder / "scores", judge_config=config)
                self.assertEqual(status["usage"]["total_tokens"], 11)
                self.assertEqual(
                    scoring.score_longmemeval(hyps, refs, folder / "scores", judge_config=config)["replayed"],
                    1,
                )
                post.assert_called_once()
                body = post.call_args.args[1]
                self.assertEqual(
                    (body["options"]["temperature"], body["options"]["seed"], body["options"]["num_predict"]),
                    (0, 42, 10),
                )
                self.assertNotIn("HIDDEN", repr(body))
            path = Path(status["output_dir"])
            result = jsonl(path / "qwen-results.jsonl")[0]
            self.assertTrue(result["qwen_label"]["label"])
            self.assertNotIn("autoeval_label", result)
            self.assertFalse((path / "official-results.jsonl").exists())
            self.assertEqual(jsonl(path / "judge-journal.jsonl")[0]["model_digest"], "synthetic")
