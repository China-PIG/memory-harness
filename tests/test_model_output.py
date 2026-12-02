from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from memory_harness.agents import ModelConfig
from memory_harness.longmemeval_offline import AnswerJudge
from memory_harness.maintenance_audit import audit, maintenance_counts
from memory_harness.maintenance_rescore import rescore
from memory_harness.model_output import OutputValidationError, validated_completion
from memory_harness.server_models import make_chat
from memory_harness.trajectory_quality import DIMENSIONS, TrajectoryQualityScorer, repairable


class Model:
    config = ModelConfig("glm-5.3", "http://fixture/chat", "openai", max_tokens=8192)
    request_options = {}
    output_retry = dict(attempts=2, max_tokens=32768)

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def complete(self, messages, **options):
        response, finish = self.responses.pop(0)
        self.calls.append(dict(id=str(len(self.calls)), request=dict(messages=deepcopy(messages), **options),
            finish_reason=finish, output_tokens=options.get("max_tokens", self.config.max_tokens)))
        if isinstance(response, Exception):
            raise response
        if not response:
            raise ValueError("Model returned empty content")
        return response


def diagnosis():
    return dict(objective_quality=dict(score=4, justification="Clear", evidence=[]),
        process={name: dict(score=2, justification="Missed observed check", evidence=[0]) for name in DIMENSIONS},
        memory_related=True, memory_diagnosis="A delivered rule omitted a check")


class ModelOutputTests(TestCase):
    def test_empty_truncated_output_regenerates_with_larger_budget_and_same_input(self):
        model = Model([(None, "length"), ('{"ok":true}', "stop")])
        messages = [dict(role="user", content="Return JSON")]
        value, raw, attempts = validated_completion(model, messages, json.loads)
        self.assertEqual(value, dict(ok=True))
        self.assertEqual(attempts[0]["failure_type"], "output_truncated")
        self.assertEqual(model.calls[1]["request"]["max_tokens"], 16384)
        self.assertEqual(model.calls[0]["request"]["messages"], model.calls[1]["request"]["messages"])

    def test_malformed_stop_output_retries_without_salvaging_partial_json(self):
        model = Model([('{"ok":true', "stop"), ('{"ok":false}', "stop")])
        value, _, attempts = validated_completion(model, [], json.loads)
        self.assertEqual(value, dict(ok=False))
        self.assertEqual(attempts[0]["failure_type"], "invalid_output")

    def test_failure_remains_unknown_and_exhaustion_is_bounded(self):
        model = Model([(None, "length"), ('{"broken":', "length")])
        scorer = TrajectoryQualityScorer(model)
        result = scorer.score("Question", dict(status="completed", events=[dict(type="completed")]))
        self.assertEqual(result["status"], "judge_error")
        self.assertEqual(result["failure_type"], "output_truncated")
        self.assertIsNone(result["quality"])
        self.assertFalse(repairable(result))
        self.assertEqual(len(result["calls"]), 2)

    def test_successful_diagnosis_after_format_retry_keeps_observable_evidence(self):
        model = Model([("invalid", "stop"), (json.dumps(diagnosis()), "stop")])
        result = TrajectoryQualityScorer(model).score("Q", dict(status="completed", events=[dict(type="completed")]))
        self.assertEqual(result["status"], "scored")
        self.assertTrue(repairable(result))
        self.assertEqual(len(result["output_attempts"]), 2)

    def test_request_errors_do_not_enter_format_retry_loop(self):
        model = Model([(RuntimeError("HTTP 403: not enabled"), None)])
        with self.assertRaises(OutputValidationError) as error:
            validated_completion(model, [], json.loads)
        self.assertEqual(error.exception.failure_type, "request_error")
        self.assertEqual(len(model.calls), 1)

    def test_answer_judge_retries_then_caches_success_without_inventing_a_label(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompt = root / "rubric.py"
            prompt.write_text("def get_anscheck_prompt(*args, **kwargs):\n    return 'fixed rubric'\n")
            model = Model([(None, "length"), ("no", "stop")])
            judge = AnswerJudge(model, prompt, root / "scores")
            reference = dict(question_type="single-session-user", question="Q", answer="GOLD", question_id="id")
            self.assertEqual(judge.score(reference, "answer"), 0)
            self.assertEqual(judge.score(reference, "answer"), 0)
            self.assertEqual(len(model.calls), 2)
            self.assertNotIn("GOLD", json.dumps(model.calls))  # Fixture rubric does not expose it.

    def test_retry_configuration_is_not_an_api_payload_option(self):
        model = make_chat(dict(model="fixture", endpoint="http://fixture/chat", protocol="openai", max_tokens=8192,
                               output_retry=dict(attempts=2, max_tokens=32768)), "trajectory_judge", 0)
        self.assertEqual(model.output_retry["attempts"], 2)
        self.assertNotIn("output_retry", model.request_options)
        for policy in (dict(attempts=True), dict(attempts=9), dict(attempts=2, max_tokens=1), dict(typo=1)):
            with self.assertRaises(ValueError):
                make_chat(dict(model="fixture", endpoint="http://fixture/chat", protocol="openai", output_retry=policy), "judge", 0)

    def test_glm_profile_preserves_task_and_creates_an_explicit_answer_judge(self):
        script = Path(__file__).resolve().parents[1] / "scripts/configure-glm-output.py"
        spec = importlib.util.spec_from_file_location("glm_profile", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = {role: dict(model="glm-5.3", max_tokens=8192) for role in ("trajectory_judge", "decision", "experience_writer")}
        original.update(task=dict(model="qwen-task"), memory_embedding=dict(provider="maas"))
        before = deepcopy(original)
        updated = module.configure(original)
        self.assertEqual(original, before)
        self.assertEqual(updated["task"], original["task"])
        self.assertEqual(updated["memory_embedding"], original["memory_embedding"])
        self.assertEqual(updated["trajectory_judge"]["output_retry"], dict(attempts=2, max_tokens=32768))
        self.assertEqual(updated["experience_writer"]["output_retry"], dict(attempts=2, max_tokens=32768))
        self.assertEqual(updated["answer_judge"]["request_options"]["reasoning_effort"], "low")


class MaintenanceAuditTests(TestCase):
    def test_stop_on_error_preserves_receipt_and_does_not_call_next_episode(self):
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "original", Path(tmp) / "audit"
            checkpoint = root / "seed-42/batches/0001/checkpoint.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text(json.dumps(dict(seed=42, batch=1, start=1, maintenance=True, ids=["q1", "q2"],
                repairs=[dict(episode_id=key, diagnosis=dict(status="judge_error")) for key in ("q1", "q2")])))
            for index in (1, 2):
                run = root / f"seed-42/stream/{index:04d}/common/run.json"
                run.parent.mkdir(parents=True)
                run.write_text(json.dumps(dict(snapshot=dict(retrieval=dict(query=dict(text="Q"))),
                    trace=dict(status="completed", events=[dict(type="completed")]))))
            model = Model([("invalid", "stop"), (json.dumps(diagnosis()), "stop")])
            model.output_retry = dict(attempts=1, max_tokens=32768)
            stopped = rescore(root, out, {}, 2, model=model, stop_on_error=True)
            self.assertEqual(stopped["status"], "stopped_on_error")
            self.assertEqual(len(model.calls), 1)
            self.assertEqual(len(list((out / "diagnoses").glob("*.json"))), 1)
            self.assertFalse((out / "summary.json").exists())
            self.assertEqual(rescore(root, out, {}, 2, model=model, stop_on_error=True), stopped)
            self.assertEqual(len(model.calls), 1)
            finished = rescore(root, out, {}, 2, model=model)
            self.assertEqual(finished["status"], "completed_with_errors")
            self.assertEqual(len(model.calls), 2)
            self.assertEqual(len(list((out / "diagnoses").glob("*.json"))), 2)
            # Select the failed question directly, without paying for the prefix.
            focused = Path(tmp) / "focused"
            focused_model = Model([(json.dumps(diagnosis()), "stop")])
            summary = rescore(root, focused, {}, 1, model=focused_model, episode_id="q2")
            self.assertEqual(summary["episodes"], 1)
            self.assertEqual(summary["after"]["diagnoses"], {"scored": 1})
            self.assertEqual(len(focused_model.calls), 1)
            stopped = json.loads((focused / "registration.json").read_text())
            self.assertEqual(stopped["episode_id"], "q2")

    def test_saved_trajectory_rescore_is_isolated_read_only_and_resumable(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "original"
            checkpoint = root / "seed-42/batches/0001/checkpoint.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text(json.dumps(dict(seed=42, batch=1, start=1, maintenance=True, ids=["q"],
                repairs=[dict(episode_id="q", status="skipped", diagnosis=dict(status="judge_error", error="empty"))])))
            run = root / "seed-42/stream/0001/common/run.json"
            run.parent.mkdir(parents=True)
            run.write_text(json.dumps(dict(snapshot=dict(retrieval=dict(query=dict(text="QUESTION"))),
                trace=dict(status="completed", events=[dict(type="completed")], criteria=dict(ground_truth="PRIVATE GOLD")))))
            before = {str(p): p.read_bytes() for p in root.rglob("*.json")}
            model = Model([(json.dumps(diagnosis()), "stop")])
            out = base / "audit"
            summary = rescore(root, out, {}, limit=1, model=model)
            self.assertEqual(summary["after"]["diagnoses"], dict(scored=1))
            self.assertEqual(rescore(root, out, {}, limit=1, model=model), summary)
            self.assertEqual(len(model.calls), 1)
            self.assertNotIn("PRIVATE GOLD", json.dumps(model.calls))
            self.assertEqual(before, {str(p): p.read_bytes() for p in root.rglob("*.json")})
            with self.assertRaisesRegex(ValueError, "separate"):
                rescore(root, root / "audit", {}, limit=1, model=model)

    def test_old_receipts_distinguish_no_candidate_from_replay_rejection(self):
        repairs = [dict(status="skipped", diagnosis=dict(status="judge_error", error="empty content",
                    calls=[dict(finish_reason="length")])) for _ in range(7)]
        repairs += [dict(status="skipped", diagnosis=dict(status="judge_error", error="Invalid JSON",
                    calls=[dict(finish_reason="stop")]))]
        repairs += [dict(status="skipped", diagnosis=dict(status="scored", quality=0.8333, memory_related=False)) for _ in range(28)]
        summary = maintenance_counts(repairs)
        self.assertEqual(summary["episodes"], 36)
        self.assertEqual(summary["candidate_attempts"], 0)
        self.assertEqual(summary["replayed_candidates"], 0)
        self.assertEqual(summary["output_failures"]["output_truncated"], 7)
        self.assertEqual(summary["skip_reasons"]["quality_not_below_threshold"], 28)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed-42/batches/0001/checkpoint.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(seed=42, batch=1, maintenance=True, repairs=repairs)))
            report = audit(tmp)
            self.assertEqual(report["summary"], summary)
