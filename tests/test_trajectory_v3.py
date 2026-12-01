"""Behavioral contracts and controlled replay integration, not empirical judge calibration."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from memory_harness.agents import ModelConfig
from memory_harness.maintenance_demo import demo_study
from memory_harness.maintenance_rescore import main, rescore
from memory_harness.periodic import run_periodic
from memory_harness.scorer_calibration import compare, export_review
from memory_harness.trajectory_quality import TrajectoryQualityScorer, repairable, skip_reason
from memory_harness.trajectory_v3 import DIMENSIONS, PROFILE, trajectory_input, validate_score
from tests.test_offline_maintenance import components
from tests.test_periodic import task_stream
from tests.test_qa_quality import fixture


def rating(overall=2):
    if overall in (3, 4):
        return dict(overall_score=overall, dimensions=dict.fromkeys(DIMENSIONS, overall),
            reason="A minor omission is present." if overall == 3 else "The observed requirements are satisfied.",
            observed_issue="Minor omission" if overall == 3 else "")
    return dict(overall_score=overall, dimensions=dict(zip(DIMENSIONS, (4, 2, 3, 2, 2))),
                reason="The answer overlooks the available update.", observed_issue="Outdated information")


class Model:
    config = ModelConfig("fixture", "http://fixture", "openai", max_tokens=1024)
    request_options = {}
    output_retry = dict(attempts=3, max_tokens=4096)

    def __init__(self, responses=None):
        self.responses = None if responses is None else iter(responses)
        self.calls = []

    def complete(self, messages, **options):
        response = rating() if self.responses is None else next(self.responses)
        self.calls.append(dict(request=deepcopy(messages), finish_reason="stop", options=options))
        if isinstance(response, Exception):
            raise response
        return json.dumps(response) if isinstance(response, dict) else response


def v3_harness(root, model=None, **options):
    harness = components(root, **options)
    harness.scorer = TrajectoryQualityScorer(model or Model(), profile=PROFILE)
    return harness


def saved_stream(root, count=3):
    data, trace, snapshot = fixture()
    snapshot["retrieval"] = dict(query=dict(text=data["question"]))
    keys = [f"q{i}" for i in range(count)]
    checkpoint = root / "seed-42/batches/0001/checkpoint.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(json.dumps(dict(seed=42, batch=1, start=1, ids=keys, maintenance=True,
        repairs=[dict(episode_id=key, diagnosis=dict(status="judge_error")) for key in keys])))
    for index in range(count):
        run = root / f"seed-42/stream/{index + 1:04d}/common/run.json"
        run.parent.mkdir(parents=True)
        run.write_text(json.dumps(dict(snapshot=snapshot, trace=trace)))


class ScoreContractTests(TestCase):
    def test_holistic_score_and_na_without_attribution_or_quote_contract(self):
        raw = rating()
        raw["dimensions"]["memory_utilization"] = "N/A"
        raw["reason"] *= 100
        value = validate_score(raw)
        self.assertEqual(value["overall_score"], 2)
        self.assertEqual(value["quality"], .5)  # Not the dimension mean.
        self.assertIsNone(value["dimensions"]["memory_utilization"])
        self.assertNotIn("memory_related", value)
        self.assertNotIn("claims", value)
        self.assertTrue(repairable(value, objective_min=4))
        self.assertTrue(repairable(validate_score(rating(3))))
        self.assertFalse(repairable(validate_score(rating(4))))

    def test_v3_cutoff_includes_boundary_but_legacy_selection_does_not_change(self):
        for overall in (1, 2, 3, 4):
            score = validate_score(rating(overall))
            self.assertEqual(repairable(score), overall <= 3)
            self.assertEqual(repairable(score, threshold=.5), overall <= 2)
        legacy = dict(status="scored", quality=.75, memory_related=True,
                      objective_quality=dict(score=4))
        self.assertFalse(repairable(legacy))
        self.assertEqual(skip_reason(validate_score(rating(4))), "quality_above_threshold")

    def test_unknown_is_never_a_low_score(self):
        raw = rating(None)
        raw["dimensions"] = dict.fromkeys(DIMENSIONS)
        value = validate_score(raw)
        self.assertIsNone(value["quality"])
        self.assertFalse(repairable(value))
        self.assertEqual(skip_reason(value), "process_unobservable")

    def test_invalid_scores_and_missing_fields_are_rejected(self):
        for invalid in (True, 0, 5, 1.5, "2"):
            raw = rating()
            raw["dimensions"]["evidence_grounding"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_score(raw)
        raw = rating()
        del raw["dimensions"]["answer_quality"]
        with self.assertRaisesRegex(ValueError, "answer_quality"):
            validate_score(raw)
        raw = rating(None)
        with self.assertRaisesRegex(ValueError, "unobservable"):
            validate_score(raw)

    def test_one_retry_retains_both_outputs_and_feedback_without_score_changes(self):
        model = Model(["{broken", rating()])
        model.output_retry = dict(attempts=1, max_tokens=4096)
        result = TrajectoryQualityScorer(model, PROFILE).score("Question", dict(events=[]))
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["overall_score"], 2)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(result["output_attempts"][0]["raw_response"], "{broken")
        self.assertEqual(json.loads(result["output_attempts"][1]["raw_response"]), rating())
        first, second = (c["request"] for c in model.calls)
        self.assertEqual(second[:2], first)
        self.assertIn("complete JSON", second[-1]["content"])

    def test_second_failure_is_unscored_even_if_config_allows_three_attempts(self):
        raw = rating()
        del raw["dimensions"]["answer_quality"]
        model = Model([raw, dict(rating(), overall_score=9), rating()])
        result = TrajectoryQualityScorer(model, PROFILE).score("Question", dict(events=[]))
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(result["status"], "unscored")
        self.assertIsNone(result["quality"])
        self.assertIsNone(result["overall_score"])
        self.assertEqual(result["failure_type"], "invalid_output")
        self.assertFalse(repairable(result))

    def test_request_failures_are_not_content_retries(self):
        for error in (RuntimeError("HTTP 503"), ValueError("Malformed API envelope")):
            model = Model([error, rating()])
            result = TrajectoryQualityScorer(model, PROFILE).score("Question", dict(events=[]))
            self.assertEqual(result["status"], "request_error")
            self.assertEqual(len(model.calls), 1)
            self.assertFalse(repairable(result))
            self.assertIsNone(result["quality"])


class ObservableInputTests(TestCase):
    def test_delivered_memory_and_trace_position_without_gold_or_hidden_reasoning(self):
        data, trace, snapshot = fixture()
        snapshot["retrieval"] = dict(query=dict(text=data["question"]), hits=[dict(rank=1, unit_ids=["episode:rule"])])
        snapshot["original_observation"]["prepared"]["visible"]["U"][0]["native"] = dict(secret="UNDISCLOSED")
        snapshot["original_observation"]["prepared"]["visible"]["U"].append(
            dict(id="undelivered", fields=dict(Content="UNDISCLOSED")))
        trace["events"].insert(0, dict(type="context_accepted", payload=deepcopy(trace["events"][0]["payload"])))
        trace["events"].extend([
            dict(type="plan", text="Check the latest update.", reasoning_content="HIDDEN REASONING"),
            dict(type="tool_call", name="lookup", arguments=dict(date="today"), sequence=7),
            dict(type="tool_result", name="lookup", result=dict(date="Friday")),
            dict(type="business_state", content="PRIVATE STATE"),
            dict(type="model_response", reasoning_content="HIDDEN REASONING")])
        value = trajectory_input(data["question"], trace, snapshot)
        encoded = json.dumps(value)
        for secret in ("GOLD SECRET", "PRIVATE STATE", "UNDISCLOSED", "HIDDEN REASONING"):
            self.assertNotIn(secret, encoded)
        memory = value["memory"]
        self.assertEqual(memory["status"], "model_input_recorded")
        self.assertEqual(memory["event_index"], 1)
        self.assertEqual(memory["query"], data["question"])
        self.assertTrue(memory["items"])
        for item in memory["items"]:
            at = item["position"]
            text = trace["events"][at["event_index"]]["payload"]["messages"][at["message_index"]]["content"]
            self.assertEqual(item["content"], text[at["start"]:at["end"]])
        self.assertEqual(value["reasoning"][0]["text"], "Check the latest update.")
        self.assertEqual(value["action"][-1]["sequence"], 7)
        self.assertEqual(value["observation"][-1]["result"]["date"], "Friday")

    def test_mismatched_snapshot_does_not_invent_delivery_or_reasoning(self):
        data, trace, snapshot = fixture()
        snapshot["original_observation"]["prepared"]["payload"] = dict(messages=[])
        value = trajectory_input(data["question"], trace, snapshot)
        self.assertEqual(value["memory"], dict(status="not_observed", items=[]))
        self.assertEqual(value["reasoning"], [])
        self.assertEqual(value["recording_notes"]["reasoning"], "not_observed")


class RoleSeparationTests(TestCase):
    def test_score_three_enters_actual_replay_and_still_requires_task_gain(self):
        for gate, status in (("Cedar Gate", "accepted"), ("North Gate", "rejected")):
            initial, learning, future = demo_study()
            learning[0]["gate"] = gate
            with TemporaryDirectory() as tmp:
                harness = v3_harness(tmp, Model([rating(3)]), replay_seeds=(42,))
                report = harness.run(learning, future, initial, seeds=(42,))
                repair = report["cycles"][0]["repairs"][0]
                self.assertEqual(repair["diagnosis"]["overall_score"], 3)
                self.assertEqual(repair["diagnosis"]["quality"], .75)
                self.assertEqual(repair["status"], status)
                self.assertEqual(len(repair["pairs"]), 1)
                self.assertEqual(len(harness.policy.model.calls), 1)

    def test_mixed_scores_review_three_allow_noop_and_skip_four(self):
        initial, tasks = task_stream()
        with TemporaryDirectory() as tmp:
            harness = v3_harness(tmp, Model([rating(4), rating(3)]))
            with patch.object(harness.policy, "decide", return_value=dict(
                    decision="NOOP", rationale="Minor issue needs no memory change", must_preserve=[])) as decide:
                report = run_periodic(harness, tasks[:2], initial, every=2, seeds=(42,))
            self.assertEqual(decide.call_count, 1)
            stats = report["maintenance_summary"]
            self.assertEqual(stats["candidate_attempts"], 1)
            self.assertEqual(stats["outcomes"], dict(skipped=1, noop=1))
            self.assertEqual(stats["skip_reasons"], dict(quality_above_threshold=1))
            self.assertEqual(stats["replay_pairs"], 0)

    def test_low_score_reaches_operation_agent_which_can_noop(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = v3_harness(tmp)
            with patch.object(harness.policy, "decide", return_value=dict(
                    decision="NOOP", rationale="No supported memory correction", must_preserve=[])) as decide:
                report = harness.run(learning, future, initial, seeds=(42,))
            self.assertEqual(decide.call_count, 1)
            _, trajectory, diagnosis = decide.call_args.args
            self.assertEqual(set(diagnosis), {"profile", "overall_score", "dimensions", "reason", "observed_issue"})
            self.assertIn("objective", trajectory)
            self.assertTrue(trajectory["memory"]["items"])
            self.assertTrue(trajectory["observation"][0]["tools"])
            repair = report["cycles"][0]["repairs"][0]
            self.assertEqual(repair["status"], "noop")
            self.assertNotIn("pairs", repair)
            self.assertEqual(report["cycles"][0]["frozen"]["native"], report["cycles"][0]["frozen"]["harness"])

    def test_paired_task_gains_accept_and_quality_alone_cannot_commit(self):
        for gate, accepted in (("Cedar Gate", True), ("North Gate", False)):
            initial, learning, future = demo_study()
            learning[0]["gate"] = gate
            with TemporaryDirectory() as tmp:
                harness = v3_harness(tmp, replay_seeds=(42, 43))
                report = harness.run(learning, future, initial, seeds=(42,))
                repair = report["cycles"][0]["repairs"][0]
                self.assertEqual(repair["status"], "accepted" if accepted else "rejected")
                self.assertEqual(len(harness.scorer.model.calls), 5)  # Selection plus both replay branches per seed.
                self.assertEqual(len(repair["pairs"]), 2)
                for pair in repair["pairs"]:
                    self.assertTrue(pair["baseline_reproduced"] and pair["initial_state_equal"] and pair["evidence_preserved"])
                    self.assertEqual(pair["modified"] - pair["original"], int(accepted))
                self.assertEqual(len(list(Path(tmp).rglob("*-diagnosis.json"))), 4)

    def test_cross_seed_regression_still_rejects_v3_candidate(self):
        initial, learning, future = demo_study()
        with TemporaryDirectory() as tmp:
            harness = v3_harness(tmp, replay_seeds=(42, 43))
            original = harness.runtime.run
            def run(version, task, seed):
                result = original(version, task, seed)
                if seed == 43:
                    modified = "Call lookup_delivery first" in version.state.U[0].fields["Content"]
                    result["score"] = 0 if modified else 1
                return result
            harness.runtime.run = run
            repair = harness.run(learning, future, initial, seeds=(42,))["cycles"][0]["repairs"][0]
            self.assertEqual(repair["status"], "rejected")
            self.assertEqual([(p["original"], p["modified"]) for p in repair["pairs"]], [(0, 1), (1, 0)])

    def test_expel_uses_same_scorer_and_retains_native_rule_edit_and_replay(self):
        from tests.test_expel import episode, harness_at, memory
        with TemporaryDirectory() as tmp:
            initial = memory()
            harness = harness_at(tmp, initial)
            harness.scorer = TrajectoryQualityScorer(Model(), profile=PROFILE)
            report = run_periodic(harness, [episode()], initial, every=1, seeds=(42,))
            repair = report["cycles"][0]["repairs"][0]
            self.assertEqual(repair["status"], "accepted")
            self.assertEqual([(p["original"], p["modified"]) for p in repair["pairs"]], [(0, 1)])
            self.assertEqual(len(harness.scorer.model.calls), 3)
            request = json.loads(harness.policy.model.calls[0]["request"][-1]["content"])
            self.assertIn("objective", request["trajectory"])
            self.assertNotIn("memory_related", request["diagnosis"])
            self.assertNotIn("PRIVATE GOLD", json.dumps(harness.scorer.model.calls))

    def test_periodic_scoring_failures_do_not_stop_later_episodes_or_count_as_low(self):
        initial, tasks = task_stream()
        model = Model(["bad", "bad", RuntimeError("HTTP 503"), rating(4), rating(4)])
        with TemporaryDirectory() as tmp:
            harness = v3_harness(tmp, model)
            report = run_periodic(harness, tasks, initial, every=2, seeds=(42,))
            self.assertEqual(report["status"], "completed_with_errors")
            self.assertEqual(len(report["rows"]), 15)
            stats = report["maintenance_summary"]
            self.assertEqual(stats["diagnoses"], dict(unscored=1, request_error=1, scored=2))
            self.assertEqual(stats["candidate_attempts"], 0)
            self.assertEqual(len(harness.policy.model.calls), 0)
            count = len(model.calls)
            self.assertEqual(run_periodic(harness, tasks, initial, every=2, seeds=(42,)), report)
            self.assertEqual(len(model.calls), count)


class AuditTests(TestCase):
    def test_rescore_continues_after_failures_preserves_original_and_resumes(self):
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "old", Path(tmp) / "audit"
            saved_stream(root)
            before = {str(p): p.read_bytes() for p in root.rglob("*.json")}
            model = Model(["bad", "bad", RuntimeError("HTTP 503"), rating()])
            summary = rescore(root, out, {}, 3, model=model, profile=PROFILE, stop_on_error=True)
            self.assertEqual(summary["episodes"], 3)
            self.assertEqual(summary["after"]["diagnoses"], dict(unscored=1, request_error=1, scored=1))
            self.assertEqual(summary["after"]["eligible"], 1)
            self.assertNotIn("attempt_limit", summary["after"]["skip_reasons"])
            self.assertEqual(summary["status"], "completed_with_errors")
            self.assertEqual(len(list((out / "diagnoses").glob("*.json"))), 3)
            self.assertEqual(before, {str(p): p.read_bytes() for p in root.rglob("*.json")})
            self.assertNotIn("GOLD SECRET", json.dumps(model.calls))
            self.assertEqual(rescore(root, out, {}, 3, model=model, profile=PROFILE), summary)
            self.assertEqual(len(model.calls), 4)
            self.assertFalse(list(out.glob("stopped-*.json")))

    def test_v3_blind_review_has_behavioral_axes_and_no_memory_cause_label(self):
        with TemporaryDirectory() as tmp:
            root, out, review = (Path(tmp) / x for x in ("old", "audit", "review"))
            saved_stream(root, 1)
            summary = rescore(root, out, {}, 1, model=Model([rating(3)]), profile=PROFILE)
            self.assertEqual(summary["after"]["eligible"], 1)
            export_review(out, review)
            labels = json.loads((review / "labels-template.json").read_text())
            self.assertEqual(set(labels[0]["scores"]), {*DIMENSIONS, "overall_score"})
            self.assertNotIn("cause", labels[0])
            labels[0].update(scores=dict(rating(3)["dimensions"], overall_score=3), repairable=True)
            human = review / "human.json"
            human.write_text(json.dumps(labels))
            agreement = compare(review, human)
            self.assertNotIn("cause", agreement)
            self.assertEqual(agreement["axes"]["overall_score"]["exact_agreement"], 1)
            self.assertEqual(agreement["repairability"]["precision"], 1)

    def test_cli_default_uses_v3(self):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text("{}")
            with patch("memory_harness.maintenance_rescore.rescore", return_value=dict(status="completed")) as call:
                main(["--root", "old", "--out", "new", "--config", str(config)])
            self.assertEqual(call.call_args.kwargs["profile"], PROFILE)

    def test_offline_demo_cli_exercises_v3_end_to_end(self):
        from memory_harness.offline import main as offline_main
        with TemporaryDirectory() as tmp:
            offline_main(["--demo", "--out", tmp, "--seeds", "42"])
            registration = json.loads((Path(tmp) / "registration.json").read_text())
            self.assertEqual(registration["scorer_profile"], PROFILE)
            report = json.loads((Path(tmp) / "report.json").read_text())
            self.assertEqual(report["cycles"][0]["repairs"][0]["status"], "accepted")
