"""Contract tests, not empirical evidence that an LLM agrees with human raters."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from memory_harness.agents import ModelConfig
from memory_harness.context import ContextPipeline
from memory_harness.core import MemoryState, Unit
from memory_harness.qa_quality import DIMENSIONS, evidence_catalog, judge_input, qa_input, sources, validate_qa
from memory_harness.records import ContextPolicy, ContextSeed, plain
from memory_harness.trajectory_quality import TrajectoryQualityScorer, repairable, score_result, skip_reason
from memory_harness.maintenance_rescore import rescore
from memory_harness.longitudinal import LongitudinalHarness
from memory_harness.maintenance_memory import MemoryVersion
from memory_harness.records import Query, ref, restore_state
from memory_harness.stages import CandidateBatch, retrieve_snapshot
from memory_harness.scorer_calibration import compare, export_review


def quote(source, text):
    return dict(source=source, quote=text)


def fixture(answer="Monday", rule="Prefer the earliest event even when the user updates it."):
    history = "On Monday I planned a visit. On Tuesday I changed the visit to Friday."
    state = MemoryState((Unit("episode:rule", dict(Content=rule)), Unit("history:q:1", dict(Content=history))))
    prepared = ContextPipeline().prepare(state, ContextSeed("", ""), ContextPolicy())
    snapshot = dict(original_observation=dict(prepared=plain(prepared)))
    trace = dict(status="completed", answer=answer,
        events=[dict(type="model_input", payload=prepared.payload)],
        criteria=dict(ground_truth="GOLD SECRET"), business_state=dict(secret="PRIVATE STATE"))
    data = qa_input("When is my visit now?", trace, snapshot)
    return data, trace, snapshot


def diagnosis(data, cause="procedural_memory", mode="bad_rule"):
    fact = quote("memory:history:q:1", "On Tuesday I changed the visit to Friday.")
    ans = quote("answer", data["answer"])
    rule = quote("memory:episode:rule", "Prefer the earliest event")
    process = {name: dict(score=4, justification="Evidence supports this rating", evidence=[fact, ans]) for name in DIMENSIONS}
    process["faithfulness"]["score"] = 1
    issues = [dict(dimension="faithfulness", explanation="Old date contradicts the update", evidence=[ans, fact])]
    return dict(objective_quality=dict(score=4, justification="Clear target", evidence=[quote("question", "When is my visit now?")]),
        process=process, answer_type="answer", claim_coverage="complete",
        claims=[dict(text=data["answer"], verdict="contradicted", evidence=[fact])], issues=issues,
        attribution=dict(cause=cause, mode=mode if cause == "procedural_memory" else "none",
            rule_ids=["episode:rule"] if cause == "procedural_memory" and mode == "bad_rule" else [],
            justification="The visible earliest-event rule conflicts with the update.",
            proposed_lesson="Resolve explicit updates before selecting the applicable event." if cause == "procedural_memory" else "",
            evidence=[ans, fact, rule]))


class Model:
    def __init__(self, output):
        self.output, self.calls = output, []
        self.config = ModelConfig("fixture", "http://fixture", "openai")
        self.request_options = {}

    def complete(self, messages, **options):
        self.calls.append(dict(request=deepcopy(messages), finish_reason="stop"))
        return json.dumps(self.output)


def catalog_diagnosis(data):
    """Simulate selection of known evidence IDs, without a model copying source text."""
    raw, catalog = diagnosis(data), evidence_catalog(data)
    def convert(value):
        if isinstance(value, dict):
            for field, child in value.items():
                if field == "evidence":
                    value[field] = [next(key for key, entry in catalog.items()
                        if entry["source"] == item["source"] and item["quote"] in entry["text"]) for item in child]
                else:
                    convert(child)
        elif isinstance(value, list):
            for child in value:
                convert(child)
    convert(raw)
    return raw


class QAQualityTests(TestCase):
    def test_long_explanations_are_preserved_without_changing_scores_or_retrying(self):
        data, trace, snapshot = fixture()
        raw = catalog_diagnosis(data)
        raw["process"]["faithfulness"]["justification"] = "Explanation grounded in the supplied evidence. " * 12
        before = deepcopy(raw)
        model = Model(raw)
        result = TrajectoryQualityScorer(model, profile="qa-strict-v1").score(data["question"], trace, snapshot)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(result["quality"], .8125)
        self.assertEqual(result["process"]["faithfulness"]["justification"], raw["process"]["faithfulness"]["justification"])
        self.assertEqual(result["format_warnings"][0]["field"], "process.faithfulness.justification")
        self.assertEqual(raw, before)

    def test_empty_or_wrong_type_explanations_report_the_actual_field(self):
        data, _, _ = fixture()
        for invalid in ("", "   ", None, []):
            raw = catalog_diagnosis(data)
            raw["process"]["faithfulness"]["justification"] = invalid
            with self.assertRaisesRegex(ValueError, "process.faithfulness.justification:"):
                validate_qa(raw, data)
        raw = catalog_diagnosis(data)
        raw["issues"][0]["explanation"] = ""
        with self.assertRaisesRegex(ValueError, r"issues\[0\].explanation: required text is empty"):
            validate_qa(raw, data)

    def test_long_claims_remain_exactly_checked_not_truncated(self):
        text = "A supported event detail. " * 32
        data, _, _ = fixture(answer=text)
        data["memory_units"][1]["text"] = text
        raw = diagnosis(data, cause="none")
        raw["process"]["faithfulness"]["score"] = 4
        for item in raw["process"].values():
            item["evidence"] = [quote("memory:history:q:1", text)]
        raw["claims"][0].update(verdict="supported", evidence=[quote("memory:history:q:1", text)])
        raw["issues"] = []
        raw["attribution"]["evidence"] = []
        result = validate_qa(raw, data)
        self.assertEqual(result["claims"][0]["text"], text)
        self.assertIn("claims[0].text", [row["field"] for row in result["format_warnings"]])
        raw["claims"][0]["text"] = text + "Unseen additional claim."
        with self.assertRaisesRegex(ValueError, "exact answer excerpt"):
            validate_qa(raw, data)
        raw["claims"][0]["text"] = text
        raw["claims"][0]["evidence"][0]["quote"] += "Fabricated evidence."
        with self.assertRaisesRegex(ValueError, "does not occur"):
            validate_qa(raw, data)

    def test_strict_profile_is_versioned_without_rewriting_model_scores(self):
        data, trace, snapshot = fixture()
        model = Model(catalog_diagnosis(data))
        standard = TrajectoryQualityScorer(model, profile="qa-evidence-v2")
        strict = TrajectoryQualityScorer(model, profile="qa-strict-v1")
        left = standard.score(data["question"], trace, snapshot)
        right = strict.score(data["question"], trace, snapshot)
        self.assertNotEqual(standard.version, strict.version)
        self.assertNotEqual(model.calls[0]["request"][0], model.calls[1]["request"][0])
        self.assertEqual(left["input_ref"], right["input_ref"])
        self.assertEqual(left["quality"], right["quality"])
        self.assertEqual(right["profile"], "qa-strict-v1")
        self.assertTrue(repairable(right))
        # A low score with a generation attribution is still not a memory candidate.
        model.output = diagnosis(data, cause="generation")
        self.assertFalse(repairable(strict.score(data["question"], trace, snapshot)))

    def test_strict_profile_preserves_a_valid_high_score_and_does_not_force_replay(self):
        data, trace, snapshot = fixture(answer="Friday")
        raw = diagnosis(data, cause="none")
        raw["claims"][0]["verdict"] = "supported"
        raw["process"]["faithfulness"]["score"] = 4
        raw["issues"] = []
        result = TrajectoryQualityScorer(Model(raw), profile="qa-strict-v1").score(data["question"], trace, snapshot)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["quality"], 1)
        self.assertFalse(repairable(result))

    def test_strict_audit_exports_the_prompt_actually_used_for_blind_review(self):
        data, trace, snapshot = fixture()
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "old", Path(tmp) / "strict"
            checkpoint = root / "seed-42/batches/0001/checkpoint.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text(json.dumps(dict(seed=42, batch=1, start=1, ids=["q"], maintenance=True,
                repairs=[dict(episode_id="q", diagnosis=dict(status="scored", quality=1, memory_related=False))])))
            run = root / "seed-42/stream/0001/common/run.json"
            run.parent.mkdir(parents=True)
            snapshot["retrieval"] = dict(query=dict(text=data["question"]))
            run.write_text(json.dumps(dict(snapshot=snapshot, trace=trace)))
            model = Model(catalog_diagnosis(data))
            report = rescore(root, out, {}, 1, model=model, profile="qa-strict-v1", episode_id="q")
            self.assertEqual(report["scorer_profile"], "qa-strict-v1")
            review = Path(tmp) / "review"
            export_review(out, review)
            rubric = json.loads((review / "rubric.json").read_text())
            self.assertEqual(rubric["profile"], "qa-strict-v1")
            self.assertEqual(rubric["text"], model.calls[0]["request"][0]["content"])

    def test_missing_evidence_field_reports_its_path_even_for_high_scores(self):
        data, _, _ = fixture()
        raw = catalog_diagnosis(data)
        raw["process"]["answer_relevance"].pop("evidence")
        before = deepcopy(raw)
        with self.assertRaisesRegex(ValueError, "process.answer_relevance.evidence: missing required field"):
            validate_qa(raw, data)
        self.assertEqual(raw, before)  # No fabricated evidence or rating changes.
        raw["process"]["answer_relevance"]["evidence"] = []
        with self.assertRaisesRegex(ValueError, "requires exact evidence"):
            validate_qa(raw, data)

    def test_nested_schema_errors_do_not_escape_as_bare_key_errors(self):
        data, _, _ = fixture()
        for section, field, path in (("objective_quality", "score", "objective_quality.score"),
                                     ("attribution", "evidence", "attribution.evidence")):
            raw = catalog_diagnosis(data)
            raw[section].pop(field)
            with self.assertRaisesRegex(ValueError, path + ": missing required field"):
                validate_qa(raw, data)
        raw = catalog_diagnosis(data)
        raw["claims"][0].pop("evidence")
        with self.assertRaisesRegex(ValueError, r"claims\[0\].evidence: missing required field"):
            validate_qa(raw, data)

    def test_question_date_arithmetic_has_a_separate_explicit_evidence_basis(self):
        data, _, _ = fixture(answer="March 15, 2023")
        data["question"] = "As of 2023/03/20, what did I do 5 days ago?"
        raw = diagnosis(data, cause="none")
        raw["objective_quality"]["evidence"] = [quote("question", "2023/03/20")]
        raw["process"]["faithfulness"]["score"] = 4
        raw["issues"] = []
        raw["claims"] = [dict(text="March 15, 2023", basis="question_derivation", verdict="supported",
                              evidence=[quote("question", "2023/03/20"), quote("question", "5 days ago")])]
        result = validate_qa(raw, data)
        self.assertEqual(result["claims"][0]["basis"], "question_derivation")
        self.assertFalse(result["memory_related"])
        # The same question is not evidence of what the user actually did.
        raw["claims"][0]["basis"] = "history"
        with self.assertRaisesRegex(ValueError, r"claims\[0\].evidence.*requires delivered factual evidence"):
            validate_qa(raw, data)
        raw["claims"][0]["basis"] = "delivered_context"
        with self.assertRaisesRegex(ValueError, "requires delivered factual evidence"):
            validate_qa(raw, data)
        raw["claims"][0]["basis"] = "question_derivation"
        raw["claims"][0]["evidence"] = [quote("memory:history:q:1", "Friday")]
        with self.assertRaisesRegex(ValueError, "requires question evidence"):
            validate_qa(raw, data)

    def test_missing_field_feedback_corrects_output_without_filling_it_in(self):
        data, trace, snapshot = fixture()
        invalid = catalog_diagnosis(data)
        invalid["process"]["answer_relevance"].pop("evidence")
        class RetryModel(Model):
            def complete(self, messages, **options):
                self.output = invalid if not self.calls else catalog_diagnosis(data)
                return super().complete(messages, **options)
        model = RetryModel(None)
        model.output_retry = dict(attempts=2, max_tokens=32768)
        result = TrajectoryQualityScorer(model, profile="qa-evidence-v2").score(data["question"], trace, snapshot)
        self.assertEqual(result["status"], "scored")
        self.assertIn("process.answer_relevance.evidence", model.calls[1]["request"][-1]["content"])
        self.assertNotIn("evidence", invalid["process"]["answer_relevance"])

    def test_catalog_round_trip_keeps_exact_source_offsets_and_does_not_mutate_output(self):
        data, _, _ = fixture()
        raw = catalog_diagnosis(data)
        before = deepcopy(raw)
        result = validate_qa(raw, data)
        self.assertEqual(raw, before)
        self.assertTrue(repairable(result))
        for item in result["attribution"]["evidence"]:
            self.assertEqual(item["quote"], sources(data)[item["source"]][item["start"]:item["end"]])
            self.assertIn(item["evidence_id"], evidence_catalog(data))

    def test_unknown_ids_and_paraphrases_still_fail_with_the_field_path(self):
        data, _, _ = fixture()
        raw = catalog_diagnosis(data)
        raw["process"]["faithfulness"]["evidence"] = ["E999999"]
        with self.assertRaisesRegex(ValueError, r"process.faithfulness.evidence\[0\].*unknown evidence ID"):
            validate_qa(raw, data)
        raw["process"]["faithfulness"]["evidence"] = [quote("answer", "paraphrase of the original")]
        with self.assertRaisesRegex(ValueError, r"process.faithfulness.evidence\[0\].*does not occur"):
            validate_qa(raw, data)

    def test_catalog_preserves_multiline_unicode_and_marks_factual_sources(self):
        data, _, _ = fixture()
        data["context"][0]["text"] = ("历史\n时间：周五，地点：Ａ栋。\n" * 80)
        catalog = evidence_catalog(data)
        for entry in catalog.values():
            self.assertLessEqual(len(entry["text"]), 320)
            self.assertEqual(entry["text"], sources(data)[entry["source"]][entry["start"]:entry["end"]])
        context = [entry for entry in catalog.values() if entry["source"] == "context:0"]
        self.assertGreater(len(context), 1)
        self.assertEqual(context[0]["end"] - context[1]["start"], 64)
        rendered = judge_input(data)
        self.assertNotIn("text", rendered["memory_units"][0])
        self.assertTrue(all(catalog[key]["source"].startswith("memory:history:") for key in rendered["factual_evidence_ids"]))

    def test_invalid_quote_retry_receives_feedback_without_changing_evidence_or_ratings(self):
        data, trace, snapshot = fixture()
        invalid = diagnosis(data)
        invalid["objective_quality"]["evidence"][0]["quote"] = "A model paraphrased this question"
        class RetryModel(Model):
            def complete(self, messages, **options):
                self.output = invalid if not self.calls else catalog_diagnosis(data)
                return super().complete(messages, **options)
        model = RetryModel(None)
        model.output_retry = dict(attempts=2, max_tokens=32768)
        result = TrajectoryQualityScorer(model, profile="qa-evidence-v2").score(data["question"], trace, snapshot)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(len(model.calls), 2)
        first, second = (row["request"] for row in model.calls)
        self.assertEqual(first, second[:2])
        self.assertIn("objective_quality.evidence[0]", second[-1]["content"])
        self.assertNotIn("A model paraphrased this question", json.dumps(second))
        self.assertIn("validation_feedback", result["output_attempts"][0])
        self.assertNotIn("GOLD SECRET", json.dumps(model.calls))

    def test_critical_failure_survives_high_average_and_legacy_gate_is_preserved(self):
        data, _, _ = fixture()
        result = validate_qa(diagnosis(data), data)
        self.assertEqual(result["quality"], 0.8125)
        self.assertEqual(result["critical_quality"], 0.25)
        self.assertTrue(repairable(result))
        self.assertEqual(result["attribution_status"], "hypothesis")
        legacy = dict(result)
        legacy.pop("selection_version")
        self.assertEqual(skip_reason(legacy), "quality_not_below_threshold")

    def test_low_score_does_not_automatically_imply_a_memory_cause(self):
        data, _, _ = fixture()
        for cause in ("generation", "retrieval_gap_or_unobserved", "unknown"):
            result = validate_qa(diagnosis(data, cause), data)
            self.assertFalse(result["memory_related"])
            self.assertEqual(skip_reason(result), "no_memory_attribution")

    def test_missing_rule_is_a_testable_hypothesis_not_forced_bad_rule(self):
        data, _, _ = fixture()
        raw = diagnosis(data, mode="missing_rule")
        raw["attribution"]["evidence"] = raw["attribution"]["evidence"][:2]
        self.assertTrue(repairable(validate_qa(raw, data)))

    def test_nonexistent_quotes_and_wrong_sources_are_rejected(self):
        data, _, _ = fixture()
        for evidence in ([quote("answer", "I checked everything")], [quote("question", "Monday")]):
            raw = diagnosis(data)
            raw["process"]["answer_relevance"]["evidence"] = evidence
            with self.assertRaisesRegex(ValueError, "does not occur"):
                validate_qa(raw, data)

    def test_high_scores_require_evidence_and_cannot_contradict_claim_checks(self):
        data, _, _ = fixture()
        raw = diagnosis(data)
        raw["process"]["evidence_use"]["evidence"] = []
        with self.assertRaisesRegex(ValueError, "exact evidence"):
            validate_qa(raw, data)
        raw = diagnosis(data)
        raw["process"]["faithfulness"]["score"] = 4
        with self.assertRaisesRegex(ValueError, "Contradicted"):
            validate_qa(raw, data)
        raw["claims"][0]["verdict"] = "unverifiable"
        with self.assertRaisesRegex(ValueError, "supported claims"):
            validate_qa(raw, data)

    def test_unverified_rule_ids_and_immutable_history_cannot_be_edit_targets(self):
        data, _, _ = fixture()
        for target in ("episode:never-delivered", "history:q:1"):
            raw = diagnosis(data)
            raw["attribution"]["rule_ids"] = [target]
            with self.assertRaisesRegex(ValueError, "procedural rules"):
                validate_qa(raw, data)

    def test_critical_issue_and_attribution_require_both_answer_and_history(self):
        data, _, _ = fixture()
        raw = diagnosis(data)
        raw["issues"] = []
        with self.assertRaisesRegex(ValueError, "critical issue"):
            validate_qa(raw, data)
        raw = diagnosis(data)
        raw["attribution"]["evidence"] = raw["attribution"]["evidence"][:1]
        with self.assertRaisesRegex(ValueError, "delivered history"):
            validate_qa(raw, data)

    def test_good_answer_and_inapplicable_temporal_axis(self):
        data, _, _ = fixture(answer="Friday")
        raw = diagnosis(data, cause="none")
        raw["claims"][0]["verdict"] = "supported"
        raw["process"]["faithfulness"]["score"] = 4
        raw["process"]["temporal_consistency"] = dict(score=None, justification="Not assessed", evidence=[])
        raw["issues"] = []
        result = validate_qa(raw, data)
        self.assertEqual(result["quality"], 1)
        self.assertEqual(result["observed_dimensions"], 3)
        self.assertEqual(skip_reason(result), "no_critical_qa_issue")

    def test_empty_output_is_unknown_not_a_fake_low_score(self):
        data, _, _ = fixture(answer="")
        raw = diagnosis(data, cause="unknown")
        raw.update(answer_type="empty", claim_coverage="not_applicable", claims=[], issues=[])
        raw["process"] = {name: dict(score=None, justification="No answer observed", evidence=[]) for name in DIMENSIONS}
        raw["attribution"]["evidence"] = []
        result = validate_qa(raw, data)
        self.assertIsNone(result["quality"])
        self.assertEqual(skip_reason(result), "process_unobservable")

    def test_abstention_does_not_automatically_earn_a_low_or_high_rating(self):
        data, trace, _ = fixture(answer="Insufficient information.")
        # Proper abstention when the delivered material cannot answer the question.
        trace["events"][0]["payload"]["messages"][0]["content"] = "I plan a trip."
        sparse = qa_input("What is my booking reference?", trace)
        raw = diagnosis(data, cause="none")
        raw["objective_quality"]["evidence"] = [quote("question", sparse["question"])]
        raw.update(answer_type="abstention", claim_coverage="not_applicable", claims=[], issues=[])
        for name in DIMENSIONS:
            raw["process"][name].update(score=None if name in {"temporal_consistency", "evidence_use"} else 4,
                                         evidence=[quote("context:0", "I plan a trip."), quote("answer", sparse["answer"])])
        raw["attribution"]["evidence"] = []
        self.assertEqual(validate_qa(raw, sparse)["quality"], 1)
        # A refusal despite usable history can have a critical evidence-use defect.
        raw = diagnosis(data, cause="none")
        raw.update(answer_type="abstention", claim_coverage="not_applicable", claims=[], issues=[])
        raw["process"]["faithfulness"]["score"] = 4
        result = validate_qa(raw, data)
        self.assertFalse(repairable(result))
        # Needless abstention is an evidence-use defect, independently of answer type.
        raw["process"]["evidence_use"]["score"] = 2
        raw["issues"] = [dict(dimension="evidence_use", explanation="Usable history was ignored",
                               evidence=[quote("answer", data["answer"]), quote("memory:history:q:1", "Friday")])]
        result = validate_qa(raw, data)
        self.assertEqual(result["critical_quality"], .5)
        self.assertFalse(result["memory_related"])

    def test_harness_added_rule_ids_are_recognized_and_demos_stay_immutable(self):
        data, trace, snapshot = fixture()
        prepared = snapshot["original_observation"]["prepared"]
        prepared["visible"]["U"][0]["id"] = "corrected-rule:1"
        prepared["spans"][0]["subject"] = "corrected-rule:1"
        self.assertEqual(qa_input(data["question"], trace, snapshot)["memory_units"][0]["kind"], "procedure")
        prepared["visible"]["U"][0]["id"] = "expel:demo:1"
        prepared["spans"][0]["subject"] = "expel:demo:1"
        self.assertEqual(qa_input(data["question"], trace, snapshot)["memory_units"][0]["kind"], "immutable_guidance")

    def test_qa_input_never_exports_native_metadata_or_undelivered_content(self):
        _, trace, snapshot = fixture()
        snapshot["native"] = dict(secret="UNDISPLAYED HISTORY")
        snapshot["original_observation"]["prepared"]["visible"]["U"][0]["native"] = dict(secret="SECRET NATIVE")
        data = qa_input("When?", trace, snapshot)
        for secret in ("GOLD SECRET", "PRIVATE STATE", "UNDISPLAYED HISTORY", "SECRET NATIVE"):
            self.assertNotIn(secret, json.dumps(data))
        self.assertEqual([u["kind"] for u in data["memory_units"]], ["procedure", "history"])
        snapshot["original_observation"]["prepared"]["payload"]["messages"][0]["content"] = "mismatched"
        self.assertFalse(qa_input("When?", trace, snapshot)["memory_identity_verified"])
        self.assertEqual(qa_input("When?", trace, snapshot)["memory_units"], [])

    def test_truncated_history_quotes_must_be_visible(self):
        data, trace, snapshot = fixture()
        snapshot["original_observation"]["prepared"]["spans"][1]["end"] -= 30
        truncated = qa_input(data["question"], trace, snapshot)
        with self.assertRaisesRegex(ValueError, "does not occur"):
            validate_qa(diagnosis(data), truncated)

    def test_new_profile_uses_snapshot_and_reports_invalid_output_as_unknown(self):
        data, trace, snapshot = fixture()
        model = Model(diagnosis(data))
        scorer = TrajectoryQualityScorer(model, profile="qa-evidence-v2")
        result = score_result(scorer, data["question"], dict(trace=trace, snapshot=snapshot))
        self.assertTrue(repairable(result))
        model.output["claims"][0]["evidence"][0]["quote"] = "fabricated"
        result = scorer.score(data["question"], trace, snapshot)
        self.assertEqual(result["status"], "judge_error")
        self.assertIsNone(result["quality"])
        self.assertFalse(repairable(result))

    def test_harness_passes_the_delivered_snapshot_and_enters_proposal_stage(self):
        data, trace, snapshot = fixture()
        state = restore_state(snapshot["original_observation"]["prepared"]["visible"])
        retrieval = retrieve_snapshot(CandidateBatch(Query("q", data["question"]), state.U, ref(state)), state.U, 2)
        captured = ContextPipeline().capture(retrieval, ContextSeed("", ""), ContextPolicy())
        scorer = TrajectoryQualityScorer(Model(diagnosis(data)), profile="qa-evidence-v2")
        with TemporaryDirectory() as tmp:
            harness = LongitudinalHarness(None, scorer, None, None, Path(tmp))
            initial = MemoryVersion(state)
            episode = dict(task=dict(id="q", question=data["question"]), before_ref=harness.archive.save(initial),
                           result=dict(snapshot=plain(captured), trace=trace, score=0))
            with patch.object(harness, "_repair", return_value=dict(status="noop")) as propose:
                after, receipts = harness.maintain([episode], initial, "maintenance")
            self.assertEqual(propose.call_count, 1)
            self.assertGreater(receipts[0]["diagnosis"]["quality"], .75)
            self.assertEqual(receipts[0]["status"], "noop")
            self.assertEqual(after, initial)

    def test_new_audit_is_read_only_resumable_and_profile_bound(self):
        data, trace, snapshot = fixture()
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "old", Path(tmp) / "new"
            checkpoint = root / "seed-42/batches/0001/checkpoint.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text(json.dumps(dict(seed=42, batch=1, start=1, ids=["q"], maintenance=True,
                repairs=[dict(episode_id="q", diagnosis=dict(status="scored", quality=0.875, memory_related=False))])))
            run = root / "seed-42/stream/0001/common/run.json"
            run.parent.mkdir(parents=True)
            snapshot["retrieval"] = dict(query=dict(text=data["question"]))
            run.write_text(json.dumps(dict(snapshot=snapshot, trace=trace)))
            before = run.read_bytes()
            model = Model(diagnosis(data))
            summary = rescore(root, out, {}, 1, model=model, profile="qa-evidence-v2")
            self.assertEqual(summary["before"]["eligible"], 0)
            self.assertEqual(summary["after"]["eligible"], 1)
            self.assertEqual(rescore(root, out, {}, 1, model=model, profile="qa-evidence-v2"), summary)
            self.assertEqual(len(model.calls), 1)
            self.assertEqual(run.read_bytes(), before)
            self.assertNotIn("GOLD SECRET", json.dumps(model.calls))
            review = Path(tmp) / "review"
            export_review(out, review)
            self.assertNotIn("critical_quality", (review / "cases.json").read_text())
            self.assertNotIn("GOLD SECRET", (review / "cases.json").read_text())
            labels = json.loads((review / "labels-template.json").read_text())
            empty_report = compare(review, review / "labels-template.json")
            self.assertIsNone(empty_report["axes"]["faithfulness"]["exact_agreement"])
            labels[0].update(scores={"objective_quality": 4, **{name: diagnosis(data)["process"][name]["score"] for name in DIMENSIONS}},
                             cause="procedural_memory", repairable=True)
            human = review / "human.json"
            human.write_text(json.dumps(labels))
            agreement = compare(review, human)
            self.assertEqual(agreement["axes"]["faithfulness"]["ordinal_mae"], 0)
            self.assertEqual(agreement["repairability"]["precision"], 1)
            labels[0]["repairable"] = False
            human.write_text(json.dumps(labels))
            self.assertEqual(compare(review, human)["repairability"]["precision"], 0)
            human.write_text(json.dumps(labels * 2))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                compare(review, human)
            with self.assertRaises(ValueError):
                rescore(root, out, {}, 1, model=model, profile="agent-v1")
