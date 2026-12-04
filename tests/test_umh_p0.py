"""Reproducible P0 experiments with optional durable evidence directories."""

import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from memory_harness.benchmark_native import read_json
from memory_harness.records import plain, publish_json, ref
from memory_harness.universal.backends import ExpeL, ReasoningBank, as_proposal
from memory_harness.universal.contracts import ContentChange, Task
from memory_harness.universal.controller import Diagnoser, Runtime, validate_finding
from memory_harness.universal.study import run_study
from memory_harness.universal.traces import (
    diagnosis_record, diagnostic_view, event_evidence, events_at, record_agent_input, verified_delivery,
)
from memory_harness.universal.validation import repair_pair, verify_operation
from test_universal import CheckedActionExecutor, FixtureEmbedding, FixtureModel


def citation(trace, kind, field, *, stream="memory", status="observed"):
    return event_evidence(stream, events_at(trace, stream, kind, status=status)[-1], field)


class DiagnosticFixture(FixtureModel):
    def __init__(self, decide):
        super().__init__()
        self.decide = decide

    def complete(self, messages, **options):
        super().complete(messages, **options)
        return json.dumps(self.decide(json.loads(messages[-1]["content"])))


class NoOnlineWrite(ReasoningBank):
    def learn(self, version, *args, **kwargs):
        return version, {}


class FixedOrder(NoOnlineWrite):
    def _rank(self, records, query, limit, *, history=False):
        return list(records)[:limit] if history else super()._rank(records, query, limit)


class MeasureP0(unittest.TestCase):
    def workspace(self, name):
        if evidence := os.getenv("UMH_P0_EVIDENCE"):
            root = Path(evidence) / name
            root.mkdir(parents=True, exist_ok=False)
            return root
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def study(self, root, backend, diagnosis, learning, guard, final, *, executor=None, **options):
        stage = []

        def grade(task, answer):
            if task.id != final.id:
                self.assertEqual(options.get("expel_feedback"), "oracle")
            else:
                self.assertEqual(stage[-1], "held-out")
                self.assertTrue((root / "gold-free-validation.json").is_file())
                self.assertTrue((root / "frozen-heads.json").is_file())
            return int(answer == "dog")

        judge = Mock(side_effect=grade, model=None)
        report = run_study(root, learning, [final], Runtime(backend, FixtureModel(), executor=executor),
            Diagnoser(DiagnosticFixture(diagnosis)), judge, every=len(learning), seeds=(42,),
            replay_seeds=(42, 43), guard=[guard], progress=lambda *args: stage.append(args[2]), **options)
        publish_json(root / "judge-calls.json", [call.args[0].id for call in judge.call_args_list])
        return report, [call.args[0].id for call in judge.call_args_list]

    @staticmethod
    def window(report):
        return next(row["maintenance"] for row in report["cycles"] if row["maintenance"])

    def test_a_recall_repair_preserves_guard(self):
        root = self.workspace("a-recall")
        baseline = Task("proposal", "Which pet was adopted by Riley?", (
            "Session A: Unrelated schedule.", "Session B: Riley adopted a pet. Answer marker for pet is dog."))
        guard = Task("guard", "Which cat eats fish?", ("Session C: The cat eats fish.",))
        final = Task("final", "Which pet answer marker is found in the last story?", (
            "Session D: Unrelated forecast.", "Session E: Answer marker for pet is dog."))

        def diagnosis(view):
            self.assertEqual(view["task"]["id"], baseline.id)
            recall = view["recall_audit"]["omissions"][0]
            self.assertEqual(view["agent_trajectory"]["coverage"]["memory_context"], "observed")
            self.assertNotIn(recall["id"], view["delivered"])
            return dict(route="recall", reason="The audit record is missing from native recall.",
                        evidence=[dict(id=recall["id"], quote="Riley adopted a pet.")],
                        trace_evidence=[citation(view, "retrieval_result", "candidate_ids")], change=None)

        backend = FixedOrder(root / "native", FixtureEmbedding(), FixtureModel(), top_n=1)
        report, calls = self.study(root, backend, diagnosis, [baseline], guard, final, modes=("native", "system"))
        maintenance = self.window(report)
        candidate = maintenance["proposals"][0]
        self.assertEqual(maintenance["diagnoses"][0]["failure_type"], "Retrieval Failure")
        self.assertEqual(candidate["status"], "accepted")
        self.assertEqual([x["status"] for x in candidate["repair_replay"]], ["repaired", "repaired"])
        self.assertEqual([x["status"] for x in candidate["guard_checks"]], ["pass", "pass"])
        for pair in candidate["repair_replay"]:
            first, second = [read_json(root / pair[key])["value"] for key in ("baseline_ref", "candidate_ref")]
            self.assertEqual((first["task_id"], first["seed"]), (second["task_id"], second["seed"]))
            self.assertNotEqual(first["version_ref"], second["version_ref"])
            self.assertEqual((first["answer"], second["answer"]), ("unknown", "dog"))
        self.assertEqual(calls, ["final", "final"])

    def test_b_delivery_repair_and_rejection(self):
        root = self.workspace("b-delivery")
        learning = [Task(f"proposal-{i}", f"Which pet has the answer marker in conversation {i}?", (
            f"Session {i}: " + "pet answer marker conversation " * 20,
            f"Session {i}: Answer marker for pet is dog.")) for i in (1, 2)]
        guard = Task("guard", "Which owl flies at night?", ("Session C: This owl flies at night.",))
        final = Task("final", "Which pet answer marker is in the future conversation?", (
            "Session F: " + "pet answer marker conversation " * 20, "Session G: Answer marker for pet is dog."))

        def diagnosis(view):
            self.assertIn(view["task"]["id"], {t.id for t in learning})
            target = view["candidates"][1]["id"]
            return dict(route="delivery", reason="Budget cut the quoted passage.",
                evidence=[dict(id=target, quote="Answer marker for pet is dog.")],
                trace_evidence=[citation(view, kind, field) for kind, field in (
                    ("retrieval_result", "candidate_ids"), ("ranking_result", "selected_ids"),
                    ("filtering_result", "output"), ("memory_delivery", "selected_ids"),
                )], change=None)

        backend = FixedOrder(root / "native", FixtureEmbedding(), FixtureModel())
        report, calls = self.study(root, backend, diagnosis, learning, guard, final, memory_chars=80)
        maintenance = self.window(report)
        candidates = {p["operation"]["after"]: p for p in maintenance["proposals"]}
        self.assertEqual(candidates["fit-complete"]["status"], "accepted")
        self.assertEqual(candidates["query-rerank"]["status"], "rejected")
        self.assertEqual(candidates["query-rerank"]["guard_checks"], [])
        self.assertIn(candidates["query-rerank"]["version_ref"], maintenance["transactions"]["rolled_back"])
        self.assertEqual(calls, ["final", "final"])

    def test_c_agent_tool_failure_stops_memory_intervention(self):
        root = self.workspace("c-agent")
        proposal = Task("proposal", "Which pet likes the park?", ("Session A: The pet likes the park.",))
        guard = Task("guard", "Which owl flies at night?", ("Session C: The owl flies at night.",))
        final = Task("final", "Which dog plays fetch?", ("Session D: The dog plays fetch.",))

        class ToolExecutor:
            mode = "controlled-tool-agent"

            def execute(self, task, prepared, seed, agent, memory):
                record_agent_input(prepared, prepared.payload["messages"], memory, agent)
                if task.id == "proposal":
                    call = agent.add("tool_call", source="fixture executor", input={"numerator": 1, "denominator": 0})
                    try:
                        return dict(answer=str(1 / 0))
                    except ZeroDivisionError as err:
                        agent.add("tool_result", source="fixture executor", status="failed",
                                  output=dict(call=call, error=str(err)))
                        raise RuntimeError("Tool execution failed") from err
                return dict(answer="dog")

        def diagnosis(view):
            return dict(route="agent", reason="The tool received a zero denominator after memory delivery.",
                        evidence=[], change=None, trace_evidence=[
                            citation(view, "tool_call", "input", stream="agent"),
                            citation(view, "tool_result", "output", stream="agent", status="failed")])

        backend = NoOnlineWrite(root / "native", FixtureEmbedding(), FixtureModel())
        report, calls = self.study(root, backend, diagnosis, [proposal], guard, final, executor=ToolExecutor())
        maintenance = self.window(report)
        self.assertEqual(maintenance["diagnoses"][0]["failure_type"], "Agent Execution Failure")
        self.assertEqual(maintenance["proposals"], [])
        self.assertIsNone(maintenance["transactions"]["committed"])
        self.assertEqual(calls, ["final", "final"])

    def test_d_expel_gold_free_and_explicit_oracle(self):
        proposal = Task("proposal", "Which pet likes the park?", ("Session A: The pet likes the park. Check the speaker.",))
        guard = Task("guard", "Which owl flies at night?", ("Session C: The owl flies at night.",))
        final = Task("final", "Which dog plays fetch?", ("Session D: Answer marker for pet is dog.",))
        lesson = "Verify the speaker before using a memory."
        executor = CheckedActionExecutor(lesson)

        def diagnosis(view):
            return dict(route="content", reason="Add a missing speaker check.",
                        evidence=[dict(id="history:proposal:0", quote="Check the speaker.")],
                        behavior_check_id=executor.check_id,
                        trace_evidence=[citation(view, "memory_delivery", "selected_ids"),
                                        citation(view, "behavior_check", "output", stream="agent")],
                        change=dict(action="add", target=None, text=lesson))

        for feedback in ("disabled", "oracle"):
            with self.subTest(feedback=feedback):
                root = self.workspace("d-expel-" + feedback)
                backend = ExpeL(root / "native", FixtureEmbedding(), FixtureModel(), native_retries=0)
                backend.learn = Mock(wraps=backend.learn)
                report, calls = self.study(root, backend, diagnosis, [proposal], guard, final,
                                           expel_feedback=feedback, executor=executor)
                self.assertEqual(report["validation_mode"], "gold-free")
                self.assertEqual(report["oracle_feedback_enabled"], feedback == "oracle")
                self.assertEqual(calls, (["proposal", "proposal"] if feedback == "oracle" else []) + ["final", "final"])
                self.assertEqual(backend.learn.call_count, 2 if feedback == "oracle" else 0)
                self.assertEqual(self.window(report)["proposals"][0]["status"], "accepted")


class BoundaryValidation(unittest.TestCase):
    def test_failure_routes_follow_retrieval_ranking_and_delivery_boundaries(self):
        task = Task("p", "Which pet has the answer marker in Riley's notes?", (
            "Session A: " + "Old notes " * 30, "Session B: Riley's answer marker for pet is dog."))
        target = dict(id="history:p:1", quote="answer marker for pet is dog.")
        with TemporaryDirectory() as root:
            backend = FixedOrder(root, FixtureEmbedding(), FixtureModel())
            runtime = Runtime(backend, FixtureModel())
            base = replace(backend.initial, policy=replace(backend.initial.policy, memory_chars=80))
            delivery = plain(runtime.run(base, task, 42))
            # Fixture an observed selector that excludes the target before budget filtering.
            ranking = plain(delivery)
            rank = events_at(ranking, "memory", "ranking_result")[-1]
            filtering = events_at(ranking, "memory", "filtering_result")[-1]
            rank["selected_ids"].remove(target["id"])
            filtering["candidate_ids"].remove(target["id"])
            self.assertIn(target["id"], rank["candidate_ids"])
            backend.top_n = 1
            recall = plain(runtime.run(base, task, 42))

        kinds = {"recall": "Retrieval Failure", "ranking": "Ranking Failure", "delivery": "Delivery Failure"}
        for actual, trace in (("recall", recall), ("ranking", ranking), ("delivery", delivery)):
            for claimed in kinds:
                with self.subTest(actual=actual, claimed=claimed):
                    finding = dict(route=claimed, reason="The target evidence was lost.", evidence=[target], change=None)
                    if actual == claimed:
                        self.assertEqual(diagnosis_record(validate_finding(finding, trace), trace)["failure_type"],
                                         kinds[actual])
                    else:
                        with self.assertRaises(ValueError):
                            validate_finding(finding, trace)
        # A true field value from an earlier, ineffective ranking result cannot substantiate a diagnosis.
        old = plain(rank)
        old["event_id"] = "earlier-ranking"
        delivery["memory_trace"]["events"].insert(0, old)
        finding = dict(route="ranking", reason="Wrong boundary cited.", evidence=[target], change=None,
                       trace_evidence=[event_evidence("memory", old, "selected_ids"),
                           citation(delivery, "retrieval_result", "candidate_ids"),
                           citation(delivery, "filtering_result", "selected_ids"),
                           citation(delivery, "memory_delivery", "selected_ids")])
        with self.assertRaisesRegex(ValueError, "non-effective"):
            validate_finding(finding, delivery)

    def test_retrieval_repair_requires_full_payload_after_filtering(self):
        task = Task("p", "Which pet has the answer marker in Riley's notes?", (
            "Session A: unrelated.", "Session B: Riley's answer marker for pet is dog. " + "Later details. " * 20))
        target = dict(id="history:p:1", quote="answer marker for pet is dog.")
        finding = dict(route="recall", evidence=[target])
        with TemporaryDirectory() as root:
            backend = FixedOrder(root, FixtureEmbedding(), FixtureModel(), top_n=1)
            runtime = Runtime(backend, FixtureModel())
            base = backend.initial
            baseline = runtime.run(base, task, 42)
            backend.top_n = 2
            complete = plain(runtime.run(base, task, 42))
            short = runtime.run(replace(base, policy=replace(base.policy, memory_chars=80)), task, 42)
            dropped = runtime.run(replace(base, delivery="fit-complete",
                                           policy=replace(base.policy, memory_chars=80)), task, 42)
            self.assertEqual(repair_pair(finding, baseline, complete, {}, None)["status"], "repaired")
            for trace, filter_passed in ((short, True), (dropped, False)):
                result = repair_pair(finding, baseline, trace, {}, None)
                self.assertEqual(result["status"], "failed")
                self.assertTrue(result["repair_checks"]["target_evidence_recovered"])
                self.assertEqual(result["repair_checks"]["target_survives_filtering"], filter_passed)
                self.assertFalse(result["repair_checks"]["full_evidence_at_agent_input"])
            events_at(complete, "memory", "memory_delivery")[-1]["input"] = None
            complete.pop("events")
            self.assertEqual(repair_pair(finding, baseline, complete, {}, None)["status"], "inconclusive")

    def test_custom_executor_cannot_certify_delivery_with_only_ids_or_wrong_payload(self):
        class IdOnly:
            mode = "id-only"

            def execute(self, task, prepared, seed, agent, memory):
                ids = [u.id for u in prepared.visible.U]
                event = memory.add("memory_delivery", source="fixture", selected_ids=ids,
                                   output=dict(payload_ref=ref(prepared.payload), spans=plain(prepared.spans)))
                agent.add("memory_context", source="fixture", selected_ids=ids, output=dict(memory_event=event))
                return {"answer": "dog"}

        class WrongPayload(IdOnly):
            def execute(self, task, prepared, seed, agent, memory):
                record_agent_input(prepared, [{"role": "user", "content": "Unrelated text."}], memory, agent)
                return {"answer": "dog"}

        with TemporaryDirectory() as root:
            backend = FixedOrder(root, FixtureEmbedding(), FixtureModel())
            task = Task("p", "Which pet likes the park?", ("Session A: The pet likes the park.",))
            for executor in (IdOnly(), WrongPayload()):
                with self.subTest(executor=type(executor).__name__):
                    trace = Runtime(backend, None, executor=executor).run(backend.initial, task, 42)
                    self.assertIsNone(verified_delivery(trace))
            model_trace = plain(Runtime(backend, FixtureModel()).run(backend.initial, task, 42))
            self.assertEqual(verified_delivery(model_trace), model_trace["delivered"])
            # Pre-fix v3 model traces held this exact request in the legacy event.
            events_at(model_trace, "memory", "memory_delivery")[-1]["input"] = None
            self.assertEqual(verified_delivery(model_trace), model_trace["delivered"])

    def test_add_requires_action_fault_persisted_content_and_behavior_change(self):
        lesson = "Verify the speaker before using a memory."
        task = Task("p", "Which speaker adopted the pet?", ("Session A: Check the speaker for the adopted pet.",))
        with TemporaryDirectory() as root:
            backend = FixedOrder(root, FixtureEmbedding(), FixtureModel())
            base = backend.initial
            proposed = as_proposal(base, ContentChange("add", lesson, ("history:p:0",), "speaker", ref(base)))
            candidate, receipt = backend.apply_operation(base, task, proposed)
            operation = dict(type="memory-operation", operation_result=plain(receipt))
            self.assertTrue(verify_operation(backend, base, candidate, operation))
            self.assertFalse(verify_operation(backend, base, base, operation))
            wrong = plain(operation)
            wrong["operation_result"]["operation"]["values"]["Content"] = "Check something else."
            self.assertFalse(verify_operation(backend, base, candidate, wrong))
            executor = CheckedActionExecutor(lesson)
            runtime = Runtime(backend, None, executor=executor)
            left, right = (plain(runtime.run(state, task, 42)) for state in (base, candidate))

        finding = dict(route="content", evidence=[dict(id="history:p:0", quote="Check the speaker")])
        id_only = repair_pair(finding, left, right, operation, True)
        self.assertTrue(id_only["repair_checks"]["changed_content_at_delivery"])
        self.assertEqual(id_only["status"], "inconclusive")
        finding["behavior_check_id"] = executor.check_id
        self.assertEqual(repair_pair(finding, left, right, operation, True)["status"], "repaired")
        self.assertEqual(repair_pair(finding, left, right, operation, None)["status"], "inconclusive")
        for disabled in ("unavailable", "missing"):
            unavailable = plain(left)
            check = events_at(unavailable, "agent", "behavior_check")[-1]
            if disabled == "unavailable":
                check["status"] = "unavailable"
            else:
                unavailable["agent_trajectory"]["events"].remove(check)
            self.assertEqual(repair_pair(finding, unavailable, right, operation, True)["status"], "inconclusive")
        unchanged = plain(right)
        events_at(unchanged, "agent", "behavior_check")[-1]["output"]["passed"] = False
        self.assertEqual(repair_pair(finding, left, unchanged, operation, True)["status"], "failed")

    def test_citations_reject_forged_fields_streams_and_unavailable_events(self):
        with TemporaryDirectory() as root:
            runtime = Runtime(FixedOrder(root, FixtureEmbedding(), FixtureModel()), FixtureModel())
            task = Task("p", "Which pet likes the park?", ("Session A: The pet likes the park." + "X" * 3000,))
            trace = runtime.run(runtime.backend.initial, task, 42)
        view = diagnostic_view(trace)
        self.assertEqual(view["candidates"][0]["fields"]["Content"]["original_chars"], len(task.history[0]))
        self.assertTrue(view["candidates"][0]["fields"]["Content"]["truncated"])
        self.assertEqual(view["agent_trajectory"]["coverage"]["tool_call"], "unavailable")
        good = citation(view, "retrieval_result", "candidate_ids")
        unavailable = citation(view, "candidate_generation", "status", status="unavailable")
        finding = dict(route="unknown", reason="No confirmed failure.", evidence=[], change=None)
        self.assertEqual(validate_finding(dict(finding, trace_evidence=[good]), trace)["trace_evidence"], [good])
        for bad in (dict(good, event_id="invented"), dict(good, stream="agent"),
                    dict(good, event_type="storage_read"), dict(good, value=[]), unavailable):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "citation"):
                validate_finding(dict(finding, trace_evidence=[bad]), trace)

    def test_answer_change_alone_does_not_repair_delivery(self):
        with TemporaryDirectory() as root:
            backend = FixedOrder(root, FixtureEmbedding(), FixtureModel())
            runtime = Runtime(backend, FixtureModel())
            task = Task("p", "Which pet has the answer marker?", (
                "Session A: " + "Old notes " * 30, "Session B: Answer marker for pet is dog."))
            base = replace(backend.initial, policy=replace(backend.initial.policy, memory_chars=80))
            left = runtime.run(base, task, 42)
            finding = validate_finding(dict(route="delivery", reason="The context budget cut the evidence.",
                evidence=[dict(id="history:p:1", quote="Answer marker for pet is dog.")], change=None), left)
            self.assertEqual(repair_pair(finding, left, dict(left, answer="dog"), {}, None)["status"], "failed")
            right = runtime.run(replace(base, delivery="fit-complete"), task, 42)
            self.assertEqual(repair_pair(finding, left, right, {}, None)["status"], "repaired")

    def test_older_registrations_are_untouched(self):
        for protocol in ("universal-memory-harness-v2", "universal-memory-harness-v3"):
            with self.subTest(protocol=protocol), TemporaryDirectory() as root:
                self.check_old_registration(root, protocol)

    def check_old_registration(self, root, protocol):
        path = Path(root)
        previous = {"protocol": protocol}
        publish_json(path / "registration.json", previous)
        backend = FixedOrder(path / "native", FixtureEmbedding(), FixtureModel())
        with self.assertRaisesRegex(ValueError, "different protocol"):
            run_study(path, [Task("p", "Proposal", ())], [Task("f", "Final", ())],
                Runtime(backend, FixtureModel()), Mock(), Mock(), every=1, modes=("native",))
        self.assertEqual(read_json(path / "registration.json"), previous)
        self.assertFalse((path / "versions").exists())
