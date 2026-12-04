import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_harness.core import Adapter, Kind, Operation, Scope, Status
from memory_harness.maintenance_memory import MemoryArchive
from memory_harness.records import Query, ref
from memory_harness.universal.backends import ReasoningBank, ExpeL
from memory_harness.universal.contracts import OperationProposal, Support, Task
from memory_harness.universal.native_stores import Mem0, OpenViking
from test_universal import CheckedActionExecutor, FixtureEmbedding, FixtureModel


class AdapterConformance(unittest.TestCase):
    def exercise(self, adapter, *, native):
        self.assertIsInstance(adapter, Adapter)
        before = adapter.snapshot(adapter.initial)
        manifest = adapter.discover_capabilities()
        self.assertEqual(manifest.features["structural.LINK"].status, Support.UNSUPPORTED)
        self.assertEqual(manifest.features["content.ADD"].status, Support.UNVERIFIED)
        task = Task("t", "Check the speaker and pet.", ("Session one\nI adopted a pet dog.",))
        def apply(state, kind, key, text=None):
            op = Operation(kind, Scope.UNIT, (key,), {"Content": text} if text else {})
            return adapter.apply_operation(state, task, OperationProposal(op, ("source",), "test", ref(state)))
        result, added = apply(before, Kind.ADD, "lesson", "Check the speaker before answering.")
        self.assertEqual(added.status, Status.APPLIED, added.detail)
        self.assertTrue(adapter.discover_capabilities().supports("content.ADD"))
        key = added.native["target"]
        archive = MemoryArchive(adapter.workspace / "archive", partitioned=True)
        restored = adapter.restore(archive.read(archive.save(result)))
        active = adapter.commit(restored)
        self.assertIn(key, [u.id for u in adapter.read_state(active).U])
        self.assertEqual(adapter.read_state(before).U, ())
        if native:
            self.assertIsNotNone(active.native_snapshot)
            self.assertNotEqual(before.native_snapshot["namespace"], active.native_snapshot["namespace"])
            self.assertTrue(adapter.discover_capabilities().supports("versioning.restore"))
        changed, update = apply(active, Kind.UPDATE, key, "Verify the speaker before selecting the pet.")
        self.assertEqual(update.status, Status.APPLIED, update.detail)
        restored = adapter.rollback(active, changed)
        self.assertEqual(restored, active)
        self.assertEqual(adapter.read_state(active).U[0].fields["Content"], added.native["after"])
        excluded, deletion = apply(active, Kind.DELETE, key)
        if isinstance(adapter, ExpeL):
            self.assertEqual(deletion.status, Status.UNSUPPORTED)
        else:
            self.assertEqual(deletion.status, Status.APPLIED, deletion.detail)
            self.assertEqual(adapter.read_state(excluded).U, ())
            self.assertNotEqual(active.state, excluded.state)
        self.assertTrue(adapter.observe(active, task, Query(task.id, task.question)).units)

    def test_repository_adapters(self):
        with TemporaryDirectory() as root:
            for backend in (ReasoningBank, ExpeL):
                self.exercise(backend(Path(root) / backend.__name__, FixtureEmbedding(), FixtureModel()), native=False)

    @unittest.skipUnless(os.getenv("UMH_TEST_NATIVE") == "1", "requires Mem0")
    def test_mem0_persistence(self):
        with TemporaryDirectory() as root:
            self.exercise(Mem0({}, FixtureEmbedding(), workspace=root), native=True)

    @unittest.skipUnless(os.getenv("UMH_TEST_OPENVIKING"), "requires OpenViking")
    def test_viking_persistence(self):
        with TemporaryDirectory() as root:
            adapter = OpenViking({"endpoint": os.environ["UMH_TEST_OPENVIKING"]}, workspace=root)
            try:
                self.exercise(adapter, native=True)
            finally:
                adapter.close()


class ObservationConformance(unittest.TestCase):
    def test_native_boundary_failures_retain_evidence(self):
        from memory_harness.universal.controller import Runtime
        from memory_harness.universal.native_stores import OpenVikingWorkspace
        from memory_harness.universal.traces import diagnosis_record

        class FailedWrite(ReasoningBank):
            def observe(self, version, task, query):
                OpenVikingWorkspace._check_write(result)

        task = Task("failed", "Find the source", ("Session one",))
        with TemporaryDirectory() as root:
            backend = FailedWrite(root, FixtureEmbedding(), FixtureModel())
            for result, failure in (
                ({"vector_status": "timeout"}, "Indexing Failure"),
                ({"conflicts": 1}, "Storage Failure"),
            ):
                with self.subTest(failure=failure):
                    trace = Runtime(backend, FixtureModel()).run(backend.initial, task, 42)
                    finding = dict(route="unknown", reason=trace["error"], evidence=[], change=None)
                    diagnosis = diagnosis_record(finding, trace)
                    self.assertEqual(diagnosis["failure_type"], failure)
                    event = trace["memory_trace"]["events"][-1]
                    self.assertEqual(diagnosis["related_trace_events"], [event["event_id"]])

    def test_trace_audit_and_unobservable_execution(self):
        from memory_harness.universal.controller import Runtime, validate_finding
        from memory_harness.universal.traces import diagnosis_record

        class NarrowRecall(ReasoningBank):
            def _rank(self, records, query, limit, *, history=False):
                return list(records)[:1] if history else []

        with TemporaryDirectory() as root:
            backend = NarrowRecall(root, FixtureEmbedding(), FixtureModel())
            task = Task("audit", "Which adopted pet dog did Riley choose?",
                        ("Session one\nUnrelated schedule.", "Session two\nRiley adopted a pet dog."))
            trace = Runtime(backend, FixtureModel()).run(backend.initial, task, 42)
        self.assertEqual(trace["agent_trajectory"]["mode"], "single-turn-qa")
        self.assertEqual(trace["agent_trajectory"]["coverage"]["tool_call"], "unavailable")
        self.assertIsNone(trace["trajectory_scores"]["memory_utilization"]["value"])
        omitted = trace["recall_audit"]["omissions"][0]
        finding = dict(route="recall", reason="An audit candidate is missing.", change=None,
                       evidence=[dict(id=omitted["id"], quote="Riley adopted a pet dog.")])
        diagnosed = diagnosis_record(validate_finding(finding, trace), trace)
        self.assertEqual(diagnosed["failure_type"], "Retrieval Failure")
        self.assertTrue(diagnosed["related_trace_events"])
        self.assertEqual(diagnosed["confidence"], "hypothesis")

    def test_injectable_executor_records_real_actions(self):
        from memory_harness.universal.controller import Runtime

        class Executor:
            mode = "test-tool-agent"
            def execute(self, task, prepared, seed, agent, memory):
                def add(a, b):
                    return a + b
                ids = [u.id for u in prepared.visible.U]
                agent.add("agent_action", source="executor", input="add")
                call = agent.add("tool_call", source="executor", input=[2, 3])
                answer = add(2, 3)
                agent.add("tool_result", source="executor", output=dict(call=call, answer=answer))
                return dict(answer=str(answer), memory_use=ids)

        with TemporaryDirectory() as root:
            backend = ReasoningBank(root, FixtureEmbedding(), FixtureModel())
            trace = Runtime(backend, None, executor=Executor()).run(
                backend.initial, Task("tool", "Add values", ("Session tool",)), 42)
        self.assertEqual(trace["answer"], "5")
        self.assertEqual(trace["agent_trajectory"]["coverage"]["tool_result"], "observed")


class NativeSystemConformance(AdapterConformance):
    def exercise(self, adapter, *, native):
        from memory_harness.universal.contracts import SystemOperation

        before = adapter.snapshot(adapter.initial)
        if isinstance(adapter, ExpeL):
            from dataclasses import replace
            attempts = [adapter.pool.save(dict(score=1, demonstration="Check the speaker for pet dog.",
                demonstration_format="trajectory", history_keys=[f"background-{i}"], task_key=f"case-{i}",
                question="Which pet dog was adopted?")) for i in range(2)]
            before = replace(before, state=replace(before.state, native={**before.state.native, "attempts": attempts}))
        task = Task("settings", "Which pet dog was adopted?", ("Session dog\nI adopted a pet dog.",))
        option = adapter.system_options(before, "retrieval", task.id)[0]
        after, receipt = adapter.apply_system_operation(before, option, task)
        self.assertEqual(receipt.status, Status.APPLIED, receipt.detail)
        self.assertTrue(adapter.discover_capabilities().supports("system.retrieval"))
        self.assertEqual(receipt.native["trace"]["native_settings"][option.parameter], option.value)
        restored = adapter.commit(after)
        query = Query(task.id, task.question)
        self.assertEqual(adapter.observe(restored, task, query).events[-1]["native_settings"][option.parameter],
                         option.value)
        self.assertIsNone(before.configuration)
        if native:
            self.assertNotEqual(before.native_snapshot, after.native_snapshot)
        self.assertEqual(adapter.rollback(before, after), before)
        _, unsupported = adapter.apply_system_operation(
            before, SystemOperation("index", "index_type", "new", ref(before)), task)
        self.assertEqual(unsupported.status, Status.UNSUPPORTED)


class IndependentValidation(unittest.TestCase):
    def test_native_system_candidate_replays_and_commits(self):
        from memory_harness.universal.controller import Runtime
        from memory_harness.universal.study import run_study

        class NarrowRecall(ReasoningBank):
            def _rank(self, records, query, limit, *, history=False):
                return list(records)[:1] if history else []

        def task(key):
            return Task(key, f"Which pet was adopted by Riley in {key}?", (
                f"Session {key}: Unrelated schedule.",
                f"Session {key}: Riley adopted a pet. Answer marker for pet is dog.",
            ))

        def diagnose(task, trace, seed):
            self.assertEqual(task.id, "proposal")
            omitted = trace["recall_audit"]["omissions"][0]
            return dict(route="recall", reason="The audit surfaced the omitted evidence.",
                        evidence=[dict(id=omitted["id"], quote="Riley adopted a pet.")], change=None)

        with TemporaryDirectory() as root:
            out = Path(root)
            backend = NarrowRecall(out / "native", FixtureEmbedding(), FixtureModel(), top_n=1)
            report = run_study(out, [task("proposal")], [task("final")], Runtime(backend, FixtureModel()),
                diagnose, lambda _, answer: int(answer == "dog"), every=1, seeds=(42,),
                replay_seeds=(42, 43), modes=("native", "system"), guard=[task("guard")])
            run = next(c for c in report["cycles"] if c["arm"] == "system")
            proposal = run["maintenance"]["proposals"][0]
            self.assertEqual(proposal["status"], "accepted")
            self.assertEqual(proposal["operation"]["type"], "system-operation")
            self.assertEqual(report["paired"]["system"]["42"]["wins"], 1)
            version = MemoryArchive(out / "versions", partitioned=True).read(run["after_ref"])
            self.assertEqual(version.configuration, {"recall_strategy": "query-overlap-v1"})

    def test_guard_never_enters_diagnosis_and_missing_guard_rejects(self):
        from memory_harness.universal.controller import Controller, Runtime

        with TemporaryDirectory() as root:
            adapter = ReasoningBank(root, FixtureEmbedding(), FixtureModel())
            initial = adapter.initial
            executor = CheckedActionExecutor("Verify the speaker first.")
            runtime = Runtime(adapter, None, executor=executor)
            proposal = Task("p", "Which speaker adopted the pet?", ("Session one: Verify speaker for the adopted pet.",))
            guard = Task("g", "Which pet likes exercise?", ("Session two: The pet likes exercise.",))
            trace = runtime.run(initial, proposal, 1)
            def doctor(task, *_):
                self.assertEqual(task.id, "p")
                return dict(route="content", reason="A reusable check is missing",
                            evidence=[dict(id="history:p:0", quote="Verify speaker")],
                            behavior_check_id=executor.check_id,
                            change=dict(action="add", target=None, text="Verify the speaker first."))
            seen = []
            def replay(version, task, seed, phase):
                self.assertEqual(task.id, "g" if phase == "guard" else "p")
                if phase == "guard":
                    seen.append(seed)
                observed = runtime.run(version, task, seed, audit=not (phase == "guard" and seed == 2))
                return dict(ref=ref([task.id, seed, version]), trace=observed)

            after, report = Controller(runtime, doctor).maintain(
                initial, [(proposal, trace)], 1, mode="full", replay_seeds=(1, 2),
                save=ref, replay=replay, guard=[guard])
            self.assertEqual(after, initial)
            self.assertEqual(report["validation_scope"], "independent_guard")
            self.assertEqual(report["proposals"][0]["guard_checks"][1]["status"], "inconclusive")
            self.assertEqual(seen, [1, 1, 2, 2])

    def test_split_checks_guard_leakage(self):
        from memory_harness.universal.study import validate_study

        proposal = Task("p", "Proposal question", ("shared history",))
        guard = Task("g", "Guard question", ("shared history",))
        final = Task("f", "Final question", ("isolated history",))
        with self.assertRaisesRegex(ValueError, "shares questions or history"):
            validate_study([proposal], [final], 1, (1,), (1,), ("native", "full"), guard=[guard])
