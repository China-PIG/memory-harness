import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from memory_harness.benchmark_native import read_json
from memory_harness.maintenance_memory import MemoryArchive
from memory_harness.records import ContextPolicy, Query, ref
from memory_harness.universal.backends import ExpeL, ReasoningBank, content
from memory_harness.universal.contracts import ContentChange, Task
from memory_harness.universal.controller import Controller, Runtime, pairs_summary, validate_finding
from memory_harness.universal.native_stores import Mem0, OpenViking
from memory_harness.universal.study import run_study, validate_study
from memory_harness.universal.traces import record_agent_input


class FixtureEmbedding:
    model = "test-word-vector"
    endpoint = "deterministic-test"
    dimensions = 7

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        terms = ("pet", "dog", "color", "blue", "verify", "check")
        return [[1 + sum(w in text.casefold() for w in terms) * 0.01,
                 *(5 if w in text.casefold() else 0 for w in terms)] for text in texts]


class FixtureModel:
    config = SimpleNamespace(max_tokens=256)

    def __init__(self):
        self.calls = []

    def with_seed(self, seed):
        return self

    def complete(self, messages, **options):
        self.calls.append(dict(id=f"call:{id(self)}:{len(self.calls)}", request=dict(messages=messages)))
        if "Self-assess" in messages[0]["content"]:
            return '{"outcome":"success","memory_items":["Check the date first."]}'
        prompt = messages[-1]["content"]
        return "dog" if "Answer marker for pet is dog." in prompt else "unknown"


class CheckedActionExecutor:
    """Run a fixture action and measure its arguments without an answer key."""
    mode = "checked-action-fixture"
    check_id = "verify-speaker"

    def __init__(self, instruction):
        self.instruction = instruction

    def execute(self, task, prepared, seed, agent, memory):
        messages = prepared.payload["messages"]
        record_agent_input(prepared, messages, memory, agent)
        prompt = messages[-1]["content"]
        speaker = "current" if self.instruction in prompt else "unspecified"
        action = agent.add("agent_action", source="fixture action", input={"speaker": speaker})
        agent.add("behavior_check", source="fixture argument check",
                  output=dict(check_id=self.check_id, action_event=action, passed=speaker == "current"))
        return dict(answer="dog" if speaker == "current" else "unknown")


def task(key, prefix):
    return Task(key, f"Which pet belongs to {prefix}?",
                (f"Session {prefix} | Monday\nuser: " + "Irrelevant content. " * 20,
                 f"Session {prefix} | Tuesday\nuser: Answer marker for pet is dog."))


def delivery_finding(_task, trace, _seed):
    item = next(u for u in trace["candidates"] if "Answer marker for pet" in u["fields"]["Content"])
    return dict(route="delivery", reason="The observed evidence was excluded by delivery.",
                evidence=[dict(id=item["id"], quote="Answer marker for pet is dog.")], change=None)


def add_change(state, target=None):
    return ContentChange("replace" if target else "add", "Verify the date or check the speaker.",
                         ("source:id",), "sourced test edit", ref(state), target)


class NativeContracts(unittest.TestCase):
    def check_backend(self, backend):
        task_ = Task("q", "Which pet was adopted?", ("Session one\nuser: I adopted a dog as a pet.",))
        query = Query(task_.id, task_.question)
        initial = backend.initial
        first = backend.observe(initial, task_, query)
        expanded = backend.observe(replace(initial, delivery="expanded-recall"), task_, query)
        self.assertEqual(expanded.events[-1]["limit"], 2 * first.events[-1]["limit"])
        self.assertTrue(any("adopted a dog" in content(u) for u in first.units))
        after, receipt = backend.change(initial, task_, add_change(initial))
        key = receipt["target"]
        self.assertEqual(len(after.state.U), 1)
        self.assertEqual(len(initial.state.U), 0)
        changed = replace(add_change(after, key), text="Check the speaker before choosing evidence.")
        edited, edit = backend.change(after, task_, changed)
        self.assertEqual(edit["target"], key)
        self.assertEqual(content(edited.state.U[0]), changed.text)
        self.assertEqual(content(after.state.U[0]), receipt["after"])
        query = Query(task_.id, "Check the speaker before choosing evidence.")
        new = backend.observe(edited, task_, query)
        self.assertTrue(any(u.id == key and content(u) == changed.text for u in new.units))
        old = backend.observe(initial, task_, query)
        self.assertNotIn(key, [u.id for u in old.units])
        with self.assertRaises(ValueError):
            backend.change(after, task_, add_change(initial))
        return receipt, edit

    def check_end_to_end(self, backend):
        lesson = "Verify the date or check the speaker."

        executor = CheckedActionExecutor(lesson)
        learning = Task("before", "Which pet was adopted? Check the speaker.",
                        ("Session Alpha\nuser: I adopted a dog as a pet.",))
        future = Task("after", "Which pet did I adopt in the later conversation? Check the speaker.",
                      ("Session Beta\nuser: I also adopted a dog as a pet.",))

        def diagnose(t, trace, seed):
            self.assertEqual(t.id, learning.id)
            key = next(iter(trace["delivered"]))
            return dict(route="content", reason="Check the relevant speaker before answering.",
                        evidence=[dict(id=key, quote="I adopted a dog as a pet.")],
                        behavior_check_id=executor.check_id,
                        change=dict(action="add", target=None, text=lesson))

        guard = Task("guard", "Which pet was adopted from a shelter? Check the speaker.",
                     ("Session Gamma\nuser: I adopted a dog from a shelter.",))
        with TemporaryDirectory() as path:
            report = run_study(path, [learning], [future], Runtime(backend, None, executor=executor), diagnose,
                               lambda _, answer: int(answer == "dog"), every=1, seeds=(42,), replay_seeds=(42,),
                               guard=[guard])
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["paired"]["full"]["42"]["delta"], 1)
            self.assertTrue(report["cycles"][1]["maintenance"]["selected_ref"])

    def test_reasoningbank_and_expel_native_operators(self):
        with TemporaryDirectory() as path:
            for adapter in (ReasoningBank, ExpeL):
                with self.subTest(adapter=adapter.__name__):
                    options = {"native_retries": 0} if adapter is ExpeL else {}
                    backend = adapter(Path(path) / adapter.__name__, FixtureEmbedding(), FixtureModel(), **options)
                    receipt, edit = self.check_backend(backend)
                    if adapter is ExpeL:
                        self.assertEqual(receipt["native"]["operation"]["kind"], "ADD")
                        self.assertEqual(edit["native"]["operation"]["kind"], "EDIT")
                    self.check_end_to_end(backend)

    @unittest.skipUnless(os.getenv("UMH_TEST_NATIVE") == "1", "requires pinned Mem0 OSS runtime")
    def test_mem0_native_storage(self):
        backend = Mem0({}, FixtureEmbedding())
        receipt, edit = self.check_backend(backend)
        self.assertEqual(receipt["native"]["operation"], "mem0.add")
        self.assertEqual(edit["native"]["operation"], "mem0.update")
        self.check_end_to_end(backend)

    @unittest.skipUnless(os.getenv("UMH_TEST_OPENVIKING"), "requires OpenViking test service")
    def test_openviking_native_storage(self):
        backend = OpenViking(dict(endpoint=os.environ["UMH_TEST_OPENVIKING"], timeout=120))
        self.addCleanup(backend.close)
        receipt, edit = self.check_backend(backend)
        self.assertEqual(receipt["native"]["mode"], "create")
        self.assertEqual(edit["native"]["mode"], "replace")
        self.check_end_to_end(backend)


class StudyContracts(unittest.TestCase):
    def test_policy_isolated_replay_and_independent_evaluation(self):
        class OrderedHistory(ReasoningBank):
            def _rank(self, records, query, limit, *, history=False):
                return list(records)[:limit] if history else []

            def learn(self, version, *args, **kwargs):
                return version, {}

        with TemporaryDirectory() as path:
            root = Path(path)
            backend = OrderedHistory(root, FixtureEmbedding(), FixtureModel())
            learning = [task(f"learn-{i}", str(i)) for i in range(10)]
            future = [task("future-c", "C")]
            calls = []

            def diagnose(task_, trace, seed):
                self.assertIn(task_.id, {t.id for t in learning})
                return delivery_finding(task_, trace, seed)

            def judge(task_, answer):
                if task_.id.startswith("future"):
                    self.assertTrue((root / "frozen-heads.json").exists())
                calls.append(task_.id)
                return int(answer == "dog")

            runtime = Runtime(backend, FixtureModel())
            guard = [task(f"guard-{i}", f"G{i}") for i in range(3)]
            options = dict(every=10, seeds=(42,), replay_seeds=(42, 43), memory_chars=130, guard=guard)
            report = run_study(root, learning, future, runtime, diagnose, judge, **options)
            self.assertEqual(report["paired"]["full"]["42"]["delta"], 1)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["cycles"][1]["maintenance"]["diagnoses"][0]["route"], "delivery")
            head = read_json(root / "frozen-heads.json")["42"]["full"]
            archive = MemoryArchive(root / "versions", partitioned=True)
            native = archive.read(report["heads"]["42"]["native"])
            improved = archive.read(head)
            self.assertEqual(native.state, improved.state)
            self.assertNotEqual(native.delivery, improved.delivery)
            restored = archive.rollback(head, report["heads"]["42"]["native"], "policy")
            self.assertEqual(archive.read(restored), native)
            self.assertEqual(ref(run_study(root, learning, future, runtime, diagnose, judge, **options)), ref(report))
            self.assertEqual(calls, ["future-c", "future-c"])

    def test_independent_history_and_evidence_contract(self):
        first = task("learn", "A")
        shifted = replace(task("future", "B"), history=first.history)
        with self.assertRaisesRegex(ValueError, "shares"):
            validate_study([first], [shifted], 1, (42,), (42,), ("native", "full"), guard=[task("guard", "C")])
        self.assertIsNone(pairs_summary([(None, 1)])["delta"])
        trace = dict(candidates=[dict(id="x", fields={"Content": "a sufficiently long quote"},
                                      native=dict(kind="evidence"))],
                     delivered={"x": "a sufficiently long quote"})
        finding = dict(route="delivery", evidence=[dict(id="x", quote="sufficiently long")],
                       reason="Unseen evidence", change=None)
        with self.assertRaisesRegex(ValueError, "boundary citations"):
            validate_finding(finding, trace)

    def test_content_route_commits_only_after_repair_and_guard(self):
        with TemporaryDirectory() as path:
            backend = ReasoningBank(path, FixtureEmbedding(), FixtureModel())
            current = backend.initial
            executor = CheckedActionExecutor("Check the session date.")
            runtime = Runtime(backend, None, executor=executor)
            learning = Task("learn", "Which pet was adopted? Which speaker?",
                            ("Session A: A dog was adopted as a pet.",))
            trace = runtime.run(current, learning, 42)

            def diagnose(t, *_):
                if t.id == "guard":
                    return dict(route="unknown", reason="no fault", evidence=[], change=None)
                return dict(route="content", reason="Date check is missing.",
                            evidence=[dict(id="history:learn:0", quote="A dog was adopted as a pet.")],
                            behavior_check_id=executor.check_id,
                            change=dict(action="add", target=None, text="Check the session date."))

            controller = Controller(runtime, diagnose)
            def replay(state, t, seed, phase):
                return dict(ref=ref([state, t.id, seed, phase]), trace=runtime.run(state, t, seed))

            guards = [Task("guard", "Which adopted pet likes the park?", ("Session B: This adopted pet likes the park.",))]
            window = [(learning, trace)]
            after, report = controller.maintain(current, window, 42, mode="full",
                replay_seeds=(42, 43), save=ref, replay=replay, guard=guards)
            self.assertEqual(len(after.state.U), 1)
            self.assertEqual(report["proposals"][0]["operation"]["action"], "add")
            self.assertEqual(report["selected_ref"], ref(after))
            def regress(state, task, seed, phase):
                if phase == "guard" and state.state.U:
                    return dict(ref=ref([state, task, seed]), trace=dict(status="execution_error"))
                return replay(state, task, seed, phase)

            rejected, report = controller.maintain(current, window, 42, mode="full",
                replay_seeds=(42,), save=ref, guard=guards, replay=regress)
            self.assertEqual(rejected, current)
            self.assertIsNone(report["selected_ref"])


if __name__ == "__main__":
    unittest.main()
