import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_harness.benchmark_native import bind, read_json
from memory_harness.core import MemoryState
from memory_harness.maintenance_memory import MemoryArchive, MemoryVersion, append_experience
from memory_harness.reasoningbank_benchmark import evaluate
from memory_harness.reasoningbank_controller import WindowController, decision_from
from memory_harness.reasoningbank_periodic import PROTOCOL, load_stream, run_periodic, schedule_rollback
from memory_harness.reasoningbank_stages import EvidenceLocator, StagedReasoningBank
from memory_harness.agents import ChatModel, ModelConfig
from memory_harness.records import ContextPolicy, ref
from memory_harness.trajectory_v3 import PROFILE


EVIDENCE = "I keep the red bicycle in the downtown garage."
LESSON = "Consider information after long stretches of irrelevant dialogue."
REPAIR = "Use the applicable observed location evidence to answer directly."


class Embedder:
    endpoint = "test://embed"
    model = "test-embedding"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append({"inputs": list(texts)})
        return [[1.0, 0.0] for _ in texts]


class TaskModel(ChatModel):
    def invoke(self, payload):
        self.calls.append(dict(request=payload))
        content = payload["messages"][-1]["content"]
        if EVIDENCE in content or REPAIR in content:
            return dict(content="The downtown garage.")
        return dict(content="The delivered notes are insufficient.")


class Scorer:
    accepts_snapshot = True

    def score(self, objective, trace, snapshot):
        answer = trace["answer"]
        q = 4 if answer == "The downtown garage." else 2
        return dict(status="scored", quality=q / 4, dimensions=dict(evidence_grounding=q, answer_quality=q),
                    selection_version=PROFILE, observed_issue="Incomplete answer" if q == 2 else "")


class LocatorModel(ChatModel):
    def complete(self, messages, **options):
        texts = json.loads(messages[-1]["content"])["recalled_conversations"]
        self.calls.append(dict(request=messages, finish_reason="stop"))
        anchors = [dict(source=key, quote=EVIDENCE) for key, text in texts.items() if EVIDENCE in text]
        return json.dumps(dict(anchors=anchors))


class Writer:
    def learn(self, task, result):
        assert "score" not in result
        return [LESSON], []


class Noop:
    def decide(self, *args):
        return dict(decision="NOOP", rationale="Procedural memory is adequate.", must_preserve=[])


class Add:
    def decide(self, snapshot, trajectory, diagnosis):
        return dict(decision="operate", rationale="The observed response failed to use visible task facts.",
                    must_preserve=[], proposal=dict(kind="memory_operations", operations=[
                        dict(kind="ADD", scope="U", targets=["maintenance:reading"], values=dict(
                            position=0, fields=dict(Content=REPAIR, Provenance="model-claimed-source")))]))


def factory(operation, calls, locator_calls=None, task_model=TaskModel):
    def create(arm, seed, root, archive):
        model = task_model(ModelConfig(model="test", endpoint="test://task", protocol="openai"), "task")
        model.calls = calls[arm, seed]
        runtime = StagedReasoningBank(Embedder(), model, root / "vectors.sqlite")
        locator = LocatorModel(ModelConfig(model="test", endpoint="test://locator", protocol="openai"), "evidence")
        if locator_calls is not None:
            locator.calls = locator_calls
        controller = WindowController(runtime, Scorer(), EvidenceLocator(locator), operation, archive)
        return runtime, Writer(), controller
    return create


def tasks(n, *, truncated=True):
    filler = "assistant: " + ("unrelated chatter " * 220) + "\n" if truncated else ""
    return tuple(dict(id=f"task-{i:04d}", question="Where do I keep the red bicycle?",
                      history=[f"Session 1 | 2023/01/01\n{filler}user: {EVIDENCE}",
                               "Session 2 | 2023/01/02\nuser: An unrelated note."])
                 for i in range(1, n + 1))


class ReasoningBankPeriodicTests(unittest.TestCase):
    def test_delivery_search_commit_next_window_and_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            locator_calls = []
            create = factory(Noop(), calls, locator_calls)
            report = run_periodic(tasks(21), root, create, seeds=(42,), context=ContextPolicy(memory_chars=550))
            arms = {name: [r["answer"] for r in report["rows"] if r["arm"] == name]
                    for name in ("native", "harness")}
            self.assertEqual(arms["native"], ["The delivered notes are insufficient."] * 21)
            self.assertEqual(arms["harness"][:10], arms["native"][:10])
            self.assertEqual(arms["harness"][10:], ["The downtown garage."] * 11)
            record = read_json(root / "seed-42/harness/windows/0001/checkpoint.json")
            maintenance = record["maintenance"]
            self.assertEqual(maintenance["committed"], dict(bank=False, policy=True))
            self.assertEqual({r["route"] for r in maintenance["routes"]}, {"system"})
            system = maintenance["system"]
            evaluation = system["task_replay_candidates"][system["accepted_delivery"]]
            self.assertEqual(evaluation["status"], "accepted")
            self.assertEqual({r["task_id"] for r in evaluation["pairs"]},
                             {f"task-{i:04d}" for i in range(1, 11)})
            self.assertEqual(len(locator_calls), 20)
            self.assertEqual(report["maintenance"]["policy_commits"], 1)
            self.assertTrue((root / "seed-42/native/vectors.sqlite").exists())
            self.assertTrue((root / "seed-42/harness/vectors.sqlite").exists())
            sizes = {key: len(value) for key, value in calls.items()}
            second = run_periodic(tasks(21), root, create, seeds=(42,), context=ContextPolicy(memory_chars=550))
            self.assertEqual(second, report)
            self.assertEqual(sizes, {key: len(value) for key, value in calls.items()})

    def test_memory_operation_changes_only_bank(self):
        class NeedsGuidance(TaskModel):
            def invoke(self, payload):
                self.calls.append(dict(request=payload))
                return dict(content="The downtown garage." if REPAIR in payload["messages"][-1]["content"]
                            else "The delivered notes are insufficient.")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            report = run_periodic(tasks(3, truncated=False), root, factory(Add(), calls, task_model=NeedsGuidance),
                                  seeds=(42,), every=2)
            checkpoint = read_json(root / "seed-42/harness/windows/0001/checkpoint.json")
            self.assertEqual(checkpoint["maintenance"]["committed"], dict(bank=True, policy=False))
            self.assertEqual(report["rows"][-1]["answer"], "The downtown garage.")
            archive = MemoryArchive(root / "seed-42/harness/versions")
            version = archive.read(checkpoint["after_ref"])
            self.assertEqual(version.delivery, "native")
            unit = next(u for u in version.state.U if u.id.startswith("maintenance:"))
            self.assertNotEqual(unit.fields["Provenance"], "model-claimed-source")

    def test_reject_delivery_when_task_replay_has_no_gain(self):
        class IgnoresExtraEvidence(TaskModel):
            def invoke(self, payload):
                self.calls.append(dict(request=payload))
                return dict(content="The delivered notes are insufficient.")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            report = run_periodic(tasks(3), root, factory(Noop(), calls, task_model=IgnoresExtraEvidence),
                                  seeds=(42,), every=2, context=ContextPolicy(memory_chars=550))
            maintenance = read_json(root / "seed-42/harness/windows/0001/checkpoint.json")["maintenance"]
            self.assertEqual(maintenance["system"]["status"], "stage_candidate")
            attempts = maintenance["system"]["task_replay_candidates"]
            self.assertTrue(attempts)
            self.assertTrue(all(a["status"] == "rejected" for a in attempts.values()))
            self.assertEqual(report["maintenance"]["policy_commits"], 0)
            self.assertEqual(report["rows"][-1]["answer"], "The delivered notes are insufficient.")

    def test_independent_rollback_from_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = MemoryArchive(root / "seed-42/harness/versions")
            first = MemoryVersion(MemoryState(()))
            from dataclasses import replace
            current = replace(append_experience(first, "task-0001", "objective", [LESSON], "trace"),
                              delivery="multi-passages-v1")
            bind(root / "registration.json", dict(protocol=PROTOCOL, total=30, every=10, seeds=[42]))
            windows = root / "seed-42/harness/windows"
            bind(windows / "0001/checkpoint.json", dict(after_ref=archive.save(first)))
            bind(windows / "0002/checkpoint.json", dict(after_ref=archive.save(current)))
            rollback_path = schedule_rollback(root, 42, "policy", 1)
            rollback = archive.read(read_json(rollback_path)["after_ref"])
            self.assertEqual(rollback.state, current.state)
            self.assertEqual(rollback.delivery, "native")
            bank = archive.read(archive.rollback(archive.save(current), archive.save(first), "bank"))
            self.assertEqual(bank.state, first.state)
            self.assertEqual(bank.delivery, current.delivery)

    def test_label_projection_and_first_answer_only_evaluation(self):
        raw = dict(question_id="qid_abs", question_type="gold-type", question="objective",
                   question_date="2023/01/01", answer="secret answer", answer_session_ids=["classified"],
                   haystack_dates=["2023/01/01"], haystack_sessions=[[dict(
                       role="user", content="visible", has_answer=True, other_label="classified")]])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "benchmark.json"
            data.write_text(json.dumps([raw]))
            stream = load_stream(data, expected=1)
            task = stream.tasks[0]
            self.assertEqual(task, dict(id="task-0001", question="Question date: 2023/01/01\nobjective",
                                        history=["Session 1 | 2023/01/01\nuser: visible"]))
            bind(root / "benchmark-index.json", dict(protocol=PROTOCOL, stream_ref=ref(stream.tasks),
                                                    tasks={"task-0001": "qid_abs"}))
            bind(root / "registration.json", dict(stream_ref=ref(stream.tasks), every=10))
            bind(root / "report.json", dict(protocol=PROTOCOL, task_count=1, rows=[
                dict(task_id="task-0001", ordinal=1, arm=arm, seed=42, answer=answer)
                for arm, answer in (("native", "wrong"), ("harness", "secret answer"))]))

            class Judge:
                def score(self, reference, answer):
                    return int(reference["answer"] == answer)
            summary, _ = evaluate(root, data, Judge())
            self.assertEqual(summary["paired"]["42"]["full"]["delta"], 1.0)

    def test_reject_factual_memory_edits(self):
        op = dict(decision="operate", rationale="reason", must_preserve=[],
                  proposal=dict(kind="memory_operations", operations=[
                      dict(kind="DELETE", scope="U", targets=["history:task-0001:1"], values={})]))
        with self.assertRaisesRegex(ValueError, "procedural units"):
            decision_from(op, "trace")


if __name__ == "__main__":
    unittest.main()
