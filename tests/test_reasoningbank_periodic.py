import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from memory_harness.benchmark_native import bind, read_json
from memory_harness.benchmark_transport import BgeRateLimitExhausted
from memory_harness.core import MemoryState
from memory_harness.maintenance_memory import MemoryArchive, MemoryVersion, append_experience
from memory_harness.reasoningbank_benchmark import evaluate
from memory_harness.reasoningbank_controller import WindowController, decision_from, passes_replay_gate
from memory_harness.reasoningbank_periodic import PROTOCOL, load_stream, run_periodic, schedule_rollback
from memory_harness.reasoningbank_components import ProceduralPolicy
from memory_harness.reasoningbank_prompt_evolution import PromptEvolution, validate_revision
from memory_harness.reasoningbank_stages import EXPANDED_RECALL, LEXICAL_HISTORY, EvidenceLocator, StagedReasoningBank
from memory_harness.agents import ChatModel, ModelConfig
from memory_harness.records import ContextPolicy, ref
from memory_harness.reasoningbank_system_operations import SystemOperationAgent, validate_proposals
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


def factory(operation, calls, locator_calls=None, task_model=TaskModel, scorer=Scorer, **controller_options):
    def create(arm, seed, root, archive):
        model = task_model(ModelConfig(model="test", endpoint="test://task", protocol="openai"), "task")
        model.calls = calls[arm, seed]
        runtime = StagedReasoningBank(Embedder(), model, root / "vectors.sqlite",
                                     recall_search="recall" in controller_options.get("system_stages", ()))
        locator = LocatorModel(ModelConfig(model="test", endpoint="test://locator", protocol="openai"), "evidence")
        if locator_calls is not None:
            locator.calls = locator_calls
        controller = WindowController(runtime, scorer(), EvidenceLocator(locator), operation, archive,
                                      **controller_options)
        return runtime, Writer(), controller
    return create


def tasks(n, *, truncated=True):
    filler = "assistant: " + ("unrelated chatter " * 220) + "\n" if truncated else ""
    return tuple(dict(id=f"task-{i:04d}", question="Where do I keep the red bicycle?",
                      history=[f"Session 1 | 2023/01/01\n{filler}user: {EVIDENCE}",
                               "Session 2 | 2023/01/02\nuser: An unrelated note."])
                 for i in range(1, n + 1))


class ReasoningBankPeriodicTests(unittest.TestCase):
    def test_window_net_allows_only_comparable_small_regressions_without_net_loss(self):
        gain = dict(valid=True, comparable=True, quality_gain=0.5, groundedness_gain=2, answer_quality_gain=2)
        small_loss = dict(valid=False, comparable=True, quality_gain=-0.25, groundedness_gain=-1,
                          answer_quality_gain=-1)
        self.assertFalse(passes_replay_gate([gain, small_loss], "strict"))
        self.assertTrue(passes_replay_gate([gain, small_loss], "window-net"))
        self.assertFalse(passes_replay_gate([gain, dict(small_loss, comparable=False)], "window-net"))
        self.assertFalse(passes_replay_gate([gain, dict(small_loss, answer_quality_gain=-2)], "window-net"))
        self.assertFalse(passes_replay_gate([gain, small_loss, small_loss, small_loss], "window-net"))

    def test_answer_net_uses_one_window_score(self):
        gain = dict(valid=False, comparable=True, answer_quality_gain=3, groundedness_gain=-3)
        loss = dict(valid=False, comparable=True, answer_quality_gain=-2)
        self.assertTrue(passes_replay_gate([gain, loss], "answer-net"))
        self.assertFalse(passes_replay_gate([gain, dict(loss, answer_quality_gain=-3)], "answer-net"))
        self.assertFalse(passes_replay_gate([gain, dict(loss, comparable=False)], "answer-net"))

    def test_prompt_evolution_replays_and_restores_accepted_guidance(self):
        rule = "When two facts answer different facets, check evidence for each facet before answering."

        class Reflector(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                data = json.loads(messages[-1]["content"])
                assert set(data["prompts"]) == {"memory_operation", "system_operation"}
                assert "reference_answer" not in messages[-1]["content"]
                return json.dumps(dict(role="memory_operation", guidance=[rule],
                    task_ids=[case["task_id"] for case in data["feedback"]["cases"]],
                    rationale="Several answers ignored distinct pieces of evidence."))

        class MemoryModel(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                data = json.loads(messages[-1]["content"])
                if data["learned_guidance"] == [rule] and (accept or data["query"]["id"] == "task-0003"):
                    return json.dumps(Add().decide(None, None, None))
                return json.dumps(Noop().decide())

        class SystemModel(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                return json.dumps(dict(proposals=[]))

        class NeedsGuidance(TaskModel):
            def invoke(self, payload):
                self.calls.append(dict(request=payload))
                content = payload["messages"][-1]["content"]
                return dict(content="The downtown garage." if REPAIR in content
                            else "The delivered notes are insufficient.")

        for accept in (True, False):
            with self.subTest(accept=accept), TemporaryDirectory() as directory:
                root = Path(directory)
                calls = {(arm, 42): [] for arm in ("native", "harness")}
                cfg = ModelConfig(model="test", endpoint="test://feedback", protocol="openai")
                reflection = Reflector(cfg, "reflection")
                memory = MemoryModel(cfg, "decision")
                create = factory(ProceduralPolicy(memory), calls, task_model=NeedsGuidance, memory_attempts=1,
                                 replay_gate="answer-net", system_operation=SystemOperationAgent(SystemModel(cfg, "system")),
                                 prompt_evolution=PromptEvolution(reflection))
                stream = tasks(5, truncated=False)
                if accept:
                    original = StagedReasoningBank.run

                    def interrupt(runtime, version, task, seed):
                        if task["id"] == "task-0003" and "harness" in runtime.retrieval.cache_path.parts:
                            raise BgeRateLimitExhausted("pause after committed prompt revision")
                        return original(runtime, version, task, seed)

                    with patch.object(StagedReasoningBank, "run", interrupt):
                        with self.assertRaises(BgeRateLimitExhausted):
                            run_periodic(stream, root, create, seeds=(42,), every=2)
                report = run_periodic(stream, root, create, seeds=(42,), every=2)
                windows = root / "seed-42/harness/windows"
                first = read_json(windows / "0001/checkpoint.json")["maintenance"]
                revision = first["prompt_evolution"]
                self.assertEqual(revision["status"], "accepted" if accept else "rejected")
                self.assertEqual(revision["guidance"], {"memory_operation": [rule]} if accept else {})
                self.assertEqual(revision["before"], 0)
                self.assertEqual(revision["after"], 4 if accept else 0)
                self.assertTrue((windows / "0001/maintenance/prompt-replay.json").is_file())
                self.assertEqual(report["rows"][7]["answer"], "The downtown garage." if accept
                                 else "The delivered notes are insufficient.")
                first_online = report["rows"][5:7]
                self.assertTrue(all(r["answer"] == "The delivered notes are insufficient." for r in first_online))
                self.assertEqual(len(reflection.calls), 1 if accept else 2)
                if not accept:
                    third = [json.loads(c["request"][-1]["content"])["learned_guidance"] for c in memory.calls
                             if json.loads(c["request"][-1]["content"])["query"]["id"] == "task-0003"]
                    self.assertEqual(third[0], [])

    def test_system_prompt_revision_changes_the_proposal_and_next_window(self):
        rule = "When a long opening hides a relevant later turn, prioritize the turn containing the fact."

        class Reflector(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                data = json.loads(messages[-1]["content"])
                return json.dumps(dict(role="system_operation", guidance=[rule],
                    task_ids=[case["task_id"] for case in data["feedback"]["cases"]],
                    rationale="Delivery cut off relevant later turns in several tasks."))

        class SystemModel(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                data = json.loads(messages[-1]["content"])
                witnesses = [dict(task_id=trace["task_id"], evidence_ref=journey["evidence_ref"])
                             for trace in data["memory_system_traces"] for journey in trace["evidence_journeys"]
                             if any(gap["first_absent"] == "context" for gap in journey["loss_intervals"])]
                if data["learned_guidance"] != [rule] or not witnesses:
                    return json.dumps(dict(proposals=[]))
                return json.dumps(dict(proposals=[dict(hypothesis="Long prefixes hid relevant later turns.",
                    stage="delivery", parameters=dict(initial_share=35, prefer_opening=0), witnesses=witnesses)]))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            cfg = ModelConfig(model="test", endpoint="test://feedback", protocol="openai")
            system = SystemModel(cfg, "system")
            create = factory(Noop(), calls, replay_gate="answer-net", system_operation=SystemOperationAgent(system),
                             prompt_evolution=PromptEvolution(Reflector(cfg, "reflection")))
            report = run_periodic(tasks(5), root, create, seeds=(42,), every=2, context=ContextPolicy(memory_chars=550))
            receipt = read_json(root / "seed-42/harness/windows/0001/checkpoint.json")["maintenance"]
            self.assertEqual(receipt["prompt_evolution"]["guidance"], {"system_operation": [rule]})
            self.assertEqual(receipt["controlled_replay"]["selected"]["arm"], "system_only")
            self.assertEqual(report["rows"][-1]["answer"], "The downtown garage.")
            guidance = [json.loads(call["request"][-1]["content"])["learned_guidance"] for call in system.calls]
            self.assertEqual(guidance, [[], [rule], [rule]])

    def test_prompt_revision_requires_recurring_observations(self):
        proposal = dict(role="system_operation", guidance=["Prefer independent source evidence for multi-fact questions."],
                        task_ids=["a", "b"], rationale="Both tasks lost a separate supporting passage.")
        self.assertEqual(validate_revision(proposal, {}, {"a", "b"}), proposal)
        with self.assertRaises(ValueError):
            validate_revision(proposal, {}, {"a"})

    def test_rank_only_commit_changes_next_tasks_without_changing_recall_or_delivery(self):
        long_history = "Session 1 | 2023/01/01\nassistant: " + "Unrelated chatter. " * 220
        short_history = "Session 2 | 2023/01/02\nuser: " + EVIDENCE
        stream = tuple(dict(task, history=[long_history, short_history]) for task in tasks(3))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            report = run_periodic(stream, root, factory(Noop(), calls, system_stages=("rank",)),
                                  seeds=(42,), every=2, context=ContextPolicy(memory_chars=550))
            harness = root / "seed-42/harness"
            cycle = read_json(harness / "windows/0001/checkpoint.json")
            self.assertEqual(cycle["maintenance"]["system"]["accepted_rank"], LEXICAL_HISTORY)
            self.assertEqual(cycle["maintenance"]["committed"], dict(bank=False, policy=True))
            self.assertEqual(report["rows"][-1]["answer"], "The downtown garage.")
            self.assertEqual(report["rows"][2]["answer"], "The delivered notes are insufficient.")
            record = read_json(harness / "stream/task-0003/run.json")["value"]["stage_trace"]
            self.assertEqual([s["strategy"] for s in record["stages"]],
                             ["reasoningbank-bge-v1", LEXICAL_HISTORY, "native"])
            sources = [u["id"] for u in record["checkpoint"]["source"]["units"]]
            self.assertEqual(sources[-2:], ["history:task-0003:1", "history:task-0003:2"])

    def test_recall_only_commit_delivers_previously_excluded_conversation(self):
        histories = [f"Session {i} | 2023/01/01\nuser: Unrelated message {i}." for i in range(1, 6)]
        histories.append("Session 6 | 2023/01/01\nuser: " + EVIDENCE)
        stream = tuple(dict(task, history=histories) for task in tasks(3))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            create = factory(Noop(), calls, replay_gate="window-net",
                             system_stages=("delivery", "rank", "recall"))
            report = run_periodic(stream, root, create, seeds=(42,), every=2)
            harness = root / "seed-42/harness"
            cycle = read_json(harness / "windows/0001/checkpoint.json")
            self.assertEqual(cycle["maintenance"]["system"]["accepted_recall"], EXPANDED_RECALL)
            self.assertEqual(cycle["maintenance"]["committed"], dict(bank=False, policy=True))
            self.assertEqual(report["rows"][-1]["answer"], "The downtown garage.")
            self.assertEqual(report["rows"][2]["answer"], "The delivered notes are insufficient.")
            control = StagedReasoningBank(Embedder(), None, root / "control.sqlite")
            snapshot, _ = control.capture(MemoryVersion(MemoryState(())), stream[0])
            first = read_json(harness / "stream/task-0001/run.json")["value"]["snapshot"]
            self.assertEqual(first["original_observation"]["prepared"]["payload"],
                             snapshot.original_observation.prepared.payload)
            record = read_json(harness / "stream/task-0003/run.json")["value"]["stage_trace"]
            self.assertEqual([s["strategy"] for s in record["stages"]], [EXPANDED_RECALL, "native", "native"])
            self.assertEqual(record["checkpoint"]["start"], "recall")
            self.assertEqual(run_periodic(stream, root, create, seeds=(42,), every=2), report)

    def test_exhausted_rate_limit_resumes_without_saving_a_missing_answer(self):
        def run_with_quota_limit(runtime, version, task, seed):
            if task["id"] == "task-0002":
                raise BgeRateLimitExhausted("test quota limit")
            return run(runtime, version, task, seed)

        run = StagedReasoningBank.run
        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            create = factory(Noop(), calls)
            stream = tasks(2, truncated=False)
            native = root / "seed-42" / "native"

            with patch.object(StagedReasoningBank, "run", run_with_quota_limit):
                with self.assertRaises(BgeRateLimitExhausted):
                    run_periodic(stream, root, create, every=2, seeds=(42,))

            self.assertTrue((native / "stream/task-0001/experience.json").is_file())
            self.assertFalse((native / "stream/task-0002/run.json").exists())
            self.assertFalse((native / "windows/0001/checkpoint.json").exists())
            self.assertEqual(len(calls["native", 42]), 1)

            report = run_periodic(stream, root, create, every=2, seeds=(42,))
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["summary"]["native"]["predictions"], 2)
            self.assertEqual(report["summary"]["harness"]["predictions"], 2)
            self.assertEqual(len(calls["native", 42]), 2)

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

    def test_trace_agent_compares_interventions_and_commits_best(self):
        class Proposer(ChatModel):
            def complete(self, messages, **options):
                payload = json.loads(messages[-1]["content"])
                self.calls.append(dict(request=messages, finish_reason="stop"))
                witnesses = []
                for trace in payload["memory_system_traces"]:
                    self.assert_trace(trace)
                    for journey in trace["evidence_journeys"]:
                        if any(gap["first_absent"] == "context" for gap in journey["loss_intervals"]):
                            witnesses.append(dict(task_id=trace["task_id"], evidence_ref=journey["evidence_ref"]))
                return json.dumps(dict(proposals=[dict(hypothesis="Long conversation prefixes crowd out useful turns.",
                    stage="delivery", parameters=dict(initial_share=35, prefer_opening=0), witnesses=witnesses)]))

            @staticmethod
            def assert_trace(trace):
                assert "ranked_units" in trace and trace["source_ranges"]
                assert all(stage.get("output_ref") for stage in trace["stages"])
                assert "answer" not in trace and "reference_answer" not in trace

        class MeasuresBoth(TaskModel):
            def invoke(self, payload):
                self.calls.append(dict(request=payload))
                content = payload["messages"][-1]["content"]
                has_text, has_edit = EVIDENCE in content, REPAIR in content
                return dict(content="joint" if has_text and has_edit else
                            "system" if has_text else "memory" if has_edit else "baseline")

        scenarios = (
            ({"system": 2, "memory": 3, "joint": 4}, "joint"),
            ({"system": 2, "memory": 3, "joint": 1}, "memory_only"),
            ({"system": 1, "memory": 1, "joint": 4}, "joint"),
            ({"system": 3, "memory": 2, "joint": 1}, "system_only"),
            ({"system": 1, "memory": 1, "joint": 1}, "noop"),
        )
        for grades, expected in scenarios:
            class Grades(Scorer):
                def score(self, objective, trace, snapshot):
                    q = grades.get(trace["answer"], 1)
                    return dict(status="scored", quality=q / 4, selection_version=PROFILE,
                                dimensions=dict(evidence_grounding=q, answer_quality=q))

            with self.subTest(grades=grades, winner=expected), TemporaryDirectory() as directory:
                root = Path(directory)
                calls = {(arm, 42): [] for arm in ("native", "harness")}
                model = Proposer(ModelConfig(model="test", endpoint="test://system", protocol="openai"), "system")
                create = factory(Add(), calls, task_model=MeasuresBoth, scorer=Grades, memory_attempts=1,
                                 system_operation=SystemOperationAgent(model))
                stream = tasks(3)
                report = run_periodic(stream, root, create, seeds=(42,), every=2,
                                      context=ContextPolicy(memory_chars=550))
                harness = root / "seed-42/harness"
                receipt = read_json(harness / "windows/0001/checkpoint.json")["maintenance"]
                replay = receipt["controlled_replay"]
                trials = {r["arm"]: r for r in replay["trials"]}
                self.assertEqual(set(trials), {"memory_only", "system_only", "joint"})
                self.assertEqual(replay["selected"]["arm"], expected)
                self.assertEqual(report["maintenance"]["selected_operations"], {expected: 1})
                self.assertEqual(receipt["committed"], dict(bank=expected in {"memory_only", "joint"},
                                                           policy=expected in {"system_only", "joint"}))
                self.assertEqual([r["answer"] for r in report["rows"][:5]], ["baseline"] * 5)
                last = {"joint": "joint", "memory_only": "memory", "system_only": "system", "noop": "baseline"}
                self.assertEqual(report["rows"][-1]["answer"], last[expected])
                for trial in trials.values():
                    self.assertEqual({(p["task_id"], p["seed"]) for p in trial["pairs"]},
                                     {("task-0001", 42), ("task-0002", 42)})
                for rows in zip(*(trial["pairs"] for trial in trials.values()), strict=True):
                    self.assertEqual(len({p["before_trace_ref"] for p in rows}), 1)
                self.assertEqual(len(model.calls), 1)
                self.assertEqual(run_periodic(stream, root, create, seeds=(42,), every=2,
                                              context=ContextPolicy(memory_chars=550)), report)
                self.assertEqual(len(model.calls), 1)

    def test_trace_agent_persists_custom_recall_limit(self):
        class RecallProposer(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                traces = json.loads(messages[-1]["content"])["memory_system_traces"]
                witnesses = [dict(task_id=trace["task_id"], evidence_ref=journey["evidence_ref"])
                             for trace in traces for journey in trace["evidence_journeys"]
                             if any(gap["first_absent"] == "recall" for gap in journey["loss_intervals"])]
                return json.dumps(dict(proposals=[dict(hypothesis="The relevant sixth session was recalled too late.",
                    stage="recall", parameters=dict(limit=6), witnesses=witnesses)]))

        histories = [f"Session {i} | 2023/01/01\nuser: Unrelated message {i}." for i in range(1, 6)]
        histories.extend(["Session 6 | 2023/01/01\nuser: " + EVIDENCE,
                          "Session 7 | 2023/01/01\nuser: Another unrelated tail message."])
        stream = tuple(dict(task, history=histories) for task in tasks(3))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            calls = {(arm, 42): [] for arm in ("native", "harness")}
            model = RecallProposer(ModelConfig(model="test", endpoint="test://system", protocol="openai"), "system")
            create = factory(Noop(), calls, system_stages=("recall",), system_operation=SystemOperationAgent(model))
            report = run_periodic(stream, root, create, seeds=(42,), every=2)
            harness = root / "seed-42/harness"
            cycle = read_json(harness / "windows/0001/checkpoint.json")
            self.assertEqual(cycle["maintenance"]["controlled_replay"]["selected"]["arm"], "system_only")
            after = MemoryArchive(harness / "versions").read(cycle["after_ref"])
            self.assertEqual(after.recall, 'trace-policy-v1:{"limit": 6}')
            self.assertEqual(report["rows"][-1]["answer"], "The downtown garage.")
            result = read_json(harness / "stream/task-0003/run.json")["value"]
            self.assertEqual(result["stage_trace"]["stages"][0]["strategy"], after.recall)
            ids = [unit["id"] for unit in result["snapshot"]["retrieval"]["view"]["U"]]
            self.assertIn("history:task-0003:6", ids)
            self.assertNotIn("history:task-0003:7", ids)

    def test_system_operations_require_observed_loss_and_bounded_parameters(self):
        traces = [dict(task_id="a", evidence_journeys=[
            dict(evidence_ref="actual", loss_intervals=[dict(last_present="index", first_absent="recall")])])]
        current = dict(recall="native", rank="native")
        proposal = dict(hypothesis="Increase pool coverage", stage="recall", parameters=dict(limit=7),
                        witnesses=[dict(task_id="a", evidence_ref="actual")])
        result = validate_proposals(dict(proposals=[proposal]), traces, current, ("recall", "rank"))
        self.assertEqual(result[0]["parameters"], {"limit": 7})
        for bad in (dict(proposal, parameters={"limit": 11}),
                    dict(proposal, parameters={"limit": 7, "quote": "literal"}),
                    dict(proposal, witnesses=[dict(task_id="a", evidence_ref="invented")]),
                    dict(proposal, stage="rank", parameters={"lexical_weight": 50})):
            with self.assertRaises(ValueError):
                validate_proposals(dict(proposals=[bad]), traces, current, ("recall", "rank"))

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
                              delivery="multi-passages-v1", rank=LEXICAL_HISTORY, recall=EXPANDED_RECALL)
            bind(root / "registration.json", dict(protocol=PROTOCOL, total=30, every=10, seeds=[42]))
            windows = root / "seed-42/harness/windows"
            bind(windows / "0001/checkpoint.json", dict(after_ref=archive.save(first)))
            bind(windows / "0002/checkpoint.json", dict(after_ref=archive.save(current)))
            rollback_path = schedule_rollback(root, 42, "policy", 1)
            rollback = archive.read(read_json(rollback_path)["after_ref"])
            self.assertEqual(rollback.state, current.state)
            self.assertEqual(rollback.delivery, "native")
            self.assertEqual(rollback.rank, "native")
            self.assertEqual(rollback.recall, "native")
            bank = archive.read(archive.rollback(archive.save(current), archive.save(first), "bank"))
            self.assertEqual(bank.state, first.state)
            self.assertEqual(bank.delivery, current.delivery)
            self.assertEqual(bank.rank, current.rank)
            self.assertEqual(bank.recall, current.recall)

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
