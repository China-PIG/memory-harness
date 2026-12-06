import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from memory_harness.agents import ModelConfig
from memory_harness.benchmark_native import bind, read_json
from memory_harness.expel import ExpeLWriter
from memory_harness.expel_periodic import ExpeLWindowController, OnlineExpeL, StagedExpeL
from memory_harness.maintenance_memory import MemoryArchive
from memory_harness.reasoningbank_benchmark import evaluate
from memory_harness.reasoningbank_periodic import EXPEL_PROTOCOL, load_stream, run_periodic
from memory_harness.reasoningbank_stages import EvidenceLocator
from memory_harness.records import ContextPolicy, ref
from memory_system.expel import TrajectoryPool, apply_operations, empty_state
from tests.test_reasoningbank_periodic import EVIDENCE, REPAIR, Embedder, LocatorModel, Scorer, TaskModel


CORRECT = "The downtown garage."
WRONG = "The delivered notes are insufficient."
GOLD = "evaluator-only fixture"


class MixedTaskModel(TaskModel):
    def invoke(self, payload):
        self.calls.append(dict(request=payload))
        content = payload["messages"][-1]["content"]
        question = content.rsplit("Question date:", 1)[-1]
        passed = (EVIDENCE if "System case" in question else REPAIR) in content
        return dict(content=CORRECT if passed else WRONG)


class WriterModel:
    config = ModelConfig(model="test", endpoint="test://writer", protocol="openai")

    def __init__(self):
        self.calls = []

    def complete(self, messages, **options):
        self.calls.append(dict(request=messages, finish_reason="stop"))
        if messages[0]["content"].startswith("Reflect"):
            return '{"reflection":"Try another reading method."}'
        return '{"operations":[]}'


class RuleEdit:
    def __init__(self, case):
        self.case = case

    def decide(self, trajectory, diagnosis):
        data = json.dumps(trajectory)
        self.case.assertNotIn(GOLD, data)
        self.case.assertNotIn('"score":', data)
        rule = next(item for item in trajectory["memory"]["expel_items"] if item["complete"] and item["type"] == "Insight")
        return dict(decision="operate", rationale="Use the relevant observation before abstaining", must_preserve=[],
                    proposal=dict(kind="expel_operations", operations=[dict(kind="EDIT", id=rule["id"], content=REPAIR)]))


class Judge:
    def score(self, reference, answer):
        if reference["answer"] != GOLD:
            raise AssertionError("Wrong benchmark reference")
        return int(answer == CORRECT)


class ExpeLPeriodicTests(TestCase):
    def test_two_tracks_commit_jointly_and_evaluate_following_first_answers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "questions.json"
            rows = []
            for number in range(1, 22):
                kind = "System" if number in (1, 2, 11, 21) else "Rule"
                filler = "Unrelated dialogue " * 220 if kind == "System" else ""
                turns = [dict(role="assistant", content=filler), dict(role="user", content=EVIDENCE)]
                rows.append(dict(question_id=f"qid-{number}", question_type="single-session-user",
                    question=f"{kind} case {number}. Where is the bicycle?", question_date="2026/01/01",
                    haystack_session_ids=[f"source{number}"], haystack_dates=["2025/01/01"],
                    haystack_sessions=[turns], answer=GOLD))
            data.write_text(json.dumps(rows))
            stream = load_stream(data, expected=21, expel_trajectories=True, include_references=True)
            self.assertNotIn(GOLD, json.dumps(stream.tasks))
            registration = {"reference_ref": ref(stream.references)}
            bind(root / "benchmark-index.json", dict(protocol=EXPEL_PROTOCOL, stream_ref=ref(stream.tasks),
                tasks=dict(zip((t["id"] for t in stream.tasks), stream.benchmark_ids)), expel_trajectories=True))
            state, _ = apply_operations(empty_state(), [dict(kind="ADD", content="Abstain on any location question. " * 5)],
                                        ref("seed-rule"))
            calls = {arm: [] for arm in ("native", "harness")}

            def factory(arm, seed, folder, archive):
                model = MixedTaskModel(ModelConfig(model="test", endpoint="test://task", protocol="openai"), "task")
                model.calls = calls[arm]
                pool = TrajectoryPool(folder / "expel-trajectories")
                runtime = StagedExpeL(Embedder(), model, folder / "vectors.sqlite", pool, demonstration_format="trajectory")
                online = OnlineExpeL(ExpeLWriter(WriterModel(), pool, demonstration_format="trajectory"),
                                     runtime, Judge(), stream.references, native_retries=1)
                locator = EvidenceLocator(LocatorModel(ModelConfig(model="test", endpoint="test://locator", protocol="openai"), "evidence"))
                return runtime, online, ExpeLWindowController(runtime, Scorer(), locator, RuleEdit(self), archive)

            options = dict(seeds=(42,), context=ContextPolicy(memory_chars=550), registration=registration,
                           initial_state=state, protocol=EXPEL_PROTOCOL)
            report = run_periodic(stream.tasks, root, factory, **options)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["maintenance"]["windows"], 2)
            arm = root / "seed-42/harness"
            first = read_json(arm / "windows/0001/checkpoint.json")
            self.assertEqual(first["maintenance"]["committed"], dict(bank=True, policy=True))
            self.assertEqual(first["maintenance"]["joint"]["status"], "accepted")
            self.assertEqual(len(first["maintenance"]["joint"]["pairs"]), 10)
            self.assertEqual({r["route"] for r in first["maintenance"]["routes"]}, {"system", "memory"})
            version = MemoryArchive(arm / "versions").read(first["after_ref"])
            self.assertEqual(version.state.U[0].fields["Content"], REPAIR)
            self.assertEqual(len(version.state.native["attempts"]), 20)
            self.assertNotEqual(version.delivery, "native")
            initial_run = read_json(arm / "stream/task-0001/run.json")["value"]
            self.assertNotIn("score", initial_run)
            self.assertNotIn(GOLD, json.dumps(initial_run))
            self.assertTrue((arm / "stream/task-0001/native-learning/retry-0/run.json").is_file())
            summary, predictions = evaluate(root, data, Judge())
            self.assertEqual(summary["paired"]["42"]["after_first_maintenance"]["delta"], 1)
            for arm_name in ("harness", "native"):
                self.assertEqual(len(predictions[arm_name, 42]), 21)
                self.assertEqual(predictions[arm_name, 42][0]["hypothesis"], WRONG)
            counts = {arm: len(log) for arm, log in calls.items()}
            self.assertEqual(run_periodic(stream.tasks, root, factory, **options), report)
            self.assertEqual({arm: len(log) for arm, log in calls.items()}, counts)

    def test_trace_and_prompt_evolution_keep_expel_rule_operations_and_roll_forward(self):
        from memory_harness.agents import ChatModel
        from memory_harness.expel_intervention import OperationPolicy
        from memory_harness.expel_periodic import EXPEL_MEMORY_OPERATION_PROMPT
        from memory_harness.reasoningbank_prompt_evolution import PromptEvolution
        from memory_harness.reasoningbank_system_operations import SystemOperationAgent

        better_rule = "Check the distinct relevant observations before answering."

        class RuleModel(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                payload = json.loads(messages[-1]["content"])
                assert GOLD not in messages[-1]["content"]
                guidance = payload.get("learned_guidance", [])
                content = better_rule if guidance else REPAIR
                return json.dumps(dict(decision="operate", rationale="Check the source observations.",
                    must_preserve=[], proposal=dict(kind="expel_operations",
                        operations=[dict(kind="ADD", content=content)])))

        class SystemModel(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                traces = json.loads(messages[-1]["content"])["memory_system_traces"]
                witnesses = [dict(task_id=trace["task_id"], evidence_ref=journey["evidence_ref"])
                             for trace in traces for journey in trace["evidence_journeys"]
                             if any(gap["first_absent"] == "recall" for gap in journey["loss_intervals"])]
                proposals = [dict(hypothesis="The relevant session was below the initial limit.",
                                  stage="recall", parameters=dict(limit=6), witnesses=witnesses)] if witnesses else []
                return json.dumps(dict(proposals=proposals))

        class ReflectionModel(ChatModel):
            def complete(self, messages, **options):
                self.calls.append(dict(request=messages, finish_reason="stop"))
                payload = json.loads(messages[-1]["content"])
                assert "expel_operations" in payload["prompts"]["memory_operation"]
                assert GOLD not in messages[-1]["content"]
                return json.dumps(dict(role="memory_operation", guidance=[better_rule],
                    task_ids=[case["task_id"] for case in payload["feedback"]["cases"]],
                    rationale="The initial method misses distinct observations."))

        class Task(TaskModel):
            def invoke(self, payload):
                self.calls.append(dict(request=payload))
                context = payload["messages"][-1]["content"]
                answer = {False: WRONG, True: "The bicycle is in the garage."}[EVIDENCE in context]
                if better_rule in context and EVIDENCE in context:
                    answer = CORRECT
                elif REPAIR in context:
                    answer = "It is in a garage."
                return dict(content=answer)

        class ReplayScorer(Scorer):
            def score(self, objective, trace, snapshot):
                score = super().score(objective, trace, snapshot)
                quality = {WRONG: 1, "It is in a garage.": 2,
                           "The bicycle is in the garage.": 3, CORRECT: 4}[trace["answer"]]
                return dict(score, quality=quality / 4,
                            dimensions=dict(answer_quality=quality, evidence_grounding=quality))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = ModelConfig(model="test", endpoint="test://model", protocol="openai")
            histories = [f"Session {i} | 2025/01/01\nuser: Unrelated note {i}." for i in range(1, 6)]
            histories.append("Session 6 | 2025/01/01\nuser: " + EVIDENCE)
            tasks = tuple(dict(id=f"task-{i:04d}", question="Where is the bicycle?",
                               history=histories, expel_history_keys=[f"source-{i}"]) for i in range(1, 4))
            refs = {task["id"]: dict(answer=GOLD) for task in tasks}
            rules = RuleModel(model, "rules")

            def factory(arm, seed, path, archive):
                pool = TrajectoryPool(path / "expel-trajectories")
                runtime = StagedExpeL(Embedder(), Task(model, "task"), path / "vectors.sqlite", pool,
                                     demonstration_format="trajectory", recall_search=True)
                writer = OnlineExpeL(ExpeLWriter(WriterModel(), pool, demonstration_format="trajectory"),
                                     runtime, Judge(), refs, native_retries=1)
                controller = ExpeLWindowController(runtime, ReplayScorer(), EvidenceLocator(LocatorModel(model, "evidence")),
                    OperationPolicy(rules, instructions=EXPEL_MEMORY_OPERATION_PROMPT), archive,
                    replay_gate="answer-net", system_stages=("recall",), memory_attempts=1,
                    system_operation=SystemOperationAgent(SystemModel(model, "system")),
                    prompt_evolution=PromptEvolution(ReflectionModel(model, "reflection")))
                return runtime, writer, controller

            report = run_periodic(tasks, root, factory, seeds=(42,), every=2, protocol=EXPEL_PROTOCOL,
                                  initial_state=empty_state())
            arm = root / "seed-42/harness"
            window = read_json(arm / "windows/0001/checkpoint.json")
            maintenance = window["maintenance"]
            replay = maintenance["controlled_replay"]
            self.assertEqual({row["arm"] for row in replay["trials"]}, {"memory_only", "system_only", "joint"})
            self.assertEqual(replay["selected"]["arm"], "joint")
            self.assertEqual(maintenance["prompt_evolution"]["status"], "accepted")
            version = MemoryArchive(arm / "versions").read(window["after_ref"])
            self.assertEqual(version.recall, 'trace-policy-v1:{"limit": 6}')
            self.assertIn(better_rule, [unit.fields["Content"] for unit in version.state.U])
            self.assertEqual(report["rows"][-1]["answer"], CORRECT)
            self.assertEqual(len(rules.calls), 2)
