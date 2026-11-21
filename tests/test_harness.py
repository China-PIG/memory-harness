from copy import deepcopy
from importlib.resources import files
import json
import re
from unittest import TestCase, mock

from memory_harness.agents import HttpAgentClient, ModelConfig
from memory_harness.checks import compare_runs, verify
from memory_harness.context import ContextPipeline
from memory_harness.core import Attribute as A, MemoryState, Operation, Unit
from memory_harness.policies import AgentProposalPolicy, RuleProposalPolicy
from memory_harness.post_retrieval import PostRetrievalHarness, run_repeats
from memory_harness.prompts import POLICY_PRESETS
from memory_harness.records import ContextPolicy, ContextSeed, Query, TaskCriteria, ref
from memory_harness.stage_replay import StagePatch, StageReplayHarness
from memory_harness.stages import (
    CandidateBatch,
    Checkpoint,
    HistoryInput,
    StageCheckpoint,
    StagePipeline,
    native_rank,
    retrieve_snapshot,
    reverse_rank,
)
from memory_harness.view import ViewEditor

Q = Query("q", "Choose gate")
CTX = ContextPipeline()
UNIT = Unit("record", {A.CONTENT: "old gate", A.CONDITION: "weekdays"})
SEED = ContextSeed("notes\n", "\nanswer")
POLICY = ContextPolicy()
BATCH = CandidateBatch(Q, (UNIT,), ref("store"))
SNAP = CTX.capture(retrieve_snapshot(BATCH, (UNIT,), 1), SEED, POLICY)


class Session:
    def __init__(self):
        self.state = {}

    def execute(self, name, args):
        assert name == "set_gate" and self.state == {}
        self.state.update(args)
        return self.state.copy()


class Task:
    id = "task"
    criteria = TaskCriteria("gate-state-v1", {"gate": "new"})
    trajectory_expectations = [
        dict(
            kind="first_write_parameter",
            tool="set_gate",
            parameter="gate",
            expected="new",
            basis="independent fixture",
        )
    ]

    def restore(self):
        return Session()

    def score(self, run):
        return int(run["business_state"]["gate"] == "new")


class ToolModel:
    config = ModelConfig("test", "unused", "ollama")

    def __init__(self):
        self.calls = []

    def invoke(self, payload):
        content = payload["messages"][0]["content"]
        gate = "new" if "new gate" in content else "old"
        if payload["messages"][-1]["role"] == "tool":
            msg = dict(role="assistant", content=gate)
        else:
            msg = dict(
                role="assistant",
                content="",
                tool_calls=[
                    dict(function=dict(name="set_gate", arguments={"gate": gate}))
                ],
            )
        self.calls.append(
            dict(
                request=deepcopy(payload),
                response=msg["content"],
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
            )
        )
        return msg


def harness(decision):
    return PostRetrievalHarness(
        CTX,
        ViewEditor(),
        RuleProposalPolicy(lambda _: decision, {}),
        HttpAgentClient(ToolModel()),
    )


UPDATE = dict(
    decision="operate",
    must_preserve=["weekdays"],
    proposal=dict(
        kind="memory_operations",
        operations=[
            dict(
                kind="UPDATE",
                scope="U",
                targets=["record"],
                values=dict(fields={"Content": "new gate"}),
            )
        ],
    ),
)


class ContextAndViewTests(TestCase):
    def test_default_decision_request_carries_complete_p1_and_can_replay_p0(self):
        model = mock.Mock()
        AgentProposalPolicy(model).decide(SNAP)
        default_request = model.complete.call_args.args[0]
        prompt = (
            files("memory_harness")
            .joinpath("memory_operation_agent_p1.md")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(default_request[0]["role"], "system")
        self.assertTrue(default_request[0]["content"].startswith(prompt + "\n"))
        self.assertEqual(re.findall(r"^(\d+)\. \*\*", prompt, re.M), list("1234567"))
        self.assertIn("7. **项目假设", prompt)
        self.assertEqual(
            set(json.loads(default_request[1]["content"])),
            {"query", "delivered", "original_hits", "budget"},
        )

        original = POLICY_PRESETS["P0"]
        self.assertEqual(
            ref(original),
            "6b770ba5c36ce3ec0745d84490dab6ccf13723883b5655953632d9051bd60e87",
        )
        AgentProposalPolicy(model, original).decide(SNAP)
        old_request = model.complete.call_args.args[0]
        self.assertTrue(
            old_request[0]["content"].startswith(original["sections"]["decision"] + "\n")
        )
        self.assertEqual(old_request[1], default_request[1])

    def test_budget_visible_and_duplicate_hits(self):
        state = retrieve_snapshot(BATCH, (UNIT, UNIT), 2)
        snap = CTX.capture(state, SEED, ContextPolicy(memory_chars=4))
        self.assertEqual([h.rank for h in state.hits], [1, 2])
        self.assertEqual(snap.memory.U[0].fields, {A.CONTENT: "old "})
        c = snap.original_observation.prepared
        self.assertEqual(CTX.prepare(snap.memory, SEED, c.policy).payload, c.payload)
        self.assertEqual(
            [
                r["status"]
                for r in verify(
                    c,
                    [
                        dict(kind="field_visible", text="weekdays"),
                        dict(kind="evidence_present", text="Monday", match="semantic"),
                        dict(kind="relative_order", texts=["old", " "]),
                    ],
                )
            ],
            ["fail", "unknown", "pass"],
        )
        complete = CTX.capture(state, SEED, POLICY)
        self.assertEqual(
            complete.original_observation.prepared.payload["messages"][0][
                "content"
            ].count("old gate"),
            2,
        )
        self.assertEqual(len(complete.retrieval.view.U), 1)

    def test_relations_and_organization_are_independent(self):
        editor = ViewEditor()
        s = MemoryState((UNIT, Unit("other", {A.CONTENT: "B"})))
        for kind, scope, targets, values, label in [
            ("LINK", "R", ("record", "other"), {"type": "depends"}, "Relation"),
            ("LINK", "P", ("team", "record"), {"type": "group"}, "Structure"),
            ("UNLINK", "P", ("team", "record"), {}, "Structure"),
            ("UNLINK", "R", ("record", "other"), {"type": "depends"}, "Relation"),
        ]:
            s, receipt = editor.apply(s, Operation(kind, scope, targets, values))
            self.assertEqual(receipt["labels"]["Attribute"], (label,))
        self.assertEqual(s.R, ())

    def test_split_merge_and_explicit_null(self):
        s = MemoryState((UNIT,))
        editor = ViewEditor()

        def unit(k):
            return dict(id=k, fields={"Content": k, "Provenance": "record"})

        split, _ = editor.apply(
            s, Operation("SPLIT", "U", ("record",), {"units": [unit("a"), unit("b")]})
        )
        merged, _ = editor.apply(
            split, Operation("MERGE", "U", ("a", "b"), {"units": [unit("c")]})
        )
        changed, _ = editor.apply(
            merged,
            Operation(
                "UPDATE",
                "U",
                ("c",),
                {"fields": {"Validity": None}, "remove": ["Content"]},
            ),
        )
        self.assertIsNone(changed.U[0].fields[A.VALIDITY])
        self.assertNotIn(A.CONTENT, changed.U[0].fields)
        self.assertEqual(s.U, (UNIT,))


class PostTests(TestCase):
    def test_decision_point_resume_and_unchanged_operation(self):
        class ResumableTask(Task):
            def restore(self):
                raise AssertionError("Expected decision point restore")

            def restore_point(self, point):
                assert point["expected_state_ref"] == ref({})
                return Session()

        captured = CTX.capture(
            SNAP.retrieval,
            SNAP.context_seed,
            SNAP.original_observation.prepared.policy,
            decision_point={"expected_state_ref": ref({})},
        )
        report = harness(UPDATE).run(captured, ResumableTask())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["resume_mode"], "decision_point")
        self.assertEqual(
            [r["initial_state_ref"] for r in report["task_traces"]], [ref({}), ref({})]
        )
        self.assertIsNone(report["decision_record"]["decision_inputs"].decision_point)
        missing_ref = CTX.capture(
            SNAP.retrieval,
            SNAP.context_seed,
            SNAP.original_observation.prepared.policy,
            decision_point={"state": {}},
        )
        self.assertEqual(
            harness(UPDATE).run(missing_ref, ResumableTask())["status"], "missing_input"
        )
        self.assertEqual(harness(UPDATE).run(captured, Task())["status"], "unsupported")
        unchanged = deepcopy(UPDATE)
        unchanged["proposal"]["operations"][0]["values"]["fields"]["Content"] = (
            "old gate"
        )
        self.assertEqual(harness(unchanged).run(SNAP, Task())["status"], "unchanged")

    def test_actual_tool_inputs_and_isolated_sessions(self):
        out = harness(UPDATE).run(SNAP, Task())
        self.assertEqual(out["status"], "completed")
        fb = out["task_feedback"]
        self.assertEqual(
            (fb["scores"], fb["outcome"], fb["exposure"]),
            ([0, 1], "improved", "verified"),
        )
        self.assertEqual(fb["cost_change"]["tool_calls"]["delta"], 0)
        self.assertEqual(
            [r["business_state"]["gate"] for r in out["task_traces"]], ["old", "new"]
        )
        self.assertEqual(
            [x[0]["status"] for x in fb["trajectory_checks"]], ["fail", "pass"]
        )
        self.assertEqual(SNAP.memory.U[0].fields[A.CONTENT], "old gate")

    def test_error_rejection_noop_and_repeats(self):
        no = dict(decision="NOOP", must_preserve=[])
        for decision, status in (
            ({}, "policy_error"),
            (dict(UPDATE, must_preserve=["missing"]), "proposal_rejected"),
            (no, "completed"),
        ):
            out = harness(decision).run(SNAP, Task())
            self.assertEqual(out["status"], status)
            self.assertEqual(len(out["task_traces"]), int(status == "completed"))
        self.assertEqual(out["task_feedback"]["status"], "single_run")
        for mode, n in (("fixed", 1), ("redraw", 3)):
            count = []

            def factory(a, b):
                h = harness(no)
                h.policy.callback = lambda _: count.append(True) or no
                return h

            report = run_repeats(
                factory, SNAP, Task(), [(1, 1), (2, 2), (3, 3)], mode=mode
            )
            self.assertEqual(len(report["reports"]), 3)
            self.assertEqual(len(count), n)

    def test_repeat_execution_failure_preserves_scored_runs(self):
        def factory(decision_seed, task_seed):
            result = harness(UPDATE)
            if task_seed == 2:
                result.agent.model.invoke = mock.Mock(
                    side_effect=TimeoutError("task timed out")
                )
            return result

        report = run_repeats(
            factory, SNAP, Task(), [(1, 1), (1, 2), (1, 3)], mode="fixed"
        )
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["remaining_not_run"], 0)
        self.assertEqual(
            report["repeat_status_counts"], {"completed": 2, "agent_error": 1}
        )
        self.assertEqual(
            [r["task_feedback"]["scores"] for r in report["reports"]],
            [[0, 1], [None, None], [0, 1]],
        )
        self.assertEqual(report["quality_outcomes"], {"improved": 2, "unknown": 1})
        self.assertEqual(report["repeat_variation"]["n_effective"], 2)

    def test_absent_exposure_keeps_measured_delta(self):
        report = harness(UPDATE).run(SNAP, Task())
        a, b = report["task_traces"]
        b["calls"][0]["request"] = deepcopy(a["calls"][0]["request"])
        fb = compare_runs([a, b], [0, 1])
        self.assertEqual(
            (fb["quality_change"], fb["exposure"], fb["outcome"]),
            ("improved", "absent", "unknown"),
        )


class StageTests(TestCase):
    def test_native_missing_or_unreplaceable(self):
        h = StageReplayHarness(CTX)

        def run(checkpoint, stage):
            return h.run(
                checkpoint,
                SEED,
                POLICY,
                SNAP,
                arms={"baseline": [], "b": [StagePatch(stage, "reverse")]},
                comparisons=[("baseline", "b", [])],
            )

        self.assertEqual(run(None, "rank")["status"], "missing_input")
        cp = Checkpoint("native", Q, 1, "store", BATCH, ())
        self.assertEqual(run(cp, "context")["status"], "unsupported")
        with mock.patch.object(HttpAgentClient, "run", side_effect=AssertionError):
            self.assertFalse(run(cp, "rank")["agent_api_called"])

    def test_five_stage_factorial_fixed_prefix_and_no_agent(self):
        ct = []

        def extract(h):
            ct.append("extract")
            self.assertFalse(hasattr(h, "query"))
            return h.history

        def organize(u):
            return MemoryState(tuple(Unit(k, {A.CONTENT: k}) for k in u.writes))

        def recall(r):
            return CandidateBatch(r.query, r.indexed.store.U, ref(r.indexed.store))

        impl = dict(
            extract=extract,
            organize=organize,
            index=lambda s: tuple(u.id for u in s.U),
            recall=recall,
            rank=native_rank,
        )
        binds = {
            (stage, "original"): (lambda root, fn=fn: fn) for stage, fn in impl.items()
        }
        binds["extract", "extra"] = lambda root: lambda h: extract(h) + ("C",)
        binds["rank", "reverse"] = lambda root: reverse_rank
        pipe = StagePipeline(binds, dict.fromkeys(impl, "original"))
        cp = StageCheckpoint(
            "test", Q, 2, "extract", HistoryInput(("A", "B"), MemoryState(), None), {}
        )
        x, y = StagePatch("extract", "extra"), StagePatch("rank", "reverse")
        arms = {"baseline": [], "x": [x], "y": [y], "xy": [x, y]}
        report = StageReplayHarness(CTX, pipeline=pipe).run(
            cp,
            SEED,
            POLICY,
            None,
            arms=arms,
            comparisons=[
                ("baseline", "x", []),
                ("baseline", "y", []),
                ("x", "xy", [dict(kind="field_visible", text="C")]),
            ],
        )
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(ct), 2)
        self.assertIsNone(report["comparisons"][0]["baseline_reproduced"])
        self.assertTrue(
            report["comparisons"][-1]["stage_effect_checks"][-1]["same_input"]
        )
        self.assertEqual(report["comparisons"][-1]["alignment"], "pass")
        self.assertEqual(report["comparisons"][-1]["task_effect"], "not_evaluated")
