from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness.agents import ChatModel
from memory_harness.checks import aligned_arguments, compare_runs, exposure_assessment
from memory_harness.cli import AnswerTask, QWEN, rank_replay, run_pipeline
from memory_harness.context import ContextPipeline
from memory_harness.evaluation import SplitPlan, SystemRunner, aggregate
from memory_harness.policy_evaluation import (
    PolicyEvaluationHarness,
    main as evaluate_cli,
)
from memory_harness.prompts import DEFAULT_POLICY, load, save_new
from memory_harness.records import ContextPolicy, ref, restore_decision
from memory_harness.stage_replay import StageReplayHarness, StagePatch
from memory_harness.stages import restore_checkpoint
from memory_system import SYSTEMS

RUNS = Path(__file__).resolve().parents[1] / "runs" / "review-001"


def read(name):
    return json.loads((RUNS / (name + ".json")).read_text())


class ReviewRegressions(TestCase):
    def test_task_weighting_partial_coverage_and_attribution(self):
        rows = [
            dict(
                pair_key=str(i),
                task_id=str(i),
                sequence="long" if i < 3 else "short",
                repeat=0,
                group="one",
                feedback=dict(
                    status="paired",
                    scores=[0, int(i < 3)],
                    attribution_status="eligible" if i in (0, 3) else "unsupported",
                ),
            )
            for i in range(4)
        ]
        out = aggregate(rows, [r["pair_key"] for r in rows])
        self.assertEqual(
            (
                out["delta_accuracy"],
                out["by_repeat"][0]["accuracy_b"],
                out["by_group"]["one"]["transitions"]["wrong_to_right"],
            ),
            (0.75, 0.75, 3),
        )
        self.assertEqual(out["n_independent"], 2)
        self.assertEqual(
            (out["delta_accuracy_attributable"], out["n_attributable"]), (0.5, 2)
        )
        rows[-1]["feedback"].update(status="incomparable", scores=[None, None])
        partial = aggregate(rows, [r["pair_key"] for r in rows])
        self.assertEqual(
            (partial["n_planned"], partial["n_scored"], partial["delta_accuracy"]),
            (4, 3, 1.0),
        )
        self.assertIsNone(partial["complete_plan_delta_accuracy"])

    def test_real_ablation_score_trace_and_request_provenance(self):
        report = read("reasoningbank-ablation")["post_retrieval"]
        record = report["decision_record"]
        self.assertEqual(record["decision"], "operate")
        self.assertEqual(record["proposal"]["operations"][0]["kind"], "DELETE")
        self.assertEqual(
            record["prompt_ref"],
            ref(record["decision_calls"][0]["request"]["messages"]),
        )
        self.assertEqual(
            record["decision_observation_ref"], ref(record["decision_observation"])
        )
        self.assertEqual(
            record["decision_observation"]["calls_ref"], ref(record["decision_calls"])
        )
        self.assertTrue(record["compiled_plan_ref"])
        a, b = report["task_traces"]
        feedback = compare_runs([a, b], report["task_feedback"]["scores"])
        self.assertEqual(
            (feedback["exposure"], feedback["gt_change"]), ("verified", "unchanged")
        )
        self.assertNotEqual(a["expected_payload"], b["expected_payload"])
        shadow = deepcopy(b)
        shadow["calls"] = [a["calls"][0], b["calls"][0]]
        self.assertEqual(exposure_assessment(a, shadow)["state"], "absent")
        self.assertEqual(len(exposure_assessment(a, shadow)["requests"]), 2)
        shadow.update(criteria_ref="changed", criteria={"ground_truth": ["different"]})
        diff = compare_runs([a, shadow], [0, 1])
        self.assertEqual(
            (diff["status"], diff["gt_change"]), ("incomparable", "changed")
        )

        def tool(name, value):
            return dict(type="tool_call", name=name, arguments={"v": value})

        args = aligned_arguments(
            {"events": [tool("lookup", 1), tool("update", 2)]},
            {"events": [tool("lookup", 1), tool("check", 0), tool("update", 3)]},
        )
        self.assertEqual(
            [(r["tool"], r["before_index"], r["after_index"]) for r in args],
            [("update", 1, 2)],
        )

    def test_diagnosis_proposes_rank_patch_for_each_real_backend(self):
        for name in SYSTEMS:
            report = read(name)
            cp = restore_checkpoint(report["checkpoint"])
            snap = restore_decision(report["post_retrieval"]["snapshot"])
            rules = [
                dict(
                    stage="rank",
                    observed=True,
                    context_status="pass",
                    strategy="lexical-v1",
                    basis="test recorded observed stage",
                )
            ]
            replay = rank_replay(cp, snap, "Cedar Gate", rules=rules)
            self.assertEqual(replay["status"], "completed")
            self.assertTrue(replay["proposals"][0]["evidence_ref"])
            self.assertTrue(replay["comparisons"][0]["baseline_reproduced"])
            self.assertIsNone(replay["arm_reports"]["candidate-1"]["task_id"])
            self.assertIn("fused", replay["capabilities"])
            self.assertEqual(
                rank_replay(cp, snap, "absent text", rules=rules)["status"],
                "no_proposal",
            )

        def recall(fixed):
            return fixed.candidates

        runner = StageReplayHarness(ContextPipeline(), recall={"test": recall})
        event = dict(
            seed=snap.context_seed,
            policy=snap.original_observation.prepared.policy,
            original=snap,
            checkpoint=cp,
        )
        seq = runner.run_events(
            [dict(event, event_id="1"), dict(event, event_id="2")],
            arms={"baseline": [], "modified": [StagePatch("recall", "test")]},
            comparisons=[("baseline", "modified", [])],
        )
        self.assertEqual([e["event_id"] for e in seq["events"]], ["1", "2"])
        self.assertEqual(seq["status"], "completed")

    def test_normal_execution_binds_initial_store_and_extraction(self):
        runner = SystemRunner(
            SYSTEMS["memochat"], QWEN, QWEN, lambda c: AnswerTask(c["id"], ("ok",))
        )
        case = dict(id="x", question="?", history=["new"])

        def complete(model, payload, **kwargs):
            prompt = payload["messages"][0]["content"]
            val = (
                "ok"
                if model.role == "task"
                else (
                    '[{"topic":"abc","summary":"native","start":1,"end":1}]'
                    if "Topic Options:" not in prompt
                    else "2"
                )
            )
            model.calls.append(dict(request=payload, response=val))
            return dict(role="assistant", content=val)

        with mock.patch.object(ChatModel, "invoke", complete):
            original = runner.version()
            alt = runner.version(extraction="window-v1")
            self.assertEqual({k for k in alt if original[k] != alt[k]}, {"extraction"})
            base = runner.run(original, [case], ["k"], None)[0]
            modified = runner.run(alt, [case], ["k"], None)[0]
            self.assertNotEqual(base["checkpoint"].store, modified["checkpoint"].store)
            seeded = runner.version(initial_state=base["checkpoint"].store)
            self.assertEqual(
                {k for k in seeded if original[k] != seeded[k]}, {"initial_state"}
            )
            restored = runner.run(seeded, [dict(case, history=[])], ["k"], None)[0]
            self.assertEqual(restored["checkpoint"].store, base["checkpoint"].store)
            self.assertIn("memory_system/__init__.py", seeded["sources"])
            self.assertIn("memory_harness/_http.py", seeded["sources"])

    def test_outer_policy_errors_retained_and_validation_selects_winner(self):
        capture = read("reasoningbank")
        controlled = read("reasoningbank-ablation")["post_retrieval"]
        case = capture["case"]
        split = SplitPlan({case["id"]: "validation"}, (), "review")
        with TemporaryDirectory() as repo:
            p = save_new(repo, DEFAULT_POLICY)
            q = save_new(repo, dict(DEFAULT_POLICY, rules={"variant": "alternate"}))

            def factory(policy, seed):
                def run(*args, **kwargs):
                    if policy["rules"] and seed == 2:
                        return dict(
                            status="policy_error",
                            task_traces=[],
                            decision_record={"decision_calls": []},
                        )
                    r = deepcopy(
                        controlled if policy["rules"] else capture["post_retrieval"]
                    )
                    for t in r["task_traces"]:
                        t["pair_key"] = kwargs["pair_key"]
                    r["task_feedback"]["scores"][-1] = int(bool(policy["rules"]))
                    return r

                return mock.Mock(run=run)

            harness = PolicyEvaluationHarness(repo, factory)
            args = ([p, q], [case], split, lambda _: capture)
            with self.assertRaisesRegex(ValueError, "different split"):
                harness.run(*args, subset="validation", seeds=[1])
            capture = dict(
                capture,
                split_ref=dict(
                    split="validation", member=case["id"], plan_ref=ref(split)
                ),
            )
            partial = harness.run(*args, subset="validation", seeds=[1, 2])
            self.assertEqual(
                (partial["summary"]["n_planned"], partial["summary"]["n_scored"]),
                (2, 1),
            )
            self.assertNotIn("frozen_ref", partial)
            selected = harness.run(*args, subset="validation", seeds=[1])
            self.assertEqual(load(repo, selected["frozen_ref"])["version"], q)
            self.assertEqual(load(repo, selected["control_frozen_ref"])["version"], p)
            self.assertEqual(
                load(repo, selected["frozen_ref"])["executor"],
                selected["pairs"][0]["executor"],
            )
            control_cost = selected["extra_control_cost"]
            self.assertEqual(control_cost[0]["model_calls"]["observed_total"], 0)
            self.assertGreater(control_cost[1]["model_calls"]["observed_total"], 0)

    def test_validation_to_heldout_through_cli(self):
        cases = [
            dict(
                id=key,
                question="Which gate for " + key + "?",
                accepted_answers=["B"],
                history=["obsolete A"],
                top_n=1,
            )
            for key in ("v", "t")
        ]
        plan = SplitPlan({"v": "validation", "t": "test"}, (), "two-case-regression-v1")
        trim = dict(
            decision="operate",
            rationale="Remove obsolete evidence.",
            must_preserve=[],
            proposal=dict(kind="context_policy_change", memory_chars=0),
        )

        def invoke(model, payload, **_):
            text = payload["messages"][0]["content"]
            if model.role == "memory_pipeline":
                answer = "obsolete A"
            elif model.role == "decision":
                answer = json.dumps(
                    trim
                    if "trim-rule" in text
                    else {
                        "decision": "NOOP",
                        "rationale": "Retain the captured delivery.",
                        "must_preserve": [],
                    }
                )
            else:
                answer = "A" if "obsolete A" in text else "B"
            model.calls.append(
                dict(
                    request=deepcopy(payload),
                    response=answer,
                    total_tokens=2,
                    input_tokens=1,
                    output_tokens=1,
                )
            )
            return dict(role="assistant", content=answer)

        with (
            TemporaryDirectory() as tmp,
            mock.patch.object(ChatModel, "invoke", invoke),
            mock.patch.dict("os.environ", {"MAAS_API_KEY": "test-key"}),
        ):
            root = Path(tmp)
            repo = root / "policies"
            policies = [
                save_new(repo, DEFAULT_POLICY),
                save_new(repo, dict(DEFAULT_POLICY, rules={"trim-rule": "test"})),
            ]
            for case in cases:
                capture = run_pipeline(
                    "memagent",
                    case,
                    ChatModel(QWEN, "memory_pipeline"),
                    None,
                    None,
                    entry="stage-replay",
                    split_ref=dict(
                        split=plan.members[case["id"]],
                        member=case["id"],
                        plan_ref=ref(plan),
                    ),
                )
                (root / (case["id"] + ".json")).write_text(json.dumps(capture))
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    dict(
                        plan=plan.__dict__,
                        cases=cases,
                        reports={"v": "v.json", "t": "t.json"},
                    )
                )
            )
            for subset in ("validation", "test"):
                output = root / (subset + ".json")
                args = [
                    "eval",
                    "evaluate",
                    "--repository",
                    str(repo),
                    "--manifest",
                    str(manifest),
                    "--subset",
                    subset,
                    "--output",
                    str(output),
                    "--policy",
                    policies[0],
                    "--policy",
                    policies[1],
                ]
                with mock.patch("sys.argv", args):
                    evaluate_cli()
                report = json.loads(output.read_text())
                self.assertEqual(report["summary"]["delta_accuracy"], 1)
                if subset == "validation":
                    policies = [report["control_frozen_ref"], report["frozen_ref"]]
                else:
                    self.assertEqual(report["pairs"][0]["task_id"], "t")

    def test_distinct_delivery_strategies_are_observable(self):
        snap = restore_decision(read("reasoningbank")["post_retrieval"]["snapshot"])
        contexts = ContextPipeline()
        partial = contexts.prepare(
            snap.memory, snap.context_seed, ContextPolicy(memory_chars=6)
        )
        whole = contexts.prepare(
            snap.memory, snap.context_seed, ContextPolicy("whole-fields-v1", 6)
        )
        self.assertTrue(partial.visible.U)
        self.assertFalse(whole.visible.U)
        reverse = replace(snap.memory, U=tuple(reversed(snap.memory.U)))
        ordered = contexts.prepare(
            reverse, snap.context_seed, ContextPolicy("unit-id-order-v1")
        )
        self.assertEqual(
            [u.id for u in ordered.visible.U], sorted(u.id for u in snap.memory.U)
        )
