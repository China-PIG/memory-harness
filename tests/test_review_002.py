from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, mock

from memory_harness.agents import ChatModel
from memory_harness.checks import compare_runs
from memory_harness.context import ContextPipeline
from memory_harness.evaluation import (
    RepeatPlan,
    SplitPlan,
    SystemEvaluationHarness,
    SystemRunner,
    aggregate,
)
from memory_harness.pipeline import (
    AnswerSession,
    AnswerTask,
    DEEPSEEK,
    DEMO,
    QWEN,
    intervention_expectations,
    rank_replay,
    run_pipeline,
)
from memory_harness.policies import parse
from memory_harness.policy_evaluation import PolicyEvaluationHarness, main as policy_cli
from memory_harness.prompts import DEFAULT_POLICY, freeze, save_new
from memory_harness.records import TaskCriteria, ref, restore_decision
from memory_harness.stage_replay import StagePatch
from memory_harness.stages import StageCheckpoint, StagePipeline, restore_checkpoint
from memory_system import SYSTEMS

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / "runs/review-001/reasoningbank.json"


def shell(*args, cwd, **env):
    return subprocess.run(
        [str(ROOT / "run.sh"), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, **env},
    )


class ReviewTests(TestCase):
    def test_repeated_cli_runs_one_capture_and_counts_only_exposed_pairs(self):
        seen = []

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(
                    (self.path, body.get("seed", body.get("options", {}).get("seed")))
                )
                if self.path == "/decision":
                    answer = json.dumps(
                        dict(
                            decision="operate",
                            rationale="Remove obsolete gate",
                            must_preserve=["Cedar Gate"],
                            proposal=dict(
                                kind="context_policy_change", memory_chars=10
                            ),
                        )
                    )
                    response = dict(
                        choices=[dict(message=dict(role="assistant", content=answer))]
                    )
                else:
                    answer = (
                        "Cedar Gate; obsolete gate"
                        if self.path == "/memory"
                        else "wrong"
                        if "obsolete gate" in body["messages"][0]["content"]
                        else "Cedar Gate"
                    )
                    response = dict(message=dict(role="assistant", content=answer))
                data = json.dumps(dict(response, model=body["model"])).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server,
            TemporaryDirectory() as tmp,
        ):
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                config = {
                    k: {"endpoint": base + "/" + path, "seed": 12}
                    for k, path in (
                        ("decision", "decision"),
                        ("task", "task"),
                        ("memory_pipeline", "memory"),
                    )
                }
                Path(tmp, "config.json").write_text(json.dumps(config))
                for mode, decisions in (("fixed", [12]), ("redraw", [12, 13, 14])):
                    seen.clear()
                    result = shell(
                        "post-retrieval",
                        "--system",
                        "memagent",
                        "--config",
                        "config.json",
                        "--repeats",
                        3,
                        "--decision-mode",
                        mode,
                        "--output",
                        mode + ".json",
                        cwd=tmp,
                        MAAS_API_KEY="local-fixture",
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    post = json.loads(Path(tmp, mode + ".json").read_text())[
                        "post_retrieval"
                    ]
                    self.assertEqual(
                        [s for p, s in seen if p == "/decision"], decisions
                    )
                    self.assertEqual(
                        [s for p, s in seen if p == "/task"], [12, 12, 13, 13, 14, 14]
                    )
                    self.assertEqual(len([p for p, s in seen if p == "/memory"]), 3)
                    self.assertEqual(
                        post["repeat_variation"],
                        dict(
                            metric="exposed paired binary score delta",
                            n_effective=3,
                            mean=1,
                            std=0,
                        ),
                    )
                    for r in post["reports"][1:]:
                        if mode == "fixed":
                            self.assertEqual(
                                r["reused_decision_ref"],
                                ref(post["reports"][0]["decision_record"]),
                            )
                        else:
                            self.assertNotIn("reused_decision_ref", r)
                    if mode == "fixed":
                        followup = shell(
                            "stage-replay",
                            "--from-report",
                            mode + ".json",
                            "--intervention-evidence",
                            "--output",
                            "fixed-handoff.json",
                            cwd=tmp,
                            MAAS_API_KEY="",
                        )
                        self.assertEqual(followup.returncode, 0, followup.stderr)
                        specs = intervention_expectations(post)
                        self.assertEqual(
                            len(specs[0]["basis"]["repeat_feedback_refs"]), 3
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "fixed-proposal"):
                            intervention_expectations(post)
                first = shell(
                    "pipeline",
                    "--system",
                    "memagent",
                    "--config",
                    "config.json",
                    "--output",
                    "pair.json",
                    cwd=tmp,
                    MAAS_API_KEY="local-fixture",
                )
                self.assertEqual(first.returncode, 0, first.stderr)
                post = json.loads(Path(tmp, "pair.json").read_text())["post_retrieval"]
                replay = shell(
                    "stage-replay",
                    "--from-report",
                    "pair.json",
                    "--intervention-evidence",
                    "--output",
                    "handoff.json",
                    cwd=tmp,
                    MAAS_API_KEY="",
                )
                self.assertEqual(replay.returncode, 0, replay.stderr)
                check = json.loads(Path(tmp, "handoff.json").read_text())[
                    "stage_replay"
                ]["comparisons"][0]["checks"][0]
                self.assertEqual(check["expectation"]["text"], "Cedar Gate")
                self.assertEqual(
                    check["expectation"]["basis"]["task_feedback_ref"],
                    ref(post["task_feedback"]),
                )

                class OrderTask(AnswerTask):
                    def restore_point(self, point):
                        session = AnswerSession()
                        session.state.update(deepcopy(point["state"]))
                        return session

                live = AnswerSession()
                live.state.update(order="picked", step=2)
                resumed = run_pipeline(
                    "memagent",
                    DEMO,
                    ChatModel(
                        replace(QWEN, endpoint=base + "/memory"), "memory_pipeline"
                    ),
                    ChatModel(
                        replace(DEEPSEEK, endpoint=base + "/decision"), "decision"
                    ),
                    ChatModel(replace(QWEN, endpoint=base + "/task"), "task"),
                    entry="post-retrieval",
                    task=OrderTask(DEMO["id"], ("Cedar Gate",)),
                    decision_session=live,
                )["post_retrieval"]
                self.assertEqual(resumed["status"], "completed")
                self.assertEqual(resumed["resume_mode"], "decision_point")
                self.assertEqual(
                    [r["initial_state_ref"] for r in resumed["task_traces"]],
                    [ref(live.state)] * 2,
                )
                self.assertEqual(
                    resumed["snapshot"]["decision_point"]["state"], live.state
                )
                self.assertIsNone(
                    resumed["decision_record"]["decision_inputs"]["decision_point"]
                )
            finally:
                server.shutdown()
                thread.join()

    def test_registered_store_provenance_and_future_cutoff_before_calls(self):
        runner = SystemRunner(
            SYSTEMS["memagent"], QWEN, QWEN, lambda c: AnswerTask(c["id"], ("x",))
        )
        source = dict(id="d", history_end="2020-01-10", history=["old fact"])
        target = dict(
            id="t", history_end="2020-01-01", question="?", history=["new fact"]
        )
        with (
            TemporaryDirectory() as repo,
            mock.patch.object(
                ChatModel, "invoke", side_effect=AssertionError("unexpected model call")
            ),
        ):
            snapshot = runner.capture_initial_state(repo, source)

            def evaluate(state, end):
                split = SplitPlan(
                    {"d": "dev", "t": "test"},
                    (),
                    "ds",
                    {"d": source["history_end"], "t": end},
                    initial_store_refs={"d": [ref(snapshot)]},
                )
                versions = []
                for value in (None, state):
                    version = save_new(repo, runner.version(initial_state=value))
                    evidence = save_new(
                        repo,
                        dict(
                            version=version,
                            split="validation",
                            selected=True,
                            plan_ref=ref(split),
                        ),
                    )
                    versions.append(freeze(repo, version, evidence))
                return SystemEvaluationHarness(repo, {"memagent": runner}).run(
                    versions, [source, target], split, RepeatPlan()
                )

            with self.assertRaisesRegex(ValueError, "Future initial"):
                evaluate(snapshot, "2020-01-02")
            with self.assertRaisesRegex(ValueError, "registered source"):
                evaluate(snapshot["store"], "2020-01-12")
            with self.assertRaisesRegex(ValueError, "registered source"):
                evaluate(dict(snapshot, history_ref="tampered"), "2020-01-12")
            with mock.patch.object(
                runner, "run", return_value=[{"error": "planned failure"}]
            ):
                result = evaluate(snapshot, "2020-01-12")
            self.assertEqual(
                result["initial_memory_provenance"][1]["store_ref"],
                ref(snapshot["store"]),
            )

    def test_cli_multiple_recorded_events_and_combined_arms(self):
        original = json.loads(CAPTURE.read_text())
        event = dict(
            checkpoint=original["checkpoint"],
            snapshot=original["post_retrieval"]["snapshot"],
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "events.json")
            path.write_text(
                json.dumps(
                    dict(
                        system="reasoningbank",
                        case=original["case"],
                        upstream_commit=original["upstream_commit"],
                        retrieval_events=[
                            dict(event, event_id="first"),
                            dict(event, event_id="second"),
                        ],
                    )
                )
            )
            result = shell(
                "stage-replay",
                "--from-report",
                path,
                "--stage-plan",
                ROOT / "examples/recall-rank-plan.json",
                "--output",
                "replay.json",
                cwd=tmp,
                MAAS_API_KEY="",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(Path(tmp, "replay.json").read_text())
            self.assertFalse(any(report["cost_breakdown"].values()))
            self.assertEqual(
                [e["event_id"] for e in report["stage_replay"]["events"]],
                ["first", "second"],
            )
            for event in report["stage_replay"]["events"]:
                replay = event["replay"]
                self.assertEqual(
                    set(replay["arm_reports"]), {"baseline", "recall", "rank", "both"}
                )
                self.assertEqual(len(replay["comparisons"]), 3)
                for pair in replay["comparisons"]:
                    self.assertTrue(pair["baseline_reproduced"])
                    self.assertEqual(pair["task_effect"], "not_evaluated")

    def test_capabilities_and_fused_stage_guard(self):
        original = json.loads(CAPTURE.read_text())
        cp = restore_checkpoint(original["checkpoint"])
        snap = restore_decision(original["post_retrieval"]["snapshot"])
        rules = json.loads((ROOT / "examples/stage-rules.json").read_text())
        replay = rank_replay(cp, snap, "Cedar Gate", rules=rules)
        self.assertEqual(replay["status"], "unsupported")
        self.assertNotIn(
            "rerun-native-v1", replay["capabilities"]["strategies"]["recall"]
        )
        self.assertIn("--native-recall", replay["error"])
        # Keep the real candidate order, deliberately shorten top_n to test the loss rule.
        from memory_harness.stages import native_rank, retrieve_snapshot

        narrow = replace(cp, top_n=1)
        retrieval = retrieve_snapshot(cp.candidates, native_rank(cp.candidates, 1), 1)
        narrow_snap = ContextPipeline().capture(
            retrieval, snap.context_seed, snap.original_observation.prepared.policy
        )
        rank = rank_replay(narrow, narrow_snap, "Cedar Gate", rules=rules)
        self.assertEqual(
            rank["proposals"][0]["patch"], StagePatch("rank", "lexical-v1")
        )
        self.assertEqual(rank["comparisons"][0]["alignment"], "fail")
        from memory_harness.stages import HistoryInput

        checkpoint = StageCheckpoint(
            "memagent", cp.query, 1, "extract", HistoryInput((), snap.memory, None), {}
        )
        pipe = StagePipeline({("extract", "pretend"): lambda root: None}, {})
        with self.assertRaisesRegex(NotImplementedError, "fused"):
            pipe.validate_plan(checkpoint, {"x": [StagePatch("extract", "pretend")]})

    def test_normal_reasoningbank_uses_same_candidate_implementation(self):
        from memory_system.reasoningbank.retrieval import BgeConfig

        original = json.loads(CAPTURE.read_text())
        case = original["case"]
        runner = SystemRunner(
            SYSTEMS["reasoningbank"],
            BgeConfig(),
            QWEN,
            lambda c: AnswerTask(c["id"], tuple(c["accepted_answers"])),
        )
        version = runner.version(recall="query-overlap-v1", rank="lexical-v1")
        with (
            mock.patch.dict(os.environ, {"MAAS_API_KEY": ""}),
            mock.patch.object(
                ChatModel,
                "invoke",
                return_value={"role": "assistant", "content": "Cedar Gate"},
            ),
        ):
            normal = runner.run(version, [case], ["pair"], 0)[0]
        replay = rank_replay(
            restore_checkpoint(original["checkpoint"]),
            restore_decision(original["post_retrieval"]["snapshot"]),
            "Cedar Gate",
            plan=json.loads((ROOT / "examples/recall-rank-plan.json").read_text()),
        )
        self.assertEqual(
            normal["snapshot"].retrieval, replay["arm_reports"]["both"]["retrieval"]
        )
        self.assertEqual(normal["memory_calls"], [])

    def test_invalid_feedback_cli_and_legacy_decisions(self):
        decision = {"decision": "NOOP", "must_preserve": []}
        self.assertEqual(parse(decision), decision)
        with self.assertRaisesRegex(ValueError, "rationale"):
            parse(decision, require_rationale=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = save_new(root, DEFAULT_POLICY)
            (root / "manifest").write_text(
                json.dumps(
                    dict(
                        plan=dict(
                            members={"d": "dev"}, grouping_keys=[], source_version="v"
                        ),
                        cases=[{"id": "d"}],
                    )
                )
            )
            (root / "edits").write_text("[]")
            (root / "stage").write_text('{"stage_replay":{"learning_records":[]}}')
            argv = [
                "revise",
                "revise",
                "--repository",
                tmp,
                "--manifest",
                str(root / "manifest"),
                "--edits",
                str(root / "edits"),
                "--feedback",
                str(root / "stage"),
                "--parent",
                parent,
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                policy_cli()
            self.assertIn("post_retrieval", json.loads(err.getvalue())["error"])

    def test_executor_mismatch_and_separate_aggregates(self):
        original = json.loads(CAPTURE.read_text())
        case = original["case"]
        plan = SplitPlan({case["id"]: "validation"}, (), "v")
        original["split_ref"] = dict(
            member=case["id"], split="validation", plan_ref=ref(plan)
        )

        def factory(policy, seed):
            def run(snapshot, task, **kwargs):
                post = deepcopy(original["post_retrieval"])
                for t in post["task_traces"]:
                    t["pair_key"] = kwargs["pair_key"]
                post["decision_record"]["decision_calls"][0]["actual_model"] = (
                    "other" if policy["rules"] else "first"
                )
                return post

            return mock.Mock(run=run)

        with TemporaryDirectory() as repo:
            versions = [
                save_new(repo, p)
                for p in (DEFAULT_POLICY, dict(DEFAULT_POLICY, rules={"x": 1}))
            ]
            report = PolicyEvaluationHarness(repo, factory).run(
                versions, [case], plan, lambda _: original, subset="validation"
            )
        self.assertEqual(report["summary"]["n_scored"], 0)
        self.assertNotIn("frozen_ref", report)
        rows = [
            dict(
                pair_key="same scheduled pair",
                executor={"model": m},
                sequence="s",
                repeat=0,
                feedback={"status": "paired", "scores": [0, 1]},
            )
            for m in "abc"
        ]
        summary = aggregate(rows, ["same scheduled pair"] * 3)
        self.assertIsNone(summary["delta_accuracy"])
        self.assertEqual(
            {g["executor"]["model"] for g in summary["by_executor"].values()},
            set("abc"),
        )

    def test_handoff_requires_score_gain_for_single_and_fixed_repeats(self):
        post = json.loads((CAPTURE.parent / "reasoningbank-ablation.json").read_text())[
            "post_retrieval"
        ]
        post["decision_record"]["must_preserve"] = ["Cedar Gate"]

        def scored(scores):
            feedback = compare_runs(post["task_traces"], scores)
            return dict(post, task_feedback=feedback)

        tie, gain, loss = (scored(scores) for scores in ([1, 1], [0, 1], [1, 0]))
        self.assertEqual(tie["task_feedback"]["efficiency_change"], "improved")
        self.assertEqual(tie["task_feedback"]["outcome"], "improved")
        with self.assertRaisesRegex(ValueError, "improved task score"):
            intervention_expectations(tie)
        for runs in ([tie] * 3, [gain, tie, loss]):
            with self.assertRaisesRegex(ValueError, "improved score"):
                intervention_expectations(dict(mode="fixed", n_planned=3, reports=runs))
        basis = intervention_expectations(
            dict(mode="fixed", n_planned=3, reports=[tie, tie, gain])
        )[0]["basis"]
        self.assertEqual(basis["quality_outcomes"], ["flat", "flat", "improved"])
        self.assertEqual(
            basis["efficiency_outcomes"], ["improved", "improved", "not_applicable"]
        )
        self.assertEqual(basis["task_feedback_ref"], ref(gain["task_feedback"]))

    def test_scoring_and_intervention_evidence(self):
        for options in ({"score_scale": "graded"}, {"primary_costs": {"latency": 0}}):
            with self.assertRaises(ValueError):
                TaskCriteria("test", 1, **options)
        post = json.loads((CAPTURE.parent / "reasoningbank-ablation.json").read_text())[
            "post_retrieval"
        ]
        with self.assertRaisesRegex(ValueError, "improved"):
            intervention_expectations(post)
        a, b = deepcopy(post["task_traces"])
        del b["business_state"]
        feedback = compare_runs(
            [a, b], [1, 1], primary_costs={"tool_calls:unobserved": 0}
        )
        self.assertEqual(
            (feedback["result_change"], feedback["efficiency_change"]),
            ("unknown", "unknown"),
        )
