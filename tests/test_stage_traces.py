import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness import launcher
from memory_harness.agents import ChatModel
from memory_harness.context import ContextPipeline
from memory_harness.core import MemoryState, Organization, Relation, Unit
from memory_harness.evidence import diagnose, verify
from memory_harness.evaluation import SplitPlan, member_binding
from memory_harness.pipeline import rank_replay
from memory_harness.records import (
    ContextPolicy,
    ContextSeed,
    plain,
    ref,
    restore_decision,
)
from memory_harness.stage_aggregation import (
    aggregate_reports,
    revise_stage_rules,
    revision_rules,
)
from memory_harness.stage_replay import StagePatch, StageReplayHarness
from memory_harness.stages import (
    StageCheckpoint,
    native_rank,
    restore_checkpoint,
    retrieve_snapshot,
)
from memory_system.reasoningbank.retrieval import BgeM3

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "runs/review-001"
SPEC = dict(kind="evidence_present", text="Cedar Gate")
RULES = json.loads((ROOT / "examples/stage-rules.json").read_text())


def capture(name):
    raw = json.loads((CAPTURES / (name + ".json")).read_text())
    return (
        raw,
        restore_checkpoint(raw["checkpoint"]),
        restore_decision(raw["post_retrieval"]["snapshot"]),
    )


def narrow(cp, snap, k):
    retrieval = retrieve_snapshot(cp.candidates, native_rank(cp.candidates, k), k)
    return replace(cp, top_n=k), ContextPipeline().capture(
        retrieval, snap.context_seed, snap.original_observation.prepared.policy
    )


class EvidenceTests(TestCase):
    def test_literal_attribution_and_all_positions(self):
        for name, refs, indices in [
            ("reasoningbank", ["history-2"], [1]),
            ("memagent", ["working-memory"], [0]),
            (
                "memochat",
                ["6dd4ec9bb3aca730-0", "feb638967a9abfaf-1", "90130ea17ccb1dfa-2"],
                [0, 1, 2],
            ),
        ]:
            _, cp, snap = capture(name)
            report = rank_replay(cp, snap, "Cedar Gate")
            cmp = report["comparisons"][0]
            self.assertTrue(cmp["baseline_reproduced"])
            check = cmp["baseline_checks"][0]
            self.assertEqual(check["observed_refs"], refs)
            self.assertEqual(check["match_count"], len(refs))
            self.assertEqual(len(check["checked_refs"]), len(cp.candidates.units))
            ctx = cmp["evidence_journeys"]["a"][0]["hops"][-1]
            self.assertEqual([p["delivery_index"] for p in ctx["positions"]], indices)
            if name == "reasoningbank":
                self.assertEqual(ctx["positions"][0]["original_chars"], 92)
                self.assertEqual(cmp["diagnosis"][0]["stages"][-2]["rank"], 2)
            rank = cmp["stage_effect_checks"][-1]
            self.assertEqual(
                rank["status"], "not_applicable" if name == "memagent" else "pass"
            )

    def test_relation_structure_order_negation_and_unknown(self):
        u = Unit("u", {"Content": "edge-type"})
        v = Unit("v", {"Content": "more"})
        state = MemoryState(
            (u, v),
            (Relation("v", "edge-type", "u"),),
            (Organization("group", "group-label", ("u", "v")),),
            {"delivery_order": ["u", "v", "u"]},
        )
        ctx = ContextPipeline().prepare(state, ContextSeed("", ""), ContextPolicy())
        specs = [
            dict(kind="relation_visible", text="edge-type"),
            dict(
                kind="field_visible", text="group-label", where={"field": "Structure"}
            ),
            dict(kind="evidence_absent", text="edge-type", where={"field": "Content"}),
            dict(kind="relative_order", texts=["more", "edge-type"]),
            dict(kind="evidence_present", text="paraphrase", match="semantic"),
        ]
        checks = verify(ctx, specs)
        self.assertEqual(
            [c["observed_refs"] for c in checks[:3]], [["v"], ["group"], ["u"]]
        )
        self.assertEqual(checks[2]["status"], "fail")
        self.assertEqual(checks[2]["match_count"], 2)
        self.assertEqual(checks[3]["positions"], [10, 15])
        self.assertEqual(checks[4]["status"], "unknown")
        records = [dict(stage="organize", output=state)]
        for finding in diagnose(records, ctx, specs[:2]):
            self.assertTrue(finding["stages"][1]["observed"])
            self.assertIsNone(finding["stages"][2]["observed"])
            self.assertTrue(finding["stages"][-1]["observed"])

    def test_cut_before_after_and_another_visible_occurrence(self):
        _, cp, snap = capture("reasoningbank")
        retrieved = snap.retrieval
        records = [dict(stage="rank", output=retrieved)]
        for target, budget, visible, dropped in [
            ("Monday", 12, True, None),
            ("Cedar Gate", 85, False, "context"),
            ("North Gate", 85, True, None),
        ]:
            prepared = ContextPipeline().prepare_retrieval(
                retrieved, snap.context_seed, ContextPolicy(memory_chars=budget)
            )
            f = diagnose(
                records, prepared, [dict(kind="evidence_present", text=target)]
            )[0]
            self.assertEqual(f["dropped_stage"], dropped)
            ctx = f["stages"][-1]
            self.assertIs(ctx["observed"], visible)
            if dropped:
                self.assertEqual(ctx["reason"], "truncated")
            if target == "Monday":
                self.assertTrue(ctx["positions"][0]["truncated"])
                self.assertEqual(ctx["positions"][0]["visible_chars"], 12)
        # An unobserved suffix cannot localize a loss across the gap.
        f = diagnose([dict(stage="organize", output=retrieved.view)], prepared, [SPEC])[
            0
        ]
        self.assertIsNone(f["dropped_stage"])


class TracePipelineTests(TestCase):
    def test_sweep_search_and_no_improvement(self):
        for name, k in (("memagent", 1), ("memochat", 1), ("reasoningbank", 2)):
            _, cp, snap = capture(name)
            report = rank_replay(
                cp,
                snap,
                None,
                expectations=[SPEC],
                search=True,
                top_n_sweep=range(1, 6),
            )
            self.assertEqual(report["sensitivity"]["min_k"][ref(SPEC)]["native"], k)
            self.assertEqual(report["search"]["top"], [])
            lex = next(
                r
                for r in report["search"]["candidates"]
                if r["arm"] == "rank/lexical-v1"
            )
            self.assertEqual(lex["reorders"], name == "memochat")
            self.assertEqual(report["search"]["task_effect"], "not_evaluated")
        # Only reverse brings the last MemoChat unit (catering) into top 1.
        _, cp, snap = capture("memochat")
        cp, snap = narrow(cp, snap, 1)
        r = rank_replay(cp, snap, "The cafe opens", search=True)
        self.assertEqual(r["search"]["top"], ["rank/reverse"])
        r = rank_replay(cp, snap, ["The cafe opens", "Cedar Gate"], search=True)
        self.assertEqual(r["search"]["top"], [])
        self.assertEqual(
            next(c for c in r["search"]["candidates"] if c["arm"] == "rank/reverse")[
                "regressions"
            ],
            1,
        )

    def test_duplicate_evidence_and_payload_sweep(self):
        _, cp, snap = capture("memochat")
        cp, snap = narrow(cp, snap, 1)
        target = dict(SPEC, text="The cafe opens")
        r = rank_replay(
            cp, snap, None, expectations=[target, target], search=True, top_n_sweep=[1]
        )
        self.assertEqual(r["expectation_counts"], {"requested": 2, "unique": 1})
        self.assertEqual(len(r["comparisons"][0]["checks"]), 1)
        best = next(c for c in r["search"]["candidates"] if c["eligible"])
        self.assertEqual(best["coverage_gain"], 1)
        self.assertEqual(r["sensitivity"]["min_k"][ref(target)]["reverse"], 1)

        _, cp, snap = capture("reasoningbank")
        specs = [
            SPEC,
            dict(kind="baseline_preserved"),
            dict(kind="budget_respected", max_payload_chars=350),
        ]
        sweep = rank_replay(cp, snap, None, expectations=specs, top_n_sweep=[1, 2, 3])[
            "sensitivity"
        ]
        self.assertEqual(set(sweep["min_k"]), {ref(SPEC)})
        rows = [r for r in sweep["sweep"] if r["strategy"] == "native"]
        self.assertEqual(
            [r["payload_checks"][0]["status"] for r in rows], ["fail", "fail", "pass"]
        )
        self.assertEqual(
            [r["payload_checks"][1]["status"] for r in (rows[0], rows[-1])],
            ["pass", "fail"],
        )
        empty = rank_replay(cp, snap, "Cedar Gate", top_n_sweep=[100])["sensitivity"]
        self.assertEqual((empty["status"], empty["tested"]), ("not_applicable", []))

    def test_old_duplicate_diagnosis_is_verified_before_deduplication(self):
        raw, cp, snap = capture("reasoningbank")
        old = raw["stage_replay"]["comparisons"][0]["diagnosis"]
        requirements = [old[0]["expectation"]] * 2
        for version, recorded in (
            (1, old),
            (
                2,
                rank_replay(cp, snap, None, expectations=requirements)["comparisons"][
                    0
                ]["diagnosis"],
            ),
        ):
            args = dict(expectations=requirements, rules=[], recorded_version=version)
            replay = rank_replay(
                cp, snap, None, recorded_diagnosis=recorded * 2, **args
            )
            self.assertEqual(replay["recorded_diagnosis_ref"], ref(recorded * 2))
            self.assertEqual(len(replay["diagnosis"]), 1)
            with self.assertRaisesRegex(ValueError, "Recorded diagnosis"):
                rank_replay(cp, snap, None, recorded_diagnosis=recorded, **args)

    def test_staged_checkpoint_sweep_and_rule_origin(self):
        raw, cp, snap = capture("memagent")
        staged = StageCheckpoint(
            cp.system, cp.query, cp.top_n, "rank", cp.candidates, {}
        )
        for rules in (None, RULES):
            r = rank_replay(staged, snap, "Cedar Gate", rules=rules, top_n_sweep=[1])
            self.assertEqual(
                (r["status"], r["sensitivity"]["status"]),
                ("unsupported", "unsupported"),
            )
            self.assertEqual(r["sensitivity"]["tested"], [])
        no_proposal = rank_replay(cp, snap, "Cedar Gate", rules=[])
        unavailable = rank_replay(cp, snap, "Cedar Gate", rules=RULES)
        self.assertEqual(
            (no_proposal["origin"], no_proposal["status"]), ("rule", "no_proposal")
        )
        self.assertEqual(
            (unavailable["origin"], unavailable["status"]), ("rule", "unsupported")
        )
        inputs = [(p.name, json.loads(p.read_text())) for p in CAPTURES.glob("*.json")]
        inputs.append(("new", dict(raw, stage_replay=no_proposal)))
        self.assertEqual(aggregate_reports(inputs)["legacy_files"], 4)

    def test_development_revision_and_legacy_integrity(self):
        raw, cp, snap = capture("reasoningbank")
        original = raw["stage_replay"]["comparisons"][0]["diagnosis"]
        rules = [
            dict(RULES[0], observed=True, context_status="pass", dropped_stage=None)
        ]
        r = rank_replay(
            cp, snap, "Cedar Gate", rules=rules, recorded_diagnosis=original
        )
        self.assertEqual(r["recorded_diagnosis_ref"], ref(original))
        self.assertEqual(r["learning_records"][0]["rule_outcome"], "contradicted")
        bad = deepcopy(original)
        bad[0]["context"]["observed_refs"] = ["history-2"]
        with self.assertRaisesRegex(ValueError, "Recorded diagnosis"):
            rank_replay(cp, snap, "Cedar Gate", rules=rules, recorded_diagnosis=bad)
        cp, snap = narrow(cp, snap, 1)
        case = raw["case"]
        plan = SplitPlan({case["id"]: "dev"}, (), "registered")
        manifest = dict(plan=plain(plan), cases=[case])
        binding = member_binding(case, manifest)
        r = rank_replay(cp, snap, "Cedar Gate", rules=RULES, split_ref=binding)
        self.assertEqual(r["learning_records"][0]["rule_outcome"], "contradicted")
        report = dict(system=cp.system, case=case, stage_replay=r, split_ref=binding)
        revised = revise_stage_rules(RULES, RULES[1:], [report], manifest)
        self.assertEqual(revision_rules(revised), RULES[1:])
        self.assertEqual(revised["rule_outcomes"][ref(RULES[0])]["contradicted"], 1)
        with self.assertRaisesRegex(ValueError, "version"):
            revise_stage_rules(rules, [], [report], manifest)
        with self.assertRaisesRegex(ValueError, "Held-out"):
            revise_stage_rules(
                RULES,
                [],
                [dict(report, split_ref=dict(binding, split="test"))],
                manifest,
            )

    def test_reproduction_singleton_and_flat_coverage(self):
        _, cp, snap = capture("memagent")
        rule = dict(
            stage="rank",
            strategy="reverse",
            observed=True,
            context_status="pass",
            expected_change=False,
        )
        r = rank_replay(cp, snap, "Cedar Gate", rules=[rule])
        self.assertEqual(r["comparisons"][0]["stage_effect_status"], "pass")
        self.assertEqual(r["learning_records"][0]["rule_outcome"], "supported")
        _, cp, snap = capture("memochat")
        r = rank_replay(
            cp,
            snap,
            "Cedar Gate",
            rules=[dict(rule, strategy="lexical-v1", expected_change=True)],
        )
        self.assertEqual(r["learning_records"][0]["rule_outcome"], "flat")

    def test_recall_feasibility_uses_only_same_input_controls(self):
        _, cp, snap = capture("reasoningbank")
        runner = StageReplayHarness(
            ContextPipeline(),
            recall={
                "same": lambda c: c.candidates,
                "other": lambda c: replace(c.candidates, units=c.candidates.units[1:]),
            },
        )
        arms = {"baseline": [], "same": [StagePatch("recall", "same")]}
        for expected in ("unknown", "fail"):
            replay = runner.run(
                cp,
                snap.context_seed,
                snap.original_observation.prepared.policy,
                snap,
                arms=arms,
                comparisons=[("baseline", "same", [SPEC], {"recall": True})],
            )
            self.assertEqual(
                replay["comparisons"][0]["stage_effect_checks"][0]["status"], expected
            )
            arms["other"] = [StagePatch("recall", "other")]

        mismatch = runner.run(
            cp,
            snap.context_seed,
            snap.original_observation.prepared.policy,
            snap,
            arms=arms,
            comparisons=[("baseline", "other", [SPEC], {"recall": False})],
        )
        check = mismatch["comparisons"][0]["stage_effect_checks"][0]
        self.assertEqual(
            (check["status"], check["status_reason"]), ("fail", "compared")
        )

    def test_rule_feedback_roundtrip_through_cli(self):
        raw, _, _ = capture("memochat")
        case = raw["case"]
        manifest = dict(
            plan=plain(SplitPlan({case["id"]: "dev"}, (), ref(case))), cases=[case]
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            parent = [
                dict(
                    stage="rank",
                    strategy="lexical-v1",
                    observed=True,
                    context_status="pass",
                )
            ]
            for name, value in (
                ("parent", parent),
                (
                    "revised",
                    [dict(parent[0], basis="changed order with flat coverage")],
                ),
                ("manifest", manifest),
            ):
                (path / f"{name}.json").write_text(json.dumps(value))
            report_file = path / "feedback.json"
            report_args = [
                "stage-replay",
                "--from-report",
                str(CAPTURES / "memochat.json"),
            ]
            self.assertEqual(
                launcher.main(
                    [
                        *report_args,
                        "--stage-rules",
                        str(path / "parent.json"),
                        "--repository",
                        str(path / "store"),
                        "--output",
                        str(report_file),
                    ]
                ),
                0,
            )
            stage = json.loads(report_file.read_text())["stage_replay"]
            record = stage["learning_records"][0]
            for key in [
                record["policy_ref"],
                record["proposal_ref"],
                record["delivery_feedback_ref"],
                *record["rule_refs"],
            ]:
                self.assertEqual(
                    ref(json.loads((path / "store" / (key + ".json")).read_text())), key
                )
            revision = path / "revision.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "memory_harness.stage_aggregation",
                    "--parent",
                    str(path / "parent.json"),
                    "--revised",
                    str(path / "revised.json"),
                    "--manifest",
                    str(path / "manifest.json"),
                    "--feedback",
                    str(report_file),
                    "--output",
                    str(revision),
                ],
                cwd=ROOT,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                launcher.main(
                    [
                        "stage-replay",
                        "--from-report",
                        str(report_file),
                        "--stage-rules",
                        str(revision),
                        "--output",
                        str(path / "next.json"),
                    ]
                ),
                0,
            )
            final = json.loads((path / "next.json").read_text())["stage_replay"]
            self.assertEqual(
                final["rule_version"], json.loads(revision.read_text())["version"]
            )
            self.assertEqual(final["learning_records"][0]["rule_outcome"], "flat")

    def test_old_and_new_summary_and_repeat_identity(self):
        legacy, current = [], []
        for p in sorted(CAPTURES.glob("*.json")):
            raw, cp, snap = capture(p.stem)
            legacy.append((str(p), raw))
            stage = rank_replay(cp, snap, "Cedar Gate", top_n_sweep=[1, 2, 3, 4])
            current.append((str(p), dict(raw, stage_replay=stage)))
        for reports, files, key, status in (
            (legacy, 4, "1", "fail"),
            (current, 0, "2", "not_applicable"),
        ):
            s = aggregate_reports(reports)
            self.assertEqual(
                (
                    s["legacy_files"],
                    s["independent_tasks"],
                    s["events"],
                    s["comparisons"],
                ),
                (files, 1, 3, 3),
            )
            self.assertEqual(
                s["by_system"]["memagent"]["stages"][key]["rank"][status], 1
            )
        self.assertEqual(
            sorted(
                next(iter(row["delivery"].values()))["payload_chars"]
                for row in s["by_system"].values()
            ),
            [401, 953, 1335],
        )
        s = aggregate_reports(current + [("repeat", dict(current[-1][1], repeat_id=2))])
        self.assertEqual(
            (s["independent_tasks"], s["events"], s["comparisons"]), (1, 4, 4)
        )

    def test_cli_gate_checks_the_captured_payload(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp, "replay.json")
            for source in sorted(CAPTURES.glob("*.json")):
                with self.subTest(source=source.name):
                    out = dest.with_name(source.name)
                    args = [
                        "stage-replay",
                        "--from-report",
                        str(source),
                        "--check",
                        "--output",
                        str(out),
                    ]
                    self.assertEqual(launcher.main(args), 0)
                    report = json.loads(out.read_text())
                    self.assertTrue(report["regression_check"]["passed"])
                    if source.stem == "memagent":
                        self.assertEqual(
                            report["stage_replay"]["comparisons"][0][
                                "stage_effect_status"
                            ],
                            "not_applicable",
                        )
            raw, _, _ = capture("reasoningbank")
            prepared = raw["post_retrieval"]["snapshot"]["original_observation"][
                "prepared"
            ]
            prepared["payload"]["messages"][0]["content"] += " DIFF"
            tampered = Path(tmp, "tampered.json")
            tampered.write_text(json.dumps(raw))
            self.assertEqual(
                launcher.main(
                    [
                        "stage-replay",
                        "--from-report",
                        str(tampered),
                        "--check",
                        "--output",
                        str(dest),
                    ]
                ),
                1,
            )
            failures = json.loads(dest.read_text())["regression_check"]["failures"]
            self.assertTrue(
                any(
                    f.get("check") == "baseline"
                    and f.get("comparison") == "baseline/reverse"
                    for f in failures
                )
            )

    def test_cli_gate_on_all_events(self):
        raw, _, _ = capture("reasoningbank")
        event = dict(
            checkpoint=raw["checkpoint"], snapshot=raw["post_retrieval"]["snapshot"]
        )
        raw["retrieval_events"] = [
            dict(event, event_id="first"),
            dict(event, event_id="second", expected_evidence=["missing"]),
        ]
        with TemporaryDirectory() as root:
            path = Path(root, "capture.json")
            path.write_text(json.dumps(raw))
            for i, prefix in enumerate(
                ([str(ROOT / "run.sh")], [sys.executable, "-m", "memory_harness.cli"])
            ):
                dest = Path(root, f"r{i}.json")
                args = [
                    *prefix,
                    "stage-replay",
                    "--system",
                    "reasoningbank",
                    "--from-report",
                    str(path),
                    "--check",
                    "--output",
                    str(dest),
                ]
                run = subprocess.run(args, capture_output=True, timeout=20, cwd=ROOT)
                self.assertEqual(run.returncode, 1, run.stderr)
                report = json.loads(dest.read_text())
                self.assertEqual(
                    [f["event_id"] for f in report["regression_check"]["failures"]],
                    ["second"],
                )
                failure = report["regression_check"]["failures"][0]["check"]
                spec = report["stage_replay"]["events"][1]["replay"]["comparisons"][0][
                    "checks"
                ][0]["expectation"]
                self.assertEqual(
                    failure, {"kind": spec["kind"], "expectation_ref": ref(spec)}
                )
                self.assertFalse(any(report["cost_breakdown"].values()))

    def test_three_system_pipeline_with_local_provider_fixtures(self):
        # The adapters, context construction, decision/QA and both harness entries
        # execute normally. Only provider responses are supplied by fixtures.
        with TemporaryDirectory() as tmp:
            for name in ("memagent", "memochat", "reasoningbank"):
                raw, _, _ = capture(name)
                memory = iter(raw["cost_breakdown"]["memory_pipeline"])

                def invoke(model, payload, **kwargs):
                    if model.role == "memory_pipeline":
                        answer = next(memory)["response"]
                    elif model.role == "decision":
                        answer = json.dumps(
                            dict(
                                decision="NOOP",
                                rationale="The gate is present.",
                                must_preserve=[],
                            )
                        )
                    else:
                        answer = "Cedar Gate"
                    model.calls.append(dict(request=payload, response=answer))
                    return dict(role="assistant", content=answer)

                out = Path(tmp, name + ".json")
                with (
                    mock.patch.dict("os.environ", {"MAAS_API_KEY": "fixture"}),
                    mock.patch.object(ChatModel, "invoke", invoke),
                    mock.patch.object(
                        BgeM3, "embed", lambda self, texts: [[1.0, 0.0] for _ in texts]
                    ),
                ):
                    self.assertEqual(
                        launcher.main(
                            ["pipeline", "--system", name, "--output", str(out)]
                        ),
                        0,
                    )
                report = json.loads(out.read_text())
                self.assertEqual(
                    report["post_retrieval"]["task_feedback"]["scores"], [1]
                )
                cmp = report["stage_replay"]["comparisons"][0]
                self.assertTrue(cmp["baseline_reproduced"])
                self.assertEqual(cmp["task_effect"], "not_evaluated")
                self.assertTrue(
                    cmp["evidence_journeys"]["a"][0]["hops"][-1]["observed"]
                )
