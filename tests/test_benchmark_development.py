import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness.agents import ChatModel, ModelConfig
from memory_harness.benchmark_add_replay import canonical_add
from memory_harness.benchmark_dev_report import compare_policies, decision_budgets
from memory_harness.benchmark_experiment import work_directory
from memory_harness.benchmark_development import run_paired_development
from memory_harness.context import ContextPipeline
from memory_harness.core import Attribute, Unit
from memory_harness.prompts import POLICY_PRESETS
from memory_harness.records import ContextPolicy, ContextSeed, Query, plain
from memory_harness.stages import CandidateBatch, retrieve_snapshot


class PairedDevelopmentTests(TestCase):
    def test_budget_report_counts_physical_outputs_and_preserves_missing_usage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = work_directory(
                root, "dev", "longmemeval", "memagent", "q", 42, "discovery"
            )
            folder = directory / "paired/decision-v2/policies/P1/version"
            folder.mkdir(parents=True)
            call = {
                "id": "p",
                "request": {"max_tokens": 10},
                "input_tokens": 2,
                "output_tokens": 13,
            }
            retry = dict(call, id="retry", output_tokens=None)
            (folder / "decision.attempt-1.json").write_text(
                json.dumps({"calls": [retry]})
            )
            (folder / "decision.json").write_text(json.dumps({"calls": [retry, call]}))
            budget = decision_budgets(root, "memagent", "P1", "version", [("q", 42)])
            self.assertEqual(
                (budget["physical_calls"], budget["missing_output"]), (2, 1)
            )
            self.assertEqual(
                (budget["known_output_tokens"], len(budget["above_requested"])), (13, 1)
            )

    def test_replayed_add_changes_only_encoding_and_rejects_conflicting_ids(self):
        decision = {
            "status": "proposal_rejected",
            "decision": "operate",
            "rationale": "visible rule",
            "must_preserve": ["May 1"],
            "proposal": {
                "kind": "memory_operations",
                "operations": [
                    {
                        "kind": "ADD",
                        "scope": "U",
                        "targets": [],
                        "values": {
                            "id": "new",
                            "fields": {"Content": "May 1"},
                            "position": 1,
                        },
                    }
                ],
            },
        }
        op = decision["proposal"]["operations"][0]
        for targets in ([], ["new"]):
            op["targets"] = targets
            repaired = canonical_add(decision)
            r = repaired["proposal"]["operations"][0]
            self.assertEqual(r["targets"], ["new"])
            self.assertEqual(
                r["values"], {"fields": {"Content": "May 1"}, "position": 1}
            )
            self.assertEqual(repaired["must_preserve"], decision["must_preserve"])
            self.assertIn("id", op["values"])
        op["targets"] = ["different"]
        self.assertIsNone(canonical_add(decision))

    def test_new_gain_requires_observed_p0_and_verified_p1_delivery(self):
        rows = {
            "original": {"score": 0},
            "P0": {"score": None},
            "P1": {"score": 1, "intervention": {"delivered": True}},
        }
        self.assertTrue(compare_policies(rows)["p1_gain_p0_unscored"])
        self.assertFalse(compare_policies(rows)["p1_new_gain_vs_p0"])
        rows["P0"]["score"] = 0
        self.assertTrue(compare_policies(rows)["p1_new_gain_vs_p0"])
        rows["P1"]["intervention"]["delivered"] = False
        self.assertFalse(compare_policies(rows)["p1_gain"])
        rows["original"]["score"] = rows["P0"]["score"] = 1
        rows["P1"] = {"score": 0, "intervention": {"delivered": True}}
        self.assertTrue(compare_policies(rows)["p1_harm_avoided_by_p0"])

    def setUp(self):
        unit = Unit(
            "m1", {Attribute.CONTENT: "Meeting Friday. Prior schedule: Thursday."}
        )
        batch = CandidateBatch(
            Query("q1_abs", "When is the meeting?"), (unit,), "store"
        )
        self.snapshot = ContextPipeline().capture(
            retrieve_snapshot(batch, (unit,), 1),
            ContextSeed("Context: ", ""),
            ContextPolicy(),
        )
        self.decision = ChatModel(
            ModelConfig("decision", "local/tests", "openai", seed=1), "decision"
        )
        self.task = ChatModel(
            ModelConfig("task", "local/tests", "openai", seed=2), "task"
        )
        self.noop = {"decision": "NOOP", "rationale": "sufficient", "must_preserve": []}
        self.edit = {
            "decision": "operate",
            "rationale": "clarify date",
            "must_preserve": ["Friday"],
            "proposal": {
                "kind": "memory_operations",
                "operations": [
                    {
                        "kind": "UPDATE",
                        "scope": "U",
                        "targets": ["m1"],
                        "values": {
                            "fields": {
                                "Content": "Current meeting Friday; prior schedule Thursday."
                            }
                        },
                    }
                ],
            },
        }

    def run_case(self, directory, **kwargs):
        return run_paired_development(
            directory,
            plain(self.snapshot),
            benchmark="fixture",
            system="fixture",
            decision_model=self.decision,
            task_model=self.task,
            **kwargs,
        )

    def test_noop_shares_real_baseline_with_compiled_branch_and_checkpoints(self):
        calls = []

        def provider(endpoint, body, **kwargs):
            calls.append(body)
            if body["model"] == "decision":
                reply = json.dumps(
                    self.noop
                    if body["messages"][0]["content"].startswith("Decide")
                    else self.edit
                )
            else:
                reply = (
                    "Friday"
                    if "Current meeting" in body["messages"][0]["content"]
                    else "Thursday"
                )
            return {
                "choices": [{"message": {"content": reply}}],
                "model": body["model"],
            }

        with (
            TemporaryDirectory() as root,
            mock.patch("memory_harness.agents.post_json", provider),
        ):
            result = self.run_case(root)
            self.assertEqual([call["seed"] for call in calls], [1, 1, 2, 2])
            decision_queries = [
                json.loads(c["messages"][1]["content"])["query"] for c in calls[:2]
            ]
            self.assertEqual(decision_queries[0], decision_queries[1])
            self.assertNotEqual(
                decision_queries[0]["id"], self.snapshot.retrieval.query.id
            )
            self.assertEqual(
                decision_queries[0]["text"], self.snapshot.retrieval.query.text
            )
            self.assertNotIn("_abs", json.dumps(calls[:2]))
            self.assertEqual(result["task_id"], self.snapshot.retrieval.query.id)
            self.assertEqual(result["decision_input"]["version"], "decision-v2")
            self.assertTrue(
                result["arms"]["P1"]["decision_trace"].startswith("decision-v2/")
            )
            self.assertEqual(
                result["answers"],
                {"original": "Thursday", "P0": "Thursday", "P1": "Friday"},
            )
            self.assertEqual(
                result["original"]["task_trace"], result["arms"]["P0"]["task_trace"]
            )
            self.assertFalse(result["arms"]["P0"]["task_called"])
            self.assertTrue(result["arms"]["P1"]["compiled"])
            self.assertTrue(result["arms"]["P1"]["delivered"])
            self.assertEqual(result["scoring"], "pending_official_evaluator")
            trace = json.loads(
                (Path(root) / result["arms"]["P1"]["decision_trace"]).read_text()
            )
            self.assertEqual(
                trace["proposal"]["operations"], self.edit["proposal"]["operations"]
            )
            self.assertEqual(
                trace["calls"][0]["request"]["messages"][1], calls[0]["messages"][1]
            )
            self.assertEqual(self.run_case(root), result)
            self.assertEqual(len(calls), 4)

    def test_rejects_invalid_proposal_and_resumes_transport_failure_only(self):
        counts = {"decision": 0, "task": 0}
        invalid = dict(
            self.edit,
            proposal={
                "kind": "memory_operations",
                "operations": [
                    {
                        "kind": "DELETE",
                        "scope": "U",
                        "targets": ["missing"],
                        "values": {},
                    }
                ],
            },
        )

        def provider(endpoint, body, **kwargs):
            role = body["model"]
            counts[role] += 1
            if role == "decision" and counts[role] == 1:
                raise TimeoutError("temporary")
            reply = json.dumps(invalid if role == "decision" else "Friday")
            return {"choices": [{"message": {"content": reply}}]}

        with (
            TemporaryDirectory() as root,
            mock.patch("memory_harness.agents.post_json", provider),
        ):
            policies = {"P0": POLICY_PRESETS["P0"]}
            failed = self.run_case(root, policies=policies)
            self.assertEqual(failed["arms"]["P0"]["status"], "decision_error")
            self.assertIsNone(failed["answers"]["P0"])
            rerun = self.run_case(root, policies=policies)
            self.assertEqual(rerun["arms"]["P0"]["status"], "proposal_rejected")
            self.assertFalse(rerun["arms"]["P0"]["compiled"])
            self.assertFalse(rerun["arms"]["P0"]["task_called"])
            self.assertIsNone(rerun["answers"]["P0"])
            self.assertNotEqual(failed["report_file"], rerun["report_file"])
            self.assertEqual(self.run_case(root, policies=policies), rerun)
            self.assertEqual(counts, {"decision": 2, "task": 1})
            with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                self.run_case(root, policies=policies, max_task_calls=3)

    def test_bounded_transport_retries(self):
        with (
            TemporaryDirectory() as root,
            mock.patch(
                "memory_harness.agents.post_json", side_effect=TimeoutError("busy")
            ) as api,
        ):
            for _ in range(4):
                result = self.run_case(root, policies={"P0": POLICY_PRESETS["P0"]})
            self.assertEqual(result["answers"], {"original": None, "P0": None})
            self.assertEqual(api.call_count, 4)
