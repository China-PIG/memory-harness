from copy import deepcopy
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness.agents import ChatModel, ModelConfig
from memory_harness.records import ref
from memory_harness.cli import AnswerTask
from memory_harness.evaluation import (
    RepeatPlan,
    SplitPlan,
    SystemEvaluationHarness,
    SystemRunner,
    aggregate,
    validate_split,
)
from memory_harness.prompts import DEFAULT_POLICY, PolicyLearner, freeze, load, save_new
from memory_system.memagent import MemAgent


class EvaluationTests(TestCase):
    def test_normal_frozen_sequences_and_missing_metric_coverage(self):
        cases = [
            dict(
                id="q1",
                sequence="s",
                history=["a"],
                question="q1?",
                accepted_answers=["a"],
            ),
            dict(
                id="q2",
                sequence="s",
                history=["b"],
                question="q2?",
                accepted_answers=["b"],
            ),
        ]
        split = SplitPlan({"q1": "test", "q2": "test"}, ("sequence",), "v1")
        config = ModelConfig("local", "http://unused", "ollama")
        task = lambda c: AnswerTask(c["id"], tuple(c["accepted_answers"]))
        runner = SystemRunner(MemAgent, config, config, task)
        observed = []

        def invoke(model, payload, **kwargs):
            text = payload["messages"][0]["content"]
            # Simulate a model at the HTTP seam. The native recurrent loop and
            # workspace, the normal runner, and the evaluator all execute.
            if model.role == "memory_pipeline":
                val = text.split("<section>")[1].split("</section>")[0].strip()
            else:
                val = text.split("<memory>")[1].split("</memory>")[0].strip()
                observed.append((text, val, model.config.seed))
            event = dict(
                request=deepcopy(payload),
                input_tokens=4,
                output_tokens=1,
                total_tokens=5,
                response=val,
            )
            if model.role == "task" and model.config.seed == 2:
                event.update(
                    input_tokens=None,
                    output_tokens=None,
                    total_tokens=None,
                    error="timed out",
                )
                model.calls.append(event)
                raise TimeoutError("timed out")
            model.calls.append(event)
            return dict(role="assistant", content=val)

        with (
            TemporaryDirectory() as root,
            mock.patch.object(ChatModel, "invoke", invoke),
        ):
            versions = []
            for rank in ("native", "reverse"):
                k = save_new(root, runner.version(rank=rank, top_n=1))
                val = save_new(root, dict(version=k, split="validation", selected=True))
                versions.append(freeze(root, k, val))
            result = SystemEvaluationHarness(root, {"memagent": runner}).run(
                versions, cases, split, RepeatPlan((0, 1, 2), 0)
            )
            summary = result["summary"]
            self.assertEqual(
                (
                    summary["n_scored"],
                    summary["n_independent"],
                    summary["n_error_pairs"],
                ),
                (6, 1, 2),
            )
            self.assertEqual(summary["transitions"]["both_pass"], 4)
            self.assertEqual(summary["cost_metrics"]["total_tokens"]["n_effective"], 4)
            self.assertEqual(len(observed), 12)
            self.assertEqual(summary["delta_accuracy"], 0)
            self.assertEqual(
                result["pairs"][1]["runs"][0]["checkpoint"].store, '["a", "b"]'
            )
            self.assertTrue(
                all(
                    out["runs"][0]["snapshot"].memory
                    == out["runs"][1]["snapshot"].memory
                    for out in result["pairs"]
                )
            )

    def test_splits_versions_and_feedback_are_isolated(self):
        descriptors = [dict(id="d", session="x"), dict(id="t", session="y")]
        split = SplitPlan({"d": "dev", "t": "test"}, ("session",), "s1")
        self.assertEqual(
            validate_split(split, [descriptors[0], dict(id="t", session="x")])[
                "status"
            ],
            "fail",
        )
        self.assertEqual(
            validate_split(split, [descriptors[0], dict(id="t")])["status"], "unknown"
        )
        with TemporaryDirectory() as root:
            parent = save_new(root, DEFAULT_POLICY)
            edit = dict(
                kind="bind_hypothesis",
                target="h1",
                value=dict(
                    status="unverified",
                    basis="human",
                    applicability="weekday entries",
                    expected_effect="preserve exceptions",
                    operation_pattern="UPDATE",
                    trajectory_expectations=[{"kind": "lookup_before_write"}],
                ),
                source="human",
                evidence_refs=["review"],
            )
            learner = PolicyLearner(root, lambda version, reports: [edit])
            record = dict(
                split_ref=dict(split="dev", member="d", plan_ref=ref(split)),
                policy_ref=parent,
            )
            child = learner.learn(
                parent, [dict(learning_records=[record])], split, descriptors
            )
            self.assertEqual(load(root, parent)["hypotheses"], {})
            self.assertEqual(
                load(root, child)["hypotheses"]["h1"]["status"], "unverified"
            )
            with self.assertRaises(ValueError):
                learner.learn(
                    parent,
                    [
                        dict(
                            learning_records=[
                                dict(record, split_ref=dict(split="dev", member="t"))
                            ]
                        )
                    ],
                    split,
                    descriptors,
                )
            val = save_new(
                root, dict(version=parent, split="validation", selected=True)
            )
            with self.assertRaises(ValueError):
                freeze(root, child, val)

    def test_preplanned_pairs_must_be_complete(self):
        with self.assertRaises(ValueError):
            aggregate([], ["missing"])
        with self.assertRaises(ValueError):
            aggregate([dict(pair_key="a"), dict(pair_key="a")], ["a", "b"])
