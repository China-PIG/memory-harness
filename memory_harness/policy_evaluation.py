"""Compare immutable operation policies on the same recorded deliveries and task sessions."""

import argparse
from copy import deepcopy
from dataclasses import replace
from getpass import getpass
import json
import os
from pathlib import Path

from .agents import ChatModel, HttpAgentClient
from .checks import compare_runs
from .pipeline import AnswerTask, DEEPSEEK, QWEN
from .context import ContextPipeline
from .evaluation import SplitPlan, aggregate, validate_split
from .policies import AgentProposalPolicy
from .post_retrieval import PostRetrievalHarness
from .prompts import DEFAULT_POLICY, PolicyLearner, freeze, resolve_policy, save_new
from .records import publish_json, ref, restore_decision, usage
from .view import ViewEditor


class PolicyEvaluationHarness:
    """An outer pair compares each policy's realized action, including NOOP."""

    def __init__(self, repository, harness_factory, task_factory=None):
        self.repository = repository
        self.harness_factory = harness_factory
        self.task_factory = task_factory or (
            lambda c: AnswerTask(c["id"], tuple(c["accepted_answers"]))
        )

    def run(self, versions, cases, split, capture, *, subset, seeds=(None,)):
        if len(versions) != 2 or versions[0] == versions[1] or not seeds:
            raise ValueError(
                "Two distinct policy references and a nonempty repeat plan are required"
            )
        if (
            subset not in ("dev", "validation", "test")
            or validate_split(split, cases)["status"] != "pass"
        ):
            raise ValueError("Invalid policy evaluation split")
        policies = [
            resolve_policy(self.repository, key, subset, ref(split)) for key in versions
        ]
        if ref(policies[0]) == ref(policies[1]):
            raise ValueError("Both arms resolve to the same policy")
        members = [case for case in cases if split.members[case["id"]] == subset]
        if not members:
            raise ValueError("Empty policy evaluation split")
        expected = [
            ref([versions, ref(split), c["id"], i])
            for c in members
            for i in range(len(seeds))
        ]
        rows = []
        for case in members:
            binding = dict(split=subset, member=case["id"], plan_ref=ref(split))
            original = capture(case)
            if original["case"] != case:
                raise ValueError("Recorded task differs from registered case")
            if original.get("split_ref") != binding:
                raise ValueError("Capture belongs to a different split or dataset plan")
            saved = original.get("snapshot") or original["post_retrieval"]["snapshot"]
            snapshot = restore_decision(saved)
            if (
                snapshot.retrieval.query.id != case["id"]
                or snapshot.retrieval.query.text != case["question"]
            ):
                raise ValueError("Captured delivery belongs to a different query")
            task = self.task_factory(case)
            for i, seed in enumerate(seeds):
                key = ref([versions, ref(split), case["id"], i])
                outcomes = []
                for policy in policies:
                    try:
                        h = self.harness_factory(deepcopy(policy), seed)
                        result = h.run(
                            deepcopy(snapshot),
                            task,
                            pair_key=key,
                            split_ref=binding,
                            system_ref=original["system"],
                        )
                        traces = result["task_traces"]
                        trace = (
                            traces[-1]
                            if traces and traces[-1]["status"] == "completed"
                            else None
                        )
                        decision_calls = result["decision_record"]["decision_calls"]
                        outcomes.append(
                            dict(
                                report=result,
                                selected_trace=trace,
                                score=result["task_feedback"]["scores"][-1]
                                if trace
                                else None,
                                decision_usage=usage(decision_calls),
                                actual_task_usage=traces[-1].get("usage")
                                if traces
                                else None,
                                extra_control_usage=traces[0].get("usage")
                                if len(traces) == 2
                                else None,
                            )
                        )
                    except Exception as err:
                        outcomes.append(
                            dict(
                                report=dict(status="failed", error=str(err)),
                                selected_trace=None,
                                score=None,
                            )
                        )
                scores = [o["score"] for o in outcomes]
                if None in scores:
                    feedback = dict(
                        status="incomparable",
                        scores=scores,
                        attribution_status="unsupported",
                    )
                else:
                    feedback = compare_runs(
                        [o["selected_trace"] for o in outcomes], scores, normal=True
                    )
                for metric in ("total_tokens", "model_calls"):
                    before, after = (
                        o.get("decision_usage", {}).get(metric) for o in outcomes
                    )
                    feedback.setdefault("cost_change", {})["decision_" + metric] = dict(
                        before=before,
                        after=after,
                        delta=after - before if None not in (before, after) else None,
                    )
                rows.append(
                    dict(
                        pair_key=key,
                        task_id=case["id"],
                        sequence=case.get("sequence", case["id"]),
                        group=case.get("group", "all"),
                        repeat=i,
                        runs=outcomes,
                        feedback=feedback,
                        errors=[
                            o["report"]["status"]
                            for o in outcomes
                            if o["score"] is None
                        ],
                    )
                )
        summary = aggregate(rows, expected)
        report = dict(
            status="completed",
            split=subset,
            plan_ref=ref(split),
            versions=versions,
            seeds=seeds,
            failure_rule="unscored; retain every planned pair",
            pairs=rows,
            summary=summary,
            selection_rule="complete paired accuracy; ties retain the first policy",
        )
        if subset == "validation" and summary["n_scored"] == summary["n_planned"]:
            selected = int(summary["accuracy_b"] > summary["accuracy_a"])
            report_ref = save_new(self.repository, report)
            version = ref(policies[selected])
            selection = save_new(
                self.repository,
                dict(
                    split=subset,
                    plan_ref=ref(split),
                    version=version,
                    members=[c["id"] for c in members],
                    selected=True,
                    evaluation_ref=report_ref,
                ),
            )
            report.update(
                selection_ref=selection,
                frozen_ref=freeze(self.repository, version, selection),
            )
            if selected:
                baseline = ref(policies[0])
                control = save_new(
                    self.repository,
                    dict(
                        split=subset,
                        plan_ref=ref(split),
                        version=baseline,
                        selected=True,
                        role="prespecified control",
                        evaluation_ref=report_ref,
                    ),
                )
                report["control_frozen_ref"] = freeze(
                    self.repository, baseline, control
                )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    revise = sub.add_parser("revise")
    evaluate = sub.add_parser("evaluate")
    for command in (init, revise, evaluate):
        command.add_argument("--repository", type=Path, required=True)
    for command in (revise, evaluate):
        command.add_argument("--manifest", type=Path, required=True)
    revise.add_argument("--parent", required=True)
    revise.add_argument("--edits", type=Path, required=True)
    revise.add_argument("--feedback", nargs="*", type=Path, default=[])
    evaluate.add_argument("--policy", required=True, action="append")
    evaluate.add_argument(
        "--subset", choices=["dev", "validation", "test"], required=True
    )
    evaluate.add_argument("--seed", action="append", type=int)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "init":
        print(save_new(args.repository, DEFAULT_POLICY))
        return
    manifest = json.loads(args.manifest.read_text())
    split = SplitPlan(**manifest["plan"])
    cases = manifest["cases"]
    if args.action == "revise":
        edits = json.loads(args.edits.read_text())
        reports = [json.loads(path.read_text()) for path in args.feedback]
        reports = [r.get("post_retrieval", r) for r in reports]
        learner = PolicyLearner(args.repository, lambda *_: edits)
        print(learner.learn(args.parent, reports, split, cases))
        return
    if args.output.exists():
        parser.error("Choose a new evaluation output path")
    credential = os.environ.get("MAAS_API_KEY") or getpass("MaaS key: ")

    def factory(policy, seed):
        decision = ChatModel(replace(DEEPSEEK, seed=seed), "decision", credential)
        task = ChatModel(replace(QWEN, seed=seed), "task")
        return PostRetrievalHarness(
            ContextPipeline(),
            ViewEditor(),
            AgentProposalPolicy(decision, policy),
            HttpAgentClient(task),
        )

    def capture(case):
        path = args.manifest.parent / manifest["reports"][case["id"]]
        return json.loads(path.read_text())

    report = PolicyEvaluationHarness(args.repository, factory).run(
        args.policy,
        cases,
        split,
        capture,
        subset=args.subset,
        seeds=args.seed or [None],
    )
    publish_json(args.output, report)
    print(args.output, report.get("frozen_ref", ""))


if __name__ == "__main__":
    main()
