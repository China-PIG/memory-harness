"""Compare immutable operation policies on the same recorded deliveries and task sessions."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import sys
from pathlib import Path

from .agents import ChatModel, HttpAgentClient
from .checks import compare_runs
from .credentials import read_key
from .pipeline import AnswerTask, DEEPSEEK, QWEN
from .context import ContextPipeline
from .evaluation import SplitPlan, aggregate, validate_split
from .policies import AgentProposalPolicy
from .post_retrieval import PostRetrievalHarness
from .prompts import POLICY_PRESETS, PolicyLearner, freeze, resolve_policy, save_new
from .records import criteria_binding, plain, publish_json, ref, restore_decision, usage
from .view import ViewEditor


def decision_executor(calls, configured):
    """Separate scheduled seeds from the identity used to group independent repeats."""
    config = calls[0].get("config") if calls else None
    if not config and configured is not None:
        config = plain(configured)
    if not isinstance(config, dict) or not config.get("model"):
        return None, None
    actual = sorted({c["actual_model"] for c in calls if c.get("actual_model")})
    identity = {
        k: config.get(k)
        for k in ("model", "protocol", "temperature", "max_tokens", "timeout")
    }
    identity.update(
        endpoint_ref=ref(config.get("endpoint")),
        actual_models=actual,
        observation="provider_reported" if actual else "configured_only",
    )
    return identity, config.get("seed")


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
        tasks = [self.task_factory(case) for case in members]
        for task in tasks:
            criteria_binding(task)
        for case, task in zip(members, tasks, strict=True):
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
                        executor, decision_seed = decision_executor(
                            decision_calls,
                            getattr(
                                getattr(getattr(h, "policy", None), "model", None),
                                "config",
                                None,
                            ),
                        )
                        outcomes.append(
                            dict(
                                report=result,
                                executor=executor,
                                decision_seed=decision_seed,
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
                                else usage([]),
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
                executors = [o.get("executor") for o in outcomes]
                same_executor = (
                    executors[0] is not None
                    and executors[0] == executors[1]
                    and outcomes[0].get("decision_seed")
                    == outcomes[1].get("decision_seed")
                )
                if None in scores or not same_executor:
                    feedback = dict(
                        status="incomparable",
                        scores=scores,
                        attribution_status="unsupported",
                        limitations=["Missing or different decision executors/seeds"]
                        if not same_executor
                        else ["Unscored task arm"],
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
                    left, right = (
                        (o.get("extra_control_usage") or {}).get(metric)
                        for o in outcomes
                    )
                    feedback["cost_change"]["extra_control_" + metric] = dict(
                        before=left,
                        after=right,
                        delta=right - left if None not in (left, right) else None,
                    )
                rows.append(
                    dict(
                        pair_key=key,
                        executor=executors[0] if same_executor else None,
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
        control_cost = []
        for arm, version in enumerate(versions):
            usage_rows = [r["runs"][arm] for r in rows]
            totals = {}
            for metric in ("model_calls", "total_tokens"):
                observed = [
                    (item.get("extra_control_usage") or {}).get(metric)
                    for item in usage_rows
                ]
                seen = [v for v in observed if v is not None]
                totals[metric] = dict(
                    observed_total=sum(seen) if seen else None,
                    n_observed=len(seen),
                    n_planned=len(rows),
                )
            control_cost.append(dict(version=version, **totals))
        report = dict(
            status="completed",
            split=subset,
            plan_ref=ref(split),
            versions=versions,
            executor=summary.get("executor"),
            seeds=seeds,
            failure_rule="unscored; retain every planned pair",
            pairs=rows,
            summary=summary,
            extra_control_cost=control_cost,
            selection_rule="complete paired accuracy; ties retain the first policy",
        )
        if (
            subset == "validation"
            and summary.get("executor")
            and summary["n_scored"] == summary["n_planned"]
        ):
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
                    executor=summary["executor"],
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
                        executor=summary["executor"],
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
    init.add_argument(
        "--preset", choices=POLICY_PRESETS, default="P1",
        help="Initial decision policy (default: P1)",
    )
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
    try:
        execute(args, parser)
    except (OSError, ValueError, KeyError, TypeError) as err:
        print(
            json.dumps(
                {"status": "failed", "action": args.action, "error": str(err)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        raise SystemExit(2) from None


def execute(args, parser):
    if args.action == "init":
        print(save_new(args.repository, POLICY_PRESETS[args.preset]))
        return
    manifest = json.loads(args.manifest.read_text())
    split = SplitPlan(**manifest["plan"])
    cases = manifest["cases"]
    if args.action == "revise":
        edits = json.loads(args.edits.read_text())
        reports = [json.loads(path.read_text()) for path in args.feedback]
        if any(not isinstance(r, dict) for r in reports):
            raise ValueError("Expected a development post_retrieval feedback object")
        posts = [r.get("post_retrieval", r) for r in reports]
        if any(not isinstance(p, dict) for p in posts):
            raise ValueError("Expected a development post_retrieval report")
        reports = [item for post in posts for item in post.get("reports", [post])]
        learner = PolicyLearner(args.repository, lambda *_: edits)
        print(learner.learn(args.parent, reports, split, cases))
        return
    if args.output.exists():
        parser.error("Choose a new evaluation output path")
    credential = read_key()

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
