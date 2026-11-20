"""Run a memory system on a shared QA case or replay a recorded retrieval offline."""

import argparse
import json
import os
from dataclasses import replace
from getpass import getpass
from pathlib import Path

from memory_system import SYSTEMS, memory_client
from memory_system.reasoningbank.retrieval import BgeConfig, read_bank

from .agents import ChatModel
from .evaluation import member_binding
from .pipeline import (
    AnswerTask as AnswerTask,
    AnswerSession as AnswerSession,
    DEEPSEEK,
    DEMO,
    QWEN,
    rank_replay,
    run_pipeline,
)
from .prompts import FeedbackSink, resolve_policy
from .records import plain, publish_json, restore_decision
from .stages import restore_checkpoint


SUCCESS_STATES = {"completed", "no_proposal"}


def build_parser(*, batch=False):
    p = argparse.ArgumentParser(
        description=__doc__
        if not batch
        else "运行一个记忆系统或依次运行全部系统；默认运行三套系统的 pipeline。",
        prog="./run.sh" if batch else None,
    )

    entries = ("pipeline", "post-retrieval", "stage-replay")
    if batch:
        p.add_argument("entry", choices=entries, nargs="?", default="pipeline")
        p.add_argument(
            "--system",
            choices=[*SYSTEMS, "all"],
            help="默认 all；重放时自动读取报告中的系统",
        )
        output = p.add_mutually_exclusive_group()
        output.add_argument(
            "--output-dir", type=Path, help="批次目录的父目录，默认 runs/local"
        )
        output.add_argument("--output", type=Path, help="为单个系统指定新报告路径")
    else:
        p.add_argument("entry", choices=entries)
        p.add_argument("--system", choices=SYSTEMS, required=True)
        p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--case",
        type=Path,
        help="JSON with id, history, question, accepted_answers, top_n",
    )
    p.add_argument(
        "--bank",
        type=Path,
        help="Use this ReasoningBank WebArena JSONL as the case history",
    )
    p.add_argument(
        "--from-report",
        type=Path,
        help="Replay a saved report offline unless --native-recall is selected",
    )
    p.add_argument(
        "--config",
        type=Path,
        help="JSON role configurations: memory_pipeline, decision, task",
    )
    p.add_argument(
        "--policy", help="Content-addressed decision policy or frozen policy reference"
    )
    p.add_argument(
        "--repository", type=Path, help="Policy and feedback artifact directory"
    )
    p.add_argument(
        "--split-plan", type=Path, help="JSON with plan and registered cases"
    )
    p.add_argument(
        "--stage-rules", type=Path, help="JSON diagnosis rules for stage proposals"
    )
    p.add_argument(
        "--native-recall",
        action="store_true",
        help="Allow a proposed native recall to call the memory model",
    )
    return p


def validate_args(p, args):
    if args.policy and (not args.repository or args.entry == "stage-replay"):
        p.error("--policy requires --repository and a decision entry point")
    if args.stage_rules and args.entry == "post-retrieval":
        p.error("Stage options require a stage replay")
    if args.native_recall and not args.stage_rules:
        p.error("--native-recall requires --stage-rules")
    if args.bank and args.system != "reasoningbank":
        p.error("--bank requires --system reasoningbank")
    if args.from_report and (
        args.entry != "stage-replay"
        or args.case
        or (args.config and not args.native_recall)
        or args.bank
        or args.split_plan
    ):
        p.error(
            "--from-report requires stage-replay and uses the recorded case and configuration"
        )
    if args.output and (args.output.exists() or args.output.is_symlink()):
        p.error("Choose a new report filename")


def read_key():
    return os.environ.get("MAAS_API_KEY") or getpass("MaaS key: ")


def execute(args, *, credential_provider=read_key, original=None):
    """Execute one validated system request and retain partial model ledgers on failure."""
    memory = decision = agent = None
    try:
        configs = json.loads(args.config.read_text()) if args.config else {}
        rules = json.loads(args.stage_rules.read_text()) if args.stage_rules else None
        if args.from_report:
            if original is None:
                original = json.loads(args.from_report.read_text())
            if original["system"] != args.system:
                raise ValueError("Recorded system does not match requested system")
            saved = (
                original["snapshot"]
                if "snapshot" in original
                else original["post_retrieval"]["snapshot"]
            )
            snapshot = restore_decision(saved)
            if args.native_recall:
                embedding = args.system == "reasoningbank"
                credential = credential_provider() if embedding else None
                original_calls = original.get("cost_breakdown", {}).get(
                    "memory_pipeline", []
                )
                defaults = (
                    original_calls[0].get("config", {})
                    if original_calls and not embedding
                    else {}
                )
                memory = memory_client(
                    replace(
                        BgeConfig() if embedding else QWEN,
                        **{**defaults, **configs.get("memory_pipeline", {})},
                    ),
                    credential,
                )
            binding = original.get("split_ref") or member_binding(original["case"])
            comparisons = original.get("stage_replay", {}).get("comparisons", [])
            recorded_diagnosis = original.get("stage_replay", {}).get("diagnosis") or (
                comparisons[0].get("diagnosis")
                if comparisons and rules is not None
                else None
            )
            replay = rank_replay(
                restore_checkpoint(original["checkpoint"]),
                snapshot,
                original["case"].get(
                    "expected_evidence", original["case"]["accepted_answers"][0]
                ),
                rules=rules,
                memory=memory,
                split_ref=binding,
                recorded_diagnosis=recorded_diagnosis,
            )
            report = plain(
                dict(
                    system=args.system,
                    case=original["case"],
                    checkpoint=original["checkpoint"],
                    snapshot=saved,
                    upstream_commit=original["upstream_commit"],
                    stage_replay=replay,
                    split_ref=binding,
                    source_report=str(args.from_report),
                    cost_breakdown=dict(
                        decision=[],
                        task=[],
                        evaluation=[],
                        memory_pipeline=memory.calls if memory else [],
                    ),
                )
            )
        else:
            case = json.loads(args.case.read_text()) if args.case else DEMO
            if args.bank:
                case = dict(case, history=read_bank(args.bank))
            binding = member_binding(
                case,
                json.loads(args.split_plan.read_text()) if args.split_plan else None,
            )
            artifact = (
                resolve_policy(
                    args.repository, args.policy, binding["split"], binding["plan_ref"]
                )
                if args.policy
                else None
            )
            if (
                binding["split"] == "test"
                and args.entry != "stage-replay"
                and not args.policy
            ):
                raise ValueError("Test decisions require a frozen --policy")
            embedding = args.system == "reasoningbank"
            credential = None
            if embedding or args.entry != "stage-replay":
                credential = credential_provider()
            memory = memory_client(
                replace(
                    BgeConfig() if embedding else QWEN,
                    **configs.get("memory_pipeline", {}),
                ),
                credential,
            )
            if args.entry != "stage-replay":
                decision = ChatModel(
                    replace(DEEPSEEK, **configs.get("decision", {})),
                    "decision",
                    credential,
                )
                agent = ChatModel(replace(QWEN, **configs.get("task", {})), "task")
            report = run_pipeline(
                args.system,
                case,
                memory,
                decision,
                agent,
                entry=args.entry,
                artifact=artifact,
                rules=rules,
                native_recall=args.native_recall,
                split_ref=binding,
                repository=args.repository,
            )
        if args.from_report and args.repository:
            report["learning_refs"] = FeedbackSink(args.repository).record_report(
                report
            )
    except Exception as e:
        report = dict(
            system=args.system,
            status="failed",
            error=str(e),
            cost_breakdown=dict(
                memory_pipeline=memory.calls if memory else [],
                decision=decision.calls if decision else [],
                task=agent.calls if agent else [],
            ),
        )
    return report


def report_status(report):
    if report.get("status") == "failed":
        return "failed"
    states = [
        report[key]["status"]
        for key in ("stage_replay", "post_retrieval")
        if key in report
    ]
    for state in states:
        if state not in SUCCESS_STATES:
            return state
    return (
        "completed" if "completed" in states else "no_proposal" if states else "failed"
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    report = execute(args)
    publish_json(args.output, report)
    statuses = {
        k: report[k]["status"]
        for k in ("post_retrieval", "stage_replay")
        if k in report
    }
    print(args.output, statuses or report.get("error"))
    if report_status(report) not in SUCCESS_STATES:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
