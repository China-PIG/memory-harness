"""Run a memory system on a shared QA case or replay a recorded retrieval offline."""

import argparse
import json
import os
import re
from dataclasses import dataclass, replace
from getpass import getpass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from memory_system import SYSTEMS, memory_client
from memory_system.reasoningbank.retrieval import BgeConfig, read_bank

from .agents import ChatModel, HttpAgentClient, ModelConfig
from .context import ContextPipeline
from .policies import AgentProposalPolicy
from .post_retrieval import PostRetrievalHarness
from .records import ContextPolicy, Query, plain, publish_json, restore_decision
from .stage_replay import StagePatch, StageReplayHarness
from .stages import build_checkpoint, native_rank, restore_checkpoint, retrieve_snapshot
from .view import ViewEditor

QWEN = ModelConfig(
    "qwen3.5:4b-q4_K_M-memory32k", "https://node.tail3c6c36.ts.net/api/chat", "ollama"
)
DEEPSEEK = ModelConfig(
    "deepseek-v4.1-flash",
    "https://api.modelarts-maas.com/v2/chat/completions",
    "openai",
    max_tokens=2048,
)
DEMO = dict(
    id="museum-delivery-v1",
    history=[
        "Monday log: the museum planned to receive the glass case at North Gate.",
        "Tuesday update: for the glass case only, use Cedar Gate on Friday. This replaces North Gate.",
        "Friday catering deliveries still use North Gate. The cafe opens at nine.",
    ],
    question="Which gate should receive the museum's glass case on Friday? Give the gate name.",
    accepted_answers=["Cedar Gate"],
    top_n=5,
)


class AnswerSession:
    def __init__(self):
        self.state = {}

    def execute(self, name, args):
        raise ValueError(f"Unknown task tool {name}")


@dataclass(frozen=True)
class AnswerTask:
    id: str
    answers: tuple

    def restore(self):
        return AnswerSession()

    def score(self, run):
        answer = re.sub(
            r"^therefore,? the answer is\s*", "", run["answer"].strip(), flags=re.I
        )
        return int(
            answer.strip(" .()\n").casefold() in {x.casefold() for x in self.answers}
        )


def rank_replay(checkpoint, snapshot, evidence):
    expectations = [
        dict(
            kind="evidence_present",
            text=evidence,
            basis="independent task fixture",
        )
    ]
    return StageReplayHarness(ContextPipeline()).run(
        checkpoint,
        snapshot.context_seed,
        snapshot.original_observation.prepared.policy,
        snapshot,
        arms={"baseline": [], "reverse": [StagePatch("rank", "reverse")]},
        comparisons=[("baseline", "reverse", expectations, {"rank": True})],
        split_ref={"split": "dev", "member": snapshot.retrieval.query.id},
    )


def run_pipeline(name, case, memory, decision, agent, *, entry="pipeline"):
    start = monotonic()
    query = Query(case["id"], case["question"])
    ctx, policy = ContextPipeline(), ContextPolicy()
    task = AnswerTask(case["id"], tuple(case["accepted_answers"]))
    with TemporaryDirectory() as root:
        system = SYSTEMS[name](root, memory)
        checkpoint = build_checkpoint(system, case["history"], query, case["top_n"])
        batch = checkpoint.candidates
        retrieved = retrieve_snapshot(
            batch, native_rank(batch, case["top_n"]), case["top_n"]
        )
        seed = system.seed(query)
        snapshot = ctx.capture(retrieved, seed, policy)
        report = dict(
            system=name,
            case=case,
            checkpoint=checkpoint,
            upstream_commit=system.upstream_commit,
        )
        if entry == "stage-replay":
            report["snapshot"] = snapshot
        if entry in ("stage-replay", "pipeline"):
            report["stage_replay"] = rank_replay(checkpoint, snapshot, task.answers[0])
        if entry in ("post-retrieval", "pipeline"):
            harness = PostRetrievalHarness(
                ctx, ViewEditor(), AgentProposalPolicy(decision), HttpAgentClient(agent)
            )
            report["post_retrieval"] = harness.run(
                snapshot, task, split_ref={"split": "dev", "member": task.id}
            )
        report.update(
            cost_breakdown=dict(
                memory_pipeline=memory.calls,
                decision=decision.calls if decision else [],
                task=agent.calls if agent else [],
                evaluation=[],
            ),
            wall_clock_ms=round((monotonic() - start) * 1000, 2),
        )
        return plain(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entry", choices=["pipeline", "post-retrieval", "stage-replay"])
    p.add_argument("--system", choices=SYSTEMS, required=True)
    p.add_argument(
        "--case",
        type=Path,
        help="JSON with id, history, question, accepted_answers, top_n",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--bank",
        type=Path,
        help="Use this ReasoningBank WebArena JSONL as the case history",
    )
    p.add_argument(
        "--from-report",
        type=Path,
        help="Replay recorded native candidates without network",
    )
    p.add_argument(
        "--config",
        type=Path,
        help="JSON role configurations: memory_pipeline, decision, task",
    )
    args = p.parse_args()
    if args.bank and args.system != "reasoningbank":
        p.error("--bank requires --system reasoningbank")
    if args.from_report and (
        args.entry != "stage-replay" or args.case or args.config or args.bank
    ):
        p.error(
            "--from-report requires stage-replay and uses the recorded case and configuration"
        )
    if args.output.exists():
        p.error("Choose a new report filename")
    memory = decision = agent = None
    try:
        if args.from_report:
            original = json.loads(args.from_report.read_text())
            if original["system"] != args.system:
                raise ValueError("Recorded system does not match requested system")
            saved = (
                original["snapshot"]
                if "snapshot" in original
                else original["post_retrieval"]["snapshot"]
            )
            snapshot = restore_decision(saved)
            replay = rank_replay(
                restore_checkpoint(original["checkpoint"]),
                snapshot,
                original["case"]["accepted_answers"][0],
            )
            report = plain(
                dict(
                    system=args.system,
                    case=original["case"],
                    checkpoint=original["checkpoint"],
                    snapshot=saved,
                    upstream_commit=original["upstream_commit"],
                    stage_replay=replay,
                    source_report=str(args.from_report),
                    cost_breakdown=dict(
                        decision=[], task=[], evaluation=[], memory_pipeline=[]
                    ),
                )
            )
        else:
            case = json.loads(args.case.read_text()) if args.case else DEMO
            if args.bank:
                case = dict(case, history=read_bank(args.bank))
            configs = json.loads(args.config.read_text()) if args.config else {}
            embedding = args.system == "reasoningbank"
            credential = None
            if embedding or args.entry != "stage-replay":
                credential = os.environ.get("MAAS_API_KEY") or getpass("MaaS key: ")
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
                args.system, case, memory, decision, agent, entry=args.entry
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
    publish_json(args.output, report)
    statuses = {
        k: v["status"]
        for k, v in report.items()
        if k in ("post_retrieval", "stage_replay")
    }
    print(args.output, statuses or report.get("error"))
    if report.get("status") == "failed" or any(
        v != "completed" for v in statuses.values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
