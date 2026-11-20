"""Execute a QA case with a native memory system and the shared harness."""

import re
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from time import monotonic

from memory_system import SYSTEMS

from .agents import HttpAgentClient, ModelConfig
from .checks import diagnose
from .context import ContextPipeline
from .evaluation import member_binding
from .policies import AgentProposalPolicy, StageProposalPolicy
from .post_retrieval import PostRetrievalHarness
from .prompts import FeedbackSink
from .records import ContextPolicy, Query, TaskCriteria, plain, ref
from .stage_replay import StagePatch, StageReplayHarness
from .stages import NativeRecall, build_checkpoint, native_rank, retrieve_snapshot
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

    @property
    def criteria(self):
        return TaskCriteria(
            "normalized-exact-answer-v1", sorted({a.casefold() for a in self.answers})
        )

    def restore(self):
        return AnswerSession()

    def score(self, run):
        answer = re.sub(
            r"^therefore,? the answer is\s*", "", run["answer"].strip(), flags=re.I
        )
        return int(
            answer.strip(" .()\n").casefold() in {x.casefold() for x in self.answers}
        )


def rank_replay(
    checkpoint,
    snapshot,
    evidence,
    *,
    rules=None,
    memory=None,
    split_ref=None,
    recorded_diagnosis=None,
):
    texts = [evidence] if isinstance(evidence, str) else list(evidence)
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Provide independent literal evidence for stage replay")
    expectations = [
        dict(
            kind="evidence_present",
            text=t,
            basis="independent task fixture",
        )
        for t in texts
    ]
    factory = SYSTEMS[checkpoint.system]
    recalls = (
        {"rerun-native-v1": NativeRecall(factory, memory)} if memory is not None else {}
    )
    harness = StageReplayHarness(ContextPipeline(), recall=recalls)
    proposals = []
    capabilities = dict(
        starts=["recorded store", "recorded candidates"],
        strategies=dict(recall=["rerun-native-v1"], rank=list(harness.rankers)),
        fused=factory.fused_stages,
    )
    arms = {"baseline": []}
    comparisons = []
    if rules is None:
        arms["reverse"] = [StagePatch("rank", "reverse")]
        comparisons.append(("baseline", "reverse", expectations, {"rank": True}))
    else:
        observations = [
            dict(
                stage="recall",
                output=checkpoint.candidates,
                output_ref=ref(checkpoint.candidates),
            ),
            dict(
                stage="rank",
                output=snapshot.retrieval,
                output_ref=ref(snapshot.retrieval),
            ),
        ]
        diagnosis = diagnose(
            observations, snapshot.original_observation.prepared, expectations
        )
        if recorded_diagnosis is not None:
            if ref(diagnosis) != ref(recorded_diagnosis):
                raise ValueError(
                    "Recorded diagnosis differs from the captured baseline evidence"
                )
            diagnosis = recorded_diagnosis
        proposals = StageProposalPolicy(rules).propose(diagnosis)
        if not proposals:
            return dict(
                status="no_proposal",
                diagnosis=diagnosis,
                proposals=[],
                capabilities=capabilities,
                agent_api_called=False,
                task_effect="not_evaluated",
            )
        for i, proposal in enumerate(proposals):
            key = f"candidate-{i + 1}"
            patch = proposal["patch"]
            arms[key] = [patch]
            comparisons.append(
                (
                    "baseline",
                    key,
                    [proposal["expectation"]],
                    {patch.stage: proposal["expected_change"]},
                )
            )
    result = harness.run(
        checkpoint,
        snapshot.context_seed,
        snapshot.original_observation.prepared.policy,
        snapshot,
        arms=arms,
        comparisons=comparisons,
        split_ref=split_ref,
    )
    result.update(capabilities=capabilities, proposals=proposals)
    if rules is not None:
        result["diagnosis_ref"] = ref(diagnosis)
        result["diagnosis"] = diagnosis
    return result


def run_pipeline(
    name,
    case,
    memory,
    decision,
    agent,
    *,
    entry="pipeline",
    artifact=None,
    rules=None,
    native_recall=False,
    split_ref=None,
    repository=None,
):
    start = monotonic()
    split_ref = split_ref or member_binding(case)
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
            report["stage_replay"] = rank_replay(
                checkpoint,
                snapshot,
                case.get("expected_evidence", task.answers[0]),
                rules=rules,
                memory=memory if native_recall else None,
                split_ref=split_ref,
            )
        if entry in ("post-retrieval", "pipeline"):
            harness = PostRetrievalHarness(
                ctx,
                ViewEditor(),
                AgentProposalPolicy(decision, artifact),
                HttpAgentClient(agent),
            )
            report["post_retrieval"] = harness.run(
                snapshot, task, split_ref=split_ref, system_ref=name
            )
        if repository:
            report["learning_refs"] = FeedbackSink(repository).record_report(report)
        report["split_ref"] = split_ref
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
