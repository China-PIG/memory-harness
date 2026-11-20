"""Execute a QA case with a native memory system and the shared harness."""

import re
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from time import monotonic

from memory_system import SYSTEMS

from .agents import HttpAgentClient, ModelConfig
from .checks import diagnose, legacy_diagnosis, verify
from .evidence import VERSION
from .stage_analysis import rule_outcome, search_arms, search_results, sweep_top_n
from .context import ContextPipeline
from .evaluation import member_binding
from .policies import AgentProposalPolicy, StageProposalPolicy
from .post_retrieval import PostRetrievalHarness, run_repeats
from .prompts import FeedbackSink
from .records import (
    ContextPolicy,
    Query,
    TaskCriteria,
    criteria_binding,
    plain,
    ref,
    restore_decision,
    restore_prepared,
)
from .stage_replay import StagePatch, StageReplayHarness
from .stages import (
    NativeRecall,
    StageCheckpoint,
    build_checkpoint,
    native_rank,
    retrieve_snapshot,
)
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


def intervention_expectations(post):
    """Derive grounded delivery checks from verified improvements in task score."""
    if "reports" in post:
        runs = post["reports"]
        if (
            post.get("mode") != "fixed"
            or not runs
            or len(runs) != post.get("n_planned")
        ):
            raise ValueError(
                "A repeated handoff needs a complete fixed-proposal experiment"
            )
        feedback = [r.get("task_feedback") or {} for r in runs]
        plans = {
            (r.get("decision_record") or {}).get("compiled_plan_ref") for r in runs
        }
        quality = [f.get("quality_change") for f in feedback]
        if (
            len(plans) != 1
            or None in plans
            or "improved" not in quality
            or any(
                r.get("status") != "completed"
                or f.get("status") != "paired"
                or f.get("exposure") != "verified"
                or f.get("attribution_status") != "eligible"
                or f.get("quality_change") not in ("flat", "improved")
                for r, f in zip(runs, feedback)
            )
        ):
            raise ValueError(
                "Automatic handoff needs a verified fixed plan with an improved score and no degraded or unknown score"
            )
        specs = intervention_expectations(runs[quality.index("improved")])
        for spec in specs:
            spec["basis"].update(
                scope="fixed-proposal experiment",
                repeat_feedback_refs=[ref(f) for f in feedback],
                outcomes=[f.get("outcome") for f in feedback],
                quality_outcomes=quality,
                efficiency_outcomes=[
                    f.get("efficiency_change", "unknown") for f in feedback
                ],
            )
        return specs
    feedback = post.get("task_feedback") or {}
    if not (
        post.get("status") == "completed"
        and feedback.get("status") == "paired"
        and feedback.get("attribution_status") == "eligible"
        and feedback.get("exposure") == "verified"
        and feedback.get("quality_change") == "improved"
    ):
        raise ValueError(
            "Evidence handoff needs an improved task score in a verified pair"
        )
    original = restore_decision(post["snapshot"])
    candidates = [
        dict(kind="evidence_present", text=text)
        for text in post["decision_record"]["must_preserve"]
    ]
    baseline = original.retrieval.view.U
    modified = post["memory_traces"][-1]["context_observation"]["prepared"]
    for edit in post.get("edits", []):
        old = {u["id"]: u["fields"] for u in edit["before"]["U"]}
        for unit in edit["after"]["U"]:
            for field, value in unit["fields"].items():
                if (
                    isinstance(value, str)
                    and value.strip()
                    and old.get(unit["id"], {}).get(field) != value
                    and any(u.fields.get(field) == value for u in baseline)
                ):
                    candidates.append(
                        dict(kind="field_visible", text=value, where={"field": field})
                    )
    # Reuse the same span-based verifier used by stage replay.
    after = restore_prepared(modified)
    specs = []
    for candidate in {ref(c): c for c in candidates}.values():
        check = verify(after, [candidate])[0]
        if check["status"] == "pass":
            specs.append(
                dict(
                    candidate,
                    basis=dict(
                        task_feedback_ref=ref(feedback),
                        quality_change=feedback["quality_change"],
                        efficiency_change=feedback.get("efficiency_change", "unknown"),
                        decision_ref=ref(post["decision_record"]),
                        edit_refs=[ref(e) for e in post.get("edits", [])],
                        delivery_ref=ref(modified),
                        scope="candidate from one task pair",
                    ),
                )
            )
    if not specs:
        raise ValueError(
            "No grounded visible evidence can be derived from this intervention"
        )
    return specs


def rank_replay(
    checkpoint,
    snapshot,
    evidence,
    *,
    rules=None,
    memory=None,
    split_ref=None,
    recorded_diagnosis=None,
    plan=None,
    expectations=None,
    event_id=None,
    task_id=None,
    top_n_sweep=None,
    search=False,
    recorded_version=None,
):
    if search and (rules is not None or plan is not None or memory is not None):
        raise ValueError("Offline search selects its own model-free replay plan")
    if expectations is None:
        texts = [evidence] if isinstance(evidence, str) else list(evidence)
        if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Provide independent literal evidence for stage replay")
        expectations = [
            dict(kind="evidence_present", text=t, basis="independent task fixture")
            for t in texts
        ]
    origin = (
        "search"
        if search
        else "rule"
        if rules is not None
        else "plan"
        if plan is not None
        else "default"
    )
    requested_expectations = list(expectations)
    expectations = list({ref(e): e for e in requested_expectations}.values())
    extras = dict(
        origin=origin,
        capture_ref=ref(snapshot),
        expectations=expectations,
        expectation_counts=dict(
            requested=len(requested_expectations), unique=len(expectations)
        ),
    )
    if getattr(checkpoint, "candidates", None) is None:
        if top_n_sweep is not None:
            extras["sensitivity"] = sweep_top_n(
                checkpoint, snapshot, None, expectations, top_n_sweep
            )
        staged = isinstance(checkpoint, StageCheckpoint)
        return dict(
            entry="stage_replay",
            status="unsupported" if staged else "missing_input",
            error="Use StageReplayHarness with stage factories"
            if staged
            else "Recorded candidates required",
            evidence_version=VERSION,
            checkpoint_ref=ref(checkpoint),
            comparisons=[],
            arm_reports={},
            learning_records=[],
            proposals=[],
            agent_api_called=False,
            task_effect="not_evaluated",
            **extras,
        )
    factory = SYSTEMS[checkpoint.system]
    recalls = (
        {"rerun-native-v1": NativeRecall(factory, memory)} if memory is not None else {}
    )
    for strategy in getattr(factory, "model_free_strategies", ()):
        recalls[strategy] = NativeRecall(factory, None, strategy=strategy)
    harness = StageReplayHarness(ContextPipeline(), recall=recalls)
    proposals = []
    capabilities = dict(
        starts=["recorded store", "recorded candidates"],
        strategies=dict(recall=list(harness.recalls), rank=list(harness.rankers)),
        disabled={}
        if memory is not None
        else {"rerun-native-v1": "requires --native-recall"},
        fused=factory.fused_stages,
    )
    arms = {"baseline": []}
    comparisons = []
    if top_n_sweep is not None:
        extras["sensitivity"] = sweep_top_n(
            checkpoint, snapshot, harness, expectations, top_n_sweep
        )
    if search:
        arms.update(search_arms(capabilities))
        comparisons.extend(
            ("baseline", key, expectations, {}) for key in arms if key != "baseline"
        )
    elif plan is not None:
        if rules is not None:
            raise ValueError("Choose a replay plan or diagnosis rules")
        arms = {
            key: [StagePatch(**spec) for spec in patches]
            for key, patches in plan["arms"].items()
        }
        for pair in plan["comparisons"]:
            changes = pair.get("expected_changes", {})
            if not isinstance(changes, dict) or any(
                type(v) is not bool for v in changes.values()
            ):
                raise ValueError(
                    "expected_changes must map stages to boolean expectations"
                )
            comparisons.append((pair["before"], pair["after"], expectations, changes))
    elif rules is None:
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
        prepared = snapshot.original_observation.prepared
        diagnosis = diagnose(observations, prepared, expectations, prepared)
        if recorded_diagnosis is not None:
            old_version = recorded_version == 1 or (
                recorded_version is None
                and recorded_diagnosis
                and "expectation_ref" not in recorded_diagnosis[0]
            )
            # Older reports can contain one diagnosis row per duplicate request.
            # Verify the original multiplicity before emitting the normalized report.
            recorded_basis = diagnosis
            if old_version:
                recorded_basis = legacy_diagnosis(
                    observations, prepared, requested_expectations
                )
            elif len(requested_expectations) != len(expectations):
                by_ref = {row["expectation_ref"]: row for row in diagnosis}
                recorded_basis = [by_ref[ref(e)] for e in requested_expectations]
            if recorded_version not in (None, 1, VERSION) or ref(recorded_basis) != ref(
                recorded_diagnosis
            ):
                raise ValueError(
                    "Recorded diagnosis differs from the captured baseline evidence"
                )
            extras["recorded_diagnosis_ref"] = ref(recorded_diagnosis)
        proposals = StageProposalPolicy(rules).propose(diagnosis)
        rule_refs = [ref(rule) for rule in rules]
        extras.update(
            rules=rules,
            rule_version=ref(rules),
            rule_refs=rule_refs,
            untriggered_rules=[
                key for key in rule_refs if all(p["rule_ref"] != key for p in proposals)
            ],
            diagnosis_ref=ref(diagnosis),
            diagnosis=diagnosis,
        )
        unavailable = [
            p
            for p in proposals
            if p["patch"].stage in capabilities["fused"]
            or p["patch"].strategy
            not in capabilities["strategies"].get(p["patch"].stage, ())
        ]
        extras["unavailable_proposals"] = unavailable
        proposals = [p for p in proposals if p not in unavailable]
        if not proposals:
            result = dict(
                entry="stage_replay",
                evidence_version=VERSION,
                checkpoint_ref=ref(checkpoint),
                status="unsupported" if unavailable else "no_proposal",
                proposals=[],
                capabilities=capabilities,
                learning_records=[],
                comparisons=[],
                agent_api_called=False,
                task_effect="not_evaluated",
                **extras,
            )
            if unavailable:
                patch = unavailable[0]["patch"]
                result["error"] = capabilities["disabled"].get(
                    patch.strategy, f"Unsupported stage/strategy {patch}"
                )
            return result
        for i, proposal in enumerate(proposals):
            key = f"candidate-{i + 1}"
            patch = proposal["patch"]
            arms[key] = [patch]
            comparisons.append(
                (
                    "baseline",
                    key,
                    expectations,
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
        event_id=event_id,
        task_id=task_id,
    )
    result.update(capabilities=capabilities, proposals=proposals, **extras)
    if search and result.get("comparisons"):
        result["search"] = search_results(result)
    for i, record in enumerate(result["learning_records"]):
        record["origin"] = origin
        if rules is not None:
            p = proposals[i]
            record.update(
                proposal_ref=ref(p),
                policy_ref=ref(rules),
                rule_refs=[p["rule_ref"]],
                rule_outcome=rule_outcome(p, result["comparisons"][i]),
            )
    if plan is not None:
        result.update(plan=plan, plan_ref=ref(plan))
    if result["status"] == "unsupported" and any(
        p.strategy in capabilities["disabled"]
        for patches in arms.values()
        for p in patches
    ):
        result["error"] += "; rerun-native-v1 requires --native-recall"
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
    repeats=None,
    decision_mode="fixed",
    stage_plan=None,
    top_n_sweep=None,
    search=False,
    task=None,
    decision_session=None,
):
    start = monotonic()
    split_ref = split_ref or member_binding(case)
    query = Query(case["id"], case["question"])
    ctx, policy = ContextPipeline(), ContextPolicy()
    task = (
        task
        if task is not None
        else AnswerTask(case["id"], tuple(case["accepted_answers"]))
    )
    if task.id != query.id:
        raise ValueError("Task does not match captured case")
    if entry != "stage-replay":
        criteria_binding(task)
    if repeats is not None and (
        type(repeats) is not int
        or repeats < 1
        or entry == "stage-replay"
        or decision_mode not in ("fixed", "redraw")
    ):
        raise ValueError(
            "Repeats require a positive count and a fixed or redraw decision entry"
        )
    with TemporaryDirectory() as root:
        system = SYSTEMS[name](root, memory)
        checkpoint = build_checkpoint(system, case["history"], query, case["top_n"])
        batch = checkpoint.candidates
        retrieved = retrieve_snapshot(
            batch, native_rank(batch, case["top_n"]), case["top_n"]
        )
        seed = system.seed(query)
        snapshot = ctx.capture(
            retrieved, seed, policy, decision_session=decision_session
        )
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
                case.get("expected_evidence") or case["accepted_answers"][0],
                rules=rules,
                memory=memory if native_recall else None,
                split_ref=split_ref,
                task_id=case["id"],
                plan=stage_plan,
                search=search,
                top_n_sweep=top_n_sweep,
            )
        if entry in ("post-retrieval", "pipeline"):

            def harness(decision_model, task_model):
                return PostRetrievalHarness(
                    ctx,
                    ViewEditor(),
                    AgentProposalPolicy(decision_model, artifact),
                    HttpAgentClient(task_model),
                )

            if repeats is None:
                post = harness(decision, agent).run(
                    snapshot, task, split_ref=split_ref, system_ref=name
                )
            else:
                decision_base, task_base = (
                    decision.config.seed or 0,
                    agent.config.seed or 0,
                )
                seeds = [
                    (
                        decision_base + (i if decision_mode == "redraw" else 0),
                        task_base + i,
                    )
                    for i in range(repeats)
                ]
                post = run_repeats(
                    lambda ds, ts: harness(decision.with_seed(ds), agent.with_seed(ts)),
                    snapshot,
                    task,
                    seeds,
                    mode=decision_mode,
                    split_ref=split_ref,
                    system_ref=name,
                )
                report["snapshot"] = snapshot
            report["post_retrieval"] = post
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
