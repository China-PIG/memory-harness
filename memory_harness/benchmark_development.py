"""Capture paired development predictions for subsequent official benchmark scoring."""

from copy import copy, deepcopy
from dataclasses import replace
import fcntl
from functools import partial
import json
from pathlib import Path
import re

from .agents import HttpAgentClient
from .checks import exposure_assessment
from .context import ContextPipeline
from .pipeline import AnswerSession
from .policies import AgentProposalPolicy, compile_plan, parse
from .prompts import POLICY_PRESETS, save_new
from .records import plain, publish_json, ref, restore_decision, restore_prepared
from .view import UnchangedOperation, ViewEditor


DECISION_INPUT_VERSION = "decision-v2"


def _load_or_run(directory, name, execute):
    """Keep completed stages immutable. Retain transport failures and retry on resume."""
    dest = directory / f"{name}.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8")), dest
    # The registered protocol allows one retry after a transport failure.
    exhausted = directory / f"{name}.attempt-2.json"
    if exhausted.exists():
        return json.loads(exhausted.read_text(encoding="utf-8")), exhausted
    record = plain(execute())
    if record.get("retryable"):
        attempt = len(list(directory.glob(f"{name}.attempt-*.json"))) + 1
        dest = directory / f"{name}.attempt-{attempt}.json"
    publish_json(dest, record)
    return record, dest


def _bind(path, value):
    if path.exists():
        if ref(json.loads(path.read_text(encoding="utf-8"))) != ref(value):
            raise ValueError(
                f"Development checkpoint differs from requested input: {path}"
            )
    else:
        publish_json(path, value)


def _decide(snapshot, policy, model, contexts):
    proposer = AgentProposalPolicy(model, policy)
    record = dict(
        policy_ref=ref(policy),
        decision=None,
        proposal=None,
        compiled=None,
        raw_response=None,
        calls=[],
        retryable=False,
    )
    offset = len(model.calls)
    try:
        raw = proposer.decide(snapshot)
        record["raw_response"] = raw
    except Exception as err:
        return dict(
            record,
            status="decision_error",
            error=str(err),
            retryable=True,
            calls=deepcopy(model.calls[offset:]),
        )
    record["calls"] = deepcopy(model.calls[offset:])
    try:
        parsed = parse(raw, require_rationale=policy.get("decision_schema") == 2)
    except (TypeError, ValueError) as err:
        return dict(record, status="parse_error", error=str(err))
    record.update(parsed)
    try:
        prepared, edits = compile_plan(parsed, snapshot, contexts, ViewEditor())
    except UnchangedOperation as err:
        return dict(record, status="unchanged", compiled=False, error=str(err))
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        NotImplementedError,
    ) as err:
        return dict(record, status="proposal_rejected", compiled=False, error=str(err))
    if parsed["decision"] == "NOOP":
        return dict(record, status="noop")
    return dict(
        record,
        status="compiled",
        compiled=True,
        prepared=prepared,
        edits=edits,
        compiled_plan_ref=ref([edits, prepared.policy]),
    )


def _run_task(context, snapshot, task, agent, pair_key, arm):
    if snapshot.decision_point is None:
        session = AnswerSession() if task is None else task.restore()
    else:
        session = task.restore_point(deepcopy(snapshot.decision_point))
    initial = ref(session.state)
    if (
        snapshot.decision_point is not None
        and initial != snapshot.decision_point["expected_state_ref"]
    ):
        raise ValueError("Restored task state differs from the captured decision point")
    trace = agent.run(context, session, pair_key, arm)
    trace.update(
        task_id=snapshot.retrieval.query.id,
        initial_state_ref=initial,
        expected_payload=context.payload,
    )
    trace["retryable"] = trace["status"] != "completed" and any(
        call.get("error") for call in trace["calls"]
    )
    return trace


def run_paired_development(
    directory,
    snapshot,
    *,
    benchmark,
    system,
    decision_model,
    task_model,
    task=None,
    policies=None,
    max_task_calls=1,
    split="dev",
):
    """Run each proposal on one frozen input; share a single original prediction.

    Supply pre-seeded ChatModel instances and a directory dedicated to the case.
    QA uses an empty AnswerSession by default. Tools require a restorable task.
    The return value exposes answers by policy, with None for failed branches.
    Full policy/task traces are stored relative to directory. No scores are inferred.
    """
    if split != "dev":
        raise ValueError(
            "Active paired proposal development requires a development member"
        )
    if isinstance(snapshot, dict):
        snapshot = restore_decision(snapshot)
    if task is not None and task.id != snapshot.retrieval.query.id:
        raise ValueError("Task ID differs from captured query")
    if snapshot.decision_point is not None and (
        not callable(getattr(task, "restore_point", None))
        or not snapshot.decision_point.get("expected_state_ref")
        or (
            "state" in snapshot.decision_point
            and ref(snapshot.decision_point["state"])
            != snapshot.decision_point["expected_state_ref"]
        )
    ):
        raise ValueError("Decision point requires a restorable task and matching state")
    contexts = ContextPipeline()
    original = snapshot.original_observation.prepared
    if snapshot.memory != original.visible or (
        contexts.prepare(
            snapshot.memory, snapshot.context_seed, original.policy
        ).payload
        != original.payload
    ):
        raise ValueError("Captured original task payload cannot be reproduced")
    if type(max_task_calls) is not int or max_task_calls < 1:
        raise ValueError("max_task_calls must be a positive integer")
    policies = POLICY_PRESETS if policies is None else policies
    if not policies or any(
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
        or name == "original"
        for name in policies
    ):
        raise ValueError(
            "Provide named policy artifacts distinct from the original arm"
        )

    # A ChatModel appends to its own ledger. Keep per-case evidence isolated when
    # caller-owned clients also serve independent cases on worker threads.
    decision_model, task_model = copy(decision_model), copy(task_model)
    for model in (decision_model, task_model):
        if model.config.seed is None:
            raise ValueError("Set an explicit seed for each development model")
        model.calls = []
    plan = dict(
        version="paired-development-v1",
        split=split,
        benchmark=benchmark,
        system=system,
        task_id=snapshot.retrieval.query.id,
        snapshot_ref=ref(snapshot),
        decision_model=plain(decision_model.config),
        task_model=plain(task_model.config),
        max_task_calls=max_task_calls,
        session_type=f"{type(task).__module__}.{type(task).__qualname__}"
        if task
        else "qa",
    )
    agent = HttpAgentClient(task_model, max_calls=max_task_calls)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Two workers may resume the same run. Serialize its irreversible model calls.
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _bind(directory / "plan.json", plan)
        _bind(directory / "snapshot.json", snapshot)
        pair_key = ref(plan)
        # LongMemEval appends an answerability label to some administrative IDs.
        # Only the decision-facing copy needs a neutral ID. The task payload and
        # registered score/member keys still refer to the original capture.
        neutral_id = (
            "q-" + ref([DECISION_INPUT_VERSION, benchmark, plan["task_id"]])[:24]
        )
        query = replace(snapshot.retrieval.query, id=neutral_id)
        decision_input = replace(
            snapshot,
            retrieval=replace(snapshot.retrieval, query=query),
            decision_point=None,
        )
        decision_dir = directory / DECISION_INPUT_VERSION
        decision_binding = dict(
            version=DECISION_INPUT_VERSION,
            query_ref=ref(query),
            source_snapshot_ref=plan["snapshot_ref"],
        )
        _bind(decision_dir / "input.json", decision_binding)
        # Record pre-task decisions without exposing baseline predictions to the proposer.
        decisions = {}
        for name, policy in policies.items():
            policy_dir = decision_dir / "policies" / name / ref(policy)
            _bind(policy_dir / "artifact.json", policy)
            decision, path = _load_or_run(
                policy_dir,
                "decision",
                partial(_decide, decision_input, policy, decision_model, contexts),
            )
            decisions[name] = (decision, path)
        baseline, baseline_path = _load_or_run(
            directory,
            "original",
            lambda: _run_task(original, snapshot, task, agent, pair_key, "original"),
        )
        baseline_relpath = str(baseline_path.relative_to(directory))
        baseline_answer = (
            baseline.get("answer") if baseline["status"] == "completed" else None
        )
        answers, arms = {"original": baseline_answer}, {}
        for name, (decision, decision_path) in decisions.items():
            arm = dict(
                decision=decision["decision"],
                proposal=decision["proposal"],
                policy_ref=decision["policy_ref"],
                decision_trace=str(decision_path.relative_to(directory)),
                status=decision["status"],
                compiled=decision["compiled"],
                decision_called=bool(decision["calls"]),
                task_called=False,
                task_trace=None,
                exposure="not_applicable",
                delivered=False,
                prediction_source=None,
            )
            arms[name], answers[name] = arm, None
            if "error" in decision:
                arm["error"] = decision["error"]
            if decision["status"] == "noop":
                arm.update(prediction_source="original", task_trace=baseline_relpath)
                if baseline_answer is None:
                    arm.update(status="agent_error", error=baseline.get("error"))
                answers[name] = baseline_answer
            elif decision["status"] == "compiled":
                prepared = restore_prepared(decision["prepared"])
                modified, path = _load_or_run(
                    decision_path.parent,
                    "modified",
                    partial(_run_task, prepared, snapshot, task, agent, pair_key, name),
                )
                if modified["initial_state_ref"] != baseline["initial_state_ref"]:
                    raise ValueError("Task branches restored different initial states")
                exposure = exposure_assessment(baseline, modified)
                state = exposure["state"]
                arm.update(
                    status=modified["status"],
                    prediction_source=name,
                    task_called=bool(modified["calls"]),
                    task_trace=str(path.relative_to(directory)),
                    exposure=state,
                    exposure_details=exposure,
                    delivered={"verified": True, "absent": False}.get(state),
                )
                if modified["status"] == "completed":
                    answers[name] = modified["answer"]
                else:
                    arm["error"] = modified.get("error")
        report = dict(
            decision_input=decision_binding,
            pair_key=pair_key,
            benchmark=benchmark,
            system=system,
            task_id=plan["task_id"],
            split=split,
            snapshot_ref=plan["snapshot_ref"],
            arms=arms,
            answers=answers,
            original=dict(
                status=baseline["status"],
                task_called=bool(baseline["calls"]),
                task_trace=baseline_relpath,
            ),
            scoring="pending_official_evaluator",
        )
        key = save_new(directory / "reports", report)
        return dict(report, report_file=f"reports/{key}.json")
