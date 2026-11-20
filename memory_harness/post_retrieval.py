"""Decision and isolated task runs on a captured delivery."""

from copy import deepcopy
from dataclasses import replace
from time import monotonic
from uuid import uuid4

from .checks import compare_runs, trajectory_checks
from .policies import compile_plan, parse
from .records import ContextObservation, criteria_binding, ref, usage
from .view import UnchangedOperation


class PostRetrievalHarness:
    def __init__(self, contexts, editor, policy, agent):
        self.contexts, self.editor, self.policy, self.agent = (
            contexts,
            editor,
            policy,
            agent,
        )

    def run(
        self,
        snapshot,
        task,
        *,
        pair_key=None,
        split_ref=None,
        decision=None,
        system_ref=None,
    ):
        started = monotonic()
        pair_key = pair_key or str(uuid4())
        if snapshot is None or not getattr(snapshot, "original_observation", None):
            return dict(
                entry="post_retrieval",
                status="missing_input",
                task_traces=[],
                learning_records=[],
            )
        original = snapshot.original_observation.prepared
        decision_inputs = replace(snapshot, decision_point=None)
        record = dict(
            policy_ref=ref(self.policy.artifact),
            artifact=deepcopy(self.policy.artifact),
            information_cutoff="after delivery, before task execution",
            decision_inputs=deepcopy(decision_inputs),
            split_ref=split_ref,
            hypothesis_refs=list(self.policy.artifact.get("hypotheses", {})),
            rule_refs=list(self.policy.artifact.get("rules", {})),
            raw_proposal_ref=None,
            compiled_plan_ref=None,
        )
        report = dict(
            entry="post_retrieval",
            decision_record=record,
            snapshot=snapshot,
            task_id=task.id,
            resume_mode="decision_point"
            if snapshot.decision_point is not None
            else "task_start",
            memory_traces=[],
            task_traces=[],
            learning_records=[],
            task_feedback=None,
        )
        if snapshot.decision_point is not None and not callable(
            getattr(task, "restore_point", None)
        ):
            return dict(
                report,
                status="unsupported",
                error="Task cannot restore the recorded decision point",
            )
        if (
            snapshot.memory != original.visible
            or self.contexts.prepare(
                snapshot.memory, snapshot.context_seed, original.policy
            ).payload
            != original.payload
        ):
            return dict(report, status="baseline_mismatch")
        model = getattr(self.policy, "model", None)
        start = len(model.calls) if model else 0
        try:
            raw = (
                self.policy.decide(deepcopy(decision_inputs))
                if decision is None
                else decision
            )
            record["raw_response"] = raw
            parsed = parse(raw)
            record.update(
                decision=parsed["decision"], must_preserve=parsed["must_preserve"]
            )
        except Exception as e:
            record["decision_error"] = dict(type=type(e).__name__, message=str(e))
            return dict(report, status="policy_error", error=str(e))
        finally:
            record["decision_calls"] = deepcopy(model.calls[start:]) if model else []
            if record["decision_calls"]:
                calls = record["decision_calls"]
                record["decision_observation"] = dict(
                    attempts=len(calls),
                    usage=usage(calls),
                    errors=[c["error"] for c in calls if c.get("error")],
                    call_refs=[ref(c) for c in calls],
                    calls_ref=ref(calls),
                )
                record.update(
                    prompt_ref=ref(record["decision_calls"][0]["request"]["messages"]),
                    decision_observation_ref=ref(record["decision_observation"]),
                )
        p = parsed.get("proposal")
        if p:
            record.update(raw_proposal_ref=ref(p), proposal=p)
        try:
            modified, edits = compile_plan(parsed, snapshot, self.contexts, self.editor)
        except UnchangedOperation as e:
            return dict(report, status="unchanged", reason="unchanged", error=str(e))
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            NotImplementedError,
        ) as e:
            return dict(
                report,
                status="proposal_rejected",
                reason="unsupported"
                if isinstance(e, NotImplementedError)
                else "invalid_request",
                error=str(e),
            )
        conditions = [("original", original)]
        if p:
            report["edits"] = edits
            record["compiled_plan_ref"] = ref([edits, modified.policy])
            conditions.append(("modified", modified))
        scores = []
        for arm, ctx in conditions:
            trace_id = str(uuid4())
            mem = dict(
                trace_id=trace_id,
                system_ref=system_ref,
                retrieval_event_id=ref(snapshot.retrieval),
                task_id=task.id,
                query_id=snapshot.retrieval.query.id,
                context_observation=ContextObservation(ctx),
            )
            report["memory_traces"].append(mem)
            env = (
                task.restore_point(deepcopy(snapshot.decision_point))
                if snapshot.decision_point is not None
                else task.restore()
            )
            initial_state_ref = ref(env.state)
            if (
                snapshot.decision_point is not None
                and snapshot.decision_point.get("expected_state_ref", initial_state_ref)
                != initial_state_ref
            ):
                return dict(
                    report,
                    status="baseline_mismatch",
                    error="Restored business state differs from recorded point",
                )
            run = self.agent.run(ctx, env, pair_key, arm)
            run.update(
                initial_state_ref=initial_state_ref, expected_payload=ctx.payload
            )
            run.update(
                task_id=task.id,
                memory_trace_refs=[trace_id],
                resume_mode=report["resume_mode"],
                decision_point_ref=ref(snapshot.decision_point)
                if snapshot.decision_point is not None
                else None,
                **criteria_binding(task),
            )
            scores.append(task.score(run) if run["status"] == "completed" else None)
            report["task_traces"].append(run)
        feedback = compare_runs(
            report["task_traces"],
            scores,
            primary_costs=getattr(
                getattr(task, "criteria", None), "primary_costs", None
            ),
        )
        feedback["resume_mode"] = report["resume_mode"]
        if report["resume_mode"] == "task_start":
            feedback.setdefault("limitations", []).append(
                "Branches started at task start; mid-task resumption was not tested."
            )
        feedback["pair_key"] = pair_key
        feedback["trajectory_checks"] = [
            trajectory_checks(r, getattr(task, "trajectory_expectations", ()))
            for r in report["task_traces"]
        ]
        feedback["hypothesis_checks"] = {
            key: [
                trajectory_checks(r, h["trajectory_expectations"])
                for r in report["task_traces"]
            ]
            for key, h in self.policy.artifact.get("hypotheses", {}).items()
            if h.get("trajectory_expectations")
        }
        report.update(
            task_feedback=feedback,
            status="completed" if None not in scores else "agent_error",
            wall_clock_ms=round((monotonic() - started) * 1000, 2),
        )
        report["learning_records"].append(
            dict(
                subject_ref=pair_key,
                decision_ref=ref(record),
                actual_delta_ref=ref(report["edits"]) if p else None,
                task_feedback_ref=ref(feedback),
                delivery_feedback_ref=None,
                split_ref=split_ref,
                policy_ref=record["policy_ref"],
                hypothesis_refs=record["hypothesis_refs"],
                rule_refs=record["rule_refs"],
            )
        )
        return report


def run_repeats(factory, snapshot, task, seeds, *, mode, split_ref=None):
    """factory binds the scheduled task/decision seeds before constructing each harness."""
    if mode not in ("fixed", "redraw") or not seeds:
        raise ValueError("Specify a repeat plan and fixed/redraw decisions")
    fixed = None
    reports = []
    binding = None
    for i, (decision_seed, task_seed) in enumerate(seeds):
        harness = factory(decision_seed, task_seed)
        version = ref(harness.policy.artifact)
        if binding is None:
            binding = version
        elif version != binding:
            raise ValueError("Policy changed within repeats")
        out = harness.run(
            snapshot,
            task,
            pair_key=ref([task.id, mode, seeds, i]),
            split_ref=split_ref,
            decision=fixed,
        )
        reports.append(out)
        if mode == "fixed" and i == 0:
            if out["status"] not in ("completed", "agent_error"):
                return dict(
                    status=out["status"],
                    reports=reports,
                    remaining_not_run=len(seeds) - 1,
                )
            fixed = out["decision_record"]["raw_response"]
        if mode == "fixed" and i:
            out["reused_decision_ref"] = ref(reports[0]["decision_record"])
    return dict(status="completed", mode=mode, seeds=seeds, reports=reports)
