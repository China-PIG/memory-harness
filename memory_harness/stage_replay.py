"""Replay native candidates or stored history to the local task-input boundary."""

from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

from .checks import aggregate_checks, diagnose, verify
from .records import ContextObservation, RetrievalSnapshot, ref
from .stages import (
    CandidateBatch,
    StageCheckpoint,
    native_rank,
    lexical_rank,
    retrieve_snapshot,
    reverse_rank,
)


def stage_content(value):
    if isinstance(value, RetrievalSnapshot):
        return value.hits, value.view
    if isinstance(value, CandidateBatch):
        return value.units
    return value


@dataclass(frozen=True)
class StagePatch:
    stage: str
    strategy: str


class StageReplayHarness:
    def __init__(self, contexts, recall=None, rank=None, pipeline=None):
        self.contexts = contexts
        self.pipeline = pipeline
        self.recalls = dict(recall or {})
        self.rankers = {
            "native": native_rank,
            "reverse": reverse_rank,
            "lexical-v1": lexical_rank,
            **(rank or {}),
        }

    def run_events(self, events, **plan):
        """Replay each recorded query with its own seed and policy, preserving event order."""
        events = list(events)
        if not events or len({e["event_id"] for e in events}) != len(events):
            raise ValueError("Expected unique recorded retrieval event IDs")
        reports = []
        for event in events:
            result = self.run(
                event["checkpoint"],
                event["seed"],
                event["policy"],
                event["original"],
                **plan,
            )
            reports.append(dict(event_id=event["event_id"], replay=result))
        return dict(
            status="completed"
            if all(r["replay"]["status"] == "completed" for r in reports)
            else "incomplete",
            events=reports,
            agent_api_called=False,
            task_effect="not_evaluated",
        )

    def run(
        self,
        checkpoint,
        seed,
        policy,
        original,
        *,
        arms,
        comparisons,
        baseline="baseline",
        split_ref=None,
    ):
        report = dict(
            entry="stage_replay",
            agent_api_called=False,
            arm_reports={},
            comparisons=[],
            learning_records=[],
            checkpoint_ref=ref(checkpoint),
        )
        if baseline not in arms or arms[baseline] or not comparisons:
            return dict(
                report,
                status="invalid_request",
                error="Explicit unpatched baseline and comparisons required",
            )
        if any(a not in arms or b not in arms or a == b for a, b, *_ in comparisons):
            return dict(
                report, status="invalid_request", error="Invalid comparison arms"
            )
        staged = isinstance(checkpoint, StageCheckpoint)
        if staged:
            if not self.pipeline:
                return dict(
                    report, status="unsupported", error="Stage factories required"
                )
            try:
                self.pipeline.validate_plan(checkpoint, arms)
            except (ValueError, NotImplementedError) as e:
                return dict(
                    report,
                    status="unsupported"
                    if isinstance(e, NotImplementedError)
                    else "invalid_request",
                    error=str(e),
                )
            cache = {}
        else:
            for patches in arms.values():
                stages = [p.stage for p in patches]
                if len(set(stages)) != len(stages):
                    return dict(
                        report,
                        status="invalid_request",
                        error="Multiple patches to same stage",
                    )
                for p in patches:
                    registry = (
                        self.recalls
                        if p.stage == "recall"
                        else self.rankers
                        if p.stage == "rank"
                        else {}
                    )
                    if p.strategy not in registry:
                        return dict(
                            report,
                            status="unsupported",
                            error=f"Unsupported stage/strategy {p}",
                        )
            if checkpoint is None or checkpoint.candidates is None:
                return dict(
                    report, status="missing_input", error="Complete candidates required"
                )
            if (
                checkpoint.candidates.store_ref != ref(checkpoint.store)
                or checkpoint.candidates.query != checkpoint.query
            ):
                return dict(
                    report,
                    status="invalid_request",
                    error="Mismatched candidate source",
                )
            cache = {None: checkpoint.candidates}
        try:
            for arm, patches in arms.items():
                if staged:
                    hits, stages = self.pipeline.execute(checkpoint, patches, cache)
                else:
                    strategies = {p.stage: p.strategy for p in patches}
                    recall = strategies.get("recall")
                    started = monotonic()
                    reused = recall in cache
                    ledger = getattr(
                        getattr(self.recalls.get(recall), "chat", None), "calls", None
                    )
                    offset = len(ledger) if ledger is not None else 0
                    if recall not in cache:
                        batch = self.recalls[recall](deepcopy(checkpoint))
                        if (
                            batch.store_ref != ref(checkpoint.store)
                            or batch.query != checkpoint.query
                        ):
                            raise ValueError("Recall changed fixed upstream inputs")
                        cache[recall] = deepcopy(batch)
                    batch = deepcopy(cache[recall])
                    recall_cost = dict(
                        wall_clock_ms=(monotonic() - started) * 1000,
                        reused=reused,
                        model_calls=0
                        if reused
                        else len(ledger) - offset
                        if ledger is not None
                        else None,
                    )
                    rank = strategies.get("rank", "native")
                    started = monotonic()
                    hits = retrieve_snapshot(
                        batch,
                        self.rankers[rank](deepcopy(batch), checkpoint.top_n),
                        checkpoint.top_n,
                    )
                    stages = [
                        dict(
                            stage="recall",
                            input_ref=ref(checkpoint.store),
                            output_ref=ref(batch),
                            strategy=recall or "recorded native",
                            output=batch,
                            cost=recall_cost,
                        ),
                        dict(
                            stage="rank",
                            input_ref=ref(batch),
                            output_ref=ref(hits),
                            strategy=rank,
                            output=hits,
                            cost=dict(
                                wall_clock_ms=(monotonic() - started) * 1000,
                                reused=False,
                                model_calls=0
                                if rank in ("native", "reverse", "lexical-v1")
                                else None,
                            ),
                        ),
                    ]
                ctx = self.contexts.prepare_retrieval(hits, seed, policy)
                report["arm_reports"][arm] = dict(
                    trace_id=ref([report["checkpoint_ref"], arm]),
                    query_id=checkpoint.query.id,
                    task_id=None,
                    retrieval_event_id=ref(hits),
                    checkpoint_ref=report["checkpoint_ref"],
                    system_ref=checkpoint.system,
                    stage_records=stages,
                    retrieval=hits,
                    context_observation=ContextObservation(ctx),
                )
        except Exception as e:
            return dict(report, status="failed", error=str(e))
        base = report["arm_reports"][baseline]
        reproduced = (
            None
            if original is None
            else base["context_observation"].prepared.payload
            == original.original_observation.prepared.payload
            and base["retrieval"] == original.retrieval
        )
        if staged and reproduced:
            refs = checkpoint.original_stage_refs
            reproduced = (
                all(
                    refs.get(r["stage"]) == r["output_ref"]
                    for r in base["stage_records"]
                )
                if all(r["stage"] in refs for r in base["stage_records"])
                else None
            )
        for a, b, expectations, *extra in comparisons:
            x, y = (report["arm_reports"][arm] for arm in (a, b))
            before, after = (trace["context_observation"].prepared for trace in (x, y))
            stage_checks = []
            expected_effects = extra[0] if extra else {}
            for left, right in zip(x["stage_records"], y["stage_records"]):
                stage = left["stage"]
                same_input = left["input_ref"] == right["input_ref"]
                changed = ref(stage_content(left["output"])) != ref(
                    stage_content(right["output"])
                )
                expectation = expected_effects.get(stage)
                stage_checks.append(
                    dict(
                        stage=stage,
                        same_input=same_input,
                        changed=changed,
                        input_refs=[left["input_ref"], right["input_ref"]],
                        output_refs=[left["output_ref"], right["output_ref"]],
                        status="not_applicable"
                        if expectation is None
                        else "pass"
                        if changed == expectation
                        else "fail",
                    )
                )
            seen = {c["stage"] for c in stage_checks}
            for stage in expected_effects.keys() - seen:
                stage_checks.append(
                    dict(
                        stage=stage,
                        status="unknown",
                        detail="Requested stage unobservable",
                    )
                )
            checks = verify(after, expectations, before)
            before_fields = {u.id: u.fields for u in before.visible.U}
            after_fields = {u.id: u.fields for u in after.visible.U}
            feedback = dict(
                comparison_id=f"{a}/{b}",
                trace_refs=[x["trace_id"], y["trace_id"]],
                baseline_reproduced=reproduced,
                stage_effect_checks=stage_checks,
                stage_effect_status=aggregate_checks(stage_checks),
                checks=checks,
                alignment=aggregate_checks(checks),
                diagnosis=diagnose(x["stage_records"], before, expectations),
                baseline_checks=verify(before, expectations, before),
                task_effect="not_evaluated",
                unexpected_changes=dict(
                    added_visible_units=sorted(
                        after_fields.keys() - before_fields.keys()
                    ),
                    removed_visible_units=sorted(
                        before_fields.keys() - after_fields.keys()
                    ),
                    lost_fields={
                        key: sorted(set(fields) - set(after_fields.get(key, {})))
                        for key, fields in before_fields.items()
                        if set(fields) - set(after_fields.get(key, {}))
                    },
                    changed_fields=[
                        dict(
                            unit=key,
                            field=field,
                            before_ref=ref(value),
                            after_ref=ref(after_fields[key][field]),
                        )
                        for key, fields in before_fields.items()
                        for field, value in fields.items()
                        if field in after_fields.get(key, {})
                        and after_fields[key][field] != value
                    ],
                ),
                limitations=[
                    "Visibility changes require interpretation against the declared expectations.",
                    "Replay costs measure this execution including cache reuse.",
                ]
                + (
                    [
                        "A combined patch does not identify individual stage contributions."
                    ]
                    if max(len(arms[a]), len(arms[b])) > 1
                    else []
                ),
                removed_visible_units=sorted(
                    {u.id for u in before.visible.U} - {u.id for u in after.visible.U}
                ),
            )
            report["comparisons"].append(feedback)
            report["learning_records"].append(
                dict(
                    subject_ref=ref(arms[b]),
                    split_ref=split_ref,
                    policy_ref=None,
                    hypothesis_refs=[],
                    rule_refs=[],
                    delivery_feedback_ref=ref(feedback),
                    task_feedback_ref=None,
                )
            )
        return dict(
            report, status="baseline_mismatch" if reproduced is False else "completed"
        )
