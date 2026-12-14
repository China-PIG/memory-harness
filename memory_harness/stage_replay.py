"""Replay native candidates or stored history to the local task-input boundary."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

from ._http import MaaSRateLimitExhausted
from .checks import aggregate_checks, diagnose
from .evidence import VERSION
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


def probe_output(record):
    value = record["output"]
    if record["stage"] == "rank":
        return [h.unit_ids for h in sorted(value.hits, key=lambda h: h.rank)]
    return stage_content(value)


def stage_check(left, right, expected, reproduced, candidates, distinct):
    stage = left["stage"]
    same_input = left["input_ref"] == right["input_ref"]
    a, b = left["output"], right["output"]
    changed = ref(stage_content(a)) != ref(stage_content(b))
    reordered = None
    feasible = None
    count = None
    if stage == "rank":
        reordered = probe_output(left) != probe_output(right)
        if isinstance(candidates, CandidateBatch):
            count = len(candidates.units)
            feasible = len({u.id for u in candidates.units}) > 1
    if distinct > 1:
        feasible = True
    effect = reordered if stage == "rank" else changed
    if expected is None:
        status, reason = "not_applicable", "no_expectation"
    elif reproduced is not True or not same_input:
        status, reason = (
            "unknown",
            "unverified_baseline" if reproduced is not True else "different_inputs",
        )
        feasible = None
    elif not expected or effect:
        feasible = True
        status, reason = ("pass" if effect == expected else "fail"), "compared"
    elif feasible is False:
        status, reason = "not_applicable", "probe_infeasible"
    elif feasible is True:
        status, reason = "fail", "unchanged"
    else:
        status, reason = "unknown", "feasibility_unknown"
    return dict(
        stage=stage,
        same_input=same_input,
        changed=changed,
        order_changed=reordered,
        expected_change=expected,
        status=status,
        status_reason=reason,
        probe=dict(feasible=feasible, candidates=count, distinct_outputs=distinct),
        input_refs=[left["input_ref"], right["input_ref"]],
        output_refs=[left["output_ref"], right["output_ref"]],
    )


def journeys(findings):
    return [
        dict(
            expectation_ref=f["expectation_ref"],
            hops=f["stages"],
            dropped_stage=f["dropped_stage"],
        )
        for f in findings
    ]


@dataclass(frozen=True)
class StagePatch:
    stage: str
    strategy: str


def replay_events(events, replay):
    events = list(events)
    ids = [e.get("event_id") for e in events]
    if (
        not ids
        or not all(isinstance(key, str) and key for key in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected unique recorded retrieval event IDs")
    reports = [dict(event_id=e["event_id"], replay=replay(e)) for e in events]
    return dict(
        status="completed"
        if all(r["replay"]["status"] in ("completed", "no_proposal") for r in reports)
        else "incomplete",
        events=reports,
        agent_api_called=False,
        task_effect="not_evaluated",
        limitations=[
            "Later queries follow the recording; task behavior was not evaluated."
        ],
    )


class StageReplayHarness:
    def __init__(self, contexts, recall=None, rank=None, pipeline=None, *, delivery=None, default_delivery=None):
        self.contexts = contexts
        self.pipeline = pipeline
        self.recalls = dict(recall or {})
        self.deliveries = dict(delivery or {})
        self.default_delivery = default_delivery
        if self.deliveries and default_delivery not in self.deliveries:
            raise ValueError("Default delivery strategy must be registered")
        self.rankers = {
            "native": native_rank,
            "reverse": reverse_rank,
            "lexical-v1": lexical_rank,
            **(rank or {}),
        }

    def prepare_delivery(self, ranked, seed, policy, strategy):
        started = monotonic()
        delivered = self.deliveries[strategy](ranked, policy)
        prepared = self.contexts.prepare_retrieval(delivered, seed, policy)
        record = dict(stage="delivery", strategy=strategy, input_ref=ref((ranked, seed, policy)),
                      output_ref=ref(prepared), output=prepared,
                      cost=dict(wall_clock_ms=(monotonic() - started) * 1000, model_calls=0, reused=False))
        return delivered, prepared, record

    def run_events(self, events, **plan):
        """Replay each recorded query with its own seed and policy, preserving event order."""

        def replay(event):
            return self.run(
                event["checkpoint"],
                event["seed"],
                event["policy"],
                event["original"],
                event_id=event["event_id"],
                **plan,
            )

        return replay_events(events, replay)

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
        event_id=None,
        task_id=None,
    ):
        report = dict(
            entry="stage_replay",
            evidence_version=VERSION,
            task_effect="not_evaluated",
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
        if any(
            len({p.stage for p in patches}) != len(patches) for patches in arms.values()
        ):
            return dict(report, status="invalid_request", error="Multiple patches to same stage")
        if any(
            p.strategy not in self.deliveries
            for patches in arms.values() for p in patches if p.stage == "delivery"
        ):
            return dict(report, status="unsupported", error="Unknown delivery strategy")
        upstream = {arm: [p for p in patches if p.stage != "delivery"] for arm, patches in arms.items()}
        staged = isinstance(checkpoint, StageCheckpoint)
        if staged:
            if not self.pipeline:
                return dict(
                    report, status="unsupported", error="Stage factories required"
                )
            try:
                self.pipeline.validate_plan(checkpoint, upstream)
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
            for patches in upstream.values():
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
                    hits, stages = self.pipeline.execute(checkpoint, upstream[arm], cache)
                else:
                    strategies = {p.stage: p.strategy for p in patches}
                    recall = strategies.get("recall")
                    started = monotonic()
                    reused = recall in cache
                    reader = self.recalls.get(recall)
                    ledger = getattr(
                        reader,
                        "calls",
                        getattr(getattr(reader, "chat", None), "calls", None),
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
                if self.deliveries:
                    delivery = next((p.strategy for p in patches if p.stage == "delivery"),
                                    self.default_delivery)
                    hits, ctx, record = self.prepare_delivery(hits, seed, policy, delivery)
                    stages.append(record)
                else:
                    ctx = self.contexts.prepare_retrieval(hits, seed, policy)
                report["arm_reports"][arm] = dict(
                    trace_id=ref([report["checkpoint_ref"], arm, event_id])
                    if event_id is not None
                    else ref([report["checkpoint_ref"], arm]),
                    query_id=checkpoint.query.id,
                    task_id=task_id,
                    retrieval_event_id=event_id if event_id is not None else ref(hits),
                    checkpoint_ref=report["checkpoint_ref"],
                    system_ref=checkpoint.system,
                    stage_records=stages,
                    retrieval=hits,
                    context_observation=ContextObservation(ctx),
                )
        except MaaSRateLimitExhausted:
            raise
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
        controls = {}
        for arm in report["arm_reports"].values():
            for record in arm["stage_records"]:
                key = (record["stage"], record["input_ref"])
                controls.setdefault(key, set()).add(ref(probe_output(record)))
        for a, b, expectations, *extra in comparisons:
            x, y = (report["arm_reports"][arm] for arm in (a, b))
            before, after = (trace["context_observation"].prepared for trace in (x, y))
            stage_checks = []
            expected_effects = extra[0] if extra else {}
            candidates = next(
                (r["output"] for r in x["stage_records"] if r["stage"] == "recall"),
                getattr(checkpoint, "source", None),
            )
            for left, right in zip(x["stage_records"], y["stage_records"]):
                stage_checks.append(
                    stage_check(
                        left,
                        right,
                        expected_effects.get(left["stage"]),
                        reproduced,
                        candidates,
                        len(controls[left["stage"], left["input_ref"]]),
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
            before_fields = {u.id: u.fields for u in before.visible.U}
            after_fields = {u.id: u.fields for u in after.visible.U}
            diagnosis = diagnose(x["stage_records"], before, expectations, before)
            after_diagnosis = diagnose(y["stage_records"], after, expectations, before)
            checks = [f["context"] for f in after_diagnosis]
            feedback = dict(
                arms=[a, b],
                patches=[arms[a], arms[b]],
                evidence_journeys=dict(
                    a=journeys(diagnosis), b=journeys(after_diagnosis)
                ),
                stage_status_counts=dict(Counter(c["status"] for c in stage_checks)),
                comparison_id=f"{a}/{b}",
                trace_refs=[x["trace_id"], y["trace_id"]],
                baseline_reproduced=reproduced,
                stage_effect_checks=stage_checks,
                stage_effect_status=aggregate_checks(stage_checks),
                checks=checks,
                alignment=aggregate_checks(checks),
                diagnosis=diagnosis,
                baseline_checks=[f["context"] for f in diagnosis],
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
            )
            for scope in ("R", "P"):
                before_refs = {ref(value) for value in getattr(before.visible, scope)}
                after_refs = {ref(value) for value in getattr(after.visible, scope)}
                feedback["unexpected_changes"][f"removed_{scope}"] = sorted(
                    before_refs - after_refs
                )
                feedback["unexpected_changes"][f"added_{scope}"] = sorted(
                    after_refs - before_refs
                )
            # Compatibility with older report readers.
            feedback["removed_visible_units"] = feedback["unexpected_changes"][
                "removed_visible_units"
            ]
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
