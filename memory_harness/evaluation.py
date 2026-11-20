"""Normal execution of frozen systems, fixed splits and paired, sequence-level statistics."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import monotonic

from .agents import ChatModel, HttpAgentClient
from .checks import compare_runs
from .context import ContextPipeline
from .prompts import load, save_new
from .records import ContextPolicy, Query, binary_score, criteria_binding, ref, usage
from .stages import (
    build_checkpoint,
    lexical_rank,
    native_rank,
    retrieve_snapshot,
    reverse_rank,
)
from memory_system import memory_client


@dataclass(frozen=True)
class SplitPlan:
    members: dict  # id -> dev/validation/test
    grouping_keys: tuple
    source_version: str
    history_cutoffs: dict | None = None
    shared_keys: tuple = ()
    initial_store_refs: dict | None = field(
        default=None, metadata={"omit_if_none": True}
    )


def validate_split(plan, cases):
    conflicts, missing, owners = [], [], {}
    ids = [c["id"] for c in cases]
    if (
        len(ids) != len(set(ids))
        or set(ids) != set(plan.members)
        or set(plan.members.values()) - {"dev", "validation", "test"}
    ):
        conflicts.append("Invalid or duplicated split membership")
    if not plan.source_version:
        missing.append("Dataset version")
    for c in cases:
        split = plan.members.get(c["id"])
        for key in plan.grouping_keys:
            value = c.get(key)
            if value in (None, ""):
                missing.append((c["id"], key))
                continue
            owner = owners.setdefault((key, value), split)
            if owner != split and key not in plan.shared_keys:
                conflicts.append((key, value, owner, split))
        if plan.history_cutoffs is not None:
            at, until = c.get("history_end"), plan.history_cutoffs.get(c["id"])
            if not at or not until:
                missing.append((c["id"], "history_end/cutoff"))
            else:
                try:
                    if datetime.fromisoformat(at) > datetime.fromisoformat(until):
                        conflicts.append((c["id"], "future history"))
                except (TypeError, ValueError):
                    missing.append((c["id"], "incomparable time metadata"))
    return dict(
        status="fail" if conflicts else "unknown" if missing else "pass",
        conflicts=conflicts,
        missing=missing,
        split_ref=ref(plan),
    )


def member_binding(case, manifest=None):
    if manifest is None:
        cases = [case]
        plan = SplitPlan({case["id"]: "dev"}, (), ref(case))
    else:
        plan = SplitPlan(**manifest["plan"])
        cases = manifest["cases"]
        if case not in cases:
            raise ValueError("Case differs from the registered split member")
    if validate_split(plan, cases)["status"] != "pass":
        raise ValueError("Invalid dataset split")
    return dict(split=plan.members[case["id"]], member=case["id"], plan_ref=ref(plan))


@dataclass(frozen=True)
class RepeatPlan:
    seeds: tuple = (None,)
    timeout_score: int | None = None
    target: str = "normal_system"
    decision_mode: str | None = None

    def __post_init__(self):
        if not self.seeds or self.timeout_score not in (0, None):
            raise ValueError("Specify repeats and the prespecified timeout rule")
        if self.target == "normal_system" and self.decision_mode is not None:
            raise ValueError("Normal evaluation does not inject decisions")


def summary(values):
    values = [v for v in values if v is not None]
    return dict(
        n_effective=len(values),
        mean=mean(values) if values else None,
        std=stdev(values) if len(values) > 1 else None,
    )


def aggregate(rows, expected_keys):
    keys = [row["pair_key"] for row in rows]
    if Counter(keys) != Counter(expected_keys):
        raise ValueError("Missing or unexpected pair keys")
    buckets = defaultdict(list)
    for row in rows:
        if "executor" in row:
            buckets[ref(row.get("executor"))].append(row)
    identified = [
        group for group in buckets.values() if group[0]["executor"] is not None
    ]
    if buckets and (
        sum(map(len, buckets.values())) != len(rows)
        or any(
            row["executor"] is None and row["feedback"]["status"] == "paired"
            for row in rows
        )
    ):
        raise ValueError("Every scored policy pair must identify its decision executor")
    if len(identified) > 1:
        # Separate executions of the same plan share its logical pair keys.
        # Check uniqueness within each executor before publishing its estimates.
        groups = {
            key: aggregate(group, [r["pair_key"] for r in group])
            for key, group in buckets.items()
        }
        return dict(
            status="mixed_executor",
            executor=None,
            by_executor=groups,
            n_planned=len(rows),
            n_scored=sum(g["n_scored"] for g in groups.values()),
            delta_accuracy=None,
            accuracy_a=None,
            accuracy_b=None,
            complete_plan_delta_accuracy=None,
        )
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate pair keys within the same execution")
    sequences, repeats, groups, costs, process, tasks = (
        defaultdict(list) for _ in range(6)
    )
    all_scores, attributable = [], []
    outcomes = {
        (0, 1): "wrong_to_right",
        (1, 0): "right_to_wrong",
        (1, 1): "both_pass",
        (0, 0): "both_fail",
    }
    for row in rows:
        fb = row["feedback"]
        if fb["status"] == "single_run":
            raise ValueError(
                "Single observation cannot contribute to intervention net benefit"
            )
        pair = tuple(fb["scores"])
        if fb["status"] != "paired" or None in pair:
            pair = (None, None)
        elif pair not in outcomes:
            raise ValueError("Expected paired binary scores")
        all_scores.append(pair)
        tasks[row.get("task_id", row["pair_key"])].append(pair)
        sequences[row["sequence"]].append(pair)
        repeats[row["repeat"]].append(pair)
        groups[row.get("group", "all")].append(pair)
        if fb.get("attribution_status") == "eligible" and None not in pair:
            attributable.append(pair)
        for metric, change in fb.get("cost_change", {}).items():
            costs[metric].append(change["delta"])
        for metric, change in row.get("process_change", {}).items():
            process[metric].append(change)

    def scores(pairs):
        valid = [pair for pair in pairs if None not in pair]
        counts = Counter(outcomes[pair] for pair in valid)
        return dict(
            n_planned=len(pairs),
            n_scored=len(valid),
            transitions={key: counts[key] for key in outcomes.values()},
            accuracy_a=mean(a for a, b in valid) if valid else None,
            accuracy_b=mean(b for a, b in valid) if valid else None,
            delta_accuracy=mean(b - a for a, b in valid) if valid else None,
        )

    by_repeat = {k: scores(v) for k, v in repeats.items()}
    by_task = {k: scores(v) for k, v in tasks.items()}
    total = scores(all_scores)

    def metrics(values):
        return {
            k: dict(summary(v), coverage=sum(x is not None for x in v) / len(rows))
            for k, v in values.items()
        }

    return dict(
        **total,
        **(
            {"executor": identified[0][0]["executor"] if identified else None}
            if buckets
            else {}
        ),
        weighting="equal scheduled task pairs; scored pairs only",
        by_task=by_task,
        complete_plan_delta_accuracy=total["delta_accuracy"]
        if total["n_scored"] == len(rows)
        else None,
        n_independent=len(sequences),
        n_attributable=len(attributable),
        delta_accuracy_attributable=scores(attributable)["delta_accuracy"],
        n_error_pairs=sum(bool(r.get("errors")) for r in rows),
        n_incomparable=sum(r["feedback"]["status"] == "incomparable" for r in rows),
        by_sequence={k: scores(v) for k, v in sequences.items()},
        by_repeat=by_repeat,
        by_group={k: scores(v) for k, v in groups.items()},
        repeat_variation=summary(
            d["delta_accuracy"]
            for d in by_repeat.values()
            if d["n_planned"] == d["n_scored"]
        ),
        cost_metrics=metrics(costs),
        process_metrics=metrics(process),
    )


class SystemRunner:
    """Create a fresh native workspace per arm/sequence. Only seen history is appended."""

    def __init__(self, factory, memory_model, task_model, task_factory):
        self.factory, self.memory_model, self.task_model, self.task_factory = (
            factory,
            memory_model,
            task_model,
            task_factory,
        )

    def version(
        self,
        *,
        rank="native",
        recall="native",
        top_n=5,
        memory_chars=12000,
        initial_state=None,
        extraction="native",
        context_strategy="plain-fields-v1",
    ):
        """Bind the adapter, its prompt/runtime sources and the shared delivery implementation."""
        import inspect
        from pathlib import Path
        import memory_system
        from . import agents, context, stages, records, _http

        source = Path(inspect.getfile(self.factory))
        files = [
            *source.parent.glob("*.py"),
            Path(agents.__file__),
            Path(context.__file__),
            Path(stages.__file__),
            Path(memory_system.__file__),
            Path(_http.__file__),
            Path(records.__file__),
            Path(__file__),
        ]
        package_root = Path(__file__).resolve().parent.parent
        sources = {}
        for path in files:
            path = path.resolve()
            key = (
                path.relative_to(package_root).as_posix()
                if path.is_relative_to(package_root)
                else self.factory.__module__ + "/" + path.name
            )
            sources[key] = ref(path.read_text())
        if initial_state is not None and not isinstance(initial_state, str):
            if (
                not isinstance(initial_state, dict)
                or not isinstance(initial_state.get("store"), str)
                or initial_state.get("store_ref") != ref(initial_state["store"])
            ):
                raise ValueError(
                    "Initial memory snapshot requires native store and matching store_ref"
                )
        if extraction not in getattr(
            self.factory, "extraction_strategies", ("native",)
        ):
            raise ValueError("Unsupported native extraction strategy")
        if recall not in getattr(self.factory, "recall_strategies", ("native",)):
            raise ValueError("Unsupported recall strategy")
        return dict(
            system=self.factory.name,
            memory_model=asdict(self.memory_model),
            task_model=asdict(self.task_model),
            rank=rank,
            **({"recall": recall} if recall != "native" else {}),
            top_n=top_n,
            memory_chars=memory_chars,
            initial_state=initial_state,
            extraction=extraction,
            context_strategy=context_strategy,
            sources=sources,
        )

    def capture_initial_state(self, repository, case, *, extraction="native"):
        """Build a seed store from registered pre-query history in an empty workspace."""
        version = self.version(extraction=extraction)
        cutoff = case.get("history_end")
        if not cutoff or not case.get("history"):
            raise ValueError("Seed memory needs dated source history")
        datetime.fromisoformat(cutoff)
        with TemporaryDirectory() as root:
            options = {"extraction": extraction} if extraction != "native" else {}
            system = self.factory(root, memory_client(self.memory_model), **options)
            system.write(deepcopy(case["history"]))
            store = system.path.read_text(encoding="utf-8")
        return dict(
            store=store,
            store_ref=ref(store),
            source_case=case["id"],
            history_ref=ref(case["history"]),
            history_cutoff=cutoff,
            derived_from_version=save_new(repository, version),
        )

    def run(self, version, sequence, keys, seed):
        tasks = [self.task_factory(case) for case in sequence]
        criteria = [criteria_binding(task) for task in tasks]
        config = replace(self.task_model, seed=seed)
        agent = HttpAgentClient(ChatModel(config, "task"))
        recall = version.get("recall", "native")
        memory = (
            None
            if recall in getattr(self.factory, "model_free_strategies", ())
            else memory_client(self.memory_model)
        )
        memory_calls = memory.calls if memory is not None else []
        contexts = ContextPipeline()
        ranker = {
            "native": native_rank,
            "reverse": reverse_rank,
            "lexical-v1": lexical_rank,
        }[version["rank"]]
        results = []
        state = version["initial_state"]
        provenance = (
            dict(origin="empty workspace")
            if state is None
            else dict(origin="unverified legacy store", store_ref=ref(state))
            if isinstance(state, str)
            else {k: v for k, v in state.items() if k != "store"}
        )
        with TemporaryDirectory() as root:
            options = (
                {"extraction": version["extraction"]}
                if version["extraction"] != "native"
                else {}
            )
            if recall != "native":
                options["recall_strategy"] = recall
            system = self.factory(root, memory, **options)
            if state is not None:
                system.path.write_text(
                    state if isinstance(state, str) else state["store"],
                    encoding="utf-8",
                )
            if system.name != version["system"]:
                raise ValueError("Frozen version belongs to another system")
            for case, key, task, criterion in zip(
                sequence, keys, tasks, criteria, strict=True
            ):
                query = Query(case["id"], case["question"])
                offset = len(memory_calls)
                try:
                    started = monotonic()
                    checkpoint = build_checkpoint(
                        system, case["history"], query, version["top_n"]
                    )
                    batch = checkpoint.candidates
                    retrieval = retrieve_snapshot(
                        batch, ranker(batch, checkpoint.top_n), checkpoint.top_n
                    )
                    ctx = contexts.capture(
                        retrieval,
                        system.seed(query),
                        ContextPolicy(
                            version["context_strategy"], version["memory_chars"]
                        ),
                    )
                    delivery_ms = (monotonic() - started) * 1000
                    session = task.restore()
                    initial_state_ref = ref(session.state)
                    run = agent.run(
                        ctx.original_observation.prepared,
                        session,
                        key,
                        version["system"],
                    )
                    run.update(
                        memory_trace_refs=[ref(ctx)],
                        task_id=task.id,
                        initial_state_ref=initial_state_ref,
                        expected_payload=ctx.original_observation.prepared.payload,
                        **criterion,
                    )
                    call_usage = usage(memory_calls[offset:])
                    results.append(
                        dict(
                            trace=run,
                            snapshot=ctx,
                            process=dict(
                                memory_and_delivery_ms=delivery_ms,
                                memory_calls=call_usage["model_calls"],
                                memory_tokens=call_usage["total_tokens"],
                                candidates=len(batch.units),
                                hits=len(retrieval.hits),
                                visible_units=len(ctx.memory.U),
                                truncations=len(
                                    ctx.original_observation.prepared.truncations
                                ),
                                evidence_coverage=(
                                    mean(
                                        any(
                                            t in str(u.fields.get("Content", ""))
                                            for u in ctx.memory.U
                                        )
                                        for t in case["expected_evidence"]
                                    )
                                    if case.get("expected_evidence")
                                    else None
                                ),
                            ),
                            checkpoint=checkpoint,
                            version_ref=ref(version),
                            initial_memory_provenance=provenance,
                            memory_calls=deepcopy(memory_calls[offset:]),
                            score=binary_score(task, run)
                            if run["status"] == "completed"
                            else None,
                        )
                    )
                except Exception as error:
                    results.append(
                        dict(
                            error=str(error),
                            memory_calls=deepcopy(memory_calls[offset:]),
                        )
                    )
                    results.extend(
                        dict(error="Earlier sequence member failed")
                        for _ in sequence[len(results) :]
                    )
                    break
        return results


def process_difference(a, b):
    change = {
        key: b["process"][key] - value
        if value is not None and b.get("process", {}).get(key) is not None
        else None
        for key, value in a.get("process", {}).items()
    }
    change.update(hit_order_changed=None, hit_id_overlap=None)
    if (
        "snapshot" in a
        and "snapshot" in b
        and a["checkpoint"].system == b["checkpoint"].system
    ):
        first, second = (
            [tuple(h.unit_ids) for h in side["snapshot"].retrieval.hits]
            for side in (a, b)
        )
        both = set(first) | set(second)
        change.update(
            hit_order_changed=int(first != second),
            hit_id_overlap=len(set(first) & set(second)) / len(both) if both else None,
        )
    return change


class SystemEvaluationHarness:
    def __init__(self, repository, runners):
        self.repository, self.runners = repository, runners

    def _check_initial_memory(self, ver, validation, split, members, targets):
        state = ver.get("initial_state")
        if state is None:
            return {"origin": "empty workspace"}
        if not isinstance(state, dict) or not split.history_cutoffs:
            raise ValueError(
                "Frozen initial memory needs a registered source snapshot and split cutoffs"
            )
        source = members.get(state.get("source_case"), {})
        if (
            split.members.get(source.get("id")) not in {"dev", "validation"}
            or validation.get("plan_ref") != ref(split)
            or ref(state)
            not in (split.initial_store_refs or {}).get(source.get("id"), [])
            or state.get("history_ref") != ref(source.get("history"))
            or state.get("history_cutoff") != source.get("history_end")
        ):
            raise ValueError("Initial memory is not bound to registered source history")
        parent = load(self.repository, state["derived_from_version"])
        if (
            parent.get("system") != ver["system"]
            or parent.get("initial_state") is not None
        ):
            raise ValueError("Invalid source system version for initial memory")
        cutoff = datetime.fromisoformat(state["history_cutoff"])
        try:
            future = any(
                cutoff > datetime.fromisoformat(split.history_cutoffs[c["id"]])
                for c in targets
            )
        except TypeError as error:
            raise ValueError(
                "Initial and target history cutoffs need comparable time zones"
            ) from error
        if future:
            raise ValueError("Future initial memory exceeds evaluation history cutoff")
        return {k: v for k, v in state.items() if k != "store"}

    def run(self, versions, cases, split, repeat, *, subset="test"):
        check = validate_split(split, cases)
        if check["status"] != "pass":
            return dict(status="invalid_split", split_check=check)
        if len(versions) != 2 or repeat.target != "normal_system":
            raise ValueError(
                "Expected two frozen versions and a normal evaluation plan"
            )
        bindings, validations = [], []
        for key in versions:
            frozen = load(self.repository, key)
            if not frozen.get("frozen") or not frozen.get("validation_ref"):
                raise ValueError("Expected a frozen system version")
            val = load(self.repository, frozen["validation_ref"])
            if (
                not frozen.get("frozen")
                or val.get("split") != "validation"
                or not val.get("selected")
                or val.get("version") != frozen["version"]
            ):
                raise ValueError("Missing version-specific freeze evidence")
            ver = load(self.repository, frozen["version"])
            if ver.get("system") not in self.runners:
                raise ValueError(
                    "Frozen artifact does not identify a registered memory system"
                )
            runner = self.runners[ver["system"]]
            if ver != runner.version(
                **{
                    k: ver[k]
                    for k in (
                        "rank",
                        "recall",
                        "top_n",
                        "memory_chars",
                        "extraction",
                        "context_strategy",
                        "initial_state",
                    )
                    if k in ver
                }
            ):
                raise ValueError("Frozen system configuration or source mismatch")
            bindings.append((ver, runner))
            validations.append(val)
        if bindings[0][1].task_model != bindings[1][1].task_model:
            raise ValueError("Task model configuration differs across arms")
        groups = defaultdict(list)
        for c in cases:
            if split.members[c["id"]] == subset:
                groups[c.get("sequence", c["id"])].append(c)
        if not groups:
            raise ValueError("Empty evaluation subset")
        members = {c["id"]: c for c in cases}
        targets = [case for group in groups.values() for case in group]
        provenance = [
            self._check_initial_memory(ver, validation, split, members, targets)
            for validation, (ver, _) in zip(validations, bindings)
        ]
        for _, runner in bindings:
            if hasattr(runner, "task_factory"):
                for group in groups.values():
                    for case in group:
                        criteria_binding(runner.task_factory(case))
        rows, expected = [], []
        for seq, group in groups.items():
            for i, seed in enumerate(repeat.seeds):
                keys = [ref([versions, seq, c["id"], i]) for c in group]
                expected.extend(keys)
                arms = []
                for version, runner in bindings:
                    try:
                        values = runner.run(version, deepcopy(group), keys, seed)
                        if len(values) != len(group):
                            raise ValueError(
                                "Runner did not return all sequence members"
                            )
                    except Exception as e:
                        values = [dict(error=str(e)) for _ in group]
                    arms.append(values)
                for j, (key, c) in enumerate(zip(keys, group)):
                    pair = [a[j] for a in arms]
                    errors = [
                        v.get("error") or v.get("trace", {}).get("error") for v in pair
                    ]
                    if any("trace" not in v for v in pair):
                        fb = dict(
                            status="incomparable",
                            scores=[v.get("score") for v in pair],
                            attribution_status="unsupported",
                        )
                    else:
                        scores = [
                            v["score"]
                            if v["score"] is not None
                            or not any(
                                s in str(err).lower() for s in ("timeout", "timed out")
                            )
                            else repeat.timeout_score
                            for v, err in zip(pair, errors)
                        ]
                        fb = compare_runs(
                            [v["trace"] for v in pair], scores, normal=True
                        )
                        if any(
                            v.get("version_ref") != ref(version)
                            or v["trace"].get("pair_key") != key
                            for v, (version, _) in zip(pair, bindings)
                        ):
                            fb.update(
                                status="incomparable",
                                attribution_status="unsupported",
                                outcome="unknown",
                            )
                    rows.append(
                        dict(
                            pair_key=key,
                            sequence=seq,
                            repeat=i,
                            task_id=c["id"],
                            group=c.get("group", "all"),
                            runs=pair,
                            feedback=fb,
                            process_change=process_difference(*pair),
                            errors=[e for e in errors if e],
                        )
                    )
        return dict(
            status="completed",
            versions=versions,
            split_check=check,
            repeat_plan=repeat,
            initial_memory_provenance=provenance,
            pairs=rows,
            summary=aggregate(rows, expected),
        )
