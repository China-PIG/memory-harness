"""Normal execution of frozen systems, fixed splits and paired, sequence-level statistics."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from .agents import ChatModel, HttpAgentClient
from .checks import compare_runs
from .context import ContextPipeline
from .prompts import load
from .records import ContextPolicy, Query, ref
from .stages import build_checkpoint, native_rank, retrieve_snapshot, reverse_rank
from memory_system import memory_client


@dataclass(frozen=True)
class SplitPlan:
    members: dict  # id -> dev/validation/test
    grouping_keys: tuple
    source_version: str
    history_cutoffs: dict | None = None
    shared_keys: tuple = ()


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
    if (
        len(set(keys)) != len(keys)
        or len(set(expected_keys)) != len(expected_keys)
        or set(keys) != set(expected_keys)
    ):
        raise ValueError("Duplicate, missing or unexpected pair keys")
    transitions = Counter()
    sequence, repetitions, subgroups, metrics = (defaultdict(list) for _ in range(4))
    attributable = errors = 0
    for row in rows:
        fb = row["feedback"]
        scores = fb["scores"]
        if fb["status"] == "single_run":
            raise ValueError(
                "Single observation cannot contribute to intervention net benefit"
            )
        valid = fb["status"] == "paired" and len(scores) == 2 and None not in scores
        if valid:
            a, b = scores
            transitions[
                {
                    (0, 1): "wrong_to_right",
                    (1, 0): "right_to_wrong",
                    (1, 1): "both_pass",
                    (0, 0): "both_fail",
                }[a, b]
            ] += 1
        else:
            a = b = None
        sequence[row["sequence"], row["repeat"]].append((a, b))
        subgroups[row.get("group", "all")].append((a, b))
        attributable += valid and fb.get("attribution_status") == "eligible"
        errors += bool(row.get("errors"))
        for k, c in fb.get("cost_change", {}).items():
            metrics[k].append(c["delta"])

    def scores(values):
        ok = [(a, b) for a, b in values if a is not None and b is not None]
        return dict(
            n_planned=len(values),
            n_scored=len(ok),
            accuracy_a=mean(a for a, b in ok) if ok else None,
            accuracy_b=mean(b for a, b in ok) if ok else None,
            delta_accuracy=mean(b - a for a, b in ok) if ok else None,
        )

    units = defaultdict(list)
    by_repeat = defaultdict(list)
    for (seq, i), values in sequence.items():
        d = scores(values)
        units[seq].append(d)
        by_repeat[i].append(d)

    def average_complete(groups):
        return {
            k: mean(g[k] for g in groups)
            if groups
            and all(
                g[k] is not None and g["n_planned"] == g["n_scored"] for g in groups
            )
            else None
            for k in ("accuracy_a", "accuracy_b", "delta_accuracy")
        }

    for i, groups in by_repeat.items():
        repetitions[i] = average_complete(groups)
    per_unit = {seq: average_complete(vals) for seq, vals in units.items()}

    def component(k):
        vals = [u[k] for u in per_unit.values()]
        return mean(vals) if vals and None not in vals else None

    return dict(
        n_planned=len(rows),
        n_scored=sum(transitions.values()),
        n_attributable=attributable,
        n_independent=len(units),
        n_error_pairs=errors,
        n_incomparable=sum(r["feedback"]["status"] == "incomparable" for r in rows),
        transitions={
            k: transitions[k]
            for k in ("wrong_to_right", "right_to_wrong", "both_pass", "both_fail")
        },
        accuracy_a=component("accuracy_a"),
        accuracy_b=component("accuracy_b"),
        delta_accuracy=component("delta_accuracy"),
        by_sequence=per_unit,
        by_repeat=dict(repetitions),
        by_group={k: scores(v) for k, v in subgroups.items()},
        repeat_variation=summary(d["delta_accuracy"] for d in repetitions.values()),
        cost_metrics={
            k: dict(summary(v), coverage=sum(x is not None for x in v) / len(rows))
            for k, v in metrics.items()
        },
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

    def version(self, *, rank="native", top_n=5, memory_chars=12000):
        """Bind the adapter, its prompt/runtime sources and the shared delivery implementation."""
        import inspect
        from pathlib import Path
        from . import agents, context, stages

        source = Path(inspect.getfile(self.factory))
        files = [
            *source.parent.glob("*.py"),
            Path(agents.__file__),
            Path(context.__file__),
            Path(stages.__file__),
        ]
        return dict(
            system=self.factory.name,
            memory_model=asdict(self.memory_model),
            task_model=asdict(self.task_model),
            rank=rank,
            top_n=top_n,
            memory_chars=memory_chars,
            initial_state="empty workspace",
            sources={f.name: ref(f.read_text()) for f in files},
        )

    def run(self, version, sequence, keys, seed):
        config = replace(self.task_model, seed=seed)
        agent = HttpAgentClient(ChatModel(config, "task"))
        memory = memory_client(self.memory_model)
        contexts = ContextPipeline()
        ranker = {"native": native_rank, "reverse": reverse_rank}[version["rank"]]
        results = []
        with TemporaryDirectory() as root:
            system = self.factory(root, memory)
            if system.name != version["system"]:
                raise ValueError("Frozen version belongs to another system")
            for case, key in zip(sequence, keys, strict=True):
                query = Query(case["id"], case["question"])
                offset = len(memory.calls)
                try:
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
                        ContextPolicy(memory_chars=version["memory_chars"]),
                    )
                    task = self.task_factory(case)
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
                    )
                    results.append(
                        dict(
                            trace=run,
                            snapshot=ctx,
                            checkpoint=checkpoint,
                            version_ref=ref(version),
                            memory_calls=deepcopy(memory.calls[offset:]),
                            score=task.score(run)
                            if run["status"] == "completed"
                            else None,
                        )
                    )
                except Exception as error:
                    results.append(
                        dict(
                            error=str(error),
                            memory_calls=deepcopy(memory.calls[offset:]),
                        )
                    )
                    results.extend(
                        dict(error="Earlier sequence member failed")
                        for _ in sequence[len(results) :]
                    )
                    break
        return results


class SystemEvaluationHarness:
    def __init__(self, repository, runners):
        self.repository, self.runners = repository, runners

    def run(self, versions, cases, split, repeat, *, subset="test"):
        check = validate_split(split, cases)
        if check["status"] != "pass":
            return dict(status="invalid_split", split_check=check)
        if len(versions) != 2 or repeat.target != "normal_system":
            raise ValueError(
                "Expected two frozen versions and a normal evaluation plan"
            )
        bindings = []
        for key in versions:
            frozen = load(self.repository, key)
            val = load(self.repository, frozen["validation_ref"])
            if (
                not frozen.get("frozen")
                or val.get("split") != "validation"
                or not val.get("selected")
                or val.get("version") != frozen["version"]
            ):
                raise ValueError("Missing version-specific freeze evidence")
            ver = load(self.repository, frozen["version"])
            runner = self.runners[ver["system"]]
            if ver != runner.version(
                rank=ver["rank"], top_n=ver["top_n"], memory_chars=ver["memory_chars"]
            ):
                raise ValueError("Frozen system configuration or source mismatch")
            bindings.append((ver, runner))
        if bindings[0][1].task_model != bindings[1][1].task_model:
            raise ValueError("Task model configuration differs across arms")
        groups = defaultdict(list)
        for c in cases:
            if split.members[c["id"]] == subset:
                groups[c.get("sequence", c["id"])].append(c)
        if not groups:
            raise ValueError("Empty evaluation subset")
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
                            group=c.get("group", "all"),
                            runs=pair,
                            feedback=fb,
                            errors=[e for e in errors if e],
                        )
                    )
        return dict(
            status="completed",
            versions=versions,
            split_check=check,
            repeat_plan=repeat,
            pairs=rows,
            summary=aggregate(rows, expected),
        )
