"""Run a versioned native/Harness comparison with an untouched final phase."""

from dataclasses import replace
from pathlib import Path
from time import monotonic

from ..benchmark_native import bind, locked, read_json
from ..maintenance_memory import MemoryArchive
from ..records import ContextPolicy, plain, publish_json, ref, usage
from .controller import Controller, pairs_summary
from .traces import TraceCollector, diagnostic_view, with_learning_trace
from ..trajectory_quality import score_trajectory


MODES = ("native", "content", "system", "delivery", "full")
PROTOCOL = "universal-memory-harness-v3"
VALIDATION_REVISION = "observed-boundaries-v1"
EXPEL_FEEDBACK = ("disabled", "oracle")


def validate_study(learning, future, every, seeds, replay_seeds, modes, *, guard=None):
    if type(every) is not int or every < 1:
        raise ValueError("The maintenance interval must be positive")
    if not learning or not future:
        raise ValueError("Learning and independent evaluation must both contain tasks")
    if len(modes) > 1 and not guard:
        raise ValueError("Intervention experiments require an independent Guard Set")
    guard = tuple(guard or ())
    tasks = (*learning, *guard, *future)
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique across phases")
    def keys(items):
        return {k for t in items for k in t.history_keys} | {
            ref(" ".join(x.casefold().split())) for t in items for x in (t.question, *t.history)
        }
    partitions = (keys(learning), keys(guard), keys(future))
    if any(left & right for index, left in enumerate(partitions) for right in partitions[index + 1:]):
        raise ValueError("A study partition shares questions or history with another partition")
    for values in (seeds, replay_seeds):
        if not values or any(type(seed) is not int for seed in values) or len(set(values)) < len(values):
            raise ValueError("Seeds must be unique integers")
    if not modes or modes[0] != "native" or len(set(modes)) < len(modes) or set(modes) - set(MODES):
        raise ValueError("Select native first, then any distinct intervention arms")
    if len(modes) > 1 and len(learning) < every:
        raise ValueError("Intervention arms require at least one complete maintenance window")


def model_ledger(runtime, diagnose, judge):
    backend = runtime.backend
    models = [backend, runtime.model, getattr(backend, "writer", None),
              getattr(diagnose, "model", None), getattr(judge, "model", None)]
    calls, seen = [], set()
    for model in models:
        ledger = getattr(model, "calls", None)
        if ledger is not None and id(ledger) not in seen:
            calls.append(ledger)
            seen.add(id(ledger))
    return calls


def run_study(root, learning, future, runtime, diagnose, judge, *,
              every=10, seeds=(42, 43), replay_seeds=(42, 43), modes=("native", "full"),
              memory_chars=12000, registration=None, progress=None, guard=None, expel_feedback="disabled"):
    """Gold is available after freeze, with an explicit opt-in for ExpeL learning."""
    learning, future = tuple(learning), tuple(future)
    guard = None if guard is None else tuple(guard)
    validate_study(learning, future, every, seeds, replay_seeds, modes, guard=guard)
    if expel_feedback not in EXPEL_FEEDBACK:
        raise ValueError("Unknown ExpeL feedback mode")
    root = Path(root)
    backend = runtime.backend
    feedback = expel_feedback if backend.capabilities.system == "expel" else "not-applicable"
    validation_metadata = dict(validation_mode="gold-free", expel_feedback=feedback,
                               oracle_feedback_enabled=feedback == "oracle")
    archive = MemoryArchive(root / "versions", partitioned=True)
    initial = backend.initial
    initial = replace(initial, policy=ContextPolicy(memory_chars=memory_chars))
    controller = Controller(runtime, diagnose)
    calls = model_ledger(runtime, diagnose, judge)

    def artifact(path, inputs, compute):
        binding = ref(inputs)
        path = root / path
        if path.exists():
            saved = read_json(path)
            if saved["binding"] != binding:
                raise ValueError(f"Artifact binding differs: {path.name}")
            return saved["value"]
        offsets = [len(ledger) for ledger in calls]
        started = monotonic()
        value = compute()
        model_calls = [entry for ledger, start in zip(calls, offsets, strict=True) for entry in ledger[start:]]
        model_calls = list({entry["id"]: entry for entry in model_calls}.values())
        cost = usage(model_calls, wall_clock_ms=round((monotonic() - started) * 1000, 2))
        cost["calls"] = [
            dict({k: c.get(k) for k in ("id", "role", "input_tokens", "output_tokens", "total_tokens")},
                 model_retries=c.get("model_retries", 0))
            for c in model_calls
        ]
        publish_json(path, dict(binding=binding, value=value, cost=cost))
        return plain(value)

    def run_answer(state, task, seed, path, *, audit=True):
        def generate():
            try:
                return runtime.run(state, task, seed, audit=audit)
            except (RuntimeError, ValueError, OSError, KeyError) as err:
                return dict(status="execution_error", task_id=task.id, error=str(err))
        return artifact(path, [PROTOCOL, ref(state), task, seed, audit], generate)

    def grade(task, trace):
        if trace["status"] != "completed":
            return None
        try:
            score = judge(task, trace["answer"])
            if type(score) is not int or score not in (0, 1):
                raise ValueError("Expected binary judge result")
            return score
        except (RuntimeError, ValueError, OSError, KeyError):
            return None

    def evaluate(state, task, seed, path):
        trace = run_answer(state, task, seed, path / "answer.json", audit=False)
        score = artifact(path / "score.json", ref(trace), lambda: grade(task, trace))
        return dict(score=score, ref=str(path / "answer.json"), status=trace["status"],
                    trajectory_scores=score_trajectory(trace, score))

    with locked(root):
        registration_path = root / "registration.json"
        if registration_path.exists():
            previous = read_json(registration_path)
            if (previous.get("protocol"), previous.get("validation_revision")) != (PROTOCOL, VALIDATION_REVISION):
                raise ValueError(f"Existing experiment uses a different protocol or validation revision. "
                                 f"Use a new output directory: {root}")
        initial = backend.snapshot(initial)
        bind(registration_path, dict(protocol=PROTOCOL, validation_revision=VALIDATION_REVISION, **validation_metadata,
            capabilities=backend.capabilities, validation="independent_guard" if guard else "native_only", every=every, modes=modes, seeds=seeds, replay_seeds=replay_seeds,
            initial_ref=archive.save(initial), memory_chars=memory_chars,
            learning=[dict(id=t.id, input_ref=ref(t)) for t in learning],
            guard=[dict(id=t.id, input_ref=ref(t)) for t in guard or ()],
            future=[dict(id=t.id, input_ref=ref(t)) for t in future],
            selection="original boundary repaired at every seed, verified operation, no observed Guard regression",
            external_evaluation="frozen final only",
            settings=registration))

        manifest_initial = root / "capability-discovery.json"
        if not manifest_initial.exists():
            bind(manifest_initial, backend.discover_capabilities())
        cycles, rows, heads = [], [], {}
        for seed in seeds:
            heads[str(seed)] = {}
            for arm in modes:
                arm_path = Path(f"seed-{seed}") / arm
                current = initial
                for start in range(0, len(learning), every):
                    path = arm_path / "windows" / f"{start // every + 1:04d}"
                    window = learning[start:start + every]
                    events, learning_results = [], []
                    before = archive.save(current)
                    if progress:
                        progress(seed, arm, "window", start + 1)
                    for index, task in enumerate(window):
                        visit = path / f"task-{index + 1:04d}"
                        trace = run_answer(current, task, seed, visit / "answer.json")
                        if trace["status"] == "completed":
                            def learn():
                                try:
                                    learn_online = getattr(backend, "learn", None)
                                    if learn_online is None:
                                        return dict(status="observed", after_ref=archive.save(current))
                                    if feedback == "disabled":
                                        return dict(status="observed", after_ref=archive.save(current),
                                                    details=dict(native_feedback="disabled"))
                                    if feedback == "oracle":
                                        def native_score(answer):
                                            score = grade(task, dict(status="completed", answer=answer))
                                            if score is None:
                                                raise ValueError("Native learning feedback unavailable")
                                            return score

                                        def retry(candidate, attempt):
                                            return run_answer(candidate, task, seed, visit / f"retry-{attempt}.json")

                                        after, details = learn_online(current, task, trace, seed,
                                                                      score=native_score, retry=retry)
                                        details = dict(details, native_feedback="oracle")
                                    else:
                                        after, details = learn_online(current, task, trace, seed)
                                    memory = TraceCollector("memory", backend.capabilities.system, after, task.id)
                                    agent = TraceCollector("agent", backend.capabilities.system, after, task.id)
                                    parent = trace.get("agent_trajectory", {}).get("id")
                                    if after.state != current.state:
                                        event = memory.add("memory_write", source="native learning",
                                            output=dict(before=ref(current), after=ref(after),
                                                        native_operations=details.get("native_operations")))
                                        agent.add("memory_write", source="learning runner",
                                                  output=dict(memory_event=event, parent_trajectory=parent))
                                    if details.get("native_retries"):
                                        agent.add("agent_retry", source="ExpeL learning runner",
                                                  output=dict(attempts=details["native_retries"], parent_trajectory=parent))
                                    return dict(status="learned", after_ref=archive.save(after), details=details,
                                                memory_trace=memory.export(), agent_trajectory=agent.export())
                                except (RuntimeError, ValueError, OSError, KeyError) as err:
                                    return dict(status="learning_error", after_ref=archive.save(current), error=str(err))
                            update = artifact(visit / "learning.json", [PROTOCOL, feedback, ref(trace), ref(current)], learn)
                            current = archive.read(update["after_ref"])
                        else:
                            update = dict(status="execution_error", after_ref=archive.save(current))
                        observed = with_learning_trace(trace, update)
                        events.append((task, observed))
                        learning_results.append(dict(task_id=task.id, status=update["status"],
                                                     version_ref=update["after_ref"]))
                    maintenance = None
                    if arm != "native" and len(window) == every:
                        diagnosis_inputs = {}
                        for index, (task, trace) in enumerate(events, 1):
                            view_path = path / f"task-{index:04d}" / "diagnostic-input.json"
                            bind(root / view_path, diagnostic_view(trace))
                            diagnosis_inputs[task.id] = view_path.as_posix()

                        def replay(state, task, s, phase):
                            target = path / phase / ref(state) / f"s{s}-{ref(task.id)[:24]}" / "answer.json"
                            return dict(trace=run_answer(state, task, s, target), ref=target.as_posix())
                        def maintain():
                            after, report = controller.maintain(current, events, seed, mode=arm,
                                replay_seeds=replay_seeds, save=archive.save, replay=replay, isolation_key=str(path), guard=guard)
                            for finding in report["diagnoses"]:
                                finding["diagnostic_input_ref"] = diagnosis_inputs[finding["task_id"]]
                            return dict(after_ref=archive.save(after), **report)
                        maintenance = artifact(path / "maintenance.json",
                            [PROTOCOL, ref(current), [(ref(t), ref(trace)) for t, trace in events],
                             [ref(t) for t in guard or ()], arm, replay_seeds], maintain)
                        current = backend.restore(archive.read(maintenance["after_ref"]))
                    cycle = dict(seed=seed, arm=arm, window=start // every + 1, before_ref=before,
                                 after_ref=archive.save(current), learning=learning_results, maintenance=maintenance)
                    bind(root / path / "checkpoint.json", cycle)
                    cycles.append(cycle)
                heads[str(seed)][arm] = archive.save(current)
        bind(root / "gold-free-validation.json", dict(protocol=PROTOCOL, validation_revision=VALIDATION_REVISION,
            **validation_metadata,
            windows=[dict(seed=c["seed"], arm=c["arm"], window=c["window"], **c["maintenance"])
                     for c in cycles if c["maintenance"] is not None]))
        # No held-out answer, score or task history enters candidate selection.
        bind(root / "frozen-heads.json", heads)
        for seed in seeds:
            for arm in modes:
                current = backend.restore(archive.read(heads[str(seed)][arm]))
                for index, task in enumerate(future, 1):
                    if progress:
                        progress(seed, arm, "held-out", index)
                    path = Path(f"seed-{seed}") / arm / "held-out" / f"{index:04d}"
                    result = evaluate(current, task, seed, path)
                    rows.append(dict(task_id=task.id, arm=arm, seed=seed, **result))

        by_key = {(r["seed"], r["task_id"], r["arm"]): r["score"] for r in rows}
        comparisons = {}
        for arm in modes[1:]:
            comparisons[arm] = {str(seed): pairs_summary([
                (by_key[seed, t.id, "native"], by_key[seed, t.id, arm]) for t in future
            ]) for seed in seeds}
        metrics = {}
        for arm in modes:
            scores = [r["score"] for r in rows if r["arm"] == arm]
            known = [s for s in scores if s is not None]
            metrics[arm] = dict(planned=len(scores), scored=len(known),
                                accuracy=sum(known) / len(known) if known else None)
        study_cost = {}
        for arm in modes:
            events = {}
            for seed in seeds:
                for path in (root / f"seed-{seed}" / arm).rglob("*.json"):
                    if path.name in {"answer.json", "learning.json", "maintenance.json", "score.json"} or path.name.startswith("retry-"):
                        for call in read_json(path)["cost"]["calls"]:
                            events[call["id"]] = call
            study_cost[arm] = usage([events[key] for key in sorted(events)])
            if backend.capabilities.system == "openviking":
                study_cost[arm]["backend_token_coverage"] = "not_observed"
        learning_ok = all(row["status"] in {"learned", "observed"} for cycle in cycles for row in cycle["learning"])
        diagnosis_ok = all(row["status"] == "observed" for cycle in cycles
                           for row in (cycle["maintenance"] or {}).get("diagnoses", []))
        validation_ok = all(
            not maintenance["transactions"]["errors"] and
            all(candidate["status"] != "inconclusive" for candidate in maintenance["proposals"])
            for maintenance in (c["maintenance"] for c in cycles) if maintenance is not None
        )
        complete = learning_ok and diagnosis_ok and validation_ok and all(r["score"] is not None for r in rows)
        manifest_final = root / "capability-verification.json"
        if not manifest_final.exists():
            bind(manifest_final, backend.discover_capabilities())
        report = dict(protocol=PROTOCOL, validation_revision=VALIDATION_REVISION,
                      **validation_metadata, backend=backend.capabilities.system,
                      heads=heads, cycles=cycles, rows=rows,
                      internal_validation_ref="gold-free-validation.json",
                      external_evaluation=dict(phase="held-out", metrics=metrics, paired=comparisons),
                      validation="independent_guard" if guard else "native_only",
                      capability_manifest=read_json(manifest_final), study_cost=study_cost, status="complete" if complete else "incomplete",
                      metrics=metrics, paired=comparisons)
        bind(root / "report.json", report)
        return report
