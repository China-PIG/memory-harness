"""Continuous three-arm learning with offline maintenance every n completed tasks."""

from pathlib import Path

from .benchmark_native import bind, locked
from .longitudinal import summarize, study_cost
from .records import plain, ref
from .maintenance_audit import maintenance_counts


ARMS = ("native", "replay", "harness")


def run_periodic(harness, tasks, initial, *, every, seeds=(42, 43), registration=None):
    """Score each task before writing its experience; update each arm independently.

    The first batch is a shared realized prefix. Later batches retain their arm's
    live memory. Maintenance sees only the just-completed harness batch, never
    later tasks. A final incomplete batch is learned normally without maintenance.
    """
    if type(every) is not int or every < 1 or not tasks:
        raise ValueError("Provide tasks and a positive maintenance interval")
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Provide unique integer task seeds")
    if any(not isinstance(t.get("id"), str) or not t["id"].strip()
           or not isinstance(t.get("question"), str) or not t["question"].strip() for t in tasks):
        raise ValueError("Every task requires an id and question")
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique in the task stream")
    root = harness.root
    source_names = ("periodic.py", "longitudinal.py", "maintenance_memory.py", "trajectory_quality.py", "qa_quality.py", "trajectory_v3.py",
                    "policies.py", "view.py", "context.py", "agents.py", "server_models.py", "model_output.py", "maintenance_audit.py",
                    "memory_operation_agent_p1.md")
    sources = {name: ref(Path(__file__).with_name(name).read_text(encoding="utf-8")) for name in source_names}
    sources.update(harness.source_bindings() if hasattr(harness, "source_bindings") else {})
    with locked(root):
        bind(root / "registration.json", dict(protocol="periodic-maintenance-v1", tasks=tasks,
            maintenance_every=every, task_seeds=list(seeds), replay_seeds=list(harness.replay_seeds),
            threshold=harness.threshold, objective_min=harness.objective_min,
            max_repairs_per_batch=harness.max_repairs, initial_ref=harness.archive.save(initial),
            sources=sources, configuration=registration,
            scorer_profile=getattr(harness.scorer, "profile", None),
            scorer_version=getattr(harness.scorer, "version", None),
            sequence="predict and score, write native experience, maintain after each complete batch"))
        rows, cycles, final_heads = [], [], {}

        def step(version, task, seed, path):
            before_ref = harness.archive.save(version)
            try:
                result = harness.execute(path + "/run.json", version, task, seed)
            except RuntimeError as exc:
                return version, None, dict(score=None, status="execution_error", error=str(exc),
                    memory_before_ref=before_ref, memory_after_ref=before_ref, learning_status="skipped",
                    artifact=path + "/run.json")
            episode = dict(task=task, before_ref=before_ref, result=plain(result))
            row = dict(score=result["score"], status=result["trace"]["status"],
                       memory_before_ref=before_ref, artifact=path + "/run.json",
                       usage=result["trace"].get("usage"), learning_status="learned")
            try:
                after = harness.learn(path + "/experience.json", version, task, result)
            except RuntimeError as exc:
                after = version
                row.update(learning_status="writer_error", learning_error=str(exc))
            row["memory_after_ref"] = harness.archive.save(after)
            return after, episode, row

        for seed in seeds:
            heads = dict.fromkeys(ARMS, initial)
            for batch_index, start in enumerate(range(0, len(tasks), every)):
                batch = tasks[start:start + every]
                episodes, before = {arm: [] for arm in ARMS}, {arm: harness.archive.save(v) for arm, v in heads.items()}
                for offset, task in enumerate(batch):
                    ordinal = start + offset + 1
                    base = f"seed-{seed}/stream/{ordinal:04d}"
                    if batch_index == 0:
                        after, episode, result = step(heads["native"], task, seed, base + "/common")
                        for arm in ARMS:
                            heads[arm] = after
                            if episode is not None:
                                episodes[arm].append(episode)
                            rows.append(dict(result, id=task["id"], ordinal=ordinal, seed=seed, arm=arm,
                                batch=batch_index + 1, shared_prefix=True,
                                evaluation_scope=task.get("evaluation_scope", "online")))
                    else:
                        for arm in ARMS:
                            heads[arm], episode, result = step(heads[arm], task, seed, base + "/" + arm)
                            if episode is not None:
                                episodes[arm].append(episode)
                            rows.append(dict(result, id=task["id"], ordinal=ordinal, seed=seed, arm=arm,
                                batch=batch_index + 1, shared_prefix=False,
                                evaluation_scope=task.get("evaluation_scope", "online")))
                cycle = dict(seed=seed, batch=batch_index + 1, start=start + 1, end=start + len(batch),
                    ids=[t["id"] for t in batch], before=before, maintenance=len(batch) == every,
                    information_cutoff=start + len(batch), repairs=[])
                if len(batch) == every:
                    prefix = f"seed-{seed}/batches/{batch_index + 1:04d}"
                    heads["harness"], repairs = harness.maintain(episodes["harness"], heads["harness"], prefix + "/maintenance")
                    cycle["repairs"] = repairs
                    for index, repair in enumerate(repairs):
                        for pair_index, pair in enumerate(repair.get("pairs", [])):
                            for repetition in range(2):
                                task = episodes["harness"][index]["task"]
                                replay_task = dict(task, id=f"replay:{batch_index}:{index}:{pair_index}:{repetition}:{task['id']}")
                                path = prefix + f"/replay-control/{index:04d}/{pair_index}-{repetition}"
                                heads["replay"], _, replay_row = step(heads["replay"], replay_task, pair["seed"], path)
                                cycle.setdefault("replay_control", []).append(replay_row)
                cycle["after"] = {arm: harness.archive.save(v) for arm, v in heads.items()}
                cycle["maintenance_summary"] = maintenance_counts(cycle["repairs"], harness.threshold, harness.objective_min)
                cycle["affects_later_scored_tasks"] = cycle["end"] < len(tasks)
                bind(root / f"seed-{seed}/batches/{batch_index + 1:04d}/checkpoint.json", cycle)
                cycles.append(cycle)
                print(f"Completed batch {batch_index + 1}: tasks {cycle['start']}..{cycle['end']}; "
                      f"maintenance={cycle['maintenance']}; accepted="
                      f"{sum(r['status'] == 'accepted' for r in cycle['repairs'])}", flush=True)
                if cycle["maintenance"]:
                    m = cycle["maintenance_summary"]
                    print(f"Maintenance: diagnoses={m['diagnoses']}; candidates={m['candidate_attempts']}; "
                          f"replayed={m['replayed_candidates']}; skipped={m['skip_reasons']}; "
                          f"outcomes={m['outcomes']}", flush=True)
            final_heads[str(seed)] = {arm: harness.archive.save(v) for arm, v in heads.items()}
        errors = any(r["score"] is None or r["learning_status"] == "writer_error" for r in rows)
        errors |= any(r["score"] is None or r["learning_status"] == "writer_error"
                      for cycle in cycles for r in cycle.get("replay_control", []))
        errors |= any(r.get("diagnosis", {}).get("status") in {"judge_error", "unscored", "request_error"} or r["status"] == "repair_error"
                      for cycle in cycles for r in cycle["repairs"])
        report = dict(protocol="periodic-maintenance-v1", status="completed_with_errors" if errors else "completed",
            memory_system=getattr(harness, "memory_system", "reasoningbank"),
            backend_limitations=getattr(harness, "backend_limitations", []),
            maintenance_summary=maintenance_counts([r for cycle in cycles for r in cycle["repairs"]],
                                                  harness.threshold, harness.objective_min),
            maintenance_every=every, task_count=len(tasks), seeds=list(seeds), rows=rows, cycles=cycles,
            final_heads=final_heads, summary=summarize(rows),
            after_first_maintenance=summarize([r for r in rows if r["ordinal"] > every]),
            by_batch={str(i): summarize([r for r in rows if r["batch"] == i]) for i in range(1, 1 + max(r["batch"] for r in rows))},
            cost=study_cost(root), limitations=[
                "Online prequential evaluation: every task is scored before its experience is written; all arms keep learning.",
                "Offline replay scores never replace the original stream score.",
                "The first batch is shared realized history, not three independent runs.",
                "Replay control matches completed replay pairs, not total model compute.",
                "A final full-batch maintenance has no measured benefit unless more tasks follow."])
        bind(root / "report.json", report)
        return report
