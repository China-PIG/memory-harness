"""Two-arm LongMemEval study with periodic ReasoningBank or ExpeL maintenance."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from memory_system.bounded_reasoningbank import LengthBoundedBge, TOKEN_LIMIT, TOKENIZER_SHA, tokenizer

from .benchmark_data import _history_keys, _longmem_history, _rows
from .benchmark_native import bind, locked, read_json
from ._http import MaaSRateLimitExhausted
from .benchmark_transport import RetryingBge
from .core import MemoryState
from .maintenance_memory import MemoryArchive, MemoryVersion, append_experience
from .reasoningbank_components import ProceduralPolicy, ProceduralWriter
from .reasoningbank_controller import REPLAY_GATES, SYSTEM_STAGES, WindowController, artifact
from .reasoningbank_prompt_evolution import PromptEvolution
from .reasoningbank_stages import EvidenceLocator, StagedReasoningBank
from .reasoningbank_system_operations import SystemOperationAgent
from .records import ContextPolicy, plain, ref
from .server_models import make_chat, make_embedder
from .trajectory_quality import TrajectoryQualityScorer, repairable


PROTOCOL = "reasoningbank-system-periodic-v1"
EXPEL_PROTOCOL = "expel-system-periodic-v1"
ARMS = ("native", "harness")
TASK_FIELDS = {"id", "question", "history"}


@dataclass(frozen=True)
class Stream:
    tasks: tuple
    benchmark_ids: tuple
    references: dict


def observed_task(row, ident, *, expel_trajectories=False):
    task = dict(id=ident, question=f'Question date: {row["question_date"]}\n{row["question"]}',
                history=_longmem_history(row))
    if expel_trajectories:
        from memory_system.expel.system import history_keys

        task["expel_history_keys"] = sorted(set(history_keys(dict(task, id=row["question_id"])))
                                            | set(map(ref, _history_keys(row))))
    return task


def load_stream(data, order_plan=None, expected=500, *, expel_trajectories=False, include_references=False):
    by_id, references = {}, {}
    for row in _rows(data):
        key = row["question_id"]
        if key in by_id:
            raise ValueError("Duplicate LongMemEval question ID")
        # Project only the observable date, question, speaker and utterance fields.
        by_id[key] = observed_task(row, key, expel_trajectories=expel_trajectories)
        if include_references:
            references[key] = {field: row[field] for field in ("question_id", "question_type", "question", "answer")}
    if len(by_id) != expected:
        raise ValueError(f"Expected {expected} LongMemEval tasks, got {len(by_id)}")
    ordered = read_json(order_plan)["task_ids"] if order_plan else list(by_id)
    if len(ordered) != expected or set(ordered) != by_id.keys():
        raise ValueError("Order plan must enumerate the entire dataset exactly once")
    tasks = tuple(dict(by_id[key], id=f"task-{i:04d}") for i, key in enumerate(ordered, 1))
    return Stream(tasks, tuple(ordered), {task["id"]: references[key] for task, key in zip(tasks, ordered)
                                         if key in references})


def online_step(path, runtime, writer, archive, version, task, seed):
    version_ref = archive.save(version)
    binding = [version_ref, task, seed]
    def execute():
        try:
            return runtime.run(version, task, seed)
        except (ValueError, RuntimeError, OSError) as exc:
            return dict(trace=dict(status="execution_error", error=str(exc), delivery_verified=False))
    result = artifact(path / "run.json", binding, execute)
    trace = result["trace"]
    if not trace.get("delivery_verified"):
        return version, dict(task=task, result=result, version_ref=version_ref,
                             after_ref=version_ref, learning_status="skipped")

    def learn():
        try:
            if hasattr(writer, "learn_online"):
                after, details = writer.learn_online(path, version, task, result)
                return {"status": "learned", **details, "after_ref": archive.save(after)}
            lessons, calls = writer.learn(task, result)
            after = append_experience(version, task["id"], task["question"], lessons, ref(trace))
            return dict(status="learned", after_ref=archive.save(after), memory_items=lessons, calls=calls)
        except (ValueError, TypeError, RuntimeError, OSError, KeyError) as exc:
            return dict(status="writer_error", after_ref=version_ref, error=str(exc))

    receipt = artifact(path / "experience.json", [binding, ref(trace)], learn)
    return archive.read(receipt["after_ref"]), dict(task=task, result=result, version_ref=version_ref,
                                                    after_ref=receipt["after_ref"],
                                                    learning_status=receipt["status"])


def schedule_rollback(root, seed, component, prior_window):
    """Schedule an audited component rollback at the next untouched Harness window."""
    root = Path(root)
    with locked(root):
        registration = read_json(root / "registration.json")
        if registration["protocol"] not in (PROTOCOL, EXPEL_PROTOCOL) or seed not in registration["seeds"]:
            raise ValueError("Seed does not belong to this study")
        arm = root / f"seed-{seed}" / "harness"
        windows = arm / "windows"
        checkpoints = sorted(windows.glob("*/checkpoint.json"))
        if not 1 <= prior_window <= len(checkpoints):
            raise ValueError("Select a completed window in this Harness arm")
        latest = read_json(checkpoints[-1])
        every, total = registration["every"], registration["total"]
        next_start = len(checkpoints) * every + 1
        if next_start > total or (arm / "stream" / f"task-{next_start:04d}" / "run.json").exists():
            raise ValueError("Rollback requires an upcoming window whose first task has not run")
        target = read_json(checkpoints[prior_window - 1])
        archive = MemoryArchive(arm / "versions", partitioned=True)
        before = latest["after_ref"]
        after = archive.rollback(before, target["after_ref"], component)
        pending = windows / f"{len(checkpoints) + 1:04d}" / "rollback.json"
        bind(pending, dict(component=component, before_ref=before, after_ref=after,
                           source_ref=target["after_ref"], source_window=prior_window))
        return pending


def cycle_summary(cycles):
    windows = [c["maintenance"] for c in cycles if c["maintenance"] is not None]
    summary = dict(windows=len(windows), bank_commits=sum(w["committed"]["bank"] for w in windows),
                   policy_commits=sum(w["committed"]["policy"] for w in windows),
                   routes=dict(Counter(r["route"] for w in windows for r in w["routes"])),
                   scoring_status=dict(Counter(r["quality_status"] for w in windows for r in w["routes"])))
    selections = Counter(w["controlled_replay"]["selected"]["arm"] for w in windows if "controlled_replay" in w)
    if selections:
        summary["selected_operations"] = dict(selections)
    revisions = Counter(w["prompt_evolution"]["status"] for w in windows if "prompt_evolution" in w)
    if revisions:
        summary["prompt_evolution"] = dict(revisions)
    return summary


def run_periodic(tasks, root, factory, *, every=10, seeds=(42, 43), context=ContextPolicy(),
                 registration=None, protocol=PROTOCOL, initial_state=MemoryState(())):
    if type(every) is not int or every < 1 or not tasks:
        raise ValueError("Provide tasks and a positive maintenance interval")
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Task seeds must be distinct integers")
    for i, task in enumerate(tasks, 1):
        fields = set(task) - ({"expel_history_keys"} if protocol == EXPEL_PROTOCOL else set())
        keys = task.get("expel_history_keys", [])
        if (fields != TASK_FIELDS or task["id"] != f"task-{i:04d}"
                or not isinstance(keys, list) or any(not isinstance(k, str) or not k for k in keys)
                or not isinstance(task["question"], str) or not task["question"].strip()
                or not isinstance(task["history"], list) or not task["history"]
                or any(not isinstance(text, str) or not text for text in task["history"])):
            raise ValueError("Task stream requires neutral IDs and public question/history fields")
    root = Path(root)
    rows, cycles, heads = [], [], {}
    with locked(root):
        bind(root / "registration.json", dict(protocol=protocol, arms=ARMS, every=every,
             seeds=seeds, stream_ref=ref(tasks), total=len(tasks), context=context, configuration=registration,
             initial_state_ref=ref(initial_state)))
        for seed in seeds:
            heads[str(seed)] = {}
            for arm in ARMS:
                arm_root = root / f"seed-{seed}" / arm
                archive = MemoryArchive(arm_root / "versions", partitioned=True)
                history = MemoryVersion(initial_state, context)
                runtime, writer, controller = factory(arm, seed, arm_root, archive)
                for start in range(0, len(tasks), every):
                    number = start // every + 1
                    batch = tasks[start:start + every]
                    prefix = arm_root / "windows" / f"{number:04d}"
                    checkpoint = prefix / "checkpoint.json"
                    if checkpoint.exists():
                        cycle = read_json(checkpoint)
                        if cycle["before_ref"] != archive.save(history):
                            raise ValueError("Saved window does not descend from the current head")
                        rows.extend(cycle["rows"])
                        cycles.append(cycle)
                        history = archive.read(cycle["after_ref"])
                        revision = (cycle["maintenance"] or {}).get("prompt_evolution")
                        if revision:
                            controller.prompt_guidance = revision["guidance"]
                        continue
                    before_ref = archive.save(history)
                    rollback_path = prefix / "rollback.json"
                    rollback = read_json(rollback_path) if rollback_path.exists() else None
                    if rollback:
                        if rollback["before_ref"] != before_ref:
                            raise ValueError("Rollback belongs to a different live head")
                        history = archive.read(rollback["after_ref"])
                    completed, online = [], []
                    for i, task in enumerate(batch, start + 1):
                        path = arm_root / "stream" / task["id"]
                        public_input = root / "observed-inputs" / (task["id"] + ".json")
                        if not public_input.exists():
                            bind(public_input, task)
                        print(f"{arm} seed={seed} {i}/{len(tasks)}", flush=True)
                        history, row = online_step(path, runtime, writer, archive, history, task, seed)
                        trace = row["result"]["trace"]
                        if trace.get("delivery_verified"):
                            completed.append(row)
                        online.append(dict(task_id=task["id"], ordinal=i, arm=arm, seed=seed, window=number,
                                           answer=trace.get("answer") if trace.get("delivery_verified") else None,
                                           status=trace["status"], learning_status=row["learning_status"],
                                           before_ref=row["version_ref"], after_ref=row["after_ref"],
                                           observed_input=str(public_input.relative_to(root)),
                                           artifact=str((path / "run.json").relative_to(root))))
                    base = archive.save(history)
                    maintenance = None
                    if arm == "harness" and len(batch) == every:
                        history, maintenance = controller.maintain(completed, history, seed, prefix / "maintenance")
                    cycle = dict(arm=arm, seed=seed, window=number, before_ref=before_ref,
                                 pre_maintenance_ref=base, after_ref=archive.save(history),
                                 head=archive.refs(history), rows=online, maintenance=maintenance,
                                 rollback=rollback, completed_tasks=len(completed),
                                 affects_later_predictions=start + len(batch) < len(tasks))
                    if maintenance:
                        print(f"maintenance seed={seed} window={number} "
                              f"committed={maintenance['committed']}", flush=True)
                    bind(checkpoint, cycle)
                    rows.extend(online)
                    cycles.append(cycle)
                heads[str(seed)][arm] = dict(version_ref=archive.save(history), **archive.refs(history))
        faults = any(r["answer"] is None or r["learning_status"] != "learned" for r in rows)
        report = dict(protocol=protocol, status="completed_with_errors" if faults else "completed",
                      task_count=len(tasks),
                      rows=rows, cycles=[{k: v for k, v in c.items() if k not in {"rows", "maintenance"}}
                                       for c in cycles], final_heads=heads, maintenance=cycle_summary(cycles),
                      summary={arm: dict(predictions=sum(r["answer"] is not None for r in rows if r["arm"] == arm),
                                         learning=dict(Counter(r["learning_status"] for r in rows if r["arm"] == arm)))
                               for arm in ARMS})
        bind(root / "report.json", report)
    return report


def source_refs(*, expel=False):
    here = Path(__file__).parent
    files = sorted(file for file in here.glob("reasoningbank_*.py")
                   if file.name != "reasoningbank_benchmark.py") + [
        here / name for name in ("_http.py", "maintenance_memory.py", "model_output.py", "server_models.py", "qa_quality.py",
                                 "trajectory_quality.py", "trajectory_v3.py", "stage_replay.py",
                                 "stage_analysis.py", "stage_aggregation.py", "stages.py", "evidence.py",
                                 "benchmark_evidence.py", "benchmark_multi_passages.py", "benchmark_candidates.py",
                                 "context.py", "agents.py", "policies.py", "view.py", "records.py",
                                 "benchmark_data.py", "benchmark_transport.py", "memory_operation_agent_p1.md")]
    files += [here.parent / "memory_system" / name for name in ("prefix_passages.py", "reasoningbank/retrieval.py",
                                                                   "bounded_reasoningbank.py")]
    if expel:
        files.extend(here / name for name in ("expel.py", "expel_periodic.py", "expel_intervention.py",
                                              "longitudinal.py", "longmemeval_offline.py", "reasoningbank_benchmark.py"))
        files.extend(sorted((here.parent / "memory_system/expel").glob("*.py")))
    return {str(file.relative_to(here.parent)): ref(file.read_text()) for file in files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--memory-system", choices=("reasoningbank", "expel"), default="reasoningbank")
    parser.add_argument("--order-plan", type=Path, help="Optional previous 500-question study plan")
    parser.add_argument("--upstream", type=Path, help="Directory with the pinned LongMemEval answer rubric for ExpeL")
    parser.add_argument("--download-rubric", action="store_true")
    parser.add_argument("--maintenance-every", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43))
    parser.add_argument("--replay-seeds", type=int, nargs="+", help="Defaults to the original task seed")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--memory-attempts", type=int, default=3)
    parser.add_argument("--replay-gate", choices=REPLAY_GATES,
                        help="Acceptance rule (default: answer-net for trace-agent, strict for preset)")
    parser.add_argument("--prompt-evolution", action=argparse.BooleanOptionalAction, default=None,
                        help="Revise the operation prompts from replay feedback (default: on for trace-agent)")
    parser.add_argument("--system-operation", choices=("trace-agent", "preset"), default="trace-agent",
                        help="Propose from memory system traces, or run the original preset search")
    parser.add_argument("--system-stages", nargs="+", choices=SYSTEM_STAGES,
                        help="Enabled System Operation stages (default: all for trace-agent, delivery for preset)")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Probe all configured runtime roles before executing")
    parser.add_argument("--rollback", choices=("bank", "policy"))
    parser.add_argument("--rollback-seed", type=int)
    parser.add_argument("--rollback-window", type=int, help="Restore this completed Harness window component")
    args = parser.parse_args(argv)
    if args.rollback:
        if args.rollback_seed is None or args.rollback_window is None:
            parser.error("--rollback requires --rollback-seed and --rollback-window")
        print(schedule_rollback(args.out, args.rollback_seed, args.rollback, args.rollback_window))
        return
    if args.data is None:
        parser.error("--data is required to prepare or run the study")
    if args.maintenance_every < 1 or args.memory_attempts < 0:
        parser.error("Maintenance interval must be positive and memory attempts nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or (
        args.replay_seeds and len(set(args.replay_seeds)) != len(args.replay_seeds)
    ):
        parser.error("Task and replay seeds must each be unique")
    trace_agent = args.system_operation == "trace-agent"
    if args.replay_gate is None:
        args.replay_gate = "answer-net" if trace_agent else ("window-net" if args.memory_system == "expel" else "strict")
    if args.prompt_evolution is None:
        args.prompt_evolution = trace_agent
    if args.prompt_evolution and not trace_agent:
        parser.error("Prompt evolution requires --system-operation trace-agent")
    if args.system_stages is None:
        args.system_stages = SYSTEM_STAGES if trace_agent else ("delivery",)
    if len(set(args.system_stages)) != len(args.system_stages):
        parser.error("System stages must be unique")
    if not args.prepare_only and args.config is None:
        parser.error("--config is required when running models")
    repairable({}, args.threshold)
    config = read_json(args.config) if args.config else {}
    expel = args.memory_system == "expel"
    protocol = EXPEL_PROTOCOL if expel else PROTOCOL
    backend_settings = {}
    if expel:
        from .expel import configuration

        try:
            backend_settings = configuration(config.get("expel", {}))
        except ValueError as exc:
            parser.error(str(exc))
    trajectory_examples = backend_settings.get("demonstration_format") == "trajectory"
    stream = load_stream(args.data, args.order_plan, expel_trajectories=trajectory_examples,
                         include_references=expel and not args.prepare_only)
    # The mapping lives outside the maintenance state and is consumed only by evaluation.
    with locked(args.out):
        index = dict(protocol=protocol, dataset="LongMemEval-S cleaned", stream_ref=ref(stream.tasks),
                     tasks=dict(zip((t["id"] for t in stream.tasks), stream.benchmark_ids, strict=True)))
        if expel:
            index["expel_trajectories"] = trajectory_examples
        bind(args.out / "benchmark-index.json", index)
    if args.prepare_only:
        print(f"Prepared {len(stream.tasks)} LongMemEval tasks, maintenance every {args.maintenance_every}", flush=True)
        return
    baseline = config.get("baseline", {})
    context = ContextPolicy(baseline.get("context_strategy", "plain-fields-v1"),
                            baseline.get("memory_chars", 12000))
    if (context.version != "plain-fields-v1" or type(context.memory_chars) is not int or context.memory_chars < 1
            or baseline.get("top_n", 5) != 5):
        parser.error("This study uses native top-5 factual recall and plain-fields-v1 with a positive shared budget")
    try:
        tokenizer()
    except FileNotFoundError as exc:
        parser.error(f"Install the pinned BGE tokenizer with the existing offline assets installer: {exc}")
    roles = ("task", "trajectory_judge", "decision", "experience_writer")
    initial_state = MemoryState(())
    demo_retriever = online_judge = judge_config = None
    if expel:
        from memory_system.expel import TrajectoryPool, empty_state
        from .expel import ExpeLWriter
        from .expel_intervention import OperationPolicy
        from .expel_periodic import EXPEL_MEMORY_OPERATION_PROMPT, ExpeLWindowController, OnlineExpeL, StagedExpeL
        from .reasoningbank_benchmark import AnswerJudge, answer_judge_config, prepare_rubric

        initial_state = empty_state()
        upstream = args.upstream or args.data.parent.parent / "upstream"
        try:
            rubric = prepare_rubric(upstream, args.download_rubric)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        judge_config = answer_judge_config(config)
        online_judge = AnswerJudge(make_chat(judge_config, "answer_judge", 0), rubric, args.out / "online-answer-checks")
        if backend_settings["demonstration_retriever"] == "mpnet-faiss":
            from memory_system.expel.mpnet import MpnetFaiss

            demo_retriever = MpnetFaiss()
    preflight_roles = {role: config[role] for role in roles}
    preflight_roles["evidence_locator"] = config.get("evidence_locator", config["trajectory_judge"])
    system_config = config.get("system_operation", config["decision"])
    if expel:
        preflight_roles["answer_judge"] = judge_config
    if trace_agent:
        preflight_roles["system_operation"] = system_config
    if args.prompt_evolution:
        preflight_roles["prompt_evolution"] = config.get("prompt_evolution", config["decision"])

    def factory(arm, seed, path, archive):
        task = make_chat(config["task"], "task", seed)
        embedder = LengthBoundedBge(RetryingBge(make_embedder(config.get("memory_embedding"))))
        cache_path = path / "cache" / "embeddings.sqlite"
        writer_model = make_chat(config["experience_writer"], "experience_writer", seed)
        if expel:
            pool = TrajectoryPool(path / "expel-trajectories")
            runtime = StagedExpeL(embedder, task, cache_path, pool,
                demonstration_format=backend_settings["demonstration_format"], demonstration_retriever=demo_retriever,
                recall_search="recall" in args.system_stages)
            learner = ExpeLWriter(writer_model, pool, success_batch_size=backend_settings["success_batch_size"],
                                  demonstration_format=backend_settings["demonstration_format"])
            writer = OnlineExpeL(learner, runtime, online_judge, stream.references, backend_settings["native_retries"])
        else:
            runtime = StagedReasoningBank(embedder, task, cache_path, recall_search="recall" in args.system_stages)
            writer = ProceduralWriter(writer_model)
        controller = None
        if arm == "harness":
            judge = make_chat(config["trajectory_judge"], "trajectory_judge", seed)
            evidence = make_chat(config.get("evidence_locator", config["trajectory_judge"]), "evidence_locator", seed)
            decision = make_chat(config["decision"], "decision", seed)
            controller_type, operation = ((ExpeLWindowController, OperationPolicy(decision, instructions=EXPEL_MEMORY_OPERATION_PROMPT)) if expel
                                          else (WindowController, ProceduralPolicy(decision)))
            system_operation = (SystemOperationAgent(make_chat(system_config, "system_operation", seed))
                                if trace_agent else None)
            evolution = (PromptEvolution(make_chat(preflight_roles["prompt_evolution"], "prompt_evolution", seed))
                         if args.prompt_evolution else None)
            controller = controller_type(runtime, TrajectoryQualityScorer(judge, "trajectory-quality-v3"),
                EvidenceLocator(evidence), operation,
                archive, threshold=args.threshold, memory_attempts=args.memory_attempts, replay_seeds=args.replay_seeds,
                replay_gate=args.replay_gate, system_stages=args.system_stages, system_operation=system_operation,
                prompt_evolution=evolution)
        return runtime, writer, controller

    if args.preflight:
        seed = args.seeds[0]
        for role, section in preflight_roles.items():
            model = make_chat(section, role, seed)
            model.complete([dict(role="user", content="Reply with the single word READY.")])
            print(f"{role} is responding", flush=True)
        RetryingBge(make_embedder(config.get("memory_embedding"))).embed(["Health check"])
        print("memory_embedding is responding", flush=True)

    registration = dict(config={name: config[name] for name in roles},
                        memory_embedding=config.get("memory_embedding"),
                        evidence_locator=config.get("evidence_locator"),
                        threshold=args.threshold, memory_attempts=args.memory_attempts,
                        replay_seeds=args.replay_seeds, sources=source_refs(expel=expel),
                        replay_gate=args.replay_gate, system_stages=args.system_stages,
                        system_operation=args.system_operation,
                        system_operation_config=system_config if trace_agent else None,
                        prompt_evolution_config=preflight_roles.get("prompt_evolution"),
                        embedding_tokenizer=TOKENIZER_SHA, embedding_token_limit=TOKEN_LIMIT)
    if expel:
        registration.update(expel=backend_settings, answer_judge=judge_config, reference_ref=ref(stream.references),
                            expel_retrieval_profile=demo_retriever.profile if demo_retriever else None)
    report = run_periodic(stream.tasks, args.out, factory, every=args.maintenance_every, seeds=args.seeds,
                          context=context, registration=registration, protocol=protocol, initial_state=initial_state)
    print(plain(dict(arms=report["summary"], maintenance=report["maintenance"])), flush=True)


if __name__ == "__main__":
    try:
        main()
    except MaaSRateLimitExhausted as exc:
        raise SystemExit(str(exc)) from None
