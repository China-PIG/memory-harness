"""CLI: episodic ReasoningBank learning, offline maintenance, and future-task A/B."""

import argparse
import importlib
import json
from pathlib import Path

from .longitudinal import (ExperienceWriter, LongitudinalHarness, OfflineOperationPolicy,
                           ReasoningBankRuntime, qa_task)
from .maintenance_memory import from_bank
from .records import ContextPolicy
from .trajectory_quality import PROFILES, TrajectoryQualityScorer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run a deterministic offline tool fixture; no API calls")
    parser.add_argument("--study", type=Path, help="JSON with initial_bank and ordered episodes")
    parser.add_argument("--n", type=int, help="Number of initial episodes used for learning")
    parser.add_argument("--config", type=Path, help="JSON model configuration")
    parser.add_argument("--task-factory", help="Trusted Python module:callable; default is QA")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--replay-seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--threshold", type=float, default=0.75,
                        help="v3 candidate cutoff is inclusive: quality <= threshold (default: overall 1/2/3)")
    parser.add_argument("--objective-min", type=int, default=3)
    parser.add_argument("--max-repairs", type=int, default=10)
    parser.add_argument("--scorer-profile", choices=PROFILES, default="trajectory-quality-v3")
    args = parser.parse_args(argv)
    if args.demo:
        if args.study or args.config or args.task_factory or args.n is not None:
            parser.error("--demo cannot be combined with study/model options")
        from .maintenance_demo import DemoModel, DeliveryTask, demo_study
        initial, learning, future = demo_study()
        runtime = ReasoningBankRuntime(None, DemoModel(), DeliveryTask, recall="query-overlap-v1")
        if args.scorer_profile not in {"agent-v1", "trajectory-quality-v3"}:
            parser.error("--demo supports agent-v1 and trajectory-quality-v3 fixtures")
        scorer = TrajectoryQualityScorer(DemoModel("quality-v3" if args.scorer_profile == "trajectory-quality-v3" else "diagnosis"),
                                         profile=args.scorer_profile)
        policy, writer = OfflineOperationPolicy(DemoModel("decision")), ExperienceWriter(DemoModel("writer"))
        registration = dict(mode="deterministic fixture; not model-effectiveness evidence", version=1)
    else:
        if not args.study or not args.config or args.n is None or args.n < 1:
            parser.error("Provide --study, --config and positive --n, or use --demo")
        from .benchmark_native import read_json
        from .server_models import make_chat, make_embedder
        study, config = read_json(args.study), read_json(args.config)
        episodes = study["episodes"]
        if args.n >= len(episodes):
            parser.error("--n must leave at least one future episode")
        settings = config.get("baseline", {})
        initial = from_bank(study.get("initial_bank", []), ContextPolicy(
            settings.get("context_strategy", "plain-fields-v1"), settings.get("memory_chars", 12000)))
        learning, future = episodes[:args.n], episodes[args.n:]
        factory = qa_task
        if args.task_factory:
            module, name = args.task_factory.split(":", 1)
            factory = getattr(importlib.import_module(module), name)
        runtime = ReasoningBankRuntime(make_embedder(config.get("memory_embedding")),
            make_chat(config["task"], "task", 0), factory, top_n=settings.get("top_n", 5),
            max_calls=config.get("task_calls", 4), max_tools=config.get("max_tools"),
            wall_time_s=config.get("wall_time_s"))
        scorer = TrajectoryQualityScorer(make_chat(config["trajectory_judge"], "trajectory_judge", 0),
                                         profile=args.scorer_profile)
        policy = OfflineOperationPolicy(make_chat(config["decision"], "decision", 0))
        writer = ExperienceWriter(make_chat(config["experience_writer"], "experience_writer", 0))
        registration = dict(mode="live", models=config, task_factory=args.task_factory or "builtin:qa")
    harness = LongitudinalHarness(runtime, scorer, policy, writer, args.out,
        threshold=args.threshold, objective_min=args.objective_min, replay_seeds=args.replay_seeds,
        max_repairs=args.max_repairs)
    report = harness.run(learning, future, initial, seeds=args.seeds, registration=registration)
    print(json.dumps(dict(report=str(args.out / "report.json"), summary=report["summary"]), ensure_ascii=False, indent=2))
    if report["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
