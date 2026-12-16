"""Run the three isolated ALFWorld systems and a shared no-memory dev control."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

from .alfworld_adapter import validate_manifest
from .audit import audit
from .cli import (
    load_config,
    lock,
    paired,
    phase_rows,
    receipt_matches,
    require,
    run_phase,
    summarize,
)
from .core import Artifacts, publish, read

SYSTEMS = ("traceevo", "reasoningbank", "expel")
PHASES = ("smoke", "learn", "dev")


def aligned_rows(root, phase):
    """Reject incomplete comparisons, disjoint cohorts and changed public initial states."""
    base = read(root / "traceevo" / "registration.json")
    manifest = Artifacts(root / "traceevo" / "artifacts").get(base["binding"]["manifest_ref"])
    validate_manifest(manifest)
    tasks = manifest["groups"][phase]
    arms = {}
    for system in SYSTEMS:
        folder = root / system
        reg = read(folder / "registration.json")
        binding = reg["binding"]
        for key in ("manifest_ref", "code_commit", "environment_ref"):
            require(binding[key] == base["binding"][key], "mismatched input: " + key)
        if system != SYSTEMS[0]:
            require(binding["paired_run_id"] == base["run_id"], "wrong reference run")
        summary = read(folder / phase / "summary.json")
        rows = phase_rows(folder, phase)
        require(
            summary["system"] == system and summary["phase_complete"] and summary["rows"] == rows,
            "incomplete or inconsistent results: " + system,
        )
        planned_arms = ("A", "B") if phase == "dev" and system == "traceevo" else ("B",)
        require(len(rows) == len(planned_arms) * len(tasks), "incorrect result count")
        if phase == "dev":
            frozen = read(folder / "learn" / "summary.json")["final_bank_ref"]
            require(frozen == summary["final_bank_ref"], "unexpected evaluation bank")
        for arm in planned_arms:
            name = "no_memory" if arm == "A" else system
            group = [r for r in rows if r["arm"] == arm]
            for row, task in zip(group, tasks, strict=True):
                require(
                    row["task_id"] == task["task_id"]
                    and row["task_type"] == task["task_type"]
                    and row["system"] == name
                    and receipt_matches(reg, phase, row)
                    and type(row["score"]) is int
                    and row["score"] in (0, 1),
                    "invalid task binding or score",
                )
                if phase == "dev":
                    require(
                        row["bank_after_ref"] == row["bank_snapshot_ref"]
                        and (row["bank_after_ref"] == frozen if arm == "B" else not row["B"]),
                        "evaluation changed bank or used wrong snapshot",
                    )
            if arms:
                require(
                    [x["initial_ref"] for x in group]
                    == [x["initial_ref"] for x in next(iter(arms.values()))],
                    "different public initial observations",
                )
            arms[name] = group
    return arms


def compare(root, phase):
    root = Path(root)
    arms = aligned_rows(root, phase)
    arms = {k: arms[k] for k in ("no_memory", "reasoningbank", "expel", "traceevo") if k in arms}
    metrics = {name: summarize(rows, len(rows)) for name, rows in arms.items()}
    pairs = {}
    if phase == "dev":
        for a, b in combinations(arms, 2):
            pairs[b + "-vs-" + a] = dict(A=a, B=b, **paired(list(zip(arms[a], arms[b], strict=True))))
    report = dict(
        phase=phase,
        aggregate=metrics,
        paired=pairs,
        manifest_ref=read(root / "traceevo" / "registration.json")["binding"]["manifest_ref"],
    )
    publish(root / phase / "comparison.json", report)
    with (root / phase / "by_type.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "task_type", "successes", "scored", "success_rate"])
        for name, metric in metrics.items():
            for category, values in metric["per_type"].items():
                w.writerow([name, category, values["successes"], values["scored"], values["success_rate"]])
    with (root / phase / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "system",
                "completed",
                "successes",
                "success_rate",
                "mean_steps",
                "delivered_tasks",
                "quarantined",
                "task_tokens",
                "memory_tokens",
                "delta_vs_no_memory",
            ]
        )
        for name, x in metrics.items():
            delta = pairs.get(name + "-vs-no_memory", {}).get("delta_success_rate")
            w.writerow(
                [
                    name,
                    x["finished"],
                    x["successes"],
                    x["success_rate_scored"],
                    x["mean_steps"],
                    x["delivered_tasks"],
                    x["learning_counts"].get("quarantined", 0),
                    x["agent_cost"]["total_tokens"],
                    x["system_cost"]["total_tokens"],
                    delta,
                ]
            )
            print(
                f"{phase} {name} {x['successes']}/{x['finished']} ({x['success_rate_scored']:.1%}), "
                f"steps={x['mean_steps']:.2f}, delivered={x['delivered_tasks']}"
            )
    with (root / phase / "paired_tasks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "task_type", "initial_ref", *arms])
        for group in zip(*arms.values(), strict=True):
            w.writerow(
                [
                    group[0]["task_id"],
                    group[0]["task_type"],
                    group[0]["initial_ref"],
                    *(r["score"] for r in group),
                ]
            )
    return report


def run_suite(args):
    require(args.allow_paid, "API execution requires --allow-paid")
    cfg, _ = load_config(args.config)
    require(cfg["feedback_to_extractor"], "ExpeL requires training feedback")
    root = Path(args.run_dir).resolve()
    with lock(root / ".suite.lock"):
        phases = PHASES if args.phase == "all" else [args.phase]
        for phase in phases:
            if phase != "smoke":
                previous = PHASES[PHASES.index(phase) - 1]
                require(
                    (root / previous / "comparison.json").exists(),
                    "missing completed comparison: " + previous,
                )
                if phase == "learn":
                    for name in SYSTEMS:
                        require(
                            read(root / name / "smoke" / "summary.json")["engineering_smoke_gate_passed"],
                            "smoke gate failed: " + name,
                        )
            for name in SYSTEMS:
                folder = root / name
                options = argparse.Namespace(**{**vars(args), "run_dir": folder, "phase": phase})
                print(f"Running {phase} / {name}", flush=True)
                run_phase(
                    options,
                    system=name,
                    reference=None if name == "traceevo" else root / "traceevo",
                    allow_paid=True,
                )
                result = audit(folder, phase)
                require(
                    not result["consistency_errors"]
                    and result["committed_receipts"] == len(phase_rows(folder, phase)),
                    "audit failed: " + name,
                )
                publish(folder / phase / "audit.json", result)
            compare(root, phase)
            if phase == "smoke":
                for name in SYSTEMS:
                    require(
                        read(root / name / phase / "summary.json")["engineering_smoke_gate_passed"],
                        "smoke gate failed: " + name + " (check writes and confirmed deliveries)",
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*PHASES, "all"))
    for key in ("data", "alfworld-source", "manifest", "run-dir"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--retry-interrupted", action="store_true")
    parser.add_argument(
        "--slow-maas", action="store_true", help="Use bounded long 429 backoff for a registered dev run"
    )
    parser.add_argument(
        "--quarantine-invalid",
        action="store_true",
        help="Keep the task score but reject malformed memory batches without a retry",
    )
    run_suite(parser.parse_args())


if __name__ == "__main__":
    main()
