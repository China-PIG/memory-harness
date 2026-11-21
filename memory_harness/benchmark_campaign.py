"""Run a registered candidate set through validation, freezing, and both held-out tests."""

import argparse
import json
from pathlib import Path
import subprocess
from time import sleep
from types import SimpleNamespace

from . import benchmark_formal_panel as panel
from .benchmark_experiment import DEFAULT_ROOT, freeze_system, registration, run
from .benchmark_judging import _journal
from .benchmark_native import locked, read_json
from .benchmark_results import atomic_json, formal_report, score_phase
from .benchmark_transport import bge_pacing, verify_ollama_model


def pending_qwen_requests(root, split, system):
    directory = panel.output_root(root, split) / "scores/qwen_ollama" / split / "longmemeval" / system
    paths = set()
    for score_file in directory.glob("*.json"):
        for row in read_json(score_file):
            if row["status"] != "pending_score":
                continue
            trace = row.get("judge_trace")
            if not row.get("prediction_ref") or not trace:
                raise ValueError("Unscored prediction requires its blind judge receipt")
            paths.add(Path(trace))
    for path in paths:
        entries = _journal(path)
        if (not entries or entries[-1]["status"] != "error" or
                entries[-1].get("error_type") not in {"CalledProcessError", "RuntimeError", "TimeoutExpired", "ConnectionError"}):
            # A concurrent reader may have completed exactly the same input.
            if not (path / "complete.json").is_file() and not (path / "exhausted.json").is_file():
                raise ValueError(f"Pending judge result requires investigation: {path}")
    return len(paths)


def finish_qwen_scoring(root, split, system, cfg):
    while count := pending_qwen_requests(root, split, system):
        print(system, split, "waiting to resolve", count, "blind judgments", flush=True)
        judge = cfg["development_judge"]
        while True:
            try:
                verify_ollama_model(judge["endpoint"], judge["model"], cfg["qwen_digest"], judge["timeout"])
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                sleep(45)
        score_phase(root, split, [system], "qwen")


def campaign(root, system, workers):
    plan, manifest = registration(root)
    if system not in plan["config"]["systems"] or workers < 1:
        raise ValueError("Unknown system or invalid worker count")
    logs = root / "campaign" / system
    with locked(logs), bge_pacing(root):

        def phase(split, track):
            print(system, "predicting", split, flush=True)
            atomic_json(
                logs / "state.json",
                {"system": system, "split": split, "stage": "predictions"},
            )
            status = run(
                root,
                SimpleNamespace(
                    split=split, system=[system], seed=None, limit=None, workers=workers
                ),
            )
            # A failed slot remains a result. Freeze distinguishes exhausted trials from pending work.
            print(
                system,
                split,
                "some failed predictions" if status else "predictions complete",
                flush=True,
            )
            atomic_json(
                logs / "state.json",
                {"system": system, "split": split, "stage": "scoring"},
            )
            score_phase(root, split, [system], track)

        if not (root / "frozen" / (system + ".json")).exists():
            statefile = logs / "state.json"
            prior = read_json(statefile) if statefile.exists() else {}
            if (prior.get("split"), prior.get("stage")) == ("validation", "scoring"):
                score_phase(root, "validation", [system], "qwen")
            else:
                phase("validation", "qwen")
            finish_qwen_scoring(root, "validation", system, plan["config"])
            frozen = freeze_system(root, system)
            print(system, "frozen", frozen["selected"], flush=True)
        scope = panel.read_scope(root, manifest)
        if scope:
            from .benchmark_experiment import arms_for
            arms_for(root, plan, "test", system)
            frozen = read_json(root / "frozen" / (system + ".json"))
            if not panel.admit(root, plan, system, frozen, scope):
                atomic_json(logs / "state.json", dict(system=system, stage="validation complete; outside small formal panel"))
                return []
        phase("test", "qwen")
        finish_qwen_scoring(root, "test", system, plan["config"])
        score_phase(root, "test", [system], "official")
        phase("external", "official")
        from .benchmark_locomo_replay import verify

        scores = panel.output_root(root, "external") / "scores/official_locomo/external/locomo" / system
        if any(row["status"] == "scored" for arm in ("A", "B") for row in read_json(scores / (arm + ".json"))):
            verify(root, system)
        with locked(root / "reports"):
            for track in ("qwen", "official"):
                formal_report(root, track)
        # A pending GPT score or missing execution is still visible in the report.
        atomic_json(
            logs / "state.json",
            {"system": system, "stage": "registered stages processed"},
        )
        return read_summary(root, system)


def read_summary(root, system):
    destination = panel.output_root(root, "test") / "reports/qwen/paired.json"
    report = json.loads(destination.read_text(encoding="utf-8"))
    return [
        (s["benchmark"], s["coverage"])
        for s in report["systems"]
        if s["system"] == system
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--system", required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(campaign(args.root.resolve(), args.system, args.workers))
