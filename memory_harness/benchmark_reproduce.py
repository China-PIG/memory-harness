"""Prepare and run the published memory candidates in an independent evaluation directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from memory_system import bounded_reasoningbank
from . import benchmark_data, benchmark_formal_panel as panel, benchmark_scoring
from .benchmark_experiment import BASE, DEFAULT_CONFIG, add_candidate, register
from .benchmark_native import bind, locked, read_json
from .benchmark_prefix_validation import prepare_tokenizer
from .benchmark_results import formal_report
from .records import ref


ASSETS = BASE / "assets"


def prepare(root, mode, config_path, systems):
    catalog = read_json(ASSETS / "benchmark-candidates.json")
    cfg = read_json(config_path)
    if not set(systems).issubset(cfg["systems"]):
        raise ValueError("Selected system is absent from the experiment configuration")
    if cfg["seeds"] != [42, 43]:
        raise ValueError("The published comparison requires seeds 42 and 43")
    with locked(root):
        marker = root / "reproduction.json"
        if (root / "data").is_symlink() or (not marker.exists() and (root / "registration.json").exists()):
            raise ValueError("Use an independent reproduction directory with its own data folder")
        if mode == "full" and (root / "data" / panel.FILE).exists():
            raise ValueError("A full run requires a directory without the small-panel selection")
        bind(marker, dict(scope=mode, config=ref(cfg), candidates=ref(catalog)))
        benchmark_scoring.prepare(root / "upstream")
        manifest = benchmark_data.prepare(root / "data", download=True)
        plan = register(root, config_path)
        if mode == "small":
            scope = read_json(ASSETS / "benchmark-formal-panel-40-60.json")
            if (scope["members_ref"] != manifest["membership_sha256"]
                    or scope["ids"] != panel.draw(manifest, scope["excluded"])):
                raise ValueError("Downloaded data differ from the published question panel")
            bind(root / "data" / panel.FILE, dict(scope, parent_ref=ref(plan)))

        for system in systems:
            entry = catalog[system]
            settings = root / "candidate-inputs" / system / "settings.json"
            evidence = root / "predictions/dev/longmemeval" / system / "published-development.json"
            bind(settings, entry["settings"])
            bind(evidence, entry["development"])
            if system == "reasoningbank":
                prepare_tokenizer()
                baseline = cfg["baseline"]
                versions = {arm: bounded_reasoningbank.version_for(system, cfg, options)
                            for arm, options in (("A", baseline), ("B", baseline | entry["settings"]))}
                bind(root / "bounded-reasoningbank.json", dict(parent=ref(plan), versions=versions))
            if not (root / "validation" / system / "candidate-set.json").exists():
                add_candidate(root, system, settings, evidence, entry["basis"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("small", "full"))
    parser.add_argument("--root", type=Path, help="Independent output directory (also used for resume)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Model and experiment configuration")
    parser.add_argument("--system", choices=("reasoningbank", "memochat", "memagent"),
                        action="append", help="Limit participating systems (repeatable; default: all configured)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent predictions per system")
    parser.add_argument("--prepare-only", action="store_true", help="Register data and candidates without calling models")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    systems = list(dict.fromkeys(args.system or read_json(args.config)["systems"]))
    root = (args.root or BASE / "runs/local" / ("reproduce-" + args.scope)).resolve()
    prepare(root, args.scope, args.config, systems)
    print(f"Prepared {args.scope} evaluation in {root} for {', '.join(systems)}", flush=True)
    if args.prepare_only:
        return

    def run_system(system):
        subprocess.run([sys.executable, "-m", "memory_harness.benchmark_campaign",
                        "--root", str(root), "--system", system, "--workers", str(args.workers)], check=True)

    # Independent processes isolate the official scorers and let the existing
    # atomic selection admit the first qualifying small-panel system.
    with ThreadPoolExecutor(max_workers=len(systems) if args.scope == "small" else 1) as pool:
        list(pool.map(run_system, systems))
    for track in (read_json(args.config).get("validation_track", "qwen"), "official"):
        formal_report(root, track)
    print("Results:", panel.output_root(root, "test") / "reports", flush=True)
    if args.scope == "small" and panel.selection(root) is None:
        print("No candidate qualified. The 100 formal questions were not dispatched.")


if __name__ == "__main__":
    main()
