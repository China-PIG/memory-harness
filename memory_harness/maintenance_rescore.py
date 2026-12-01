"""Re-diagnose saved maintenance trajectories into a separate audit directory.

Calls only the trajectory judge; never executes task models, grades answers,
changes memory, rewrites old receipts, or treats this audit as a new experiment.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from .benchmark_native import bind, locked
from .records import plain, publish_json, ref
from .server_models import make_chat
from .trajectory_quality import PROFILES, TrajectoryQualityScorer, repairable, score_result, skip_reason
from .maintenance_audit import maintenance_counts


def saved_episodes(root, limit, episode_id=None):
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    records = []
    for path in sorted(Path(root).glob("seed-*/batches/*/checkpoint.json")):
        cycle = json.loads(path.read_text())
        if not cycle.get("maintenance"):
            continue
        for repair in cycle["repairs"]:
            if episode_id is not None and repair["episode_id"] != episode_id:
                continue
            ordinal = cycle["start"] + cycle["ids"].index(repair["episode_id"])
            arm = "common" if cycle["batch"] == 1 else "harness"
            run_path = Path(root) / f"seed-{cycle['seed']}/stream/{ordinal:04d}/{arm}/run.json"
            run = json.loads(run_path.read_text())
            records.append(dict(seed=cycle["seed"], ordinal=ordinal, episode_id=repair["episode_id"],
                question=run["snapshot"]["retrieval"]["query"]["text"], trace=run["trace"], snapshot=run["snapshot"],
                original_diagnosis=repair["diagnosis"], source=str(run_path)))
            if len(records) == limit:
                return records
    return records


def rescore(root, out, config, limit=12, *, model=None, profile="agent-v1", stop_on_error=False, episode_id=None):
    root, out = Path(root).resolve(), Path(out).resolve()
    if root == out or root in out.parents or out in root.parents:
        raise ValueError("Rescore audit requires an output directory separate from the original run")
    records = saved_episodes(root, limit, episode_id)
    if not records:
        raise ValueError("No completed maintenance episodes found")
    model = model or make_chat(config["trajectory_judge"], "trajectory_judge", 0)
    scorer = TrajectoryQualityScorer(model, profile=profile)
    v3 = profile == "trajectory-quality-v3"
    if v3 and stop_on_error:
        print("trajectory-quality-v3 continues after scoring failures; --stop-on-error applies only to legacy profiles.", flush=True)
    with locked(out):
        bind(out / "registration.json", dict(protocol="maintenance-rescore-audit-v1", root=str(root), limit=limit,
            episode_id=episode_id,
            inputs_ref=ref(records), model=plain(model.config), options=model.request_options,
            output_retry=getattr(model, "output_retry", None), rubric=scorer.version, scorer_profile=profile,
            source_ref=ref(Path(__file__).read_text()),
            helper_ref=ref(Path(__file__).with_name("model_output.py").read_text())))
        rows = []
        for record in records:
            key = ref([record["seed"], record["ordinal"], record["episode_id"]])
            path = out / "diagnoses" / (key + ".json")
            if path.exists():
                diagnosis = json.loads(path.read_text())
            else:
                diagnosis = score_result(scorer, record["question"], record)
                publish_json(path, diagnosis)
            rows.append(dict(episode_id=record["episode_id"], seed=record["seed"], ordinal=record["ordinal"],
                before=record["original_diagnosis"], after=diagnosis, artifact=str(path)))
            if v3:
                print(f"{record['episode_id']}: {record['original_diagnosis'].get('status')} -> "
                      f"{diagnosis['status']}; overall={diagnosis.get('overall_score')}/4; "
                      f"quality={diagnosis.get('quality')}; issue={diagnosis.get('observed_issue', '')}", flush=True)
            else:
                print(f"{record['episode_id']}: {record['original_diagnosis'].get('status')} -> "
                      f"{diagnosis['status']}; quality={diagnosis.get('quality')}; "
                      f"critical={diagnosis.get('critical_quality')}; "
                      f"cause={diagnosis.get('attribution', {}).get('cause')}; "
                      f"memory_related={diagnosis.get('memory_related')}", flush=True)
            if diagnosis["status"] in {"judge_error", "unscored", "request_error"}:
                print(f"  {diagnosis.get('failure_type', 'unknown')}: {diagnosis.get('error', 'No error details')}", flush=True)
                if stop_on_error and not v3:
                    # A subsequent normal resume may continue remaining records.
                    # Keep this incomplete summary separate from final summary.json.
                    summary = dict(status="stopped_on_error", episodes=len(rows), episode_id=record["episode_id"],
                        artifact=str(path), error=diagnosis.get("error"),
                        warning="No memory edits or replay; failed diagnosis preserved. Use a new directory after changing code/config.")
                    bind(out / f"stopped-{key}.json", summary)
                    return summary
        registration = root / "registration.json"
        settings = json.loads(registration.read_text()) if registration.exists() else {}
        threshold, objective_min = settings.get("threshold", 0.75), settings.get("objective_min", 3)
        def describe(side):
            counts = maintenance_counts([dict(status="skipped", diagnosis=r[side]) for r in rows], threshold, objective_min)
            result = dict(diagnoses=counts["diagnoses"], output_failures=counts["output_failures"],
                        skip_reasons=counts["skip_reasons"],
                        eligible=sum(repairable(r[side], threshold, objective_min) for r in rows))
            if v3 and side == "after":
                result["overall_scores"] = dict(Counter(str(r[side].get("overall_score")) for r in rows))
                # This command only scores: an eligible row has not hit an
                # operation-attempt limit or entered replay.
                result["skip_reasons"] = dict(Counter(reason for r in rows
                    if (reason := skip_reason(r[side], threshold, objective_min)) is not None))
            else:
                result["causes"] = dict(Counter(r[side].get("attribution", {}).get("cause", "legacy_or_unknown") for r in rows))
            return result
        summary = dict(protocol="maintenance-rescore-audit-v1", scorer_profile=profile, episodes=len(rows),
            before=describe("before"), after=describe("after"),
            status="completed_with_errors" if any(r["after"]["status"] != "scored" for r in rows) else "completed",
            warning="Saved-trajectory diagnostic audit only; no memory edits, replay or task accuracy experiment.")
        bind(out / "summary.json", summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--episode-id", help="Select a recorded question without scoring the preceding episodes again")
    parser.add_argument("--scorer-profile", choices=PROFILES, default="trajectory-quality-v3")
    parser.add_argument("--stop-on-error", action="store_true", help="Legacy profiles only: stop after the first failed diagnosis")
    args = parser.parse_args(argv)
    summary = rescore(args.root, args.out, json.loads(args.config.read_text()), args.limit,
                      profile=args.scorer_profile, stop_on_error=args.stop_on_error, episode_id=args.episode_id)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
