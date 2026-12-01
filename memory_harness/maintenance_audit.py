"""Read-only maintenance funnel audit, including receipts from older code versions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .trajectory_quality import skip_reason


def maintenance_counts(repairs, threshold=0.75, objective_min=3):
    outcomes, diagnoses, skipped, failures = (Counter() for _ in range(4))
    candidates = replayed = replay_pairs = missing_pairs = 0
    for repair in repairs:
        status = repair["status"]
        diagnosis = repair.get("diagnosis", {})
        outcomes[status] += 1
        diagnoses[diagnosis.get("status", "unknown")] += 1
        if status == "skipped":
            reason = repair.get("skip_reason") or skip_reason(diagnosis, threshold, objective_min) or "attempt_limit"
            skipped[reason] += 1
        else:
            candidates += 1
        if diagnosis.get("status") in {"judge_error", "unscored", "request_error"}:
            calls = diagnosis.get("calls", [])
            last = calls[-1] if calls else {}
            kind = diagnosis.get("failure_type")
            if not kind:
                kind = ("output_truncated" if last.get("finish_reason") == "length" else
                        "empty_content" if "empty content" in diagnosis.get("error", "") else "invalid_or_failed_output")
            failures[kind] += 1
        pairs = repair.get("pairs", [])
        replayed += bool(pairs)
        replay_pairs += len(pairs)
        missing_pairs += sum(p.get("original") is None or p.get("modified") is None for p in pairs)
    return dict(episodes=len(repairs), outcomes=dict(outcomes), diagnoses=dict(diagnoses),
                skip_reasons=dict(skipped), output_failures=dict(failures),
                candidate_attempts=candidates, replayed_candidates=replayed, replay_pairs=replay_pairs,
                missing_score_pairs=missing_pairs, accepted=outcomes["accepted"])


def audit(root):
    root = Path(root)
    registration = root / "registration.json"
    config = json.loads(registration.read_text()) if registration.exists() else {}
    threshold, objective_min = config.get("threshold", 0.75), config.get("objective_min", 3)
    all_repairs, batches = [], []
    for path in sorted(root.glob("seed-*/batches/*/checkpoint.json")):
        cycle = json.loads(path.read_text())
        if not cycle.get("maintenance"):
            continue
        repairs = cycle.get("repairs", [])
        all_repairs.extend(repairs)
        batches.append(dict(seed=cycle["seed"], batch=cycle["batch"],
                            **maintenance_counts(repairs, threshold, objective_min)))
    return dict(root=str(root), completed_maintenance_batches=len(batches),
                threshold=threshold, objective_min=objective_min,
                summary=maintenance_counts(all_repairs, threshold, objective_min), batches=batches)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
