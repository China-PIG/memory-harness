"""Read-only consistency checks and all-attempt cost reporting, including partial attempts."""

import argparse
import json
from pathlib import Path

from .core import Artifacts, read
from .runner import usage_from


def audit(root, phase):
    if not __debug__:
        raise RuntimeError("Trace integrity checks require Python without -O")
    root = Path(root)
    a = Artifacts(root / "artifacts")
    committed = []
    attempt_stats = []
    errors = []
    receipts = sorted((root / phase / "receipts").glob("*.json"))
    for path in receipts:
        try:
            r = read(path)
            ar = a.get(r["agent_trace_ref"])
            sr = a.get(r["system_trace_ref"])
            raw = a.get(r["raw_ref"])
            memory = a.get(r["memory_trace_ref"])
            assert (
                memory["binding"] == ar["binding"]
                and sr["events"][-1]["memory_trace_ref"] == r["memory_trace_ref"]
            )
            ledger = memory["events"][0]
            assert a.get(raw["feedback_ref"])["score"] == r["score"] == ar["events"][-1]["score"]
            assert ledger["bank_after_ref"] == r["bank_after_ref"] and ledger["task_score"] == r["score"]
            assert {x["experience_id"] for x in ledger["items"] if x["confirmed_call_ids"]} == set(r["D"])
            for k in (
                "system",
                "task_id",
                "attempt_id",
                "trajectory_id",
                "bank_snapshot_ref",
                "policy_bundle_ref",
            ):
                assert r[k] == ar["binding"][k] == sr["binding"][k] == raw[k], k
            for obj in (ar, sr):
                assert [e["sequence"] for e in obj["events"]] == list(range(len(obj["events"])))
                for e in obj["events"]:
                    if e["event_type"] == "stage":
                        a.get(e["input_ref"])
                        a.get(e["output_ref"])
                        a.get(e["policy_ref"])
            assert set(r["D"]) <= set(r["R"]) <= set(r["C"]) <= set(r["B"])
            confirmed = []
            request_events = {e["call_id"]: e for e in ar["events"] if e["event_type"] == "model_request"}
            for e in sr["events"]:
                if e["event_type"] == "actual_delivery":
                    assert (
                        e["status"] == "verified"
                        and a.get(e["request_ref"]) == request_events[e["call_id"]]["request"]
                    )
                    if e["transport_status"] == "response_received":
                        confirmed.extend(e["D"])
            assert set(confirmed) == set(r["D"])
            deliveries = [
                e
                for e in sr["events"]
                if e["event_type"] == "actual_delivery" and e["transport_status"] == "response_received"
            ]
            for item in ledger["items"]:
                assert item["confirmed_call_ids"] == [
                    e["call_id"] for e in deliveries if item["experience_id"] in e["D"]
                ]
            bank = a.get(r["bank_snapshot_ref"])
            after = a.get(r["bank_after_ref"])
            if r["learning_status"] == "quarantined":
                assert phase in ("learn", "smoke") and r["score"] in (0, 1)
                assert r["bank_snapshot_ref"] == r["bank_after_ref"]
                assert not any(e.get("stage") == "write" for e in sr["events"])
                rejected = [e for e in sr["events"] if e["event_type"] == "memory_output_quarantined"]
                assert len(rejected) == 1 and rejected[0]["reason"] == r["learning_error"]
                assert any(
                    e["event_type"] == "model_response" and e["role"] == "extractor" for e in sr["events"]
                )
            policy = a.get(r["policy_bundle_ref"])
            assert [a.get(ref)["experience_id"] for ref in bank["experience_refs"]] == r["B"]
            for side, snapshot in [("before_ref", bank), ("after_ref", after)]:
                assert {x[side] for x in ledger["items"] if x[side]} == set(snapshot["experience_refs"])
            for ref in after["experience_refs"]:
                item = a.get(ref)
                if item.get("kind") == "rule":
                    for source in item["native"]["support_refs"]:
                        batch = a.get(source)["success_refs"]
                        for success in batch:
                            example = a.get(success)
                            assert example["scope_id"] == r["scope_id"]
                            assert example["task"]["split"] == "train"
                            assert a.get(example["feedback_ref"])["score"] == 1
                for src in item["source_refs"]:
                    t = a.get(src)
                    assert t["trajectory_id"] in item["source_trajectory_ids"]
                    assert t["task"]["split"] == "train"
                    assert set(item["source_event_sequences"]) <= {e["sequence"] for e in t["events"]}
            for k, v in policy.items():
                if k.endswith("_ref"):
                    a.get(v)
            if phase == "dev":
                assert r["bank_snapshot_ref"] == r["bank_after_ref"] and not any(
                    e.get("stage") in ("extract", "write") for e in sr["events"]
                )
            committed.append(r["attempt_id"])
        except Exception as exc:
            errors.append({"receipt": str(path), "error": type(exc).__name__ + ": " + str(exc)})
    for folder in sorted((root / phase / "attempts").glob("*/*")):
        info = {
            "path": str(folder),
            "sealed_result": (folder / "result.json").exists(),
            "trace_parse_errors": 0,
            "cost_by_role": {},
        }
        events = []
        for name in ("agent.jsonl", "system.jsonl"):
            if not (folder / name).exists():
                continue
            for line in (folder / name).read_text(encoding="utf-8").splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    info["trace_parse_errors"] += 1
        for role in ("task", "extractor", "embedding"):
            info["cost_by_role"][role] = usage_from([e for e in events if e.get("role") == role])
        info["committed"] = any(e.get("attempt_id") in committed for e in events)
        attempt_stats.append(info)
    result = {
        "phase": phase,
        "committed_receipts": len(committed),
        "consistency_errors": errors,
        "attempts": attempt_stats,
        "total_attempts_including_uncommitted": len(attempt_stats),
        "all_attempt_cost_by_role": {},
    }
    for role in ("task", "extractor", "embedding"):
        records = [r["cost_by_role"][role] for r in attempt_stats]
        out = {}
        for k in (
            "attempts",
            "logical_calls",
            "retry_attempts",
            "error_count",
            "unaccounted_attempts",
            "prompt_tokens_known_sum",
            "completion_tokens_known_sum",
            "total_tokens_known_sum",
        ):
            out[k] = sum(x[k] for x in records)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            out[k] = sum(x[k] for x in records) if all(x[k] is not None for x in records) else None
        result["all_attempt_cost_by_role"][role] = out
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--phase", required=True, choices=["smoke", "learn", "dev"])
    args = p.parse_args()
    result = audit(args.run_dir, args.phase)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(bool(result["consistency_errors"]))
