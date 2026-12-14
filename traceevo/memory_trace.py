"""A per-item view of the system trace. Observed delivery is not causal attribution."""

from pathlib import Path

from .core import TraceRecorder


def record_memory_trace(store, binding, attempt_dir, after, batch, ranked, prepared, events, score):
    trace = TraceRecorder(Path(attempt_dir) / "memory.jsonl", binding, "memory_trace", store.a)
    before = binding["bank_snapshot_ref"]

    def snapshot(ref):
        return {store.a.get(key)["experience_id"]: key for key in store.open(ref)["experience_refs"]}

    previous = snapshot(before)
    current = previous if after == before else snapshot(after)
    candidates = {r["experience_id"]: r for r in batch["C"]} if batch else {}
    ranks = {r["experience_id"]: i for i, r in enumerate(ranked["R"], 1)} if ranked else {}
    spans = {r["experience_id"]: r for r in prepared["spans"]} if prepared else {}
    confirmed = {}
    for e in events:
        if e["event_type"] == "actual_delivery" and e["transport_status"] == "response_received":
            for key in e["D"]:
                confirmed.setdefault(key, []).append(e["call_id"])
    # One append per attempt so fsync overhead does not grow with the bank size.
    entries = []
    for key in dict.fromkeys([*previous, *current]):
        old, new = previous.get(key), current.get(key)
        change = "kept" if old == new else "added" if not old else "removed" if not new else "updated"
        candidate = candidates.get(key, {})
        entries.append(
            dict(
                experience_id=key,
                before_ref=old,
                after_ref=new,
                change=change,
                eligible=(key in candidates) if old and batch else None,
                score=candidate.get("score"),
                score_type=candidate.get("score_type"),
                selected_rank=ranks.get(key),
                delivery_span=spans.get(key),
                confirmed_call_ids=confirmed.get(key, []),
            )
        )
    trace.emit("memory_lifecycle", items=entries, bank_after_ref=after, task_score=score)
    return trace.seal()
