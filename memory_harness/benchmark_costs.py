"""Account for physical attempts once, retaining known subtotals when billing is partial."""

from collections import Counter, defaultdict
import gzip
import json
from math import isfinite
from pathlib import Path
import re

from .benchmark_analysis import COST_METRICS
from .benchmark_judging import _journal, _usage, generation_sent


CALL_FIELDS = ("model_calls", "model_retries", "input_tokens", "output_tokens", "total_tokens", "cost_usd", "cost_cny")
NATIVE_TRACE = re.compile(r"(?:orphan-[a-f0-9]+-)?(memory|task)-(success|attempt)-(\d+)\.json\.gz")


class _Totals:
    def __init__(self):
        self.known = Counter({key: 0 for key in COST_METRICS})
        self.missing = Counter()

    def add(self, row, fields=COST_METRICS):
        for key in fields:
            value = row.get(key)
            if type(value) in (int, float) and value >= 0 and isfinite(value):
                self.known[key] += value
            else:
                self.missing[key] += 1

    def merge(self, other):
        self.known.update(other.known)
        self.missing.update(other.missing)

    def export(self):
        return dict(usage={key: None if self.missing[key] else self.known[key] for key in COST_METRICS},
                    known_subtotal=dict(self.known), missing=dict(self.missing))


def _native_attempt(record, stage, is_failure, issues, label, seen_calls):
    total = _Totals()
    metadata = record.get("process", {}) if stage == "memory" and not is_failure else record
    summary = metadata.get("usage") or {}
    calls = record.get("calls")
    if not isinstance(calls, list):
        issues.append(f"Missing raw call ledger in {label}")
        total.add({}, CALL_FIELDS)
    else:
        for event in calls:
            if not isinstance(event, dict):
                total.add({}, CALL_FIELDS)
                continue
            call_id = event.get("id")
            if call_id and call_id in seen_calls:
                continue
            if call_id:
                seen_calls.add(call_id)
            provider = event.get("usage")
            prices = {key: provider[key] for key in ("cost_usd", "cost_cny")
                      if isinstance(provider, dict) and key in provider}
            total.add({"model_calls": 1, **prices, **event}, CALL_FIELDS)
    # Use actual attempt elapsed time, including native work outside model calls.
    # Memory adapters have no tool gateway. Task traces record tool events.
    tools = summary.get("tool_calls")
    if stage == "memory":
        tools = 0
    elif tools is None and isinstance(record.get("events"), list):
        tools = sum(e.get("type") == "tool_call" for e in record["events"])
    total.add(dict(tool_calls=tools, wall_clock_ms=summary.get("wall_clock_ms", record.get("wall_clock_ms"))),
              ("tool_calls", "wall_clock_ms"))
    return total, metadata.get("history_cache")


def native_usage(directory, result=None):
    """Return cumulative native physical usage and stage totals, independent of replay.

    Stage totals include failed attempts and unlinked, archived successful work.
    The separate manifest for a shared history cache points to the initial build:
    its model calls already appear in the miss owner's memory attempt.
    """
    root = Path(directory)
    issues = []
    stages = {kind: _Totals() for kind in ("memory", "task")}
    numbers = defaultdict(set)
    traces = {"memory": [], "task": []}
    costs_of_failures = _Totals()
    seen_inodes = set()
    seen_calls = set()
    cache = dict(hits=0, misses=0, saved_model_calls=0)
    for path in sorted(root.glob("*.json.gz")):
        match = NATIVE_TRACE.fullmatch(path.name)
        if not match:
            continue
        stage, label, i = match.groups()
        numbers[stage].add(int(i))
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        if identity in seen_inodes:
            continue
        seen_inodes.add(identity)
        failure = stage == "memory" and label == "attempt"
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                record = json.load(handle)
            if stage == "task":
                failure = record.get("status") != "completed"
            one, event = _native_attempt(record, stage, failure, issues, path.name, seen_calls)
        except (ValueError, TypeError, KeyError, EOFError, OSError, AttributeError) as exc:
            issues.append(f"{path.name}: {type(exc).__name__}")
            one = _Totals()
            one.add({})
            event = None
        stages[stage].merge(one)
        if failure:
            costs_of_failures.merge(one)
        if event is not None:
            if event.get("hit") is True:
                cache["hits"] += 1
                if cache["saved_model_calls"] is not None:
                    count = event.get("saved_model_calls")
                    cache["saved_model_calls"] = cache["saved_model_calls"] + count if type(count) is int else None
            elif event.get("hit") is False:
                cache["misses"] += 1
        traces[stage].append(dict(file=path.name, number=int(i), failed=failure, **one.export()))
    for stage, total in stages.items():
        actual = numbers[stage]
        if not actual or actual != set(range(1, max(actual) + 1)):
            issues.append(f"Missing {stage} trace or attempt number")
            total.add({})
    # An answer claiming a missing success receipt must not turn an earlier
    # failed attempt into complete usage for the stage.
    if result is None and (root / "answer.json").is_file():
        try:
            result = json.loads((root / "answer.json").read_text())
            if not isinstance(result, dict):
                raise ValueError("Malformed persisted prediction")
        except (OSError, ValueError):
            issues.append("Invalid persisted prediction receipt")
            stages["task"].add({})
            result = None
    if result and result.get("task_trace") not in {t["file"] for t in traces["task"]}:
        issues.append("Missing task trace referenced by the prediction")
        stages["task"].add({})
    capture = root / "capture.json"
    if capture.is_file():
        try:
            name = json.loads(capture.read_text())["trace"]
            if name not in {t["file"] for t in traces["memory"]}:
                raise ValueError("missing")
        except (KeyError, TypeError, OSError, ValueError):
            issues.append("Missing or invalid memory receipt for the capture")
            stages["memory"].add({})
    elif result and not any(t["file"].startswith("memory-success-") for t in traces["memory"]):
        issues.append("Prediction lacks a successful memory trace")
        stages["memory"].add({})
    total = _Totals()
    for one in stages.values():
        total.merge(one)
    return dict(**total.export(), memory_usage=stages["memory"].export()["usage"],
                task_usage=stages["task"].export()["usage"], attempts=traces,
                history_cache=cache, failed_attempt_costs=costs_of_failures.export(),
                stage_replays={key: max(0, len(value) - 1) for key, value in traces.items()}, issues=issues)


def judge_costs(records):
    """Sum judge attempts once globally across systems, seeds and arms.

    Each directory lists every consumer. Shared charges remain unallocated by
    arm. A missing receipt or absent provider price remains unknown.
    """
    ownership = defaultdict(set)
    without = []
    issues = []
    fields = ("benchmark", "split", "system", "id", "seed", "arm", "track")
    for row in records:
        owner = tuple(row.get(k) for k in fields)
        path = row.get("judge_trace")
        if path:
            ownership[str(Path(path).resolve())].add(owner)
        elif ("judge_usage" in row or row.get("score") is not None
              or row.get("status") in {"scored", "completed"}):
            without.append(dict(zip(fields, owner)))
    grand = _Totals()
    entries = []
    for name, owners in sorted(ownership.items()):
        folder = Path(name) / "attempts"
        files = sorted(folder.glob("*.json"))
        branch = _Totals()
        preflight_failures = 0
        numbers = []
        receipts = []
        for file in files:
            try:
                numbers.append(int(file.stem))
                row = json.loads(file.read_text())
                if not isinstance(row.get("usage"), dict):
                    raise ValueError("Missing judge attempt usage")
                receipts.append(row["usage"])
            except (KeyError, OSError, ValueError, TypeError, AttributeError) as exc:
                issues.append(f"{file}: {type(exc).__name__}")
                branch.add({})
        try:
            journal = _journal(Path(name))
            preflight_failures = sum(not generation_sent(r) for r in journal)
            # Older receipts included failed model digest checks as generation calls.
            # Use exact sequential spans only when every journal entry is accounted for.
            if preflight_failures:
                lengths = [r["model_calls"] + r.get("preflight_failures", 0) for r in receipts]
                if sum(lengths) != len(journal):
                    raise ValueError("Qwen generation and preflight receipts do not cover the journal")
                offset = 0
                for i, length in enumerate(lengths):
                    subset = journal[offset:offset+length]
                    if any(not generation_sent(entry) for entry in subset):
                        receipts[i] = _usage(subset, receipts[i]["wall_clock_ms"] / 1000)
                    offset += length
        except (KeyError, OSError, ValueError, TypeError) as exc:
            issues.append(f"{name}: {exc}")
            branch.add({})
        for receipt in receipts:
            branch.add(receipt)
        if not numbers or set(numbers) != set(range(1, max(numbers) + 1)):
            issues.append(f"Missing judge attempt receipt in {name}")
            branch.add({})
        consumers = [dict(zip(fields, owner)) for owner in sorted(owners, key=repr)]
        entries.append(dict(trace=name, attempts=len(files), shared=len(owners) > 1,
                            preflight_failures=preflight_failures, consumers=consumers, **branch.export()))
        grand.merge(branch)
    if without:
        issues.append("Scored rows lack judge trace references")
        grand.add({})
    return dict(**grand.export(), entries=entries, unique_traces=len(entries),
                preflight_failures=sum(e["preflight_failures"] for e in entries),
                shared_traces=sum(e["shared"] for e in entries), without_trace=without, issues=issues)
