"""Audit LongMemEval ReasoningBank development captures without making model calls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from memory_system.prefix_passages import VERSION as PREFIX, select_passages as select_prefix

from . import benchmark_multi_passages as multi
from .benchmark_candidates import TURN
from .benchmark_data import SOURCES, _longmem_history, iter_gold
from .benchmark_execution import _gzip_json
from .benchmark_experiment import registration, work_directory
from .benchmark_native import read_json
from .benchmark_results import atomic_json
from .context import ContextPipeline
from .core import Attribute, Unit
from .records import ref, restore_decision
from .stages import CandidateBatch, native_rank, retrieve_snapshot

SYSTEM = "reasoningbank"
BENCHMARK = "longmemeval"
CITATION = re.compile(r"\bsessions?\s+#?(\d+)\b", re.I)


def annotations(raw, history):
    """Resolve annotated turns to their offsets in the task's original history."""
    sessions = {}
    turns = {}
    for number, (key, dialog, text) in enumerate(
        zip(raw["haystack_session_ids"], raw["haystack_sessions"], history, strict=True), 1
    ):
        source = f"history-{number}"
        cursor = text.index("\n") + 1
        turns[source] = []
        for n, turn in enumerate(dialog, 1):
            start = cursor + len(turn["role"]) + 2
            end = start + len(turn["content"])
            if end > start:
                turns[source].append(dict(turn=n, start=start, end=end, supporting=bool(turn.get("has_answer"))))
            cursor = end + 1
        if key in raw["answer_session_ids"] or any(t["supporting"] for t in turns[source]):
            sessions[source] = [t for t in turns[source] if t["supporting"]]
    return sessions, turns


def _legacy_passage_spans(source, rendered, meta):
    """Align a legacy single excerpt without treating its ellipses or labels as evidence."""
    if source.startswith(rendered):
        return [(0, len(rendered))]
    lower, upper = meta["source_start"], meta["source_end"]
    markers = list(TURN.finditer(rendered))
    if not markers:
        start = source.find(rendered, lower, upper)
        return [(start, start + len(rendered))] if start >= 0 else []
    ranges = []
    for index, marker in enumerate(markers):
        stop = markers[index + 1].start() if index + 1 < len(markers) else len(rendered)
        piece = rendered[marker.end():stop].rstrip()
        body = piece.removeprefix("[…] ").removesuffix(" […]")
        for variant in dict.fromkeys((piece, body)):
            start = source.find(variant, lower, upper) if variant else -1
            if start >= 0:
                lower = start + len(variant)
                ranges.append((start, lower))
                break
    return ranges


def _visible_ranges(retrieval, prepared, originals):
    by_id = {unit.id: unit for unit in retrieval.view.U}
    ranges = defaultdict(list)
    delivered_chars = 0
    for span in prepared.spans:
        shown = prepared.payload["messages"][span["message_index"]]["content"][span["start"]:span["end"]]
        delivered_chars += len(shown)
        if span["field"] != Attribute.CONTENT:
            continue
        unit = by_id[span["subject"]]
        meta = unit.native
        source_id = meta.get("source_unit", unit.id)
        source = originals[source_id]
        if "source_spans" in meta:
            for region in meta["source_spans"]:
                end = min(region["end"], len(shown))
                if region["start"] >= end:
                    continue
                left = region["source_start"]
                right = left + end - region["start"]
                excerpt = shown[region["start"]:end]
                if source[left:right] != excerpt or right > region["source_end"]:
                    raise ValueError("Delivered passage disagrees with its recorded source offsets")
                ranges[source_id].append((left, right))
        elif "source_start" in meta:
            ranges[source_id].extend(_legacy_passage_spans(source, shown, meta))
        elif source.startswith(shown):
            ranges[source_id].append((0, len(shown)))
        else:
            raise ValueError("Saved native text disagrees with the registered history")
    # The ordinary context builder inserts one newline between visible fields.
    return ranges, delivered_chars + max(0, len(prepared.spans) - 1)


def _coverage(ranges, start, end):
    cursor = start
    partial = False
    for left, right in sorted(ranges):
        if left < end and right > start:
            partial = True
        if left <= cursor < right:
            cursor = right
        if cursor >= end:
            return "complete"
    return "partial" if partial else "absent"


def _audit(prepared, retrieval, ranks, originals, sessions, turns, abstention):
    ranges, chars = _visible_ranges(retrieval, prepared, originals)
    evidence = []
    if not abstention:
        for source, marked in sessions.items():
            spans = ranges[source]
            body_visible = any(_coverage(spans, t["start"], t["end"]) != "absent" for t in turns[source])
            rank = ranks.get(source)
            full_session = _coverage(spans, 0, len(originals[source])) == "complete"
            evidence.append(dict(
                source=source, rank=rank, visible=body_visible,
                stage="recall_miss" if rank is None else "complete" if full_session else
                "partial" if body_visible else "not_delivered",
                turns=[
                    dict(t, visibility=_coverage(spans, t["start"], t["end"]), supporting=True)
                    for t in marked
                ], source_ranges=spans,
            ))
    return dict(evidence=evidence, memory_chars=chars, payload_ref=ref(prepared.payload))


def _recorded_batch(snapshot, capture, directory, originals):
    retrieval = snapshot.retrieval
    units = {u.id: u for u in retrieval.view.U}
    ranked = [units[key] for hit in sorted(retrieval.hits, key=lambda hit: hit.rank) for key in hit.unit_ids]
    for unit in ranked:
        if unit.fields.get(Attribute.CONTENT) != originals.get(unit.id):
            raise ValueError("Native hit differs from its registered history")
    trace = _gzip_json(directory / capture["trace"])
    if trace["process"] != capture["process"]:
        raise ValueError("Native capture and memory trace disagree")
    saved = trace.get("native_candidates")
    if saved is not None:
        full = tuple(Unit(**unit) for unit in saved["units"])
        if (tuple(u.id for u in full[:len(ranked)]) != tuple(u.id for u in ranked)
                or ref(full[:len(ranked)]) != ref(tuple(ranked))
                or saved["store_ref"] != capture["process"]["store_ref"]
                or ref(saved) != retrieval.source_ref):
            raise ValueError("Saved candidates disagree with the native capture")
        return CandidateBatch(retrieval.query, full, saved["store_ref"]), True

    store = "".join(json.dumps(dict(task_id=key, query=source, memory_items=[source]), ensure_ascii=False) + "\n"
                    for key, source in originals.items())
    full_recall = (capture["process"]["candidate_count"] == len(originals)
                   and capture["process"]["store_ref"] == ref(store))
    remainder = [Unit(key, {Attribute.CONTENT: source}) for key, source in originals.items() if key not in units]
    full = (*ranked, *remainder) if full_recall else tuple(ranked)
    return CandidateBatch(retrieval.query, full, capture["process"]["store_ref"]), full_recall


def _saved_scores(root):
    records = defaultdict(list)
    for path in sorted(root.glob(f"scores/*/dev/{BENCHMARK}/{SYSTEM}/original.json")):
        for row in read_json(path):
            if (row["benchmark"], row["system"], row["split"], row["arm"], row["track"]) != (
                BENCHMARK, SYSTEM, "dev", "original", path.parents[3].name
            ):
                raise ValueError(f"Unexpected score row in {path}")
            records[row["id"], row["seed"]].append((path, row))
    return records


def _score(root, directory, payload, qid, rows):
    original = directory / "paired/original.json"
    if not original.is_file():
        return dict(score=None, score_reason="missing_prediction")
    task = read_json(original)
    if (task.get("status") != "completed" or task.get("task_id") != qid
            or task.get("arm") != "original" or task.get("expected_payload") != payload
            or not task["calls"] or task["calls"][0]["request"]["messages"] != payload["messages"]):
        return dict(score=None, score_reason="prediction_input_unverified", task_trace=str(original))
    answer = task["answer"]
    verified = []
    for path, row in rows:
        if (row.get("status") != "scored" or row.get("score") not in (0, 1)
                or row.get("prediction_ref") != ref(answer)):
            continue
        prediction_file = row.get("prediction_file")
        if not prediction_file or Path(prediction_file).name == prediction_file:
            continue
        prediction = (root / prediction_file).resolve()
        if not prediction.is_relative_to(root) or not prediction.is_file():
            continue
        p = read_json(prediction)
        if (p.get("id"), p.get("system"), p.get("seed"), p.get("answers", {}).get("original")) == (
            qid, SYSTEM, row["seed"], answer
        ):
            score_task = prediction.parent / "paired/original.json"
            if score_task.is_file() and ref(read_json(score_task)) == ref(task):
                verified.append((path, row))
    if len({(row["track"], row["score"]) for _, row in verified}) != 1:
        return dict(score=None, score_reason="conflicting_scores" if verified else "no_verified_score",
                    task_trace=str(original), citations=[int(n) for n in CITATION.findall(answer)])
    path, row = verified[0]
    return dict(score=row["score"], score_track=row["track"], score_file=str(path), task_trace=str(original),
                citations=[int(n) for n in CITATION.findall(answer)])


def _ids(evidence):
    return {(s["source"], t["turn"]) for s in evidence for t in s["turns"] if t["visibility"] == "complete"}


def compare(snapshot, batch, full_recall, originals, sessions, turns, abstention, compare_delivery):
    prepared = snapshot.original_observation.prepared
    top = snapshot.retrieval.top_n
    policy = prepared.policy
    context = ContextPipeline()
    ranks = {unit.id: rank for rank, unit in enumerate(batch.units[:top], 1)}
    baseline = _audit(prepared, snapshot.retrieval, ranks, originals, sessions, turns, abstention)
    yield dict(arm="original", status="captured", **baseline)
    if not compare_delivery:
        return
    replay = context.prepare_retrieval(snapshot.retrieval, snapshot.context_seed, policy)
    if replay.payload != prepared.payload:
        raise ValueError("Native replay differs from its captured payload")
    for version, select in ((PREFIX, select_prefix), (multi.VERSION, multi.select_passages)):
        if version == PREFIX and not full_recall:
            yield dict(arm=version, status="unavailable", score=None, reason="full_corpus_unverified")
            continue
        selected = select(batch, top, policy.memory_chars)
        hits = retrieve_snapshot(selected, native_rank(selected, top), top)
        delivery = context.prepare_retrieval(hits, snapshot.context_seed, policy)
        result = _audit(delivery, hits, ranks, originals, sessions, turns, abstention)
        if result["memory_chars"] > policy.memory_chars:
            raise ValueError("Replayed delivery exceeds its character budget")
        before, after = _ids(baseline["evidence"]), _ids(result["evidence"])
        yield dict(arm=version, status="replay", score=None, **result,
                   gained_turns=sorted(after - before), lost_turns=sorted(before - after))


def audit(root, scores_root, compare_delivery):
    plan, manifest = registration(root)
    data = root / "data"
    source = data / SOURCES[BENCHMARK]["filename"]
    missing = [] if source.is_file() else [str(source)]
    gold = {} if missing else {g["id"]: g["raw"] for g in iter_gold(data, BENCHMARK, split="dev")}
    scores = _saved_scores(scores_root)
    arms = ["original", PREFIX, multi.VERSION] if compare_delivery else ["original"]
    rows = []
    for qid in plan["development_ids"]:
        raw = gold.get(qid)
        abstention = qid.endswith("_abs")
        history = _longmem_history(raw) if raw is not None else []
        originals = {f"history-{i}": text for i, text in enumerate(history, 1)}
        sessions, turns = annotations(raw, history) if raw is not None else ({}, {})
        for seed in plan["config"]["seeds"]:
            directory = work_directory(root, "dev", BENCHMARK, SYSTEM, qid, seed, "discovery")
            base = dict(id=qid, seed=seed, abstention=abstention, category=manifest["members"][BENCHMARK][qid]["category"])
            path = directory / "capture.json"
            if raw is None or not path.is_file() or not (directory / "capture-input.json").is_file():
                reason = "missing_gold" if raw is None else "missing_capture_or_binding"
                rows.extend(dict(base, arm=arm, status="unknown", reason=reason, score=None) for arm in arms)
                continue
            binding = read_json(directory / "capture-input.json")
            saved = read_json(path)
            trace = saved["trace"]
            if Path(trace).name != trace or not trace.startswith("memory-success-") or not trace.endswith(".json.gz"):
                raise ValueError(f"Capture trace reference is invalid: {path}")
            if not (directory / trace).is_file():
                rows.extend(dict(base, arm=arm, status="unknown", reason="missing_memory_trace", score=None)
                            for arm in arms)
                continue
            snapshot = restore_decision(saved["snapshot"])
            question = f'Question date: {raw["question_date"]}\n{raw["question"]}'
            if (binding["id"], binding["seed"], binding["question"], binding["history_ref"]) != (
                qid, seed, question, ref(history)
            ) or (snapshot.retrieval.query.id, snapshot.retrieval.query.text) != (qid, question):
                raise ValueError(f"Capture does not match registered history and question: {path}")
            batch, full = _recorded_batch(snapshot, saved, directory, originals)
            base.update(capture=str(path), version_ref=binding["version_ref"], budget=snapshot.original_observation.prepared.policy.memory_chars,
                        original_top=[u.id for u in batch.units[:snapshot.retrieval.top_n]])
            for result in compare(snapshot, batch, full, originals, sessions, turns, abstention, compare_delivery):
                if result["arm"] == "original":
                    task = _score(scores_root, directory, snapshot.original_observation.prepared.payload,
                                  qid, scores[qid, seed])
                    citations = task.pop("citations", [])
                    visible = {s["source"] for s in result["evidence"] if s["visible"]}
                    result.update(task, cited_sessions=[
                        dict(session=n, status="supported_and_visible" if f"history-{n}" in visible else
                             "not_in_visible_annotated_sources" if sessions and not abstention else "unknown")
                        for n in dict.fromkeys(citations)
                    ])
                rows.append(dict(base, **result))
    return dict(benchmark=BENCHMARK, system=SYSTEM, split="dev", registration_ref=ref(plan),
                root=str(root), scores_root=str(scores_root), missing=missing, rows=rows)


def markdown(report):
    rows = report["rows"]
    lines = ["# ReasoningBank 开发集证据审计", "",
             "按题目 × 种子统计。证据来自数据集标注和最终模型输入。重放没有对应的任务得分。", "",
             "| 种子 | 交付 | 快照 / 计划 | 支持会话命中 | 支持会话可见 | 全部支持会话命中 / 可见（题） | 标注轮次完整 | 全部标注轮次齐全但答错 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (seed, arm) in dict.fromkeys((row["seed"], row["arm"]) for row in rows):
        selected = [r for r in rows if (r["seed"], r["arm"]) == (seed, arm)]
        observed = [r for r in selected if "evidence" in r]
        answerable = [r for r in observed if r["evidence"]]
        sources = [s for r in answerable for s in r["evidence"]]
        turns = [t for s in sources for t in s["turns"]]
        hit = sum(all(s["rank"] is not None for s in r["evidence"]) for r in answerable)
        visible = sum(all(s["visible"] for s in r["evidence"]) for r in answerable)
        full = [r for r in answerable if (marked := [t for s in r["evidence"] for t in s["turns"]])
                and all(t["visibility"] == "complete" for t in marked)]
        lines.append(
            f"| {seed} | {arm} | {len(observed)}/{len(selected)} | "
            f"{sum(s['rank'] is not None for s in sources)}/{len(sources)} | "
            f"{sum(s['visible'] for s in sources)}/{len(sources)} | "
            f"{hit}/{len(answerable)} · {visible}/{len(answerable)} | "
            f"{sum(t['visibility'] == 'complete' for t in turns)}/{len(turns)} | "
            f"{sum(r.get('score') == 0 for r in full)}/{sum(r.get('score') is not None for r in full)} |"
        )
    refusal = Counter(r.get("score") for r in rows if r["abstention"] and r["arm"] == "original")
    lines.extend(["", f"原生拒答题正确 {refusal[1]}，错误 {refusal[0]}，未知 {refusal[None]}。", "",
                  "| 题号 | 种子 | 交付 | 记忆字符 | 标注证据缺失 | 新增 / 丢失轮次 | QA |",
                  "| --- | --- | --- | ---: | --- | --- | --- |"])
    for row in rows:
        missing = []
        for s in row.get("evidence", []):
            if s["stage"] in {"recall_miss", "not_delivered"}:
                missing.append(f"{s['source']} {s['stage']}")
            if s["visible"]:
                missing.extend(f"{s['source']}/{t['turn']} {t['visibility']}" for t in s["turns"]
                               if t["visibility"] != "complete")
        change = f"{len(row.get('gained_turns', []))} / {len(row.get('lost_turns', []))}" if row["status"] == "replay" else "—"
        score = row.get("score")
        lines.append(f"| {row['id']} | {row['seed']} | {row['arm']} | "
                     f"{row.get('memory_chars', '—')} | "
                     f"{', '.join(missing) or row.get('reason', '—')} | {change} | "
                     f"{score if score is not None else '—'} |")
    return "\n".join([*lines, "", "逐条证据与轨迹见 [evidence.json](evidence.json)。", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores-root", type=Path)
    parser.add_argument("--compare-delivery", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        report = audit(root, (args.scores_root or root).resolve(), args.compare_delivery)
    except FileNotFoundError as error:
        parser.exit(2, f"Missing local artifact: {error.filename}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / "evidence.json", report)
    (args.out / "report.md").write_text(markdown(report), encoding="utf-8")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
