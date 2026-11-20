"""Literal evidence at observable memory stages and at the delivered span boundary."""

from dataclasses import replace

from .context import field_text
from .core import MemoryState, Unit
from .records import RetrievalSnapshot, canonical, ref
from .stages import CandidateBatch, IndexedStore, STAGES, UpdateInput

VERSION = 2
TEXT_CHECKS = {
    "evidence_present",
    "evidence_absent",
    "field_visible",
    "relation_visible",
}


def in_scope(item, spec):
    if spec["kind"] == "relation_visible" and item.get("field") != "Relation":
        return False
    return all(item.get(key) == value for key, value in spec.get("where", {}).items())


def verify(prepared, expectations, baseline=None, *, legacy=False):
    messages = prepared.payload["messages"]
    results = []
    for spec in expectations:
        kind = spec["kind"]
        applicable = spec.get("applicable", True)
        spans = [
            (i, span) for i, span in enumerate(prepared.spans) if in_scope(span, spec)
        ]
        texts = [
            messages[s["message_index"]]["content"][s["start"] : s["end"]]
            for _, s in spans
        ]
        observed = None
        hits, positions = [], []
        if applicable is True:
            if kind in TEXT_CHECKS:
                hits = [i for (i, _), text in zip(spans, texts) if spec["text"] in text]
                if hits or spec.get("match", "literal") == "literal":
                    observed = bool(hits) != (kind == "evidence_absent")
            elif kind == "relative_order":
                joined = "\n".join(texts)
                offset = 0
                for target in spec["texts"]:
                    pos = joined.find(target, offset)
                    if pos < 0:
                        break
                    positions.append(pos)
                    offset = pos + len(target)
                observed = len(positions) == len(spec["texts"])
            elif kind == "budget_respected":
                observed = len(canonical(prepared.payload)) <= spec["max_payload_chars"]
            elif kind == "baseline_preserved" and baseline is not None:
                observed = prepared.payload == baseline.payload
        status = (
            "not_applicable"
            if applicable is False
            else "unknown"
            if observed is None
            else "pass"
            if observed
            else "fail"
        )
        row = dict(expectation=spec, status=status, required=spec.get("required", True))
        if legacy:
            row["observed_refs"] = [
                s["subject"]
                for s in prepared.spans
                if all(s.get(k) == v for k, v in spec.get("where", {}).items())
            ]
        else:
            row.update(
                evidence_version=VERSION,
                checked_refs=list(dict.fromkeys(s["subject"] for _, s in spans))
                if kind in TEXT_CHECKS or kind == "relative_order"
                else [],
                observed_refs=list(
                    dict.fromkeys(prepared.spans[i]["subject"] for i in hits)
                ),
                span_indices=hits,
                match_count=len(hits)
                if kind in TEXT_CHECKS and applicable is True
                else None,
            )
            if kind == "relative_order":
                row.update(
                    positions=positions,
                    coordinates="newline-joined checked spans, zero-based characters",
                )
        results.append(row)
    return results


def stage_fields(output):
    """Yield (subject, field, serialized value, candidate position or native hit rank)."""
    view = None
    if isinstance(output, RetrievalSnapshot):
        view = output.view
        by_id = {u.id: u for u in view.U}
        ordered = (
            (h.rank, by_id[key])
            for h in sorted(output.hits, key=lambda h: h.rank)
            for key in h.unit_ids
        )
    elif isinstance(output, MemoryState):
        view = output
        ordered = ((None, u) for u in view.U)
    elif isinstance(output, CandidateBatch):
        ordered = enumerate(output.units, 1)
    elif isinstance(output, UpdateInput) and all(
        isinstance(u, Unit) for u in output.writes
    ):
        ordered = ((None, u) for u in output.writes)
    else:
        return
    for rank, unit in ordered:
        for field, value in unit.fields.items():
            yield dict(
                subject=unit.id, field=field, text=field_text(field, value), rank=rank
            )
    if view is not None:
        for edge in view.R:
            yield dict(
                subject=edge.source,
                field="Relation",
                text=canonical(replace(edge, native={})),
                rank=None,
            )
        for group in view.P:
            yield dict(
                subject=group.id,
                field="Structure",
                text=canonical(replace(group, native={})),
                rank=None,
            )


def stage_hop(stage, record, spec):
    output = record.get("output")
    if isinstance(output, IndexedStore):
        output = output.index
    hop = dict(stage=stage, observed=None, source_ref=record.get("output_ref"))
    has_view = isinstance(output, (RetrievalSnapshot, MemoryState))
    unit_only = isinstance(output, CandidateBatch) or (
        isinstance(output, UpdateInput)
        and all(isinstance(u, Unit) for u in output.writes)
    )
    field = spec.get("where", {}).get("field")
    if (
        spec["kind"] not in TEXT_CHECKS
        or spec.get("applicable", True) is not True
        or set(spec.get("where", {})) - {"field", "subject"}
        or not (has_view or unit_only)
        or unit_only
        and (field in ("Relation", "Structure") or spec["kind"] == "relation_visible")
    ):
        return hop
    hits = [
        row
        for row in stage_fields(output)
        if in_scope(row, spec) and spec["text"] in row["text"]
    ]
    hop.update(
        observed=True
        if hits
        else False
        if spec.get("match", "literal") == "literal"
        else None,
        observed_refs=list(dict.fromkeys(r["subject"] for r in hits)),
    )
    if isinstance(output, (RetrievalSnapshot, CandidateBatch)):
        ranks = sorted({r["rank"] for r in hits if r["rank"] is not None})
        hop.update(
            ranks=ranks,
            rank=next(iter(ranks), None),
            total=len(
                output.hits if isinstance(output, RetrievalSnapshot) else output.units
            ),
        )
    return hop


def context_hop(prepared, spec, check, ranked):
    hop = dict(
        stage="context",
        source_ref=ref(prepared),
        observed=None,
        observed_refs=check["observed_refs"],
    )
    if check["match_count"] is None or check["status"] == "unknown":
        return hop
    hits = check["span_indices"]
    hop["observed"] = bool(hits)
    # Only Content can be partially emitted. A given unit's Content is
    # identical across duplicate deliveries; complete occurrences are longer.
    partials = {
        (c["subject"], c["field"], c["visible_chars"]): c["original_chars"]
        for c in prepared.truncations
        if c["visible_chars"]
    }
    positions = []
    for i in hits:
        span = prepared.spans[i]
        size = span["end"] - span["start"]
        original = partials.get((span["subject"], span["field"], size), size)
        positions.append(
            dict(
                delivery_index=i,
                **span,
                visible_chars=size,
                original_chars=original,
                truncated=original > size,
            )
        )
    hop.update(positions=positions, delivery_index=hits[0] if hits else None)
    if not hits and ranked is not None and prepared.truncations:
        fields = {}
        for row in stage_fields(ranked):
            key = (row["subject"], row["field"], len(row["text"]))
            fields.setdefault(key, set()).add(row["text"])
        for cut in prepared.truncations:
            if not in_scope(cut, spec):
                continue
            originals = fields.get(
                (cut["subject"], cut["field"], cut["original_chars"]), ()
            )
            if len(originals) == 1:
                text = next(iter(originals))
                if (
                    spec["text"] in text
                    and spec["text"] not in text[: cut["visible_chars"]]
                ):
                    hop.update(reason="truncated", truncation=cut)
                    break
    return hop


def diagnose(records, prepared, expectations, baseline=None):
    by_stage = {r["stage"]: r for r in records}
    findings = []
    for spec, check in zip(expectations, verify(prepared, expectations, baseline)):
        hops = [stage_hop(stage, by_stage.get(stage, {}), spec) for stage in STAGES]
        hops.append(
            context_hop(prepared, spec, check, by_stage.get("rank", {}).get("output"))
        )
        seen = [h["stage"] for h in hops if h["observed"] is True]
        drop = next(
            (
                b["stage"]
                for a, b in zip(hops, hops[1:])
                if a["observed"] is True and b["observed"] is False
            ),
            None,
        )
        first_missing = next((h["stage"] for h in hops if h["observed"] is False), None)
        known = [h for h in hops if h["observed"] is not None]
        losses = [
            dict(last_present=a["stage"], first_absent=b["stage"])
            for a, b in zip(known, known[1:])
            if a["observed"] and not b["observed"]
        ]
        findings.append(
            dict(
                expectation=spec,
                expectation_ref=ref(spec),
                stages=hops,
                context=check,
                first_visible_stage=next(iter(seen), None),
                last_seen_stage=seen[-1] if seen else None,
                first_absent_stage=first_missing,
                dropped_stage=drop,
                loss_intervals=losses,
            )
        )
    return findings
