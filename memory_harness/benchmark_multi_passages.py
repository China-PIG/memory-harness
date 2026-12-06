"""Select several grounded excerpts within a fixed list of ReasoningBank hits."""

from collections import Counter
from dataclasses import dataclass
from math import log1p
import re

from .benchmark_candidates import TURN, _question, _words
from .core import Attribute, Unit
from .stages import CandidateBatch

VERSION = "multi-passages-v1"
CURRENCY = re.compile(r"[$€£¥]\s*\d|\d[\d.,]*\s*(?:dollars?|euros?|pounds?|yuan)\b", re.I)


@dataclass(frozen=True)
class Piece:
    start: int
    end: int
    prefix: str = ""
    suffix: str = ""


def _split(source, allowance):
    markers = list(TURN.finditer(source))
    header_end = len(source[:markers[0].start()].rstrip()) if markers else 0
    pieces = []
    boundaries = [(mark.start(), mark.end(), mark.group()) for mark in markers] or [(0, 0, "")]
    for index, (start, body_start, speaker) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(source)
        end = start + len(source[start:end].rstrip())
        width = allowance - header_end - len(speaker) - 12
        if width < 8:
            continue
        if end - start + header_end + bool(header_end) <= allowance:
            if end > body_start:
                pieces.append(Piece(start, end))
            continue
        cursor = body_start
        while cursor < end:
            stop = min(cursor + width, end)
            if stop < end:
                word_end = source.rfind(" ", cursor, stop)
                if word_end > cursor + width // 2:
                    stop = word_end
            left = start if cursor == body_start else cursor
            right = left + len(source[left:stop].rstrip())
            if right > cursor:
                prefix = "" if cursor == body_start else speaker + "[…] "
                pieces.append(Piece(left, right, prefix, " […]" if stop < end else ""))
            cursor = stop
            while cursor < end and source[cursor].isspace():
                cursor += 1
    return header_end, pieces


def _render(source, header_end, pieces, indices):
    if not indices:
        return "", []
    text = ""
    spans = []
    ordered = [pieces[i] for i in sorted(indices)]
    regions = [Piece(0, header_end)] if header_end else []
    for piece in ordered:
        if regions and regions[-1].end > header_end and not source[regions[-1].end:piece.start].strip():
            previous = regions[-1]
            regions[-1] = Piece(previous.start, piece.end, previous.prefix, piece.suffix)
        else:
            regions.append(piece)
    for region in regions:
        text += ("\n" if text else "") + region.prefix
        start = len(text)
        text += source[region.start:region.end]
        spans.append(dict(source_start=region.start, source_end=region.end, start=start, end=len(text)))
        text += region.suffix
    return text, spans


def select_passages(batch, top_n, memory_chars, *, initial_share=100, prefer_opening=True):
    """Keep one hit per source while packing source-aligned excerpts before delivery."""
    if top_n < 1 or memory_chars < 0:
        raise ValueError("Invalid passage delivery budget")
    units = batch.units[:top_n]
    allowance = max(0, (memory_chars - top_n + 1) // top_n)
    query = set(_words(_question(batch.query.text)))
    if allowance < 20 or not query:
        return batch
    amounts = bool(query & {"spend", "pay", "price", "cost", "money"})
    sources = [unit.fields.get(Attribute.CONTENT, "") for unit in units]
    layouts = [_split(source, allowance) for source in sources]
    documents = [
        [Counter(_words(source[p.start:p.end])) for p in pieces]
        for source, (_, pieces) in zip(sources, layouts, strict=True)
    ]
    n_docs = sum(map(len, documents))
    frequencies = Counter(word for docs in documents for doc in docs for word in query & doc.keys())
    idf = {word: log1p((n_docs - n + 0.5) / (n + 0.5)) for word, n in frequencies.items()}
    if not idf:
        return batch
    mean_length = sum(sum(doc.values()) for docs in documents for doc in docs) / n_docs or 1
    options = []
    for rank, (source, docs, (header, pieces)) in enumerate(zip(sources, documents, layouts, strict=True)):
        for index in range(len(pieces)):
            for indices in ((index,), (index, index + 1)):
                if indices[-1] >= len(pieces):
                    continue
                if len(indices) == 2 and source[pieces[index].start:pieces[index].end] == source[
                    pieces[index + 1].start:pieces[index + 1].end
                ]:
                    continue
                doc = sum((docs[i] for i in indices), Counter())
                words = query & doc.keys()
                if not words:
                    continue
                norm = 1.2 * (0.25 + 0.75 * sum(doc.values()) / mean_length)
                score = sum(idf[w] * 2.2 * doc[w] / (doc[w] + norm) for w in sorted(words))
                cash = amounts and any(CURRENCY.search(source[pieces[i].start:pieces[i].end]) for i in indices)
                options.append((rank, indices, words, score, cash))

    initial_allowance = allowance * initial_share // 100
    selected = [set() for _ in units]
    lengths = [0 for _ in units]
    covered = set()
    seen = [set() for _ in units]
    for rank, (source, (header, pieces)) in enumerate(zip(sources, layouts, strict=True)):
        # Keep a short, relevant opening from the strongest hit available while
        # giving other hits their own share of the budget.
        candidates = sorted(
            (x for x in options if x[0] == rank),
            key=lambda x: (
                -(prefer_opening and rank == 0 and x[1] == (0,) and len(x[2]) >= 2),
                -x[4], -x[3], x[1],
            ),
        )
        for _, indices, words, _, _ in candidates:
            rendered, _ = _render(source, header, pieces, indices)
            if len(rendered) <= initial_allowance:
                selected[rank].update(indices)
                lengths[rank] = len(rendered)
                covered.update(words)
                seen[rank].update(source[pieces[i].start:pieces[i].end] for i in indices)
                break

    while options:
        options.sort(key=lambda x: (-len(x[2] - covered), -x[4], -x[3], x[0], x[1]))
        rank, indices, words, _, _ = options.pop(0)
        source = sources[rank]
        header, pieces = layouts[rank]
        extra = {i for i in indices if source[pieces[i].start:pieces[i].end] not in seen[rank]}
        if not extra:
            continue
        trial = selected[rank] | extra
        rendered, _ = _render(source, header, pieces, trial)
        joins = sum(bool(size) for size in lengths) - bool(lengths[rank])
        if sum(lengths) - lengths[rank] + len(rendered) + joins <= memory_chars:
            selected[rank] = trial
            lengths[rank] = len(rendered)
            covered.update(words)
            seen[rank].update(source[pieces[i].start:pieces[i].end] for i in extra)

    if not any(selected):
        return batch
    delivery = []
    for unit, source, (header, pieces), indices in zip(units, sources, layouts, selected, strict=True):
        rendered, spans = _render(source, header, pieces, indices)
        delivery.append(Unit(unit.id, {Attribute.CONTENT: rendered}, {
            **unit.native, "strategy": VERSION, "source_unit": unit.id, "source_spans": spans,
        }))
    return CandidateBatch(batch.query, tuple(delivery), batch.store_ref)
