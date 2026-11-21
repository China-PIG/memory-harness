"""A source-preserving, query-dependent passage delivery candidate for ReasoningBank."""

from collections import Counter
from dataclasses import dataclass
from math import log
import re

from .core import Attribute, Unit
from .stages import CandidateBatch


VERSION = "dialogue-passages-v1"
TURN = re.compile(r"^(?:user: |assistant: |\[D\d+:\d+\] [^\n:]+: )", re.M)
STOP = set(
    "a an and are as at be been by can do does did for from has have how i if in is it "
    "me my of on or our that the their them this to was we were what when where which who "
    "with would you your".split()
)


def _words(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    normalized = [word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
                  for word in words if word not in STOP]
    irregular = {"spent": "spend", "paid": "pay", "costs": "cost"}
    return [irregular.get(word, word) for word in normalized]


def _question(text):
    # Strip standardized QA/date decorations for lexical retrieval only.
    if text.startswith("Question date:"):
        return text.partition("\n")[2]
    if "\nQuestion: " in text:
        raw = text.rsplit("\nQuestion: ", 1)[1]
        return raw.removesuffix(" Short answer:").partition(" Select the correct answer:")[0]
    return text


@dataclass(frozen=True)
class Passage:
    source: str
    header: str
    start: int
    end: int
    text: str


def _passages(unit, allowance):
    source = unit.fields.get(Attribute.CONTENT, "")
    markers = list(TURN.finditer(source))
    header = source[:markers[0].start()].rstrip() if markers else ""
    room = allowance - len(header) - 1
    if room < 8:
        return
    # Keep speaker and date even when one long turn must be excerpted.
    pieces = []
    for i, marker in enumerate(markers):
        start = marker.end()
        end = markers[i + 1].start() if i + 1 < len(markers) else len(source)
        speaker = marker.group()
        width = max(1, room // 2 - len(speaker) - 12)
        while start < end:
            stop = min(end, start + width)
            if stop < end:
                boundary = source.rfind(" ", start, stop)
                if boundary > start + width // 2:
                    stop = boundary
            body = source[start:stop].strip()
            if body:
                excerpt = ("[…] " if start > marker.end() else "") + body
                if stop < end:
                    excerpt += " […]"
                pieces.append((start, stop, speaker + excerpt))
            start = stop
    if not markers:
        # Non-dialogue bank records keep their original text and source offsets.
        pieces = [(i, min(i + room, len(source)), source[i:i + room]) for i in range(0, len(source), room)]
    for i, (start, end, body) in enumerate(pieces):
        if i + 1 < len(pieces):
            _, next_end, adjacent = pieces[i + 1]
            if len(body) + 1 + len(adjacent) <= room:
                body += "\n" + adjacent
                end = next_end
        yield Passage(unit.id, header, start, end, body)


def focus_batch(batch, top_n, memory_chars):
    """Select non-overlapping verbatim passages under the ordinary delivery budget.

    Preserve the native top sessions and their order. Each receives an equal
    character allowance and its best local passage, scored using the bank's IDF.
    """
    if top_n < 1 or memory_chars < 0:
        raise ValueError("Invalid passage delivery budget")
    allowance = max(0, (memory_chars - top_n + 1) // top_n)
    query = set(_words(_question(batch.query.text)))
    passages = [p for u in batch.units for p in _passages(u, allowance)]
    if not passages or not query:
        return batch  # Preserve native delivery for an empty/very small context.
    documents = [Counter(_words(p.text)) for p in passages]
    monetary = bool(query.intersection({"spend", "pay", "price", "cost", "money"}))
    if monetary:
        query.add("__currency_value__")
        for p, doc in zip(passages, documents):
            if re.search(r"[$€£¥]\s*\d|\d[\d.,]*\s*(?:dollars?|euros?|pounds?|yuan)\b", p.text, re.I):
                doc["__currency_value__"] = 1
    mean_length = sum(sum(doc.values()) for doc in documents) / len(documents) or 1
    df = Counter(word for doc in documents for word in query.intersection(doc))
    idf = {word: log(1 + (len(documents) - n + 0.5) / (n + 0.5)) for word, n in df.items()}

    def score(doc):
        norm = 1.2 * (0.25 + 0.75 * sum(doc.values()) / mean_length)
        return sum(idf[w] * (2.2 * doc[w]) / (doc[w] + norm) for w in sorted(query & doc.keys()))

    best = {}
    for doc, p in zip(documents, passages):
        relevance = score(doc)
        # When the question asks about expenditure, prefer an actual recorded
        # amount in each source over a discussion about shopping in general.
        priority = (monetary and "__currency_value__" in doc, relevance)
        if p.source not in best or priority > best[p.source][0]:
            best[p.source] = (priority, p)
    selected = []
    for unit in batch.units[:top_n]:
        if unit.id not in best:
            continue
        (_, relevance), p = best[unit.id]
        text = (p.header + "\n" if p.header else "") + p.text
        selected.append(Unit(
            f"{p.source}:{p.start}-{p.end}", {Attribute.CONTENT: text},
            dict(source_unit=p.source, source_start=p.start, source_end=p.end,
                 retrieval_score=relevance, strategy=VERSION),
        ))
    return CandidateBatch(batch.query, tuple(selected), batch.store_ref)
