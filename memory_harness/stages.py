"""Isolated checkpoints for native recall and delivery ranking."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import re

from .core import MemoryState, Unit
from .records import Query, RetrievalHit, RetrievalSnapshot, ref


@dataclass(frozen=True)
class CandidateBatch:
    query: Query
    units: tuple[Unit, ...]
    store_ref: str


@dataclass(frozen=True)
class Checkpoint:
    system: str
    query: Query
    top_n: int
    store: str
    candidates: CandidateBatch
    stages: tuple


def native_rank(batch, top_n):
    return batch.units[:top_n]


def reverse_rank(batch, top_n):
    return tuple(reversed(batch.units))[:top_n]


def lexical_rank(batch, top_n):
    words = set(re.findall(r"\w+", batch.query.text.casefold()))

    def overlap(unit):
        return len(
            words.intersection(
                re.findall(r"\w+", str(unit.fields.get("Content", "")).casefold())
            )
        )

    return tuple(sorted(batch.units, key=overlap, reverse=True)[:top_n])


def retrieve_snapshot(batch, ranked, n):
    if n < 1 or len(ranked) > n:
        raise ValueError("Invalid top_n")
    candidates = {u.id: u for u in batch.units}
    hits = []
    unique = {}
    for idx, u in enumerate(ranked, 1):
        if u.id not in candidates or ref(u) != ref(candidates[u.id]):
            raise ValueError("Ranker supplied evidence outside candidate batch")
        hits.append(
            RetrievalHit(
                f"hit-{idx}",
                (u.id,),
                idx,
                u.native.get("retrieval_score"),
                deepcopy(u.native),
            )
        )
        unique[u.id] = u
    return RetrievalSnapshot(
        batch.query,
        MemoryState(
            tuple(unique.values()),
            native=(
                {"delivery_order": [u.id for u in ranked]}
                if len(unique) < len(ranked)
                else {}
            ),
        ),
        tuple(hits),
        n,
        ref(batch),
    )


def build_checkpoint(system, history, query, top_n):
    history_types = getattr(system, "history_types", (str,))
    if (
        not isinstance(history, (list, tuple))
        or (not history and not system.path.exists())
        or any(
            not isinstance(x, history_types) or (isinstance(x, str) and not x.strip())
            for x in history
        )
    ):
        raise ValueError(
            "Expected ordered nonempty history entries supported by this memory system"
        )
    if top_n < 1 or query.filters or query.as_of is not None:
        raise ValueError("This integration supports unfiltered, undated queries")
    if history:
        system.write(history)
    store = system.path.read_text()
    batch = CandidateBatch(query, tuple(system.recall(query)), ref(store))
    return Checkpoint(
        system.name,
        query,
        top_n,
        store,
        batch,
        (
            dict(stage="write", input=history, output_ref=ref(store)),
            getattr(
                system, "index_stage", dict(stage="index", status="not_applicable")
            ),
            dict(stage="recall", input_ref=ref(store), output_ref=ref(batch)),
        ),
    )


class NativeRecall:
    def __init__(self, factory, chat, *, strategy="native"):
        self.factory, self.chat, self.strategy = factory, chat, strategy

    @property
    def calls(self):
        return self.chat.calls if self.chat is not None else ()

    def __call__(self, checkpoint):
        with TemporaryDirectory() as root:
            options = (
                {"recall_strategy": self.strategy} if self.strategy != "native" else {}
            )
            system = self.factory(Path(root), self.chat, **options)
            system.path.write_text(checkpoint.store)
            return CandidateBatch(
                checkpoint.query,
                tuple(system.recall(checkpoint.query)),
                ref(checkpoint.store),
            )


@dataclass(frozen=True)
class HistoryInput:
    history: tuple
    before_store: MemoryState
    cutoff: str | None


@dataclass(frozen=True)
class UpdateInput:
    before_store: MemoryState
    writes: tuple


@dataclass(frozen=True)
class IndexedStore:
    store: MemoryState
    index: object
    indexed_store_ref: str


@dataclass(frozen=True)
class RecallInput:
    indexed: IndexedStore
    query: Query


STAGES = ("extract", "organize", "index", "recall", "rank")


@dataclass(frozen=True)
class StageCheckpoint:
    system: str
    query: Query
    top_n: int
    start: str
    source: HistoryInput | UpdateInput | MemoryState | IndexedStore | CandidateBatch
    original_stage_refs: dict


class StagePipeline:
    """Replay pure or workspace-local stages, reusing realized stochastic prefixes.

    Factories bind isolated native resources under the supplied directory. Artifacts
    crossing a stage boundary are values; paths into disposable workspaces are invalid.
    """

    def __init__(self, factories, defaults, *, fused_stages=()):
        self.factories = dict(factories)  # (stage, version) -> workspace -> callable
        self.defaults = dict(defaults)
        self.fused_stages = set(fused_stages)

    def validate_plan(self, checkpoint, arms):
        from memory_system import SYSTEMS

        fused = self.fused_stages.union(
            getattr(SYSTEMS.get(checkpoint.system), "fused_stages", ())
        )
        if checkpoint.start not in STAGES or checkpoint.top_n < 1:
            raise ValueError("Invalid replay start or top_n")
        suffix = STAGES[STAGES.index(checkpoint.start) :]
        types = (HistoryInput, UpdateInput, MemoryState, IndexedStore, CandidateBatch)
        if not isinstance(checkpoint.source, types[STAGES.index(checkpoint.start)]):
            raise ValueError("Checkpoint does not contain required upstream input")
        for patches in arms.values():
            seen = set()
            for p in patches:
                if p.stage in fused:
                    raise NotImplementedError(
                        f"Cannot replace fused stage {p.stage} independently"
                    )
                if p.stage in seen:
                    raise ValueError("Repeated stage in arm")
                if p.stage not in suffix or (p.stage, p.strategy) not in self.factories:
                    raise NotImplementedError(f"Unsupported stage patch {p}")
                seen.add(p.stage)
            selected = {p.stage: p.strategy for p in patches}
            if any(
                (stage, selected.get(stage, self.defaults.get(stage)))
                not in self.factories
                for stage in suffix
            ):
                raise NotImplementedError("Unobservable or fused stage")

    def execute(self, checkpoint, patches, cache):
        strategies = {p.stage: p.strategy for p in patches}
        value = deepcopy(checkpoint.source)
        records = []
        with TemporaryDirectory() as root:
            for stage in STAGES[STAGES.index(checkpoint.start) :]:
                strategy = strategies.get(stage, self.defaults[stage])
                if stage == "recall":
                    if value.indexed_store_ref != ref(value.store):
                        raise ValueError("Stale index")
                    source = RecallInput(value, checkpoint.query)
                elif stage == "rank":
                    if value.query != checkpoint.query:
                        raise ValueError("Candidate query mismatch")
                    source = (value, checkpoint.top_n)
                else:
                    source = value
                input_ref = ref(source)
                key = (stage, strategy, input_ref)
                started = monotonic()
                reused = key in cache
                calls = None
                if key not in cache:
                    invoke = self.factories[stage, strategy](Path(root))
                    ledger = getattr(invoke, "calls", None)
                    offset = len(ledger) if ledger is not None else 0
                    arg = deepcopy(source)
                    if stage == "rank":
                        out = retrieve_snapshot(arg[0], invoke(*arg), arg[1])
                    else:
                        out = invoke(arg)
                    if stage == "extract":
                        if not isinstance(out, tuple):
                            raise ValueError("Extractor must return a batch of writes")
                        out = UpdateInput(source.before_store, out)
                    elif stage == "index":
                        out = IndexedStore(deepcopy(source), out, ref(source))
                    elif stage == "organize" and not isinstance(out, MemoryState):
                        raise ValueError("Organizer must return a complete store")
                    elif stage == "recall" and (
                        not isinstance(out, CandidateBatch)
                        or out.store_ref != ref(source.indexed.store)
                    ):
                        raise ValueError("Candidate store reference mismatch")
                    cache[key] = deepcopy(out)
                    if ledger is not None:
                        calls = len(ledger) - offset
                value = deepcopy(cache[key])
                records.append(
                    dict(
                        stage=stage,
                        strategy=strategy,
                        input_ref=input_ref,
                        output_ref=ref(value),
                        output=value,
                        cost=dict(
                            wall_clock_ms=(monotonic() - started) * 1000,
                            model_calls=0 if reused else calls,
                            reused=reused,
                        ),
                    )
                )
        return value, records


def restore_checkpoint(raw):
    batch = raw["candidates"]
    return Checkpoint(
        raw["system"],
        Query(**raw["query"]),
        raw["top_n"],
        raw["store"],
        CandidateBatch(
            Query(**batch["query"]),
            tuple(Unit(**u) for u in batch["units"]),
            batch["store_ref"],
        ),
        tuple(raw["stages"]),
    )
