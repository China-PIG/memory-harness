"""Run ReasoningBank query-to-query retrieval at the harness memory boundary."""

import json
import re
from pathlib import Path

from memory_harness.core import Attribute, Unit
from memory_harness.records import ContextSeed

from .retrieval import read_bank, retrieve, validate_bank


class ReasoningBankSystem:
    name = "reasoningbank"
    fused_stages = {
        "extract": "import pre-existing items",
        "index": "vector cache built during recall",
    }
    upstream_commit = "ed80611788292ea739f1effd31f16c53823b8a0d"
    history_types = (str, dict)
    recall_strategies = ("native", "query-overlap-v1")
    model_free_strategies = ("query-overlap-v1",)

    def __init__(self, workspace, embedder, *, recall_strategy="native"):
        if recall_strategy not in self.recall_strategies:
            raise ValueError("Unknown ReasoningBank recall strategy")
        self.recall_strategy = recall_strategy
        self.path = Path(workspace) / "bank.jsonl"
        self.embedder = embedder
        self.index_stage = (
            {"stage": "index", "status": "not_applicable"}
            if recall_strategy == "query-overlap-v1"
            else {
                "stage": "index",
                "status": "built_during_recall",
                "model": embedder.model,
            }
        )

    def write(self, history):
        records = read_bank(self.path) if self.path.exists() else []
        history = list(history)
        reserved = {
            str(r.get("task_id")) for r in [*records, *history] if isinstance(r, dict)
        }
        sequence = len(records) + 1
        for item in history:
            if isinstance(item, str):
                while f"history-{sequence}" in reserved:
                    sequence += 1
                item = {
                    "task_id": f"history-{sequence}",
                    "query": item,
                    "memory_items": [item],
                }
                sequence += 1
            records.append(item)
        validate_bank(records)
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
        pending = self.path.with_suffix(".tmp")
        pending.write_text(data, encoding="utf-8")
        pending.replace(self.path)

    def recall(self, query):
        records = read_bank(self.path)
        if not records:
            return []
        if self.recall_strategy == "query-overlap-v1":
            return self.units(self.lexical_hits(records, query))
        hits = retrieve(
            records,
            query.text,
            embedder=self.embedder,
            cache_path=self.path.with_suffix(".sqlite"),
            top_k=len(records),
        )
        return self.units(hits)

    @staticmethod
    def lexical_hits(rows, query):
        """Alternative recall over the same stored queries, with no embedding calls."""
        validate_bank(rows)
        words = set(re.findall(r"\w+", query.text.casefold()))
        scored = [
            (len(words.intersection(re.findall(r"\w+", row["query"].casefold()))), row)
            for row in rows
        ]
        return [
            dict(row, rank=i, score=score)
            for i, (score, row) in enumerate(
                sorted(scored, key=lambda item: -item[0]), 1
            )
            if score
        ]

    @staticmethod
    def units(hits):
        return [
            Unit(
                str(hit["task_id"]),
                {Attribute.CONTENT: "\n\n".join(hit["memory_items"])},
                {
                    "task_id": hit["task_id"],
                    "query": hit["query"],
                    "native_rank": hit["rank"],
                    "retrieval_score": hit["score"],
                },
            )
            for hit in hits
        ]

    def seed(self, query):
        return ContextSeed(
            "Retrieved memories:\n",
            "\n\nQuestion: " + query.text,
        )
