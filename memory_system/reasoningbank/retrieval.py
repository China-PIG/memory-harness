"""Rank official ReasoningBank WebArena records by the cosine of BGE-M3 query embeddings."""

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from uuid import uuid4

from memory_harness._http import post_json


@dataclass(frozen=True)
class BgeConfig:
    model: str = field(default="bge-m3", init=False)
    endpoint: str = field(
        default="https://api.modelarts-maas.com/v1/embeddings", init=False
    )
    dimensions: int = field(default=1024, init=False)
    timeout: float = 120


class BgeM3:
    endpoint = BgeConfig.endpoint
    model = BgeConfig.model
    dimensions = BgeConfig.dimensions

    def __init__(self, api_key, config=BgeConfig()):
        if not api_key or not api_key.strip():
            raise ValueError("Set MAAS_API_KEY or supply a MaaS key when prompted")
        self._key = api_key.strip()
        self.timeout = config.timeout
        self.calls = []

    def embed(self, texts):
        body = {"model": self.model, "input": texts, "encoding_format": "float"}
        event = dict(
            id=str(uuid4()),
            role="memory_pipeline",
            model=self.model,
            inputs=len(texts),
            model_calls=1,
            model_retries=0,
        )
        self.calls.append(event)
        start = monotonic()
        try:
            result = post_json(
                self.endpoint, body, credential=self._key, timeout=self.timeout
            )
            usage = result.get("usage") or {}
            event.update(
                request_id=result.get("id"),
                actual_model=result.get("model"),
                usage=usage,
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=0,
                total_tokens=usage.get("total_tokens"),
            )
            return self._vectors(result, len(texts))
        except Exception as exc:
            event["error"] = str(exc)
            raise
        finally:
            event["wall_clock_ms"] = round((monotonic() - start) * 1000, 2)

    def _vectors(self, result, count):
        items = sorted(result["data"], key=lambda item: item["index"])
        if result.get("model") != self.model:
            raise ValueError("Embedding response model differs from request")
        if [x["index"] for x in items] != list(range(count)):
            raise ValueError("Embedding response indices differ from input batch")
        vectors = []
        for item in items:
            vec = item["embedding"]
            if (
                len(vec) != self.dimensions
                or not all(type(x) in (float, int) and math.isfinite(x) for x in vec)
                or not any(vec)
            ):
                raise ValueError("Invalid BGE-M3 vector")
            vectors.append(vec)
        return vectors


def read_bank(path):
    with Path(path).open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def _batches(texts):
    # Stay within the MaaS aggregate input budget even for non-ASCII queries.
    # Single long inputs go intact to the service for token-length validation.
    batch, size = [], 0
    for text in texts:
        length = len(text.encode("utf-8")) + 2
        if batch and (len(batch) >= 16 or size + length > 8000):
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += length
    if batch:
        yield batch


def validate_bank(records):
    seen = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Each ReasoningBank row must be a JSON object")
        task_id = row.get("task_id")
        if (
            type(task_id) not in (str, int)
            or not str(task_id).strip()
            or str(task_id) in seen
        ):
            raise ValueError("Expected a unique task_id for each bank row")
        seen.add(str(task_id))
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError(f"Missing historical query for {task_id}")
        if not isinstance(row.get("memory_items"), list) or not all(
            isinstance(x, str) for x in row["memory_items"]
        ):
            raise ValueError(f"Invalid memory_items for {task_id}")


def retrieve(records, query, *, embedder, cache_path, top_k=5):
    """Cache historical query vectors by model, endpoint and exact text; rank only current bank rows."""
    if (
        type(top_k) is not int
        or top_k < 1
        or not isinstance(query, str)
        or not query.strip()
    ):
        raise ValueError("Provide a nonempty query and a positive top_k")
    records = list(records)
    validate_bank(records)
    if not records:
        return []

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    historical = dict.fromkeys(row["query"] for row in records)
    keys = {text: hashlib.sha256(text.encode()).hexdigest() for text in historical}
    namespace = (embedder.endpoint, embedder.model)
    with closing(sqlite3.connect(cache_path)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS query_embeddings (
            endpoint TEXT, model TEXT, text_sha TEXT, vector TEXT NOT NULL,
            PRIMARY KEY (endpoint, model, text_sha))""")
        for text, key in keys.items():
            saved = db.execute(
                "SELECT vector FROM query_embeddings WHERE endpoint=? AND model=? AND text_sha=?",
                (*namespace, key),
            ).fetchone()
            if saved:
                historical[text] = json.loads(saved[0])
        for batch in _batches(
            [text for text, vec in historical.items() if vec is None]
        ):
            vectors = embedder.embed(batch)
            with db:
                for text, vec in zip(batch, vectors, strict=True):
                    db.execute(
                        "INSERT OR IGNORE INTO query_embeddings VALUES (?,?,?,?)",
                        (*namespace, keys[text], json.dumps(vec, allow_nan=False)),
                    )
                    historical[text] = vec

    current = historical.get(query) or embedder.embed([query])[0]
    norm = math.hypot(*current)
    ranked = []
    for row in records:
        vec = historical[row["query"]]
        cosine = math.fsum(a * b for a, b in zip(current, vec, strict=True)) / (
            norm * math.hypot(*vec)
        )
        ranked.append(
            {
                "task_id": row["task_id"],
                "query": row["query"],
                "score": cosine,
                "memory_items": row["memory_items"],
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return [dict(rank=i, **hit) for i, hit in enumerate(ranked[:top_k], 1)]
