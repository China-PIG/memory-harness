"""Retrieve from a ReasoningBank WebArena JSONL file using Huawei Cloud BGE-M3."""

import argparse
from getpass import getpass
import json
import os
import sqlite3
from pathlib import Path

from .retrieval import BgeM3, read_bank, retrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bank", type=Path, required=True, help="WebArena memory JSONL"
    )
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--cache", type=Path, help="SQLite cache; defaults to <bank>.bge-m3.sqlite"
    )
    args = parser.parse_args()
    cache = args.cache or args.bank.with_name(args.bank.name + ".bge-m3.sqlite")
    try:
        records = read_bank(args.bank)
        model = BgeM3(os.environ.get("MAAS_API_KEY") or getpass("MaaS key: "))
        hits = retrieve(
            records, args.query, top_k=args.top_k, embedder=model, cache_path=cache
        )
    except (ValueError, KeyError, RuntimeError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"ReasoningBank retrieval failed: {exc}\n")
    print(
        json.dumps(
            {
                "model": model.model,
                "dimensions": model.dimensions,
                "hits": hits,
                "embedding_calls": model.calls,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
