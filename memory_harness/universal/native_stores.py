"""Mem0 OSS and OpenViking Context use their upstream write/read/search APIs."""

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version
from tempfile import TemporaryDirectory
from uuid import uuid4

from memory_system.reasoningbank.retrieval import _batches

from ..records import ref
from ..server_models import credential
from .backends import NativeCorpus, OPERATIONS, STRATEGIES, content
from .contracts import Capabilities


def scoped_hit(record, identifier, score):
    return replace(record, native={**record.native, "native_id": identifier, "retrieval_score": score})


class Mem0(NativeCorpus):
    capabilities = Capabilities("mem0", "mem0ai-2.2.1", OPERATIONS, STRATEGIES,
                                "fresh local Qdrant and SQLite per materialization", "raw session ingestion")

    def __init__(self, config, embedder, **options):
        super().__init__(**options)
        if version("mem0ai") != "2.2.1":
            raise ValueError("Install the pinned Mem0 OSS dependency")
        if set(config) - {"llm"}:
            raise ValueError("Mem0 configuration only accepts an optional LLM section")
        self.config, self.embedder = deepcopy(config), embedder
        self.embedding = Mem0Embedding(embedder)

    @contextmanager
    def workspace_for(self, guidance, evidence):
        os.environ.setdefault("MEM0_TELEMETRY", "false")
        from mem0 import Memory

        with TemporaryDirectory(prefix="umh-mem0-") as root:
            options = deepcopy(self.config)
            options.update(history_db_path=root + "/history.db", vector_store=dict(provider="qdrant",
                config=dict(collection_name="memory", path=root + "/qdrant",
                            embedding_model_dims=self.embedder.dimensions)))
            # Inject the experiment's tracked embedding transport. The Mem0
            # SDK performs vector storage, search, metadata and update itself.
            options["embedder"] = dict(provider="openai", config=dict(api_key="unused"))
            options.setdefault("llm", dict(provider="openai", config=dict(api_key="unused")))
            memory = Memory.from_config(options)
            adapter = Mem0Workspace(memory)
            offset = len(self.embedder.calls)
            memory.embedding_model = self.embedding
            try:
                self.embedding.prefetch(content(item) for item in (*guidance, *evidence))
                for item in (*guidance, *evidence):
                    adapter.write(item)
                yield adapter
            finally:
                self.calls.extend(self.embedder.calls[offset:])
                try:
                    memory.close()
                finally:
                    memory.vector_store.client.close()


class Mem0Embedding:
    def __init__(self, backend):
        self.backend = backend
        self.vectors = {}

    def prefetch(self, texts):
        missing = [text for text in dict.fromkeys(t[:4000] for t in texts) if text not in self.vectors]
        for batch in _batches(missing):
            self.vectors.update(zip(batch, self.backend.embed(batch), strict=True))

    def embed(self, text, memory_action=None):
        self.prefetch([text])
        return self.vectors[text[:4000]]


class Mem0Workspace:
    def __init__(self, memory):
        self.memory = memory
        self.records, self.identifiers = {}, {}
        self.observation = dict(backend="mem0.add(infer=False)", storage="local-qdrant")

    def write(self, record, *, replace_existing=False):
        key = record.id
        if replace_existing:
            identifier = self.identifiers[key]
            self.memory.update(identifier, text=content(record))
            operation = "mem0.update"
        else:
            result = self.memory.add(content(record), user_id=record.native["kind"], infer=False,
                                     metadata=dict(harness_id=key))
            (row,) = result["results"]
            identifier, operation = row["id"], "mem0.add"
        self.identifiers[key], self.records[identifier] = identifier, record
        return dict(operation=operation, native_id=identifier, readback="mem0.get")

    def read(self, key):
        return self.memory.get(self.identifiers[key])["memory"]

    def find(self, query, kind, limit):
        result = self.memory.search(query, filters=dict(user_id=kind), top_k=limit)
        hits = []
        for item in result["results"]:
            record = self.records[item["id"]]
            if item["memory"] != content(record):
                raise ValueError("Mem0 retrieval does not match the materialized version")
            hits.append(scoped_hit(record, item["id"], item.get("score")))
        return hits


class OpenViking(NativeCorpus):
    capabilities = Capabilities("openviking", "openviking-sdk-0.1.22", OPERATIONS, STRATEGIES,
                                "fresh resource subtree per materialization, async index readiness",
                                "raw resource ingestion")

    def __init__(self, config, **options):
        super().__init__(**options)
        if version("openviking-sdk") != "0.1.22":
            raise ValueError("Install the pinned OpenViking SDK")
        from openviking_sdk import SyncHTTPClient
        from openviking_sdk.errors import OpenVikingError

        self.processing_mode = config.get("processing_mode", "vectors_only")
        if self.processing_mode not in {"full", "vectors_only"}:
            raise ValueError("Unsupported OpenViking processing mode")
        self.service_error = OpenVikingError
        self.client = SyncHTTPClient(url=config["endpoint"], api_key=credential(config),
                                     timeout=config.get("timeout", 120))
        self.client.initialize()

    def close(self):
        self.client.close()

    @contextmanager
    def workspace_for(self, guidance, evidence):
        root = "viking://resources/umh-" + uuid4().hex
        adapter = OpenVikingWorkspace(self.client, root, self.processing_mode)
        try:
            self.client.mkdir(root)
            try:
                for kind, records in (("experience", guidance), ("evidence", evidence)):
                    self.client.mkdir(root + "/" + kind)
                    adapter.ingest(records, kind)
                yield adapter
            finally:
                self.client.rm(root, recursive=True, wait=True)
        except self.service_error as exc:
            raise RuntimeError(f"OpenViking request failed: {exc}") from exc


class OpenVikingWorkspace:
    def __init__(self, client, root, processing_mode):
        self.client, self.root = client, root
        self.options = dict(processing_mode=processing_mode)
        self.records, self.uris = {}, {}
        self.observation = dict(backend="OpenViking Context", namespace=root,
                                processing_mode=processing_mode, indexed="write-wait-and-scoped-find")

    def _item(self, record, replace_existing=False):
        uri = f"{self.root}/{record.native['kind']}/{ref(record.id)[:24]}.md"
        return dict(uri=uri, content=content(record), mode="replace" if replace_existing else "create")

    def _remember(self, record, uri):
        self.records[uri], self.uris[record.id] = record, uri

    def ingest(self, records, kind):
        for start in range(0, len(records), 32):
            batch = records[start:start + 32]
            writes = [self._item(record) for record in batch]
            result = self.client.batch_write(self.root + "/" + kind, writes, wait=True, options=self.options)
            self._check_write(result)
            for record, item in zip(batch, writes, strict=True):
                self._remember(record, item["uri"])

    @staticmethod
    def _check_write(result):
        queues = result.get("queue_status") or {}
        if (result.get("failed") or result.get("errors") or result.get("conflicts")
                or result.get("status") in {"failed", "error", "partial"}
                or any(isinstance(state, dict) and (state.get("error_count") or state.get("errors"))
                       for state in queues.values())
                or result.get("vector_status") in {"failed", "error", "timeout", "deferred"}):
            raise RuntimeError("OpenViking write or indexing failed")

    def write(self, record, *, replace_existing=False):
        item = self._item(record, replace_existing)
        result = self.client.write(**item, wait=True, options=self.options)
        self._check_write(result)
        self._remember(record, item["uri"])
        return dict(operation="openviking.write", native_id=item["uri"], mode=item["mode"],
                    readback="openviking.read")

    def read(self, key):
        return self.client.read(self.uris[key])

    def find(self, query, kind, limit):
        result = self.client.find(query, target_uri=self.root + "/" + kind, limit=limit,
                                  options=dict(score_threshold=0.0))
        hits, seen = [], set()
        for item in result["resources"]:
            uri = item["uri"]
            if uri in self.records and uri not in seen:
                record = self.records[uri]
                text = self.client.read(uri)
                if text != content(record):
                    raise ValueError("OpenViking retrieval does not match the materialized version")
                hits.append(scoped_hit(record, uri, item.get("score")))
                seen.add(uri)
        return hits[:limit]
