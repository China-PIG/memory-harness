"""Mem0 OSS and OpenViking Context use their upstream write/read/search APIs."""

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from shutil import copytree, rmtree

from memory_system.reasoningbank.retrieval import _batches

from ..core import Kind
from ..benchmark_native import bind, locked, read_json
from ..records import ref
from ..server_models import credential
from .backends import NativeCorpus, OPERATIONS, STRATEGIES, content
from .contracts import Capabilities, NativeBoundaryError


def scoped_hit(record, identifier, score):
    return replace(record, native={**record.native, "native_id": identifier, "retrieval_score": score})


class Mem0(NativeCorpus):
    capabilities = Capabilities("mem0", "mem0ai-2.2.1", OPERATIONS, STRATEGIES,
                                "persistent isolated local Qdrant and SQLite", "raw session ingestion")

    sdk_version = "2.2.1"
    storage_api = "Qdrant local and Mem0 SQLite history"
    retrieval_api = "Memory.search"
    system_apis = {"retrieval": "Memory.search threshold"}
    system_parameters = {"threshold": ("retrieval", (0.0, 0.1, 0.35))}

    def default_parameter(self, name):
        return 0.1

    def storage_configuration(self):
        return dict(model=self.embedder.model, endpoint=self.embedder.endpoint, dimensions=self.embedder.dimensions)

    def retrieval_options(self, state):
        return {"threshold": (state.configuration or {}).get("threshold", 0.1)}
    content_apis = {Kind.ADD: "Memory.add", Kind.UPDATE: "Memory.update", Kind.DELETE: "Memory.delete"}

    def __init__(self, config, embedder, *, workspace=None, **options):
        from tempfile import mkdtemp

        super().__init__(workspace or mkdtemp(prefix="umh-mem0-"), **options)
        if version("mem0ai") != "2.2.1":
            raise ValueError("Install the pinned Mem0 OSS dependency")
        if set(config) - {"llm"}:
            raise ValueError("Mem0 configuration only accepts an optional LLM section")
        self.config, self.embedder = deepcopy(config), embedder
        self.embedding = Mem0Embedding(embedder)

    def _discover_apis(self):
        os.environ.setdefault("MEM0_TELEMETRY", "false")
        from mem0 import Memory

        apis = {name for name in self.content_apis.values() if callable(getattr(Memory, name.split(".")[-1], None))}
        if "threshold" in signature(Memory.search).parameters:
            apis.add(self.system_apis["retrieval"])
        return apis

    @contextmanager
    def workspace_for(self, namespace, records, *, reopen=False, base=(), apply=None, source=None):
        os.environ.setdefault("MEM0_TELEMETRY", "false")
        from mem0 import Memory

        root = self.workspace / namespace
        manifest = root / "records.json"
        with locked(self.workspace / "locks" / namespace):
            exists = manifest.is_file()
            if exists and read_json(manifest)["records_ref"] != ref(records):
                raise NativeBoundaryError("storage", "Native workspace records differ")
            if reopen and not exists:
                raise NativeBoundaryError("storage", "Persisted Mem0 workspace is missing")
            if not exists and root.exists():
                rmtree(root)
            if not exists and source:
                old = self.workspace / source
                with locked(self.workspace / "locks" / source):
                    if not (old / "records.json").is_file():
                        raise ValueError("Candidate parent workspace is missing")
                    copytree(old, root, ignore=lambda _p, names: {"records.json"}.intersection(names))
            root.mkdir(exist_ok=True)
            if exists and (not (root / "history.db").is_file() or not (root / "qdrant").is_dir()):
                raise NativeBoundaryError("storage", "Persisted Mem0 SQLite or Qdrant is missing")
            options = deepcopy(self.config)
            options.update(history_db_path=str(root / "history.db"), vector_store=dict(provider="qdrant",
                config=dict(collection_name="memory", path=str(root / "qdrant"),
                            embedding_model_dims=self.embedder.dimensions)))
            options["embedder"] = dict(provider="openai", config=dict(api_key="unused"))
            options.setdefault("llm", dict(provider="openai", config=dict(api_key="unused")))
            memory = Memory.from_config(options)
            adapter = Mem0Workspace(memory)
            offset = len(self.embedder.calls)
            memory.embedding_model = self.embedding
            try:
                if exists or source:
                    saved = read_json(manifest if exists else self.workspace / source / "records.json")
                    for item in records if exists else base:
                        adapter.remember(item, saved["ids"][item.id])
                    adapter.receipt = saved.get("receipt", {}) if exists else {}
                else:
                    items = base if apply else records
                    self.embedding.prefetch(content(item) for item in items)
                    for item in items:
                        adapter.write(item)
                if not exists and apply:
                    adapter.receipt = apply(adapter)
                for item in records:
                    if adapter.read(item.id) != content(item):
                        raise NativeBoundaryError("storage", "Persisted Mem0 readback differs")
                if not exists:
                    bind(manifest, dict(records_ref=ref(records), ids=adapter.identifiers, receipt=adapter.receipt))
                adapter.observation["index_created"] = not exists and bool(records)
                yield adapter
            finally:
                self.calls.extend(self.embedder.calls[offset:])
                try:
                    memory.close()
                finally:
                    memory.vector_store.client.close()

    def discard(self, namespace):
        with locked(self.workspace / "locks" / namespace):
            root = self.workspace / namespace
            if root.is_dir():
                rmtree(root)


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
        self.receipt = {}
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
        self.remember(record, identifier)
        return dict(operation=operation, native_id=identifier, readback="mem0.get")

    def remember(self, record, identifier):
        self.identifiers[record.id], self.records[identifier] = identifier, record

    def delete(self, key):
        identifier = self.identifiers.pop(key)
        self.memory.delete(identifier)
        if self.memory.get(identifier) is not None:
            raise ValueError("Deleted Mem0 record still exists")
        del self.records[identifier]
        return dict(operation="mem0.delete", native_id=identifier, readback="mem0.get absence")

    def read(self, key):
        return self.memory.get(self.identifiers[key])["memory"]

    def find(self, query, kind, limit, *, threshold=0.1):
        result = self.memory.search(query, filters=dict(user_id=kind), top_k=limit, threshold=threshold)
        hits = []
        for item in result["results"]:
            record = self.records[item["id"]]
            if item["memory"] != content(record):
                raise ValueError("Mem0 retrieval does not match the materialized version")
            hits.append(scoped_hit(record, item["id"], item.get("score")))
        return hits


class OpenViking(NativeCorpus):
    capabilities = Capabilities("openviking", "openviking-sdk-0.1.22", OPERATIONS, STRATEGIES,
                                "persistent isolated resource subtree, async index readiness",
                                "raw resource ingestion")

    sdk_version = "0.1.22"
    storage_api = "Viking URI resources and native index"
    retrieval_api = "SyncHTTPClient.find"
    system_apis = {"retrieval": "SyncHTTPClient.find score_threshold"}
    system_parameters = {"score_threshold": ("retrieval", (0.0, 0.2, 0.5))}

    def default_parameter(self, name):
        return 0.0

    def storage_configuration(self):
        return dict(endpoint=self.endpoint, processing_mode=self.processing_mode)

    def retrieval_options(self, state):
        return {"score_threshold": (state.configuration or {}).get("score_threshold", 0.0)}
    content_apis = {Kind.ADD: "SyncHTTPClient.write", Kind.UPDATE: "SyncHTTPClient.write",
                   Kind.DELETE: "SyncHTTPClient.rm"}
    async_api = "batch_write(wait=True), write(wait=True)"

    def __init__(self, config, *, workspace=None, **options):
        from tempfile import mkdtemp

        super().__init__(workspace or mkdtemp(prefix="umh-viking-ledger-"), **options)
        if version("openviking-sdk") != "0.1.22":
            raise ValueError("Install the pinned OpenViking SDK")
        from openviking_sdk import SyncHTTPClient
        from openviking_sdk.errors import OpenVikingError

        self.endpoint = config["endpoint"]
        self.processing_mode = config.get("processing_mode", "vectors_only")
        if self.processing_mode not in {"full", "vectors_only"}:
            raise ValueError("Unsupported OpenViking processing mode")
        self.service_error = OpenVikingError
        self.client = SyncHTTPClient(url=config["endpoint"], api_key=credential(config),
                                     timeout=config.get("timeout", 120))
        self.client.initialize()

    def close(self):
        self.client.close()

    def _discover_apis(self):
        from openviking_sdk.options import FindOptions

        apis = {name for name in self.content_apis.values() if callable(getattr(self.client, name.split(".")[-1], None))}
        if "options" in signature(self.client.find).parameters and "score_threshold" in FindOptions.__annotations__:
            apis.add(self.system_apis["retrieval"])
        return apis

    def uri(self, namespace):
        return f"viking://resources/umh-{self.namespace}-{namespace}"

    @contextmanager
    def workspace_for(self, namespace, records, *, reopen=False, base=(), apply=None, source=None):
        from openviking_sdk.errors import NotFoundError

        root = self.uri(namespace)
        manifest = self.workspace / "resources" / (namespace + ".json")
        with locked(self.workspace / "locks" / namespace):
            saved = read_json(manifest) if manifest.is_file() else None
            if saved and saved["records_ref"] != ref(records):
                raise NativeBoundaryError("storage", "Native OpenViking workspace records differ")
            if reopen and not saved:
                raise NativeBoundaryError("storage", "Persisted OpenViking workspace is missing")
            adapter = OpenVikingWorkspace(self.client, root, self.processing_mode)
            try:
                if saved:
                    try:
                        self.client.stat(root)
                    except NotFoundError as exc:
                        raise NativeBoundaryError("storage", "Persisted OpenViking resource is missing") from exc
                    for record in records:
                        adapter._remember(record, adapter._item(record)["uri"])
                    adapter.receipt = saved.get("receipt", {})
                else:
                    try:
                        self.client.rm(root, recursive=True, wait=True)
                    except NotFoundError:
                        pass
                    self.client.mkdir(root)
                    items = base if apply else records
                    for kind in ("experience", "evidence"):
                        self.client.mkdir(root + "/" + kind)
                        adapter.ingest(tuple(u for u in items if u.native["kind"] == kind), kind)
                    if apply:
                        adapter.receipt = apply(adapter)
                for item in records:
                    if (not saved or reopen) and adapter.read(item.id) != content(item):
                        raise NativeBoundaryError("storage", "Persisted OpenViking readback differs")
                if not saved:
                    bind(manifest, dict(records_ref=ref(records), receipt=adapter.receipt))
                adapter.observation["index_created"] = not saved and bool(records)
                yield adapter
            except self.service_error as exc:
                raise RuntimeError(f"OpenViking request failed: {exc}") from exc

    def discard(self, namespace):
        from openviking_sdk.errors import NotFoundError

        with locked(self.workspace / "locks" / namespace):
            try:
                self.client.rm(self.uri(namespace), recursive=True, wait=True)
            except NotFoundError:
                pass
            (self.workspace / "resources" / (namespace + ".json")).unlink(missing_ok=True)


class OpenVikingWorkspace:
    def __init__(self, client, root, processing_mode):
        self.client, self.root = client, root
        self.options = dict(processing_mode=processing_mode)
        self.records, self.uris = {}, {}
        self.receipt = {}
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
        if (result.get("vector_status") in {"failed", "error", "timeout", "deferred"}
                or any(isinstance(state, dict) and (state.get("error_count") or state.get("errors"))
                       for state in queues.values())):
            raise NativeBoundaryError("index", "OpenViking index did not become ready")
        if (result.get("failed") or result.get("errors") or result.get("conflicts")
                or result.get("status") in {"failed", "error", "partial"}):
            raise NativeBoundaryError("storage", "OpenViking write failed")

    def write(self, record, *, replace_existing=False):
        item = self._item(record, replace_existing)
        result = self.client.write(**item, wait=True, options=self.options)
        self._check_write(result)
        self._remember(record, item["uri"])
        return dict(operation="openviking.write", native_id=item["uri"], mode=item["mode"],
                    readback="openviking.read")

    def delete(self, key):
        from openviking_sdk.errors import NotFoundError

        uri = self.uris.pop(key)
        self.client.rm(uri, wait=True)
        try:
            self.client.stat(uri)
        except NotFoundError:
            del self.records[uri]
            return dict(operation="openviking.rm", native_id=uri, readback="openviking.stat absence")
        raise ValueError("Deleted OpenViking record still exists")

    def read(self, key):
        return self.client.read(self.uris[key])

    def find(self, query, kind, limit, *, score_threshold=0.0):
        result = self.client.find(query, target_uri=self.root + "/" + kind, limit=limit,
                                  options=dict(score_threshold=score_threshold))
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
