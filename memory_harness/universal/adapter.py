"""Shared discovery, operation binding and explicit lifecycle decisions."""

from dataclasses import replace

from ..core import Attribute, Kind, Operation, OperationResult, Scope, Status, observed_labels
from ..records import ref
from .contracts import Feature, Manifest, Support, SystemOperation, SystemResult


class NativeAdapter:
    sdk_version = None
    storage_api = "versioned repository records"
    retrieval_api = "repository retriever"
    content_apis = {}
    system_apis = {}
    version_api = None
    async_api = None
    system_parameters = {}

    def _discover_apis(self):
        return set(self.content_apis.values()) | set(self.system_apis.values())

    def discover_capabilities(self):
        discovered = self._discover_apis()
        checks = getattr(self, "_verified", {})
        def feature(key, api, *, constraint="", active=True):
            status = checks.get(key, (Support.UNVERIFIED if active and api else Support.UNSUPPORTED, ""))
            return Feature(status[0], api or "", "sdk-introspection" if self.sdk_version and api else "adapter",
                           constraint, status[1])

        features = {}
        for kind in Kind:
            key = f"content.{kind}" if kind in (Kind.ADD, Kind.UPDATE, Kind.DELETE) else f"structural.{kind}"
            api = self.content_apis.get(kind)
            features[key] = feature(key, api, constraint="experiment-owned experience only",
                                    active=api in discovered)
        for key in ("retrieval", "ranking", "index", "organization", "extraction", "storage"):
            api = self.system_apis.get(key)
            features[f"system.{key}"] = feature(f"system.{key}", api, active=api in discovered)
        for key, api in {
            "storage": self.storage_api, "retrieval": self.retrieval_api,
            "ranking": self.retrieval_api, "observability": "adapter boundary events",
            "versioning.snapshot": self.version_api, "versioning.restore": self.version_api,
            "isolation": self.version_api or "isolated immutable logical state",
            "transaction.commit": "validated version selection",
            "transaction.rollback": "restore prior version",
            "async.index": self.async_api, "versioning.provider_snapshot": None,
        }.items():
            features[key] = feature(key, api, constraint=self.capabilities.replay_scope if key.startswith(
                ("versioning", "isolation", "transaction")) else "")
        return Manifest({"system": self.capabilities.system, "version": self.capabilities.version,
                         "sdk_version": self.sdk_version}, features)

    def verified(self, key, evidence):
        if not hasattr(self, "_verified"):
            self._verified = {}
        self._verified[key] = (Support.SUPPORTED, evidence)

    def read_state(self, version):
        return version.state

    def snapshot(self, version):
        return version

    def restore(self, version):
        return version

    def commit(self, candidate):
        result = self.restore(candidate)
        self.verified("transaction.commit", "selected immutable repository version")
        return result

    def rollback(self, previous, candidate):
        result = self.restore(previous)
        self.verified("transaction.rollback", "restored immutable repository version")
        return result

    def system_options(self, version, category, isolation_key):
        feature = self.discover_capabilities().features.get(f"system.{category}")
        if feature is None or feature.status == Support.UNSUPPORTED:
            return ()
        return tuple(SystemOperation(category, name, value, ref(version), isolation_key)
                     for name, (kind, values) in self.system_parameters.items()
                     if kind == category
                     for value in values
                     if value != (version.configuration or {}).get(name, self.default_parameter(name)))

    def default_parameter(self, name):
        raise ValueError(f"Missing native default for {name}")

    def _system_candidate(self, version, operation, configuration):
        return replace(version, configuration=configuration)

    def _verify_system_effect(self, version, task, query, observed, operation, before):
        return dict(retrieved_ids=[u.id for u in observed.units])

    def apply_system_operation(self, version, operation, task=None):
        setting = self.system_parameters.get(operation.parameter)
        feature = self.discover_capabilities().features.get(f"system.{operation.category}")
        if setting is None or setting[0] != operation.category or feature is None or feature.status == Support.UNSUPPORTED:
            return version, SystemResult(Status.UNSUPPORTED, operation, detail="Native system operation unavailable")
        try:
            if operation.base_ref != ref(version):
                raise ValueError("Stale configuration")
            if not any(type(operation.value) is type(value) and operation.value == value for value in setting[1]):
                raise ValueError("Parameter value outside verified adapter domain")
            before = (version.configuration or {}).get(operation.parameter, self.default_parameter(operation.parameter))
            if before == operation.value or task is None:
                raise ValueError("Require a changed setting and an observable probe task")
            config = {**(version.configuration or {}), operation.parameter: operation.value}
            candidate = self._system_candidate(version, operation, config)
            from ..records import Query
            try:
                query = Query(task.id, task.question)
                observed = self.observe(candidate, task, query)
                effect = next((event for event in observed.events
                               if event.get("native_settings", {}).get(operation.parameter) == operation.value), None)
                if effect is None:
                    raise ValueError("Native trace did not verify the requested parameter")
                probe = self._verify_system_effect(version, task, query, observed, operation, before)
            except (ValueError, RuntimeError, OSError, KeyError):
                self.rollback(version, candidate)
                raise
            self.verified(f"system.{operation.category}", f"observed {self.system_apis[operation.category]}")
            return candidate, SystemResult(Status.APPLIED, operation, before, operation.value,
                dict(api=self.system_apis[operation.category], trace=effect, probe=probe, configuration_ref=ref(config)))
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            return version, SystemResult(Status.FAILED, operation, detail=str(exc))

    def apply_operation(self, version, task, proposal):
        op = proposal.operation
        if op.scope != Scope.UNIT or op.kind not in self.content_apis:
            return version, OperationResult(Status.UNSUPPORTED, op, detail="Native operation or scope unavailable")
        if self.discover_capabilities().features[f"content.{op.kind}"].status == Support.UNSUPPORTED:
            return version, OperationResult(Status.UNSUPPORTED, op, detail="Native API unavailable")
        try:
            if proposal.base_ref != ref(version):
                raise ValueError("Stale version")
            if len(op.targets) != 1 or set(op.values) != ({Attribute.CONTENT} if op.kind != Kind.DELETE else set()):
                raise ValueError("Expected a single unit and exactly the allowed fields")
            after, receipt = self._apply_content(version, task, proposal)
            result = OperationResult(Status.APPLIED, op, version.state, after.state,
                                     observed_labels(op, version.state, after.state), native=receipt)
            self.verified(f"content.{op.kind}", receipt.get("readback", "versioned native record delta"))
            return after, result
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            return version, OperationResult(Status.FAILED, op, detail=str(exc))
