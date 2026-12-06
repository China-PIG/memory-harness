"""Pace dispatch to Huawei's BGE endpoint across local experiment processes."""

from contextlib import contextmanager
import fcntl
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import subprocess
from threading import Lock
from time import monotonic_ns, sleep
from urllib.parse import urlsplit, urlunsplit

from memory_system.reasoningbank import retrieval


_guard = Lock()
_intervals = {}
_original = None
_installed = None


class BgeRateLimitExhausted(Exception):
    """Pause a study that can resume after the embedding service recovers."""


class RetryingBge:
    """Retry Huawei BGE quota responses through the shared dispatch ledger."""

    def __init__(self, backend):
        self.backend = backend
        self.endpoint, self.model = backend.endpoint, backend.model
        self.calls = backend.calls

    def embed(self, texts):
        if (self.endpoint, self.model) != (retrieval.BgeConfig.endpoint, retrieval.BgeConfig.model):
            return self.backend.embed(texts)

        with bge_pacing():
            for attempt in range(1, 4):
                try:
                    return self.backend.embed(texts)
                except RuntimeError as exc:
                    if not _cooldown_ns(exc):
                        raise
                    if attempt == 3:
                        raise BgeRateLimitExhausted(
                            "Huawei BGE returned HTTP 429 on all three attempts. "
                            "Rerun the same command and output directory to resume."
                        ) from exc


def verify_ollama_model(endpoint, model, expected_digest, timeout):
    url = urlsplit(endpoint)
    tags_url = urlunsplit((url.scheme, url.netloc, "/api/tags", "", ""))
    tags = subprocess.check_output(
        ["curl", "--disable", "--fail", "--silent", "--show-error", "--max-time", str(timeout), "--url", tags_url],
        text=True, stderr=subprocess.DEVNULL,
    )
    matches = [entry["digest"] for entry in json.loads(tags)["models"] if entry["name"] == model]
    if len(matches) != 1 or not matches[0] or expected_digest and matches[0] != expected_digest:
        raise ValueError("Ollama model digest mismatch or tag unavailable")
    return matches[0]


def _state_path():
    return Path.home() / ".cache" / "memory-harness" / "huawei-bge-request.lock"


@contextmanager
def _locked_ledger(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR, 0o600), "r+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        yield ledger


def _write(ledger, last, interval, cooldown_until):
    ledger.seek(0)
    ledger.write(f"{last} {interval} {cooldown_until}\n")
    ledger.truncate()
    ledger.flush()


def _read(ledger, now, interval_ns):
    fields = ledger.read(128).split()
    # Accept the previous two-column ledger. A different boot or incomplete state
    # starts a fresh interval before admitting a request.
    if len(fields) in (2, 3) and all(field.isdecimal() for field in fields):
        last, previous_interval = map(int, fields[:2])
        if last <= now:
            return last, previous_interval, int(fields[2]) if len(fields) == 3 else 0
    _write(ledger, now, interval_ns, 0)
    return now, interval_ns, 0


def _await_slot(path, interval_ns):
    while True:
        with _locked_ledger(path) as ledger:
            now = monotonic_ns()
            last, previous_interval, cooldown_until = _read(ledger, now, interval_ns)
            due = max(last + max(previous_interval, interval_ns), cooldown_until)
            if now >= due:
                _write(ledger, now, interval_ns, 0)
                return
        # Other processes can extend the deadline immediately on receiving a 429.
        # Re-read it after waking, before granting any waiting request.
        sleep((due - now) / 1_000_000_000)


def _apply_cooldown(path, interval_ns, delay_ns):
    with _locked_ledger(path) as ledger:
        now = monotonic_ns()
        last, previous_interval, existing = _read(ledger, now, interval_ns)
        _write(ledger, last, previous_interval, max(existing, now + delay_ns))


def _cooldown_ns(error):
    text = str(error).lower()
    if not text.startswith("http 429:"):
        return 0
    if re.search(r"(?:per\s+|/)min(?:ute)?\b|\brpm\b", text):
        return 65_000_000_000
    if re.search(r"(?:per\s+|/)s(?:ec(?:ond)?)?\b|\bqps\b", text):
        return 2_000_000_000
    # Huawei sometimes omits the quota period in the response. Reserve the
    # longer known cooldown in that case.
    return 65_000_000_000


def _paced(backend):
    def send(endpoint, body, **kwargs):
        if endpoint != retrieval.BgeConfig.endpoint or body.get("model") != retrieval.BgeConfig.model:
            return backend(endpoint, body, **kwargs)
        with _guard:
            interval_ns = max(_intervals.values(), default=1_100_000_000)
        path = _state_path()
        _await_slot(path, interval_ns)
        try:
            return backend(endpoint, body, **kwargs)
        except RuntimeError as exc:
            delay_ns = _cooldown_ns(exc)
            if delay_ns:
                _apply_cooldown(path, interval_ns, delay_ns)
            raise

    return send


@contextmanager
def bge_pacing(root=None, interval=1.1):
    """Use at CLI run scope. All roots share the user-level Huawei dispatch limit."""
    global _original, _installed
    if (
        not isinstance(interval, (int, float))
        or isinstance(interval, bool)
        or not isfinite(interval)
        or interval < 0.5
    ):
        raise ValueError("BGE pacing requires a finite interval of at least 0.5 seconds")
    token = object()
    with _guard:
        if not _intervals:
            _original = retrieval.post_json
            _installed = _paced(_original)
            retrieval.post_json = _installed
        _intervals[token] = ceil(interval * 1_000_000_000)
    try:
        yield
    finally:
        with _guard:
            del _intervals[token]
            if not _intervals:
                if retrieval.post_json is _installed:
                    retrieval.post_json = _original
                _installed = _original = None
