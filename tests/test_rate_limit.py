"""Offline transport tests. Do not send provider requests or sleep."""

import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
from email.utils import formatdate
from pathlib import Path
from unittest.mock import patch

from test_base import ROOT
from traceevo.cli import DEV_BASE, SLOW_TRANSPORT, dev_transport_revision, load_config
from traceevo.core import AgentTraceRecorder, Artifacts
from traceevo.models import MaaSClient, ModelError, rate_limit_details
from traceevo.runner import usage_from


def limited(code="ModelArts.81114", header="0"):
    data = json.dumps({"error_code": code, "error_msg": "PRIVATE_PROMPT", "extra": "secret"}).encode()
    return urllib.error.HTTPError(
        "https://example.org", 429, "slow", {"Retry-After": header}, io.BytesIO(data)
    )


class RateLimitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rec = AgentTraceRecorder(Path(tmp.name) / "trace", {}, Artifacts(tmp.name))
        self.addCleanup(self.rec.close)
        self.clock = 5000
        self.waits = []
        self.submitted = []
        self.cfg = dict(load_config(ROOT / "configs/base.json")[0]["chat"], **SLOW_TRANSPORT)
        self.messages = [{"role": "user", "content": "look around"}]

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.clock += seconds

    def chat(self, errors):
        def post(request, timeout):
            self.submitted.append(request.data)
            if errors:
                raise errors.pop(0)
            data = dict(
                model=self.cfg["model"], choices=[dict(finish_reason="stop", message={"content": "look"})]
            )
            return io.BytesIO(json.dumps(data).encode())

        client = MaaSClient(self.cfg, key="secret", opener=post, sleeper=self.sleep)
        with patch("traceevo.models.time.monotonic", side_effect=lambda: self.clock):
            return client.chat(self.messages, "task", self.rec)

    def test_retry_same_action_redacts_error_and_records_cost(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(self.chat([limited(header="85"), limited(), limited()]), "look")
        self.assertEqual(self.waits, [85, 120, 240])
        self.assertEqual(len(set(self.submitted)), 1)
        cost = usage_from(self.rec.events)
        self.assertEqual((cost["logical_calls"], cost["retry_attempts"], cost["response_count"]), (1, 3, 1))
        self.assertIn("tokens_per_minute", output.getvalue())
        for text in ("secret", "PRIVATE_PROMPT"):
            self.assertNotIn(text, output.getvalue() + str(self.rec.events))

    def test_retry_budget_is_bounded(self):
        with self.assertRaisesRegex(ModelError, "HTTP_429"):
            self.chat([limited("ModelArts.81101") for _ in range(5)])
        self.assertEqual(self.waits, [60, 120, 240, 480])
        self.assertFalse(self.rec.events[-1]["retry"])

    def test_no_shortened_wait_or_retries_for_quota(self):
        for error in (limited(header="901"), limited(code="insufficient_quota")):
            with self.assertRaisesRegex(ModelError, "HTTP_429"):
                self.chat([error])
        self.assertFalse(self.waits)
        self.assertEqual(len(self.submitted), 2)

    def test_http_date_and_unrecognized_code(self):
        with patch("traceevo.models.time.time", return_value=1000):
            info = rate_limit_details(limited("private", formatdate(1090, usegmt=True)))
        self.assertEqual(info["retry_after_s"], 90)
        self.assertIsNone(info["provider_code"])

    def test_other_revisions_are_rejected(self):
        dev_transport_revision("same", "same")
        with self.assertRaises(ValueError):
            dev_transport_revision("current", "unrelated")
        with patch("traceevo.cli.subprocess.check_output", side_effect=[DEV_BASE, "traceevo/runner.py"]):
            with self.assertRaises(ValueError):
                dev_transport_revision("changed", DEV_BASE)
