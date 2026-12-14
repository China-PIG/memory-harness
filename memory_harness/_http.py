"""JSON POST using system curl; pass credentials through stdin, not argv."""

import json
import subprocess


class HttpStatusError(RuntimeError):
    def __init__(self, status, body, retry_after=""):
        self.status, self.retry_after = status, retry_after
        super().__init__(f"HTTP {status}: {body[:800]}")


class MaaSRateLimitExhausted(Exception):
    """Pause a resumable run when Huawei MaaS stays rate limited."""


def post_json(endpoint, body, *, credential=None, timeout=120):
    headers = {"Content-Type": "application/json"}
    if credential:
        headers["Authorization"] = "Bearer " + credential
    lines = [f"header = {json.dumps(k + ': ' + v)}" for k, v in headers.items()]
    lines.append("data-binary = " + json.dumps(json.dumps(body)))
    proc = subprocess.run(
        [
            "curl",
            "--disable",
            "--silent",
            "--show-error",
            "--max-time",
            str(timeout),
            "--write-out",
            "\n%{http_code}\n%header{retry-after}",
            "--config",
            "-",
            "--url",
            endpoint,
        ],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip())
    raw, status, retry_after = proc.stdout.rsplit("\n", 2)
    status = int(status)
    if not 200 <= status < 300:
        raise HttpStatusError(status, raw, retry_after)
    return json.loads(raw)
