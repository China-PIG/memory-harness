"""JSON POST using system curl; pass credentials through stdin, not argv."""

import json
import subprocess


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
            "\n%{http_code}",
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
    raw, status = proc.stdout.rsplit("\n", 1)
    if not status.startswith("2"):
        raise RuntimeError(f"HTTP {status}: {raw[:800]}")
    return json.loads(raw)
