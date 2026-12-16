"""MaaS V2 chat and BGE-M3 HTTP clients; no hidden reasoning, no key in traces."""

import json
import math
import os
import re
import socket
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from .core import new_id


class ModelError(RuntimeError):
    pass


def rate_limit_details(error):
    """Keep classified metadata only. Provider error bodies can echo prompts and credentials."""
    header = (error.headers or {}).get("Retry-After")
    try:
        seconds = float(header)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(header).timestamp() - time.time() if header else 0
        except (TypeError, ValueError, OverflowError, OSError):
            seconds = 0
    seconds = max(0, math.ceil(seconds)) if math.isfinite(seconds) else 0
    try:
        body = json.loads(error.read(16384))
    except (ValueError, OSError, AttributeError):
        body = {}
    body = body if isinstance(body, dict) else {}
    inner = body.get("error")
    inner = inner if isinstance(inner, dict) else {}
    code = str(body.get("error_code") or inner.get("code") or body.get("code") or "")
    if not re.fullmatch(r"(?:ModelArts|APIG)\.\d{3,8}|insufficient_quota|rate_limit_exceeded", code):
        code = None
    reason = {
        "ModelArts.81101": "request_rate",
        "ModelArts.81114": "tokens_per_minute",
        "ModelArts.81111": "traffic_spike",
        "ModelArts.81116": "scaling_protection",
        "insufficient_quota": "insufficient_quota",
        "rate_limit_exceeded": "rate_limit",
    }.get(code, "unknown")
    return dict(provider_code=code, limit_reason=reason, retry_after_s=seconds)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def validate_vectors(vectors, n, dimensions):
    if not isinstance(vectors, list) or len(vectors) != n:
        raise ValueError("embedding count mismatch")
    for v in vectors:
        if (
            not isinstance(v, list)
            or len(v) != dimensions
            or not all(type(x) in (float, int) and math.isfinite(x) for x in v)
            or not math.hypot(*v)
        ):
            raise ValueError("invalid embedding vector")
    return vectors


class MaaSClient:
    def __init__(self, config, *, key=None, opener=None, sleeper=time.sleep):
        self.config = config
        self.key = key if key is not None else os.environ.get(config["api_key_env"], "")
        self.key = self.key.strip()
        if not self.key:
            raise ValueError("missing API key environment variable: " + config["api_key_env"])
        self.opener = opener or urllib.request.build_opener(NoRedirect()).open
        self.sleep = sleeper
        self.last = 0
        for k in ("endpoint",):
            u = urlsplit(config[k])
            if (
                u.scheme != "https"
                or not u.hostname
                or not (
                    u.hostname == "api.modelarts-maas.com"
                    or (u.hostname.startswith("api-") and u.hostname.endswith(".modelarts-maas.com"))
                )
                or u.username
                or u.password
                or u.query
                or u.fragment
            ):
                raise ValueError("unapproved MaaS endpoint")

    def _send(self, body, role, rec):
        cfg = self.config
        logical = new_id()
        last_error = None
        for attempt in range(1, cfg["max_attempts"] + 1):
            delay = cfg["min_interval_s"] - (time.monotonic() - self.last)
            if delay > 0:
                self.sleep(delay)
            call_id = new_id()
            start = time.monotonic()
            self.last = start
            rec.emit(
                "model_request",
                call_id=call_id,
                logical_call_id=logical,
                attempt=attempt,
                role=role,
                endpoint=cfg["endpoint"],
                request=body,
            )
            req = urllib.request.Request(
                cfg["endpoint"],
                data=json.dumps(body, ensure_ascii=False).encode(),
                headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with self.opener(req, timeout=cfg["timeout_s"]) as response:
                    data = json.loads(response.read())
                usage = data.get("usage") or {}
                safe_usage = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
                details = usage.get("completion_tokens_details") or {}
                safe_usage["reasoning_tokens"] = details.get("reasoning_tokens")
                event = dict(
                    call_id=call_id,
                    logical_call_id=logical,
                    attempt=attempt,
                    role=role,
                    actual_model=data.get("model"),
                    provider_request_id=data.get("id"),
                    usage=safe_usage,
                    latency_ms=round((time.monotonic() - start) * 1000, 2),
                )
                if "choices" in data:
                    c = data["choices"][0]
                    event.update(
                        finish_reason=c.get("finish_reason"), content=c.get("message", {}).get("content")
                    )
                rec.emit("model_response", **event)
                if data.get("model") != cfg["model"]:
                    raise ModelError("response model mismatch")
                return data
            except urllib.error.HTTPError as e:
                last_error = f"HTTP_{e.code}"
                details = {}
                retry = False
                if e.code == 429:
                    details = rate_limit_details(e)
                    wait = max(cfg["retry_delay_s"] * 2 ** (attempt - 1), details["retry_after_s"])
                    retry = (
                        attempt < cfg["max_attempts"]
                        and wait <= cfg["max_retry_wait_s"]
                        and details["limit_reason"] != "insufficient_quota"
                    )
                    details["wait_s"] = wait if retry else None
                    action = f"wait={wait}s" if retry else "stopped"
                    print(
                        f"HTTP_429 {role} attempt={attempt}/{cfg['max_attempts']} "
                        f"code={details['provider_code'] or 'unknown'} reason={details['limit_reason']} "
                        f"retry_after={details['retry_after_s']}s {action}",
                        flush=True,
                    )
                e.close()
                rec.emit(
                    "model_error",
                    call_id=call_id,
                    logical_call_id=logical,
                    attempt=attempt,
                    role=role,
                    error_type=last_error,
                    retry=retry,
                    **details,
                    usage=None,
                    latency_ms=round((time.monotonic() - start) * 1000, 2),
                )
                if retry:
                    self.sleep(wait)
                    continue
                raise ModelError(last_error) from None
            except ModelError:
                raise
            except Exception as e:
                last_error = "timeout" if isinstance(e, (TimeoutError, socket.timeout)) else type(e).__name__
                rec.emit(
                    "model_error",
                    call_id=call_id,
                    logical_call_id=logical,
                    attempt=attempt,
                    role=role,
                    error_type=last_error,
                    retry=False,
                    usage=None,
                    latency_ms=round((time.monotonic() - start) * 1000, 2),
                )
                raise ModelError(last_error) from None
        raise ModelError(last_error or "request failed")

    def chat(self, messages, role, rec):
        cfg = self.config
        body = dict(
            model=cfg["model"],
            messages=messages,
            stream=False,
            temperature=cfg["temperature"],
            max_completion_tokens=cfg["max_completion_tokens"],
            thinking={"type": cfg["thinking"]},
        )
        d = self._send(body, role, rec)
        c = d["choices"][0]
        text = c["message"].get("content")
        if c.get("finish_reason") != "stop" or not isinstance(text, str) or not text.strip():
            raise ModelError("invalid or truncated final output")
        return text

    def embed(self, texts, rec):
        if not texts:
            return []
        allvec = []
        # Single string requests avoid provider aggregate batch limits. Cache handles repeated text.
        for text in texts:
            d = self._send(
                dict(model=self.config["model"], input=[text], encoding_format="float"), "embedding", rec
            )
            items = sorted(d["data"], key=lambda x: x["index"])
            if [x["index"] for x in items] != [0]:
                raise ModelError("embedding index mismatch")
            allvec.extend(validate_vectors([x["embedding"] for x in items], 1, self.config["dimensions"]))
        return allvec
