"""Role-local HTTP transports. Credentials never enter configuration or call traces."""

from __future__ import annotations
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
import json
from time import monotonic
from uuid import uuid4
from ._http import MaaSRateLimitExhausted, post_json
from .records import usage


@dataclass(frozen=True)
class ModelConfig:
    model: str
    endpoint: str
    protocol: str
    temperature: float = 0
    max_tokens: int = 768
    timeout: float = 120
    seed: int | None = None


class ChatModel:
    available = True

    def __init__(self, config, role, credential=None):
        self.config, self.role, self._key = config, role, credential
        self.calls = []

    def with_seed(self, seed):
        """Share the role's call ledger across repetitions and bind this request's seed."""
        model = copy(self)
        model.config = replace(self.config, seed=seed)
        return model

    def _prepare_request(self, body):
        return body

    def _send(self, body, event):
        return post_json(self.config.endpoint, body, credential=self._key, timeout=self.config.timeout)

    def invoke(self, payload, *, temperature=None, max_tokens=None):
        cfg = self.config
        temp = cfg.temperature if temperature is None else temperature
        limit = cfg.max_tokens if max_tokens is None else max_tokens
        body = dict(deepcopy(payload), model=cfg.model, stream=False)
        if cfg.protocol == "ollama":
            body.update(
                think=False,
                options=dict(temperature=temp, num_predict=limit, num_ctx=32768),
            )
            if cfg.seed is not None:
                body["options"]["seed"] = cfg.seed
        elif cfg.protocol == "openai":
            body.update(temperature=temp, max_tokens=limit)
            if cfg.seed is not None:
                body["seed"] = cfg.seed
        else:
            raise ValueError("Unknown chat protocol")
        body = self._prepare_request(body)
        event = dict(
            id=str(uuid4()),
            role=self.role,
            config=asdict(cfg),
            request=body,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            model_calls=1,
            model_retries=0,
            coverage="partial",
        )
        self.calls.append(event)
        start = monotonic()
        try:
            data = self._send(body, event)
            if cfg.protocol == "ollama":
                message, stop = data["message"], data.get("done_reason")
                a, b = data.get("prompt_eval_count"), data.get("eval_count")
                total = a + b if a is not None and b is not None else None
            else:
                choice = data["choices"][0]
                message, stop = choice["message"], choice.get("finish_reason")
                usage = data.get("usage", {})
                a, b, total = (
                    usage.get(k)
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                )
            event.update(
                input_tokens=a,
                output_tokens=b,
                total_tokens=total,
                response=message.get("content"),
                tool_calls=message.get("tool_calls", []),
                actual_model=data.get("model"),
                finish_reason=stop,
                coverage="complete" if None not in (a, b, total) else "partial",
            )
            if cfg.protocol == "openai":
                event["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            return {
                k: v
                for k, v in message.items()
                if k in {"role", "content", "tool_calls"}
            }
        except Exception as e:
            event["error"] = str(e)
            raise
        finally:
            event["wall_clock_ms"] = round((monotonic() - start) * 1000, 2)

    def complete(self, messages, **options):
        message = self.invoke({"messages": messages}, **options)
        if (
            not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError("Model returned empty content")
        return message["content"].strip()


class HttpAgentClient:
    """Execute task tools against the supplied branch session, capturing each model input."""

    def __init__(self, model, max_calls=4, *, max_tools=None, wall_time_s=None):
        self.max_tools, self.wall_time_s = max_tools, wall_time_s
        self.model, self.max_calls = model, max_calls

    def run(self, context, session, pair_key, arm):
        start, offset = monotonic(), len(self.model.calls)
        payload, events = deepcopy(context.payload), []
        trace = dict(
            trace_id=str(uuid4()),
            pair_key=pair_key,
            arm=arm,
            events=events,
            execution_config=asdict(self.model.config),
            max_calls=self.max_calls,
            budgets=dict(
                model_calls=self.max_calls,
                tool_calls=self.max_tools,
                wall_time_s=self.wall_time_s,
            ),
        )

        def emit(kind, **data):
            events.append(
                dict(
                    sequence=len(events),
                    time_ms=round((monotonic() - start) * 1000, 2),
                    type=kind,
                    **deepcopy(data),
                )
            )

        try:
            emit("context_accepted", payload=payload)
            for _ in range(self.max_calls):
                if (
                    self.wall_time_s is not None
                    and monotonic() - start >= self.wall_time_s
                ):
                    raise TimeoutError("Task wall time budget exhausted")
                emit("model_input", payload=payload)
                msg = self.model.invoke(payload)
                if (
                    self.wall_time_s is not None
                    and monotonic() - start > self.wall_time_s
                ):
                    raise TimeoutError("Task wall time budget exhausted")
                if not msg.get("tool_calls"):
                    if (
                        not isinstance(msg.get("content"), str)
                        or not msg["content"].strip()
                    ):
                        raise ValueError("Empty task answer")
                    trace.update(answer=msg["content"], status="completed")
                    emit("completed", answer=trace["answer"])
                    break
                payload["messages"].append(msg)
                for call in msg["tool_calls"]:
                    if (
                        self.max_tools is not None
                        and sum(e["type"] == "tool_call" for e in events)
                        >= self.max_tools
                    ):
                        raise ValueError("Tool call budget exhausted")
                    fn = call["function"]
                    args = fn["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    emit("tool_call", name=fn["name"], arguments=args)
                    try:
                        result = session.execute(fn["name"], args)
                    except Exception as e:
                        emit("tool_error", name=fn["name"], error=str(e))
                        raise
                    emit("tool_result", name=fn["name"], result=result)
                    reply = dict(
                        role="tool", content=json.dumps(result), tool_name=fn["name"]
                    )
                    if "id" in call:
                        reply["tool_call_id"] = call["id"]
                    payload["messages"].append(reply)
            else:
                raise RuntimeError("Task request budget exhausted")
        except MaaSRateLimitExhausted:
            raise
        except Exception as e:
            emit("failed", error=str(e))
            trace.update(status="agent_error", error=str(e))
        trace.update(
            calls=deepcopy(self.model.calls[offset:]),
            business_state=deepcopy(session.state),
            wall_clock_ms=round((monotonic() - start) * 1000, 2),
        )
        trace["usage"] = usage(
            trace["calls"], events, wall_clock_ms=trace["wall_clock_ms"]
        )
        return trace


class ExistingRunnerAgentClient:
    """Bridge a task runner that emits actual model inputs and branch-local tool events."""

    def __init__(self, runner, execution_config):
        self.runner, self.execution_config = runner, deepcopy(execution_config)

    def run(self, context, session, pair_key, arm):
        started, events = monotonic(), []

        def emit(kind, **payload):
            events.append(
                dict(
                    sequence=len(events),
                    time_ms=(monotonic() - started) * 1000,
                    type=kind,
                    **deepcopy(payload),
                )
            )

        emit("context_accepted", payload=context.payload)
        trace = dict(
            trace_id=str(uuid4()),
            pair_key=pair_key,
            arm=arm,
            events=events,
            execution_config=deepcopy(self.execution_config),
            max_calls=self.execution_config.get("max_calls"),
        )
        try:
            result = self.runner(deepcopy(context.payload), session, emit)
            trace.update(result)
            emit(
                "completed" if result["status"] == "completed" else "failed",
                answer=result.get("answer"),
            )
        except Exception as e:
            emit("failed", error=str(e))
            trace.update(status="agent_error", error=str(e))
        trace.setdefault("calls", [])
        trace.update(
            business_state=deepcopy(session.state),
            wall_clock_ms=(monotonic() - started) * 1000,
        )
        return trace
