"""Role-local credentials/options and local embedding endpoints for server studies."""

from copy import deepcopy
from dataclasses import replace
import os
from urllib.parse import urlsplit

from .agents import ChatModel, ModelConfig
from .benchmark_transport import maas_chat_interval_ns, retry_maas_chat
from .credentials import read_key
from memory_system.reasoningbank.retrieval import BgeConfig, BgeM3


def credential(config):
    name = config.get("api_key_env")
    if name is not None:
        if not isinstance(name, str) or not name or not name.replace("_", "a").isalnum():
            raise ValueError("api_key_env must name an environment variable")
        key = os.environ.get(name, "").strip()
        if not key:
            raise ValueError(f"Missing credential environment variable: {name}")
        return key
    endpoint = urlsplit(config["endpoint"])
    if (endpoint.scheme, endpoint.netloc) == ("https", "api.modelarts-maas.com"):
        return read_key(interactive=False)
    return None


class ServerChatModel(ChatModel):
    def __init__(self, config, role, key, options):
        super().__init__(config, role, key)
        self.request_options = deepcopy(options)
        endpoint = urlsplit(config.endpoint)
        maas_chat = (config.protocol == "openai" and
                     (endpoint.scheme, endpoint.netloc) == ("https", "api.modelarts-maas.com") and
                     endpoint.path.endswith("/chat/completions"))
        self.maas_interval_ns = maas_chat_interval_ns() if maas_chat else None
        self.maas_deepseek_v2 = (maas_chat and endpoint.path == "/v2/chat/completions" and
                                 config.model.lower().startswith(("deepseek", "dpsk")))

    def invoke(self, payload, **options):
        if self.request_options.keys() & payload.keys():
            raise ValueError("Request options overlap the supplied payload")
        return super().invoke(dict(deepcopy(payload), **self.request_options), **options)

    def _prepare_request(self, body):
        if self.maas_deepseek_v2:
            body.pop("seed", None)
            body["max_completion_tokens"] = body.pop("max_tokens")
            template = body.pop("chat_template_kwargs", {})
            if "enable_thinking" in template:
                body.setdefault("thinking", {"type": "enabled" if template["enable_thinking"] else "disabled"})
        return body

    def _send(self, body, event):
        if self.maas_interval_ns is not None:
            return retry_maas_chat(super()._send, body, event, self.maas_interval_ns)
        return super()._send(body, event)


def make_chat(config, role, seed):
    from .model_output import retry_policy

    values = deepcopy(config)
    options = values.pop("request_options", {})
    output_retry = retry_policy(values.pop("output_retry", None))
    if not isinstance(options, dict) or set(options) - {"chat_template_kwargs", "reasoning_effort", "response_format", "thinking"}:
        raise ValueError("Unsupported server request options")
    values.pop("api_key_env", None)
    cfg = replace(ModelConfig(**values), seed=seed)
    if output_retry["attempts"] > 1 and output_retry["max_tokens"] < cfg.max_tokens:
        raise ValueError("Retry ceiling cannot be smaller than the initial output budget")
    if options and cfg.protocol != "openai":
        raise ValueError("Server request options require the openai protocol")
    model = ServerChatModel(cfg, role, credential(config), options)
    model.output_retry = output_retry
    return model


class OpenAIEmbedder(BgeM3):
    """Reuse the native vector validation and retrieval cache, with a configured service."""
    def __init__(self, config):
        self.model, self.endpoint = config["model"], config["endpoint"]
        self.dimensions, self.timeout = config.get("dimensions", 1024), config.get("timeout", 120)
        if type(self.dimensions) is not int or self.dimensions < 1:
            raise ValueError("Embedding dimensions must be positive")
        self._key, self.calls = credential(config), []


def make_embedder(config=None):
    if not config or config.get("provider", "maas") == "maas":
        if config:
            expected = dict(model=BgeConfig.model, endpoint=BgeConfig.endpoint, dimensions=BgeConfig.dimensions)
            if any(key in config and config[key] != value for key, value in expected.items()):
                raise ValueError("Use provider=openai for a custom embedding service")
        return BgeM3(read_key(interactive=False), BgeConfig(timeout=(config or {}).get("timeout", 120)))
    if config["provider"] != "openai":
        raise ValueError("Unknown embedding provider")
    return OpenAIEmbedder(config)
