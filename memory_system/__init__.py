"""Memory-system integrations and clients for the shared pipeline."""

import os

from memory_harness.agents import ChatModel

from .memagent import MemAgent
from .memochat import MemoChatSystem
from .reasoningbank import ReasoningBankSystem
from .reasoningbank.retrieval import BgeConfig, BgeM3

SYSTEMS = {
    "memagent": MemAgent,
    "memochat": MemoChatSystem,
    "reasoningbank": ReasoningBankSystem,
}


def memory_client(config, credential=None):
    if isinstance(config, BgeConfig):
        return BgeM3(credential or os.environ.get("MAAS_API_KEY"), config)
    return ChatModel(config, "memory_pipeline")
