"""Memory-system integrations and clients for the shared pipeline."""

from memory_harness.agents import ChatModel
from memory_harness.credentials import read_key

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
        return BgeM3(credential or read_key(interactive=False), config)
    return ChatModel(config, "memory_pipeline")
