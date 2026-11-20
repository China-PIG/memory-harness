"""Native MemoChat topic summaries and dialog evidence, chat-only profile."""

from hashlib import sha256
from pathlib import Path

from memory_harness.core import Attribute, Unit
from memory_harness.records import ContextSeed
from .runtime import MemoChat, PROMPTS


class MemoChatSystem:
    name = "memochat"
    fused_stages = {
        "extract": "topic extraction during write",
        "organize": "topic storage during write",
        "index": "not applicable",
    }
    extraction_strategies = ("native", "window-v1")
    upstream_commit = "bdbe698f776d921ac791d1b07c0a7fc65a8bb4bb"

    def __init__(self, workspace, chat, *, extraction="native"):
        if extraction not in self.extraction_strategies:
            raise ValueError("Unknown MemoChat extraction strategy")
        self.path = Path(workspace) / "memo.json"
        self.runtime = MemoChat(
            state_path=str(self.path),
            chat=chat,
            retrieve_num=5,
            summary_trigger_chunks=10,
            keep_recent_chunks=2,
            max_topics_per_window=8,
            summary_chars=800,
            keyword_limit=8,
            topic_top_k=4,
            recent_top_k=2,
            dialogs_per_topic=4,
            llm_max_tokens=768,
            use_llm_topic_segmentation=extraction == "native",
        )

    def write(self, chunks):
        if self.path.exists():
            self.runtime.load()
        for chunk in chunks:
            self.runtime.add_chunk(chunk)
        self.runtime.save()

    def recall(self, query):
        self.runtime.load()
        # Capture the entire native candidate sequence before top_n is applied.
        result = self.runtime.retrieve(
            query.text,
            top_k=2 * self.runtime.memory_count() + len(self.runtime.recent_dialogs),
        )
        units = []
        for i, text in enumerate(result["combined_texts"]):
            key = sha256(text.encode()).hexdigest()[:16]
            units.append(
                Unit(
                    f"{key}-{i}", {Attribute.CONTENT: text}, {"native_position": i + 1}
                )
            )
        return units

    def seed(self, query):
        return ContextSeed(
            "Related Evidences and Recent Dialogs:\n",
            "\n\nUser Input: " + query.text,
            ({"role": "system", "content": PROMPTS["chatting"]["system"]},),
        )
