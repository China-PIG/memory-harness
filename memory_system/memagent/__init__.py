"""MemoryData's query-conditioned recurrent reader on pre-segmented history."""

from pathlib import Path
import json

from .prompt import FINAL_ANSWER_TEMPLATE, NO_MEMORY, UPDATE_MEMORY_TEMPLATE
from memory_harness.core import Attribute, Unit
from memory_harness.records import ContextSeed


class MemAgent:
    name = "memagent"
    fused_stages = {
        "extract": "query-conditioned recurrent recall",
        "index": "not applicable",
    }
    upstream_commit = "bdbe698f776d921ac791d1b07c0a7fc65a8bb4bb"

    def __init__(self, workspace, chat):
        self.path = Path(workspace) / "chunks.json"
        self.chat = chat

    def write(self, chunks):
        previous = json.loads(self.path.read_text()) if self.path.exists() else []
        self.path.write_text(json.dumps(previous + list(chunks), ensure_ascii=False))

    def recall(self, query):
        memory = NO_MEMORY
        chunks = json.loads(self.path.read_text())
        for chunk in chunks:
            text = UPDATE_MEMORY_TEMPLATE.format(
                prompt=query.text, memory=memory, chunk=chunk
            )
            memory = self.chat.complete([{"role": "user", "content": text}])
        return (
            [
                Unit(
                    "working-memory",
                    {Attribute.CONTENT: memory},
                    {"chunk_count": len(chunks)},
                )
            ]
            if chunks
            else []
        )

    def seed(self, query):
        before, after = FINAL_ANSWER_TEMPLATE.split("{memory}")
        return ContextSeed(before.format(prompt=query.text), after)
