import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from memory_harness import benchmark_memagent as candidate


class SelectiveMemAgentTest(unittest.TestCase):
    def test_native_store_is_complete_and_only_reads_are_filtered_chronologically(self):
        history = [f"Session {i}\nuser: Topic {i}" for i in range(14)]
        history[-1] += "\nuser: The atlas is orange."
        selected = candidate.selected_indices(history, "What color is the atlas?")
        self.assertEqual(selected, sorted(selected))
        self.assertIn(13, selected)
        self.assertEqual(len(selected), 8)
        self.assertEqual(candidate.selected_indices(history, "zzzz"), list(range(14)))
        self.assertEqual(candidate.selected_indices(history[:3], "atlas"), [0, 1, 2])

    def test_frozen_entry_runs_with_plain_native_prompt_and_restores_without_calls(self):
        settings = dict(rank="native", recall=candidate.VERSION, top_n=5, memory_chars=12000,
                        extraction="native", context_strategy="plain-fields-v1")
        model = dict(model="local-fixture", endpoint="http://fixture.invalid/v1/chat/completions",
                     protocol="openai", temperature=0, max_tokens=100, timeout=2)
        cfg = dict(memory_chat=model, task=model, task_calls=1, max_attempts=2)
        history = [f"Session {i}\nuser: Topic {i}" for i in range(14)]
        history[11] += " The atlas is orange."
        case = dict(id="synthetic", benchmark="longmemeval", category="test",
                    group="dev:fixture", split="dev", question="What color is the atlas?", history=history)
        def reply(endpoint, payload, **kwargs):
            content = payload["messages"][-1]["content"]
            value = "Therefore, the answer is orange." if "Your answer:" in content else "retained"
            return dict(model="local-fixture", choices=[dict(message={"role": "assistant", "content": value},
                        finish_reason="stop")], usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        with TemporaryDirectory() as tmp, patch("memory_harness.agents.post_json", side_effect=reply) as http:
            root = Path(tmp)
            first = candidate.predict(root, case, "memagent", cfg, settings, 42, "candidate")
            again = candidate.predict(root, case, "memagent", cfg, settings, 42, "candidate")
            self.assertEqual(first, again)
            self.assertEqual(http.call_count, 9)
            captured = json.loads((root / "capture.json").read_text())
            with gzip.open(root / captured["trace"], "rt") as f:
                raw = json.load(f)
            indexes = raw["process"]["selected_indices"]
            self.assertEqual(raw["process"]["total_sessions"], len(history))
            self.assertEqual([c["request"]["messages"][0]["content"].split("<section>\n")[1].split("\n</section>")[0]
                              for c in raw["calls"]], [history[i] for i in indexes])
            self.assertEqual(raw["process"]["store_ref"], candidate.ref(json.dumps(history, ensure_ascii=False)))
