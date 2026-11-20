"""Replay the captured replies against today's code and check every outbound request."""

from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase, mock

from memory_harness.agents import ChatModel
from memory_harness.cli import DEEPSEEK, QWEN, run_pipeline
from memory_harness.records import ref


class RecordingTests(TestCase):
    def test_live_recordings_still_match_pipeline(self):
        for name in ("memagent", "memochat"):
            with self.subTest(system=name):
                record = json.loads(
                    (
                        Path(__file__).resolve().parents[1]
                        / "runs"
                        / "review-001"
                        / f"{name}.json"
                    ).read_text()
                )
                models = [
                    ChatModel(QWEN, "memory_pipeline"),
                    ChatModel(DEEPSEEK, "decision"),
                    ChatModel(QWEN, "task"),
                ]
                queues = {
                    role: list(calls)
                    for role, calls in record["cost_breakdown"].items()
                }

                def invoke(model, payload, *, temperature=None, max_tokens=None):
                    call = queues[model.role].pop(0)
                    expected = call["request"]
                    self.assertEqual(expected["messages"], payload["messages"])
                    self.assertEqual(expected.get("tools"), payload.get("tools"))
                    self.assertEqual(call["actual_model"], model.config.model)
                    cfg = model.config
                    sampling = expected.get("options", expected)
                    self.assertEqual(
                        sampling["temperature"],
                        cfg.temperature if temperature is None else temperature,
                    )
                    self.assertEqual(
                        sampling.get("num_predict", sampling.get("max_tokens")),
                        cfg.max_tokens if max_tokens is None else max_tokens,
                    )
                    self.assertFalse(call.get("error"))
                    model.calls.append(deepcopy(call))
                    return dict(role="assistant", content=call["response"])

                with mock.patch.object(ChatModel, "invoke", invoke):
                    current = run_pipeline(
                        name,
                        record["case"],
                        *models,
                        artifact=record["post_retrieval"]["decision_record"][
                            "artifact"
                        ],
                    )
                self.assertTrue(all(not q for q in queues.values()))
                self.assertEqual(current["checkpoint"], record["checkpoint"])
                self.assertEqual(current["post_retrieval"]["status"], "completed")
                decision = current["post_retrieval"]["decision_record"]
                saved = record["post_retrieval"]["decision_record"]
                self.assertEqual(
                    decision["prompt_ref"],
                    ref(saved["decision_calls"][0]["request"]["messages"]),
                )
                self.assertEqual(
                    decision["decision_observation_ref"],
                    saved["decision_observation_ref"],
                )
                self.assertEqual(
                    current["post_retrieval"]["task_feedback"]["scores"], [1]
                )
                self.assertEqual(
                    current["post_retrieval"]["decision_record"]["decision"], "NOOP"
                )
                replay = current["stage_replay"]
                self.assertTrue(replay["comparisons"][0]["baseline_reproduced"])
                self.assertFalse(replay["agent_api_called"])
