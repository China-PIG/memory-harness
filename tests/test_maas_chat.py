import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from memory_harness import benchmark_transport as transport
from memory_harness._http import HttpStatusError, MaaSRateLimitExhausted, post_json
from memory_harness.agents import HttpAgentClient
from memory_harness.core import MemoryState
from memory_harness.maintenance_memory import MemoryArchive, MemoryVersion
from memory_harness.pipeline import AnswerSession
from memory_harness.reasoningbank_benchmark import AnswerJudge
from memory_harness.reasoningbank_periodic import online_step
from memory_harness.server_models import make_chat


CONFIG = dict(model="deepseek-v4.1-flash-1017", endpoint="https://api.modelarts-maas.com/v2/chat/completions",
              protocol="openai", max_tokens=3072, request_options={"thinking": {"type": "disabled"}})
PAYLOAD = {"messages": [{"role": "user", "content": "Fixture"}]}
REPLY = dict(model=CONFIG["model"], choices=[dict(message=dict(role="assistant", content="yes"),
                                                 finish_reason="stop")])


class MaaSChatTests(TestCase):
    def make_model(self):
        with mock.patch.dict("os.environ", MAAS_API_KEY="fixture"):
            return make_chat(CONFIG, "task", 42)

    def test_http_keeps_status_and_retry_after(self):
        with mock.patch("memory_harness._http.subprocess.run",
                        return_value=CompletedProcess([], 0, '{"error":"quota"}\n429\n15', "")):
            with self.assertRaises(HttpStatusError) as caught:
                post_json(CONFIG["endpoint"], PAYLOAD)
        self.assertEqual((caught.exception.status, caught.exception.retry_after), (429, "15"))
        self.assertTrue(str(caught.exception).startswith("HTTP 429:"))

    def test_retry_after_http_date(self):
        with mock.patch.object(transport, "time", return_value=0):
            self.assertEqual(transport._retry_after_ns("Thu, 01 Jan 1970 00:00:10 GMT"), 10_000_000_000)

    def test_deepseek_request_and_shared_cooldown(self):
        model = self.make_model()
        now = [100_000_000_000]
        waits = []

        def advance(seconds):
            waits.append(seconds)
            now[0] += round(seconds * 1e9)

        with TemporaryDirectory() as temp:
            path = Path(temp) / "ledger"
            path.with_name("huawei-chat-request.lock").write_text("95000000000 1100000000\n")
            with (
                mock.patch.object(transport, "_state_path", return_value=path),
                mock.patch.object(transport, "monotonic_ns", side_effect=lambda: now[0]),
                mock.patch.object(transport, "sleep", side_effect=advance),
                mock.patch("memory_harness.agents.post_json",
                           side_effect=[HttpStatusError(429, "quota", "9"), REPLY, REPLY]) as post,
            ):
                trace = HttpAgentClient(model, max_calls=1).run(SimpleNamespace(payload=PAYLOAD),
                                                              AnswerSession(), "pair", "harness")
                self.assertEqual(self.make_model().complete(PAYLOAD["messages"]), "yes")
        self.assertEqual(waits, [9, 1.1])
        self.assertEqual(post.call_args_list[:2], [post.call_args] * 2)
        sent = post.call_args.args[1]
        self.assertEqual(sent["max_completion_tokens"], 3072)
        self.assertEqual(sent["thinking"], {"type": "disabled"})
        self.assertFalse({"seed", "max_tokens", "chat_template_kwargs"} & sent.keys())
        self.assertEqual(trace["status"], "completed")
        self.assertEqual(trace["usage"]["model_calls"], 2)
        self.assertEqual(trace["usage"]["model_retries"], 1)
        self.assertNotIn("fixture", json.dumps(model.calls))

    def test_persistent_429_pauses_task_and_score_without_caching_failure(self):
        model = self.make_model()
        context = SimpleNamespace(payload=PAYLOAD)
        client = HttpAgentClient(model, max_calls=1)
        task = dict(id="task-0001", question="Fixture", history=["Test"])
        runtime = SimpleNamespace(run=lambda *_: client.run(context, AnswerSession(), "pair", "harness"))
        reference = dict(question_id="q", question_type="single-session-user", question="Who?", answer="Alex")
        with (
            TemporaryDirectory() as temp,
            mock.patch.object(transport, "_await_slot"),
            mock.patch.object(transport, "_apply_cooldown") as cooldown,
            mock.patch("memory_harness.agents.post_json", side_effect=HttpStatusError(429, "TPM")) as post,
            mock.patch("memory_harness.reasoningbank_benchmark.load_rubric",
                       return_value=lambda *args, **kwargs: "judge fixture"),
        ):
            root = Path(temp)
            archive = MemoryArchive(root / "versions", partitioned=True)
            version = MemoryVersion(MemoryState(()))
            with self.assertRaises(MaaSRateLimitExhausted):
                online_step(root / "task", runtime, None, archive, version, task, 42)
            self.assertFalse((root / "task" / "run.json").exists())
            with self.assertRaises(MaaSRateLimitExhausted):
                AnswerJudge(model, "rubric", root / "scores").score(reference, "Alex")
            self.assertEqual(list((root / "scores").glob("*.json")), [])
            self.assertEqual(post.call_count, 6)
            self.assertEqual([call.args[2] for call in cooldown.call_args_list[:3]],
                             [65_000_000_000, 130_000_000_000, 260_000_000_000])

    def test_403_is_not_retried(self):
        with (
            mock.patch.object(transport, "_await_slot"),
            mock.patch.object(transport, "_apply_cooldown") as cooldown,
            mock.patch("memory_harness.agents.post_json", side_effect=HttpStatusError(403, "forbidden")) as post,
        ):
            with self.assertRaises(HttpStatusError):
                self.make_model().complete(PAYLOAD["messages"])
        post.assert_called_once()
        cooldown.assert_not_called()
