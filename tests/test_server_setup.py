import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness import server_models, server_setup


CHAT = dict(model="qwen-task", endpoint="http://localhost:8000/v1/chat/completions", protocol="openai")


class ServerModelTests(TestCase):
    def test_local_chat_needs_no_maas_key_and_preserves_request_options(self):
        cfg = dict(CHAT, request_options=dict(chat_template_kwargs=dict(enable_thinking=False)))
        with mock.patch.object(server_models, "read_key", side_effect=AssertionError("cloud credential requested")), \
             mock.patch("memory_harness.agents.post_json", return_value=dict(model="qwen-task", choices=[dict(
                 message=dict(role="assistant", content="ok"), finish_reason="stop")])) as post:
            model = server_models.make_chat(cfg, "task", 42)
            self.assertEqual(model.with_seed(43).complete([dict(role="user", content="test")]), "ok")
        body = post.call_args.args[1]
        self.assertEqual(body["chat_template_kwargs"], dict(enable_thinking=False))
        self.assertEqual(body["seed"], 43)
        self.assertNotIn("request_options", body)
        self.assertEqual(cfg["request_options"], dict(chat_template_kwargs=dict(enable_thinking=False)))

    def test_role_credential_not_in_requests_or_traces(self):
        with mock.patch.dict("os.environ", TASK_API_KEY="secret-fixture"), \
             mock.patch("memory_harness.agents.post_json", return_value=dict(choices=[dict(
                 message=dict(role="assistant", content="ok"), finish_reason="stop")])) as post:
            model = server_models.make_chat(dict(CHAT, api_key_env="TASK_API_KEY"), "task", 42)
            model.complete([dict(role="user", content="test")])
        self.assertEqual(post.call_args.kwargs["credential"], "secret-fixture")
        self.assertNotIn("secret-fixture", json.dumps(model.calls))
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "Missing credential"):
                server_models.make_chat(dict(CHAT, api_key_env="TASK_API_KEY"), "task", 42)

    def test_options_cannot_override_model_or_add_auth_headers(self):
        for key in ("model", "headers", "api_key", "messages"):
            with self.assertRaises(ValueError):
                server_models.make_chat(dict(CHAT, request_options={key: "unexpected"}), "task", 42)

    def test_local_embeddings_use_configured_endpoint_without_cloud(self):
        cfg = dict(provider="openai", model="local-bge", endpoint="http://localhost:8002/v1/embeddings", dimensions=2)
        with mock.patch.object(server_models, "read_key", side_effect=AssertionError("cloud credential requested")), \
             mock.patch("memory_system.reasoningbank.retrieval.post_json", return_value=dict(model="local-bge",
                 data=[dict(index=0, embedding=[1.0, 0.5])])) as post:
            embedder = server_models.make_embedder(cfg)
            self.assertEqual(embedder.embed(["question"]), [[1.0, 0.5]])
        self.assertEqual(post.call_args.args[0], cfg["endpoint"])
        self.assertEqual(post.call_args.args[1]["model"], "local-bge")
        self.assertIsNone(post.call_args.kwargs["credential"])
        with mock.patch("memory_system.reasoningbank.retrieval.post_json", return_value=dict(model="local-bge",
             data=[dict(index=0, embedding=[1.0])])):
            with self.assertRaisesRegex(ValueError, "Invalid BGE"):
                embedder.embed(["question"])

    def test_legacy_cloud_embeddings_remain_available(self):
        with mock.patch.object(server_models, "read_key", return_value="fixture-key"):
            model = server_models.make_embedder(dict(provider="maas", timeout=30))
            self.assertEqual(model.timeout, 30)
            self.assertEqual(model.model, "bge-m3")
            with self.assertRaisesRegex(ValueError, "provider=openai"):
                server_models.make_embedder(dict(provider="maas", endpoint="http://custom.invalid"))


class ServerSetupTests(TestCase):
    def test_task_only_profile_preserves_every_original_non_task_field(self):
        base = Path(__file__).resolve().parents[1] / "assets"
        original = json.loads((base / "offline-maintenance-config.json").read_text())
        profile = json.loads((base / "offline-maintenance-qwen.json").read_text())
        self.assertEqual({k: v for k, v in original.items() if k != "task"},
                         {k: v for k, v in profile.items() if k != "task"})
        configured = server_setup.configure_task(profile, dict(model="actual-qwen", endpoint="http://task/v1/chat/completions"))
        self.assertEqual(configured["task"]["model"], "actual-qwen")
        self.assertEqual(configured["trajectory_judge"], original["trajectory_judge"])
        self.assertEqual(configured["decision"], original["decision"])
        self.assertEqual(configured["experience_writer"], original["experience_writer"])
        self.assertNotIn("8001", json.dumps(configured))

    def test_task_only_configuration_does_not_contact_strong_service(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "server-qwen.json"
            with mock.patch.object(server_setup, "discover_model", return_value=dict(
                model="actual-qwen", endpoint="http://task/v1/chat/completions", max_model_len=32768)) as discover:
                server_setup.main(["configure", "--task-only", "--out", str(out)])
            self.assertEqual(discover.call_count, 1)
            self.assertEqual(discover.call_args.args[0], "http://127.0.0.1:8000/v1")
            cfg = json.loads(out.read_text())
            self.assertEqual(cfg["decision"]["model"], "deepseek-v4.1-flash")
            self.assertEqual(cfg["task"]["model"], "actual-qwen")

    def test_discovery_uses_real_id_and_rejects_ambiguous_listing(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(dict(data=[dict(
            id="/mnt/models/qwen-mounted", max_model_len=32768)])).encode()
        with mock.patch.object(server_setup, "urlopen", return_value=response) as get:
            service = server_setup.discover_model("http://127.0.0.1:8000/v1/")
            self.assertEqual(service["model"], "/mnt/models/qwen-mounted")
            self.assertEqual(service["endpoint"], "http://127.0.0.1:8000/v1/chat/completions")
            self.assertEqual(get.call_args.args[0].full_url, "http://127.0.0.1:8000/v1/models")
            response.__enter__.return_value.read.return_value = json.dumps(dict(data=[dict(id="a"), dict(id="b")])).encode()
            with self.assertRaisesRegex(ValueError, "multiple models"):
                server_setup.discover_model("http://127.0.0.1:8000/v1")
            self.assertEqual(server_setup.discover_model("http://127.0.0.1:8000/v1", "b")["model"], "b")

    def test_dual_config_routes_roles_and_preserves_common_writer(self):
        path = Path(__file__).resolve().parents[1] / "assets/offline-maintenance-h800-dual.json"
        template = json.loads(path.read_text())
        task = dict(model="actual-qwen", endpoint="http://task/v1/chat/completions", max_model_len=32768)
        strong = dict(model="actual-120b", endpoint="http://strong/v1/chat/completions", max_model_len=32768)
        config = server_setup.configure_dual(template, task, strong)
        self.assertEqual(config["task"]["model"], "actual-qwen")
        for role in ("trajectory_judge", "decision", "experience_writer"):
            self.assertEqual(config[role]["model"], "actual-120b")
            self.assertEqual(config[role]["endpoint"], strong["endpoint"])
            self.assertEqual(config[role]["request_options"], dict(reasoning_effort="medium"))
        self.assertEqual(config["memory_embedding"]["provider"], "maas")
        self.assertEqual(template["task"]["model"], "qwen-task")
        with self.assertRaisesRegex(ValueError, "output budget"):
            server_setup.configure_dual(template, task, dict(strong, max_model_len=4096))

    def test_mounted_model_inspection_and_launch_commands(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "uuid"
            directory.mkdir()
            (directory / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", architectures=["Qwen3_5ForCausalLM"],
                text_config=dict(num_hidden_layers=32, hidden_size=4096), quantization_config=dict(quant_method="fp8"))))
            rows = server_setup.inspect_models(tmp)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["path"], str(directory))
            self.assertEqual(rows[0]["quantization"], dict(quant_method="fp8"))
            command = server_setup.serve_command("task", directory, 1, 8000)
            self.assertIn("qwen-task", command)
            self.assertIn("--enable-auto-tool-choice", command)
            self.assertIn("qwen3_coder", command)
            self.assertIn("127.0.0.1", command)
            (directory / "config.json").write_text(json.dumps(dict(model_type="qwen3_8")))
            with self.assertRaisesRegex(ValueError, "Specify --tool-call-parser"):
                server_setup.serve_command("task", directory, 1, 8000)
            (directory / "config.json").write_text(json.dumps(dict(model_type="gpt_oss")))
            self.assertIn("harness-strong", server_setup.serve_command("strong", directory, 4, 8001))

    def test_probe_validates_tool_and_json_capabilities(self):
        model = mock.Mock(calls=[dict(actual_model="fixture")])
        model.invoke.return_value = dict(tool_calls=[dict(function=dict(name="check_service", arguments='{"value":1}'))])
        model.complete.return_value = '{"ok":true}'
        embedder = mock.Mock()
        embedder.embed.return_value = [[1, 0]]
        with mock.patch.object(server_models, "make_chat", return_value=model), \
             mock.patch.object(server_models, "make_embedder", return_value=embedder):
            cfg = {role: CHAT for role in ("task", "trajectory_judge", "decision", "experience_writer")}
            self.assertTrue(all(row["status"] == "ok" for row in server_setup.check_services(cfg)))
            model.invoke.return_value = dict(content="not a tool call")
            rows = server_setup.check_services(cfg)
            self.assertEqual(rows[0]["status"], "error")
            self.assertTrue(all(row["status"] == "ok" for row in rows[1:]))

    def test_qa_probe_does_not_require_tool_parser_but_keeps_other_checks(self):
        model = mock.Mock(calls=[dict(actual_model="fixture")])
        model.complete.side_effect = ["OK", '{"ok":true}', '{"ok":true}', '{"ok":true}']
        embedder = mock.Mock()
        embedder.embed.return_value = [[1, 0]]
        with mock.patch.object(server_models, "make_chat", return_value=model), \
             mock.patch.object(server_models, "make_embedder", return_value=embedder):
            cfg = {role: CHAT for role in ("task", "trajectory_judge", "decision", "experience_writer")}
            rows = server_setup.check_services(cfg, task_mode="qa")
        self.assertTrue(all(row["status"] == "ok" for row in rows))
        model.invoke.assert_not_called()
        self.assertEqual(model.complete.call_args_list[0].kwargs, dict(max_tokens=32))
        self.assertEqual(model.complete.call_count, 4)
