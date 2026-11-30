import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from memory_harness import benchmark_agent_data as data
from memory_harness.benchmark_agent_envs import LocalSweSession, command
from memory_harness.benchmark_agents import RetryingTaskModel


class InteractiveBenchmarkTest(unittest.TestCase):
    def test_only_transport_failure_retries_identical_model_input(self):
        class Model:
            config = None

            def __init__(self, error):
                self.calls, self.requests, self.error = [], [], error

            def invoke(self, payload):
                self.requests.append(payload)
                self.calls.append({"model_retries": 0})
                if len(self.calls) == 1:
                    raise RuntimeError(self.error)
                return {"content": "done"}

        payload = {"messages": [{"role": "user", "content": "task"}]}
        transient = Model("curl: (28) Timeout")
        self.assertEqual(RetryingTaskModel(transient).invoke(payload), {"content": "done"})
        self.assertEqual(transient.requests, [payload, payload])
        self.assertEqual(transient.calls[0]["model_retries"], 1)
        permanent = Model("HTTP 403: Forbidden")
        with self.assertRaises(RuntimeError):
            RetryingTaskModel(permanent).invoke(payload)
        self.assertEqual(len(permanent.calls), 1)

    def test_agent_inputs_exclude_reference_answers_patches_and_tests(self):
        raw = dict(instance_id="repo__issue-1", repo="org/repo", base_commit="abc",
                   problem_statement="Fix this bug", patch="GOLD_PATCH", test_patch="HIDDEN_TESTS",
                   FAIL_TO_PASS="HIDDEN_TEST_NAMES", hints_text="PRIVATE_HINTS")
        case = data.task_input(raw, "swebench")
        self.assertEqual(case["question"], "Fix this bug")
        self.assertNotIn("GOLD", json.dumps(case))
        self.assertNotIn("HIDDEN", json.dumps(case))
        self.assertNotIn("PRIVATE", json.dumps(case))
        web = dict(task_id=1, sites=["shopping"], intent="Buy an item", start_url="__SHOPPING__",
                   require_login=True, storage_state="AUTH_FILE", eval={"answer": "GOLD_ANSWER"},
                   reference_url="HIDDEN_URL")
        self.assertEqual(data.task_input(web, "webarena")["question"], "Buy an item")
        self.assertNotIn("GOLD", json.dumps(data.task_input(web, "webarena")))
        self.assertNotIn("AUTH", json.dumps(data.task_input(web, "webarena")))

    def test_corrupt_data_is_rejected_before_parsing(self):
        with TemporaryDirectory() as root:
            (Path(root) / "webarena.raw.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(data.iter_cases(root, "webarena"))

    def test_task_ids_cannot_silently_disappear_or_duplicate(self):
        from hashlib import sha256
        rows = [dict(task_id=1, sites=["shopping"])] * 2
        content = json.dumps(rows).encode()
        with TemporaryDirectory() as root:
            (Path(root) / "web.json").write_bytes(content)
            spec = dict(filename="web.json", sha256=sha256(content).hexdigest(), count=2)
            with patch.object(data, "SOURCES", {"webarena": spec}):
                with self.assertRaisesRegex(ValueError, "population"):
                    data.prepare(root)

    def test_task_shell_does_not_inherit_model_credentials(self):
        import os
        with TemporaryDirectory() as root:
            source = Path(root) / "source"
            source.mkdir()
            command(["git", "init", "-q"], source)
            (source / "source.py").write_text("value = 1\n")
            command(["git", "add", "."], source)
            command(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base"], source)
            commit = command(["git", "rev-parse", "HEAD"], source)["stdout"].strip()
            case = dict(id="test", base_commit=commit)
            with patch.dict(os.environ, {"MAAS_API_KEY": "SECRET", "OPENAI_API_KEY": "SECRET"}):
                session = LocalSweSession(case, Path(root) / "run", source, "/usr/bin/python3")
            self.assertNotIn("MAAS_API_KEY", session.env)
            self.assertNotIn("OPENAI_API_KEY", session.env)
            # A new source file must be included in the resulting prediction patch.
            (session.workspace / "new.py").write_text("new_value = 2\n")
            prediction = session.finish("done")
            self.assertIn("new.py", prediction["model_patch"])
            self.assertFalse((source / "new.py").exists())


if __name__ == "__main__":
    unittest.main()
