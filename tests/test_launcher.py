from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness import credentials, launcher
from memory_harness.agents import ChatModel
from memory_system.reasoningbank.retrieval import BgeM3

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "runs" / "review-001" / "reasoningbank.json"


class LauncherTests(TestCase):
    def test_noninteractive_credential_prefers_environment_then_mac_keychain(self):
        with (
            mock.patch.dict(os.environ, {"MAAS_API_KEY": "environment-fixture"}),
            mock.patch.object(sys, "platform", "darwin"),
            mock.patch.object(subprocess, "run") as lookup,
            mock.patch.object(credentials, "getpass", side_effect=AssertionError),
        ):
            self.assertEqual(
                credentials.read_key(interactive=False), "environment-fixture"
            )
            lookup.assert_not_called()
            del os.environ["MAAS_API_KEY"]
            lookup.return_value = subprocess.CompletedProcess(
                [], 0, stdout="keychain-fixture\n"
            )
            self.assertEqual(
                credentials.read_key(interactive=False), "keychain-fixture"
            )
            lookup.return_value = subprocess.CompletedProcess([], 44, stdout="")
            with self.assertRaisesRegex(ValueError, "MAAS_API_KEY"):
                credentials.read_key(interactive=False)

    def test_shell_replay_outside_checkout_and_concurrent_outputs(self):
        with TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            # Supply just the shell bootstrap tools. Any attempt to call curl must fail.
            bin_dir = cwd / "bin"
            bin_dir.mkdir()
            for name in ("bash", "dirname"):
                (bin_dir / name).symlink_to(shutil.which(name))
            (bin_dir / "python3").symlink_to(sys.executable)
            env = dict(os.environ, PATH=str(bin_dir), MAAS_API_KEY="")
            source = cwd / "source report.json"
            shutil.copyfile(RECORDED, source)
            args = [
                str(ROOT / "run.sh"),
                "stage-replay",
                "--from-report",
                source.name,
                "--output-dir",
                "batch results",
            ]

            def run():
                return subprocess.run(
                    args,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(run) for _ in range(2)]
                for future in futures:
                    result = future.result()
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("reasoningbank\tcompleted", result.stdout)
            reports = list((cwd / "batch results").glob("*/reasoningbank.json"))
            self.assertEqual(len(reports), 2)
            original = json.loads(source.read_text())
            for path in reports:
                report = json.loads(path.read_text())
                self.assertFalse(any(report["cost_breakdown"].values()))
                self.assertEqual(
                    report["stage_replay"]["arm_reports"]["baseline"]["retrieval"],
                    original["stage_replay"]["arm_reports"]["baseline"]["retrieval"],
                )

    def test_batch_prompts_once_and_runs_through_middle_failure(self):
        # A well-formed chat response can be a wrong answer or an invalid MemoChat
        # topic list. Exercise the real three adapters and fail only the middle one.
        def invoke(model, payload, **kwargs):
            answer = (
                '{"decision":"NOOP","rationale":"The memory supplies the gate.","must_preserve":[]}'
                if model.role == "decision"
                else "Wrong gate"
            )
            model.calls.append(dict(request=payload, response=answer))
            return dict(role="assistant", content=answer)

        with (
            TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, {"MAAS_API_KEY": ""}),
            mock.patch.object(sys.stdin, "isatty", return_value=True),
            mock.patch.object(launcher, "read_key", return_value="test-key") as prompt,
            mock.patch.object(ChatModel, "invoke", invoke),
            mock.patch.object(
                BgeM3, "embed", lambda model, texts: [[1.0, 0.0] for _ in texts]
            ),
            redirect_stdout(StringIO()) as stdout,
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(launcher.main(["--output-dir", tmp]), 1)
            prompt.assert_called_once_with()
            (batch,) = Path(tmp).iterdir()
            reports = {p.stem: json.loads(p.read_text()) for p in batch.glob("*.json")}
            self.assertEqual(set(reports), {"memagent", "memochat", "reasoningbank"})
            self.assertEqual(reports["memochat"]["status"], "failed")
            for name in ("memagent", "reasoningbank"):
                self.assertEqual(
                    reports[name]["post_retrieval"]["task_feedback"]["scores"], [0]
                )
                self.assertIn(f"{name}\tcompleted\tNOOP\t[0]", stdout.getvalue())

    def test_single_output_rejects_overwrite_or_mismatched_source(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "my report.json"
            args = [
                "stage-replay",
                "--from-report",
                str(RECORDED),
                "--output",
                str(path),
            ]
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as mismatch:
                    launcher.main([*args, "--system", "memagent"])
                self.assertEqual(mismatch.exception.code, 2)
                self.assertFalse(path.exists())
                self.assertEqual(launcher.main(args), 0)
                before = path.read_bytes()
                with self.assertRaises(SystemExit) as exists:
                    launcher.main(args)
                self.assertEqual(exists.exception.code, 2)
                self.assertEqual(path.read_bytes(), before)
