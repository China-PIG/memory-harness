"""Full CLI scheduling with synthetic environment/model fixtures; never a real benchmark."""

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from test_base import ROOT, FakeEmbed, FakeEnv, FakeModel

from traceevo.alfworld_adapter import ALF_COMMIT, TYPES, make_manifest
from traceevo.audit import audit
from traceevo.cli import run_phase
from traceevo.core import read


class ProtocolTest(unittest.TestCase):
    def test_mock_schedule_all_132_attempts_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "data"
            run = root / "run"
            config = root / "config"
            config.mkdir()
            for p in (ROOT / "configs").iterdir():
                (config / p.name).write_bytes(p.read_bytes())
            cfg = read(config / "base.json")
            cfg["approved_for_paid_run"] = True
            cfg["chat"]["region"] = cfg["embedding"]["region"] = "mock"
            cfg["embedding"]["dimensions"] = 2
            (config / "base.json").write_text(json.dumps(cfg))
            for split, n in [("train", 12), ("valid_seen", 5)]:
                for t in TYPES:
                    for i in range(n):
                        p = data / "json_2.1.1" / split / t / str(i)
                        p.mkdir(parents=True)
                        (p / "traj_data.json").write_text(json.dumps({"task_type": t}))
                        (p / "game.tw-pddl").write_text(
                            json.dumps({"solvable": True, "fixture": f"{split}/{t}/{i}"})
                        )
            profile = {"commit": ALF_COMMIT, "alfworld": "mock", "textworld": "mock"}
            with patch("traceevo.alfworld_adapter.verify_install", return_value=profile):
                make_manifest(data, root, root / "manifest.json")
            model = FakeModel()
            embed = FakeEmbed()
            calls = []

            def factory(*args):
                calls.append(1)
                return FakeEnv(score=len(calls) % 2)

            def clients(cfg):
                return model if "temperature" in cfg else embed

            args = types.SimpleNamespace(
                run_dir=str(run),
                phase="smoke",
                manifest=str(root / "manifest.json"),
                config=str(config / "base.json"),
                alfworld_source=str(root),
                data=str(data),
                retry_interrupted=False,
            )
            with (
                patch("traceevo.cli.environment_profile", return_value={"alfworld": profile}),
                patch("traceevo.cli.git_info", return_value="fixture"),
                patch("traceevo.cli.MaaSClient", side_effect=clients),
                patch("traceevo.cli.ALFWorldAdapter", side_effect=factory),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                for phase in ("smoke", "learn", "dev"):
                    args.phase = phase
                    run_phase(args)
                    before = len(calls)
                    run_phase(args)
                    self.assertEqual(len(calls), before)
            self.assertEqual(len(calls), 132)
            smoke = read(run / "smoke" / "summary.json")
            learn = read(run / "learn" / "summary.json")
            dev = read(run / "dev" / "summary.json")
            self.assertTrue(smoke["engineering_smoke_gate_passed"])
            self.assertEqual([len(x["rows"]) for x in (smoke, learn, dev)], [12, 60, 60])
            self.assertEqual(learn["final_bank_ref"], dev["final_bank_ref"])
            self.assertNotEqual(smoke["final_bank_ref"], learn["final_bank_ref"])
            for phase in ("smoke", "learn", "dev"):
                self.assertFalse(audit(run, phase)["consistency_errors"])
            self.assertTrue(all(r["bank_snapshot_ref"] == r["bank_after_ref"] for r in dev["rows"]))
