"""All task/model outputs here are synthetic, including the HTTP fixtures."""

import argparse
import contextlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_base import ROOT, FakeEnv

from memory_system.reasoningbank.experience import parse_items
from scripts.prepare_data import import_archive
from traceevo.alfworld_adapter import ALF_COMMIT, TYPES, make_manifest
from traceevo.baselines import PROMPTS
from traceevo.compare import SYSTEMS, compare, run_suite
from traceevo.core import Artifacts, read
from traceevo.models import MaaSClient
from traceevo.memory import ExperienceExtractor
from traceevo.recover import LEARN_COMMIT, SOURCE_COMMIT, import_learning, import_smoke


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "suite"

    def test_archive_is_filtered_and_never_overwrites(self):
        archive = self.root / "test.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for split in ["train", "valid_seen", "valid_unseen", "../other"]:
                for name in ["game.tw-pddl", "traj_data.json", "private.log"]:
                    entry = tarfile.TarInfo(f".cache/alfworld/json_2.1.1/{split}/task/{name}")
                    entry.size = 2
                    tar.addfile(entry, io.BytesIO(b"{}"))
        import_archive(archive, self.run)
        self.assertEqual(len(list(self.run.rglob("*.*-pddl"))), 2)
        self.assertFalse(list(self.run.rglob("*.log")))
        self.assertFalse(list(self.run.rglob("valid_unseen")))
        self.assertFalse(list(self.root.rglob("other")))
        self.assertRaises(FileExistsError, import_archive, archive, self.run)

    def test_paid_guard(self):
        with self.assertRaisesRegex(ValueError, "allow-paid"):
            run_suite(argparse.Namespace(allow_paid=False))

    def respond(self, request, timeout):
        body = json.loads(request.data)
        self.assertEqual(request.get_header("Authorization"), "Bearer OFFLINE_TEST")
        result = dict(model=body["model"], usage=dict(prompt_tokens=3, completion_tokens=2, total_tokens=5))
        if "input" in body:
            result.update(data=[dict(index=0, embedding=[1.0, 0.0])])
        else:
            self.assertNotIn("PRIVATE_SENTINEL", str(body))
            self.assertEqual(body["thinking"], {"type": "disabled"})
            prompt = body["messages"][0]["content"]
            if prompt.startswith("You are an agent"):
                self.task_calls += 1
                answer = "look"
            else:
                view = json.loads(body["messages"][1]["content"])
                if prompt == PROMPTS["reasoningbank"]:
                    answer = dict(
                        memory_items=[
                            dict(
                                title="Check",
                                description="when moving",
                                content="Check the room.",
                                source_turns=[1],
                            )
                        ]
                    )
                elif prompt == PROMPTS["expel"]["demo"]:
                    answer = dict(demonstration="Look around first.")
                elif prompt == PROMPTS["expel"]["rules"]:
                    self.assertEqual(len(view["successes"]), 4)
                    if not view["rules"]:
                        change = dict(kind="ADD", content="Observe feedback.")
                    else:
                        rule = view["rules"][0]
                        change = dict(kind="DOWNVOTE", id=rule["id"])
                    answer = dict(operations=[change])
                else:
                    answer = dict(
                        items=[
                            dict(
                                title="Inspect",
                                applicable_conditions="moving",
                                strategy="Check visible objects.",
                                failure_warnings="Watch for obstacles.",
                                evidence_status="observed",
                                source_event_sequences=[view["events"][0]["sequence"]],
                            )
                        ]
                    )
                answer = json.dumps(answer)
            result.update(choices=[dict(finish_reason="stop", message=dict(content=answer))])
        return io.BytesIO(json.dumps(result).encode())

    def make_fixture(self):
        config = self.root / "config"
        config.mkdir()
        for p in (ROOT / "configs").iterdir():
            (config / p.name).write_bytes(p.read_bytes())
        cfg = read(config / "base.json")
        cfg["embedding"]["dimensions"] = 2
        (config / "base.json").write_text(json.dumps(cfg))
        data = self.root / "data"
        for split, n in [("train", 12), ("valid_seen", 5)]:
            for t in TYPES:
                for i in range(n):
                    p = data / "json_2.1.1" / split / t / str(i)
                    p.mkdir(parents=True)
                    (p / "traj_data.json").write_text(
                        json.dumps(dict(task_type=t, private="PRIVATE_SENTINEL"))
                    )
                    (p / "game.tw-pddl").write_text(json.dumps(dict(solvable=True, case=f"{split}-{t}-{i}")))
        profile = dict(commit=ALF_COMMIT, alfworld="mock", textworld="mock")
        manifest = self.root / "manifest.json"
        with patch("traceevo.alfworld_adapter.verify_install", return_value=profile):
            make_manifest(data, self.root, manifest)
        args = argparse.Namespace(
            phase="all",
            manifest=manifest,
            run_dir=self.run,
            data=data,
            alfworld_source=self.root,
            config=config / "base.json",
            retry_interrupted=False,
            allow_paid=True,
        )
        self.task_calls = 0
        return args, profile

    def test_full_comparison_resume_freeze_and_mismatch(self):
        args, profile = self.make_fixture()

        def client(c):
            return MaaSClient(c, key="OFFLINE_TEST", opener=self.respond, sleeper=lambda _: None)

        def env(*args):
            return FakeEnv(score=int(self.task_calls % 7 != 6))

        with (
            patch("traceevo.cli.environment_profile", return_value=dict(alfworld=profile)),
            patch("traceevo.cli.git_info", return_value="test"),
            patch("traceevo.cli.MaaSClient", side_effect=client),
            patch("traceevo.cli.ALFWorldAdapter", side_effect=env),
            patch("os.fsync"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_suite(args)
            self.assertEqual(self.task_calls, 336)
            args.phase = "dev"
            run_suite(args)
            self.assertEqual(self.task_calls, 336)
        report = read(self.run / "dev" / "comparison.json")
        self.assertEqual(set(report["aggregate"]), {"no_memory", *SYSTEMS})
        self.assertEqual(len(report["paired"]), 6)
        for name, m in report["aggregate"].items():
            self.assertEqual(m["scored"], 30)
            self.assertEqual(m["delivered_tasks"], 0 if name == "no_memory" else 30)
        for name in SYSTEMS:
            folder = self.run / name
            summary = read(folder / "dev" / "summary.json")
            self.assertEqual(
                summary["final_bank_ref"], read(folder / "learn" / "summary.json")["final_bank_ref"]
            )
            self.assertEqual(
                read(folder / "dev" / "audit.json")["all_attempt_cost_by_role"]["extractor"]["attempts"], 0
            )
            self.assertFalse(read(folder / "learn" / "audit.json")["consistency_errors"])
            self.assertEqual(len(summary["rows"]), 60 if name == "traceevo" else 30)
        a = Artifacts(self.run / "expel" / "artifacts")
        expel = read(self.run / "expel" / "learn" / "summary.json")["rows"]
        changes = [
            item["change"] for row in expel for item in a.get(row["memory_trace_ref"])["events"][0]["items"]
        ]
        self.assertTrue({"added", "removed", "updated"} <= set(changes))
        self.assertTrue(all(x["learning_status"] == "no_items" for x in expel if not x["score"]))
        bad = self.run / "expel" / "dev" / "receipts" / "000-B.json"
        bad.write_text(json.dumps(dict(read(bad), initial_ref="bad")))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            compare(self.run, "dev")

    def test_extra_items_are_validated_before_selection(self):
        item = dict(title="Look", description="Inspect", content="Look", source_turns=[1])
        payload = json.dumps({"memory_items": [item] * 4})
        with self.assertRaisesRegex(ValueError, "one to three"):
            parse_items(payload, 1)
        with self.assertRaisesRegex(ValueError, "source turns"):
            parse_items(
                json.dumps({"memory_items": [item] * 3 + [dict(item, source_turns=[2])]}),
                1,
                allow_overflow=True,
            )

    def test_import_scored_learning_alias_and_resume_next_task(self):
        args, profile = self.make_fixture()
        self.run.mkdir()
        (self.run / "task_manifest.json").write_bytes(args.manifest.read_bytes())
        (self.run / "adapter_preflight.json").write_text(json.dumps(dict(match=True, profile=profile)))
        target = self.root / "continued"

        class LongEpisode(FakeEnv):
            def step(self, action):
                return "Nothing happens.", False

        def env(*_):
            return LongEpisode(score=0) if self.task_calls == 36 + 23 else FakeEnv()

        def response(req, timeout):
            output = self.respond(req, timeout)
            if self.task_calls == 36 + 23 + 20:
                data = json.loads(output.getvalue())
                msg = data["choices"][0]["message"]
                if '"items"' in msg["content"]:
                    item = json.loads(msg["content"])["items"][0]
                    del item["source_event_sequences"]
                    item["source_sequences"] = [11, 15, 16, 25, 26, 31, 35, 36, 100, 101]
                    msg["content"] = json.dumps(dict(items=[item] * 3))
                    return io.BytesIO(json.dumps(data).encode())
            return output

        def client(cfg):
            return MaaSClient(cfg, key="OFFLINE_TEST", opener=response, sleeper=lambda _: None)

        finish = ExperienceExtractor.from_response

        def strict(writer, raw, view, ref, rec):
            if "source_sequences" in writer.a.get(ref)["text"]:
                raise ValueError("invalid item fields")
            return finish(writer, raw, view, ref, rec)

        with (
            patch("traceevo.cli.environment_profile", return_value=dict(alfworld=profile)),
            patch("traceevo.recover.git_info", return_value="next"),
            patch("traceevo.cli.MaaSClient", side_effect=client),
            patch("traceevo.cli.ALFWorldAdapter", side_effect=env),
            patch("os.fsync"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with (
                patch("traceevo.cli.git_info", return_value=LEARN_COMMIT),
                patch.object(ExperienceExtractor, "from_response", strict),
                self.assertRaisesRegex(RuntimeError, "attempt failed"),
            ):
                run_suite(args)
            learn = self.run / "traceevo/learn"
            failed = read(next((learn / "attempts/023-B").glob("*/result.json")))
            with patch("traceevo.models.MaaSClient._send", side_effect=AssertionError("offline only")):
                import_learning(self.run, target, args.config, quarantine_invalid=True)
            self.assertFalse((learn / "receipts/023-B.json").exists())
            restored = read(target / "traceevo/learn/receipts/023-B.json")
            for k in ("agent_cost", "system_cost", "steps", "score", "status", "agent_trace_ref", "raw_ref"):
                self.assertEqual(restored[k], failed[k])
            self.assertEqual(
                (restored["steps"], restored["score"], restored["learning_status"]), (20, 0, "written")
            )
            store = Artifacts(target / "traceevo/artifacts")
            after = store.get(restored["bank_after_ref"])
            self.assertEqual(after["parent_ref"], restored["bank_snapshot_ref"])
            self.assertEqual(len(after["experience_refs"]), 26)
            args.run_dir = target
            args.manifest = target / "task_manifest.json"
            args.quarantine_invalid = True
            with (
                patch("traceevo.cli.git_info", return_value="next"),
                patch("traceevo.cli.ALFWorldAdapter", side_effect=RuntimeError("next task")) as start,
                self.assertRaisesRegex(RuntimeError, "next task"),
            ):
                run_suite(args)
            self.assertEqual(
                start.call_args.args[1]["task_id"], read(args.manifest)["groups"]["learn"][24]["task_id"]
            )
            self.assertEqual(self.task_calls, 36 + 23 + 20)

    def test_import_failed_smoke_without_charging_again(self):
        args, profile = self.make_fixture()
        args.phase = "smoke"
        self.run.mkdir()
        (self.run / "task_manifest.json").write_bytes(args.manifest.read_bytes())
        (self.run / "adapter_preflight.json").write_text(json.dumps(dict(match=True, profile=profile)))
        dest = self.root / "continued"

        class TimeoutEnv(FakeEnv):
            def step(self, action):
                return "still searching", False

        def env(*_):
            return TimeoutEnv(score=0) if self.task_calls == 13 else FakeEnv()

        def four_items(request, timeout):
            result = json.loads(self.respond(request, timeout).read())
            if "choices" in result:
                msg = result["choices"][0]["message"]
                if "memory_items" in msg["content"] and self.task_calls >= 33:
                    item = json.loads(msg["content"])["memory_items"][0]
                    msg["content"] = json.dumps(
                        dict(memory_items=[dict(item, title=str(i)) for i in range(4)])
                    )
            return io.BytesIO(json.dumps(result).encode())

        def client(c):
            return MaaSClient(c, key="OFFLINE_TEST", opener=four_items, sleeper=lambda _: None)

        # Simulate the v1 writer failing just after its model response.
        from traceevo.baselines import ReasoningBankWriter

        finish = ReasoningBankWriter.from_response

        def v1(writer, raw, view, response, recorder):
            parse_items(writer.a.get(response)["text"], 41)
            return finish(writer, raw, view, response, recorder)

        with (
            patch("traceevo.cli.environment_profile", return_value=dict(alfworld=profile)),
            patch("traceevo.cli.git_info", return_value="next"),
            patch("traceevo.recover.git_info", return_value="next"),
            patch("traceevo.cli.MaaSClient", side_effect=client),
            patch("traceevo.cli.ALFWorldAdapter", side_effect=env),
            patch("os.fsync"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with (
                patch("traceevo.cli.git_info", return_value=SOURCE_COMMIT),
                patch.dict(PROMPTS, reasoningbank="old writer"),
                patch.object(ReasoningBankWriter, "from_response", v1),
                self.assertRaisesRegex(RuntimeError, "attempt failed"),
            ):
                run_suite(args)
            self.assertEqual(self.task_calls, 33)
            bad = next((self.run / "reasoningbank/smoke/attempts/001-B").glob("*/result.json"))
            before = read(bad)
            with patch("traceevo.models.MaaSClient._send", side_effect=AssertionError("offline only")):
                import_smoke(self.run, dest, args.config)
            self.assertEqual(read(bad), before)
            self.assertFalse((self.run / "reasoningbank/smoke/receipts/001-B.json").exists())
            args.run_dir = dest
            args.manifest = dest / "task_manifest.json"
            run_suite(args)
            run_suite(args)
        self.assertEqual(self.task_calls, 33 + 10 + 12)
        folder = dest / "reasoningbank"
        store = Artifacts(folder / "artifacts")
        rows = read(folder / "smoke/summary.json")["rows"]
        for key in ("raw_ref", "agent_trace_ref", "score", "status", "steps", "agent_cost", "system_cost"):
            self.assertEqual(rows[1][key], before[key])
        self.assertEqual(rows[1]["score"], 0)
        self.assertEqual(rows[1]["steps"], 20)
        self.assertEqual(rows[1]["recovered_from"], before["system_trace_ref"])
        for row in rows[1:]:
            events = store.get(row["system_trace_ref"])["events"]
            cap = next(e for e in events if e["event_type"] == "memory_items_capped")
            self.assertEqual((cap["proposed"], cap["kept"]), (4, 3))
            refs = store.get(row["bank_after_ref"])["experience_refs"]
            self.assertEqual([store.get(r)["title"] for r in refs[-3:]], ["0", "1", "2"])
        costs = read(folder / "smoke/audit.json")["all_attempt_cost_by_role"]
        self.assertEqual(costs["extractor"]["attempts"], 12)
        self.assertEqual(costs["task"]["attempts"], 31)
