import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness.cli import main
from memory_system import SYSTEMS
from memory_system.reasoningbank.retrieval import BgeM3, read_bank


class ReasoningBankPipelineTests(TestCase):
    def test_jsonl_enters_shared_ranker_and_replays_without_clients(self):
        rows = [
            {"task_id": "a", "query": "unrelated", "memory_items": ["Other"]},
            {
                "task_id": 2,
                "query": "relevant",
                "memory_items": ["First", "Second"],
                "status": "success",
            },
        ]
        case = {
            "id": "test",
            "question": "relevant",
            "accepted_answers": ["First"],
            "top_n": 1,
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bank.jsonl").write_text("\n".join(map(json.dumps, rows)))
            (root / "case.json").write_text(json.dumps(case))
            args = ["cli", "stage-replay", "--system", "reasoningbank"]
            live = root / "stage.json"
            with (
                mock.patch(
                    "sys.argv",
                    args
                    + [
                        "--bank",
                        str(root / "bank.jsonl"),
                        "--case",
                        str(root / "case.json"),
                        "--output",
                        str(live),
                    ],
                ),
                mock.patch.dict("os.environ", {"MAAS_API_KEY": "test-key"}),
                mock.patch.object(
                    BgeM3, "embed", return_value=[[0, 1], [1, 0]]
                ) as embed,
            ):
                main()
            embed.assert_called_once_with(["unrelated", "relevant"])
            report = json.loads(live.read_text())
            self.assertEqual(report["case"]["history"], rows)
            self.assertEqual(len(report["checkpoint"]["candidates"]["units"]), 2)
            arms = report["stage_replay"]["arm_reports"]
            hit = arms["baseline"]["retrieval"]["hits"][0]
            self.assertEqual(
                (hit["unit_ids"], hit["native"]["task_id"], hit["score"]), (["2"], 2, 1)
            )
            message = arms["baseline"]["context_observation"]["prepared"]["payload"][
                "messages"
            ][0]
            self.assertIn("First\n\nSecond", message["content"])
            self.assertNotIn("Other", message["content"])
            self.assertEqual(arms["reverse"]["retrieval"]["hits"][0]["unit_ids"], ["a"])

            offline = root / "offline.json"
            with (
                mock.patch(
                    "sys.argv",
                    args + ["--from-report", str(live), "--output", str(offline)],
                ),
                mock.patch(
                    "memory_harness.credentials.getpass", side_effect=AssertionError
                ),
                mock.patch(
                    "memory_harness.credentials.subprocess.run",
                    side_effect=AssertionError,
                ),
                mock.patch(
                    "memory_harness.cli.memory_client", side_effect=AssertionError
                ),
                mock.patch("memory_harness.cli.ChatModel", side_effect=AssertionError),
            ):
                main()
            replay = json.loads(offline.read_text())
            for run in (replay, report):
                for arm in run["stage_replay"]["arm_reports"].values():
                    for stage in arm["stage_records"]:
                        self.assertGreaterEqual(stage["cost"].pop("wall_clock_ms"), 0)
            self.assertEqual(replay["stage_replay"], report["stage_replay"])
            self.assertFalse(any(replay["cost_breakdown"].values()))

    def test_appended_history_is_stable_and_failed_import_keeps_prior_records(self):
        with TemporaryDirectory() as root:
            system = SYSTEMS["reasoningbank"](root, BgeM3("test-key"))
            row = {
                "task_id": "history-1",
                "query": "past task",
                "memory_items": ["one", "two"],
            }
            system.write(["plain chunk", row])
            self.assertEqual(
                [r["task_id"] for r in read_bank(system.path)],
                ["history-2", "history-1"],
            )
            system.write(["next chunk"])
            saved = read_bank(system.path)
            self.assertEqual(saved[-1]["memory_items"], ["next chunk"])
            with self.assertRaises(ValueError):
                system.write([row])
            self.assertEqual(read_bank(system.path), saved)
