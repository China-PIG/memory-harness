from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from dataclasses import replace
import os
import subprocess

from memory_harness.agents import ModelConfig
from memory_harness.longmemeval_offline import (AnswerJudge, LongMemRuntime, LongMemTask,
                                               ProceduralPolicy, ProceduralWriter, build_study,
                                               export_results, export_periodic_results, answer_judge_config, ANSWER_TRACK)
from memory_harness.longitudinal import LongitudinalHarness
from memory_harness.periodic import run_periodic
from memory_harness.maintenance_memory import MemoryVersion, from_bank
from memory_harness.core import MemoryState
from memory_harness.records import plain


def row(qid, source, content, answer="PRIVATE REFERENCE"):
    return dict(question_id=qid, question_type="single-session-user", question="Which destination " + qid,
        answer=answer, question_date="2026-01-01", haystack_session_ids=[source], haystack_dates=["2025-12-01"],
        haystack_sessions=[[dict(role="user", content=content, has_answer=True)]])


class Embedder:
    endpoint, model = "http://fixture/embeddings", "fixture"

    def __init__(self):
        self.calls, self.inputs = [], []

    def embed(self, texts):
        self.inputs.extend(texts)
        return [[1.0, 0.1] for _ in texts]


class JudgeModel:
    config = ModelConfig("120b-fixture", "http://fixture/chat", "openai")
    request_options = {}

    def __init__(self, output="yes"):
        self.calls, self.output = [], output

    def complete(self, messages):
        self.calls.append(dict(role="answer_judge", request=dict(messages=messages)))
        return self.output


class LongMemEvalOfflineTests(TestCase):
    def test_cloud_judge_preserves_original_options_and_is_not_labeled_gptoss(self):
        path = Path(__file__).resolve().parents[1] / "assets/offline-maintenance-qwen.json"
        cfg = json.loads(path.read_text())
        self.assertEqual(answer_judge_config(cfg), cfg["trajectory_judge"])
        self.assertNotIn("gpt-oss", ANSWER_TRACK)
        self.assertNotIn("reasoning_effort", json.dumps(answer_judge_config(cfg)))
        dual = dict(trajectory_judge=dict(model="harness-strong", request_options=dict(reasoning_effort="medium")))
        self.assertEqual(answer_judge_config(dual)["request_options"]["reasoning_effort"], "low")
        self.assertEqual(dual["trajectory_judge"]["request_options"]["reasoning_effort"], "medium")

    def test_complete_longmem_lifecycle_and_export(self):
        rows = [row("a", "source-a", "Cedar Gate"), row("b", "source-a", "Another turn"),
                row("c", "source-c", "East Gate"), row("d", "source-d", "West Gate")]
        members = {r["question_id"]: dict(split="dev" if r["question_id"] == "a" else "test") for r in rows}
        learning, future, references, _ = build_study(rows, members, 1, expected_count=4)
        class TaskModel(JudgeModel):
            def with_seed(self, seed):
                cloned = deepcopy(self)
                cloned.calls = self.calls
                cloned.config = replace(self.config, seed=seed)
                return cloned
            def invoke(self, payload):
                self.calls.append(dict(role="task", request=deepcopy(payload)))
                return dict(role="assistant", content="fixture answer")
        class Scorer:
            def score(self, question, trace):
                return dict(status="scored", quality=1.0, memory_related=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompt = root / "rubric.py"
            prompt.write_text("def get_anscheck_prompt(*args, **kwargs):\n    return str(args)\n")
            judge = AnswerJudge(JudgeModel(), prompt, root / "task-scores")
            runtime = LongMemRuntime(Embedder(), TaskModel(),
                lambda t: LongMemTask(t, references[t["question_id"]], judge), cache_path=root / "vectors.sqlite")
            writer = ProceduralWriter(JudgeModel('{"memory_items":["Check the latest applicable instruction."]}'))
            harness = LongitudinalHarness(runtime, Scorer(), None, writer, root)
            report = harness.run(learning, future, MemoryVersion(MemoryState()), seeds=(42,))
            summary = export_results(root, report, future)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(len(report["future"]), 9)
            self.assertEqual(summary["independent_future"]["arms"]["native"]["planned"], 2)
            self.assertEqual(summary["all_future"]["arms"]["native"]["planned"], 3)
            self.assertEqual(len((root / "predictions/learning-42.jsonl").read_text().splitlines()), 1)
            self.assertEqual(len((root / "predictions/harness-42.jsonl").read_text().splitlines()), 3)
            frozen = harness.archive.read(report["cycles"][0]["frozen"]["harness"])
            self.assertNotIn("Cedar Gate", json.dumps(plain(frozen)))
            self.assertEqual(len(writer.model.calls), 1)
            periodic_root = root / "periodic"
            periodic_judge = AnswerJudge(JudgeModel(), prompt, periodic_root / "task-scores")
            periodic_runtime = LongMemRuntime(Embedder(), TaskModel(),
                lambda t: LongMemTask(t, references[t["question_id"]], periodic_judge),
                cache_path=periodic_root / "vectors.sqlite")
            periodic_writer = ProceduralWriter(JudgeModel('{"memory_items":["Check source applicability."]}'))
            periodic_harness = LongitudinalHarness(periodic_runtime, Scorer(), None, periodic_writer, periodic_root)
            stream, _, _, _ = build_study(rows, members, 2, expected_count=4, periodic=True)
            online = run_periodic(periodic_harness, stream, MemoryVersion(MemoryState()), every=2, seeds=(42,))
            exported = export_periodic_results(periodic_root, online)
            self.assertEqual(exported["all_tasks"]["arms"]["harness"]["planned"], 4)
            self.assertEqual(len((periodic_root / "predictions/harness-42.jsonl").read_text().splitlines()), 4)
            self.assertEqual(len(periodic_writer.model.calls), 8)  # shared prefix 2 + 2 tasks x 3 arms

    def test_launch_script_forwards_resume_directory_and_learning_count(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            python = directory / "python"
            recorded = directory / "arguments.txt"
            python.write_text('#!/bin/bash\nif [[ "$1" == "-c" ]]; then exit 0; fi\nprintf "%s\\n" "$@" > "$ARGUMENT_FILE"\n')
            python.chmod(0o755)
            cfg = directory / "config.json"
            cfg.write_text("{}")
            env = dict(os.environ, HARNESS_PYTHON=str(python), ARGUMENT_FILE=str(recorded))
            subprocess.run(["bash", str(root / "run-longmemeval-full.sh"), "--config", str(cfg),
                "--root", str(directory / "run"), "--learn-n", "20", "--prepare-only"],
                env=env, capture_output=True, text=True, check=True)
            args = recorded.read_text().splitlines()
            self.assertIn("memory_harness.longmemeval_offline", args)
            self.assertEqual(args[args.index("--maintenance-every") + 1], "20")
            self.assertIn("--prepare-only", args)
            self.assertEqual(args[args.index("--root") + 1], str(directory / "run"))

    def test_launch_script_uses_qa_preflight_for_longmemeval(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            python = directory / "python"
            recorded = directory / "commands.txt"
            python.write_text('#!/bin/bash\nif [[ "$1" == "-c" ]]; then exit 0; fi\nprintf "%s\\n" "$*" >> "$ARGUMENT_FILE"\n')
            python.chmod(0o755)
            cfg = directory / "config.json"
            cfg.write_text("{}")
            env = dict(os.environ, HARNESS_PYTHON=str(python), ARGUMENT_FILE=str(recorded))
            subprocess.run(["bash", str(root / "run-longmemeval-full.sh"), "--config", str(cfg),
                "--root", str(directory / "run")], env=env, capture_output=True, text=True, check=True)
            commands = recorded.read_text().splitlines()
            self.assertIn("server_setup check", commands[0])
            self.assertIn("--task-mode qa", commands[0])
            self.assertIn("longmemeval_offline", commands[1])

    def test_full_coverage_and_shared_history_scope_without_gold_leakage(self):
        rows = [row("a", "source-a", "Cedar Gate"), row("b", "source-a", "Another turn"),
                row("c", "source-c", "East Gate"), row("d_abs", "source-d", "No gate")]
        members = {r["question_id"]: dict(split="dev" if r["question_id"] == "a" else "test") for r in rows}
        learning, future, refs, plan = build_study(rows, members, 1, expected_count=4)
        self.assertEqual([t["id"] for t in learning], ["a"])
        self.assertEqual(len(learning) + len(future), 4)
        by_id = {t["id"]: t for t in future}
        self.assertEqual(by_id["b"]["evaluation_scope"], "shared-history-exploratory")
        self.assertEqual(by_id["c"]["evaluation_scope"], "independent")
        serialized = json.dumps([learning, future, plan])
        self.assertNotIn("PRIVATE REFERENCE", serialized)
        self.assertNotIn("has_answer", serialized)
        self.assertEqual(refs["a"]["answer"], "PRIVATE REFERENCE")
        self.assertEqual(plan["counts"], dict(learning=1, independent=2, exploratory=1))

    def test_factual_histories_are_isolated_and_vector_cache_is_reused(self):
        embedder = Embedder()
        memory = from_bank([dict(task_id="episode:previous", query="reading method",
                                 memory_items=["Check the latest applicable instruction."])])
        episode = dict(id="q1", question_id="q1", question="Which gate?", history=["Only this question: Cedar Gate"])
        with TemporaryDirectory() as tmp:
            runtime = LongMemRuntime(embedder, None, cache_path=Path(tmp) / "vectors.sqlite")
            task = LongMemTask(episode, {}, None)
            before = plain(memory)
            first = runtime.capture(memory, episode, task)
            runtime.capture(memory, episode, task)
            self.assertEqual(embedder.inputs.count(episode["history"][0]), 1)
            second_episode = dict(episode, id="q2", question_id="q2", history=["Separate question: East Gate"])
            second = runtime.capture(memory, second_episode, LongMemTask(second_episode, {}, None))
            first_text, second_text = json.dumps(plain(first)), json.dumps(plain(second))
            self.assertIn("Cedar Gate", first_text)
            self.assertNotIn("Cedar Gate", second_text)
            self.assertIn("East Gate", second_text)
            self.assertEqual(plain(memory), before)

    def test_answer_judge_uses_rubric_with_private_reference_and_caches(self):
        with TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "rubric.py"
            prompt.write_text("def get_anscheck_prompt(task, question, answer, response, abstention=False):\n"
                              "    return str((task, question, answer, response, abstention))\n")
            model = JudgeModel()
            judge = AnswerJudge(model, prompt, Path(tmp) / "task-scores")
            reference = dict(question_id="q_abs", question_type="temporal-reasoning", question="Q", answer="secret")
            self.assertEqual(judge.score(reference, "unknown"), 1)
            self.assertEqual(judge.score(reference, "unknown"), 1)
            self.assertEqual(len(model.calls), 1)
            request = model.calls[0]["request"]["messages"][0]["content"]
            self.assertIn("secret", request)
            self.assertIn("True", request)

    def test_answer_judge_failure_is_unknown_and_not_retried_on_resume(self):
        with TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "rubric.py"
            prompt.write_text("def get_anscheck_prompt(*args, **kwargs):\n    return 'prompt'\n")
            model = JudgeModel(output="perhaps")
            judge = AnswerJudge(model, prompt, Path(tmp) / "task-scores")
            reference = dict(question_id="q", question_type="single-session-user", question="Q", answer="secret")
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "exactly yes or no"):
                    judge.score(reference, "answer")
            self.assertEqual(len(model.calls), 1)

    def test_policy_cannot_modify_or_persist_history_records(self):
        decision = dict(decision="operate", rationale="Edit a history", must_preserve=[],
            proposal=dict(kind="memory_operations", operations=[dict(kind="UPDATE", scope="U",
                targets=["history:q:1"], values=dict(fields=dict(Content="changed")))]))
        with mock.patch("memory_harness.longitudinal.OfflineOperationPolicy.decide", return_value=decision):
            with self.assertRaisesRegex(ValueError, "factual histories"):
                ProceduralPolicy(None).decide(None, {}, {})

    def test_no_independent_future_is_rejected(self):
        rows = [row("a", "same", "one"), row("b", "same", "two")]
        members = dict(a=dict(split="dev"), b=dict(split="test"))
        with self.assertRaisesRegex(ValueError, "No history-disjoint"):
            build_study(rows, members, 1, expected_count=2)

    def test_periodic_plan_keeps_all_tasks_and_audits_history_against_entire_prefix(self):
        rows = [row("a", "source-a", "one"), row("b", "source-b", "two"),
                row("c", "source-b", "three"), row("d", "source-d", "four")]
        members = dict(a=dict(split="dev"), b=dict(split="validation"),
                       c=dict(split="quarantine"), d=dict(split="test"))
        tasks, future, _, plan = build_study(rows, members, 2, expected_count=4, periodic=True)
        self.assertEqual([t["id"] for t in tasks], ["a", "b", "c", "d"])
        self.assertEqual(future, [])
        self.assertEqual(plan["maintenance_after"], [2, 4])
        self.assertEqual(tasks[2]["evaluation_scope"], "shared-history")
        self.assertEqual(tasks[3]["evaluation_scope"], "new-history")
        self.assertEqual(plan["counts"]["full_batches"], 2)
