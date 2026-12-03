from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from memory_system.expel import ExpeLSystem, TrajectoryPool, apply_operations, empty_state
from memory_harness.agents import ModelConfig
from memory_harness.expel import (ExpeLHarness, ExpeLOperationPolicy, ExpeLWriter,
                                  apply_rule_decision, configuration, parse_decision, rule_list)
from memory_harness.longmemeval_offline import ExpeLLongMemRuntime, LongMemTask, export_periodic_results, main
from memory_harness.maintenance_memory import MemoryArchive, MemoryVersion, transplant
from memory_harness.periodic import run_periodic
from memory_harness.longitudinal import study_cost
from memory_harness.records import ContextPolicy, plain
from tests.test_longmemeval_offline import Embedder


GOOD = "Check the applicable time before choosing an answer."
BAD = "Always select an earlier statement."


def memory(content=BAD):
    state, _ = apply_operations(empty_state(), [dict(kind="ADD", content=content)], "initial")
    return MemoryVersion(state)


def result(answer="wrong", score=0):
    return dict(seed=42, score=score, trace=dict(status="completed", answer=answer,
        events=[dict(type="completed", answer=answer)], criteria=dict(ground_truth="PRIVATE GOLD")))


def episode(index=1):
    return dict(id=f"task-{index}", question_id=f"q-{index}", question=f"Question {index}",
                history=[f"PRIVATE HISTORY {index}"], evaluation_scope="new-history-online")


class Model:
    config = ModelConfig("fixture", "http://fixture/chat", "openai")
    request_options = {}

    def __init__(self, mode="writer", rule_id=None):
        self.mode, self.rule_id, self.calls = mode, rule_id, []

    def with_seed(self, seed):
        clone = deepcopy(self)
        clone.calls = self.calls
        clone.config = replace(self.config, seed=seed)
        return clone

    def invoke(self, payload):
        self.calls.append(dict(role="task", request=deepcopy(payload)))
        text = json.dumps(payload)
        return dict(role="assistant", content="correct" if GOOD in text else "wrong")

    def complete(self, messages):
        self.calls.append(dict(role=self.mode, request=deepcopy(messages)))
        prompt = messages[0]["content"]
        if self.mode == "decision":
            return json.dumps(dict(decision="operate", rationale="Observed rule contradicts the applicable time check",
                must_preserve=[], proposal=dict(kind="expel_operations",
                    operations=[dict(kind="EDIT", id=self.rule_id, content=GOOD)])))
        if prompt.startswith("Reflect"):
            return json.dumps(dict(reflection=GOOD))
        if prompt.startswith("Abstract"):
            return json.dumps(dict(demonstration="Read evidence, check its applicability, then answer."))
        return json.dumps(dict(operations=[dict(kind="ADD", content=GOOD)]))


class Judge:
    def score(self, reference, answer):
        return int(answer == "correct")


class Scorer:
    def __init__(self, repair=True):
        self.repair = repair

    def score(self, question, trace):
        return dict(status="scored", quality=0.5 if self.repair else 1.0,
                    objective_quality=dict(score=4), memory_related=self.repair,
                    memory_diagnosis="The delivered rule omitted applicability checking")


def harness_at(root, initial, *, native_retries=0, repair=True):
    root = Path(root)
    pool = TrajectoryPool(root / "expel-trajectories")
    runtime = ExpeLLongMemRuntime(Embedder(), Model("task"),
        lambda t: LongMemTask(t, {}, Judge()), pool=pool, cache_path=root / "vectors.sqlite")
    writer = ExpeLWriter(Model(), pool, success_batch_size=100)
    policy = ExpeLOperationPolicy(Model("decision", initial.state.U[0].id if initial.state.U else None))
    return ExpeLHarness(runtime, Scorer(repair), policy, writer, root,
                        native_retries=native_retries, replay_seeds=(42,), max_repairs=1)


class ExpeLMemoryTests(TestCase):
    def test_settings_fail_closed_instead_of_silently_ignoring_typos(self):
        self.assertEqual(configuration({}), dict(native_retries=1, success_batch_size=4,
            demonstration_format="trajectory", demonstration_retriever="bge"))
        for values in ({"native_retry": 2}, {"native_retries": True}, {"success_batch_size": 0},
                       {"demonstration_format": "raw"}, {"demonstration_retriever": "faiss"}, None):
            with self.assertRaises(ValueError):
                configuration(values)

    def test_native_counts_edit_and_removal_are_transactional(self):
        original = memory()
        key = original.state.U[0].id
        state, _ = apply_operations(original.state, [dict(kind="EDIT", id=key, content=GOOD),
                                                   dict(kind="UPVOTE", id=key)], "observed")
        self.assertEqual(state.U[0].native["importance"], 4)
        self.assertEqual(state.U[0].fields["Content"], GOOD)
        state, _ = apply_operations(state, [dict(kind="DOWNVOTE", id=key)] * 4, "contradiction")
        self.assertEqual(state.U, ())
        self.assertEqual(original.state.U[0].native["importance"], 2)
        self.assertEqual(original.state.U[0].fields["Content"], BAD)
        with self.assertRaises(ValueError):
            apply_operations(original.state, [dict(kind="UPVOTE", id=key),
                                              dict(kind="EDIT", id="expel:rule:absent", content=GOOD)], "invalid")
        self.assertEqual(original.state.U[0].native["importance"], 2)

    def test_vote_order_is_used_by_writer_and_by_delivered_context(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            state, added = apply_operations(initial.state, [dict(kind="ADD", content=GOOD)], "next")
            good_id = added[0]["id"]
            promoted, _ = apply_operations(state, [dict(kind="UPVOTE", id=good_id)], "promote")
            self.assertEqual(promoted.U[0].id, good_id)
            # Old archives can contain the same rules in insertion order.
            old_archive = replace(promoted, U=tuple(reversed(promoted.U)))
            version = MemoryVersion(old_archive, ContextPolicy(memory_chars=len(GOOD)))
            self.assertEqual(rule_list(old_archive)[0]["id"], good_id)
            trace = harness_at(tmp, version).runtime.run(version, episode(), 42)
            delivered = trace["snapshot"].memory.U
            self.assertEqual([(unit.id, unit.fields["Content"]) for unit in delivered], [(good_id, GOOD)])

    def test_trajectory_examples_filter_overlap_and_fit_as_whole_records(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = harness_at(root, memory())
            runtime = harness.runtime
            pool = harness.writer.pool
            writer = ExpeLWriter(Model(), pool, demonstration_format="trajectory", success_batch_size=20)
            source = dict(episode(1), expel_history_keys=["source-family"])
            shared = dict(episode(2), expel_history_keys=["source-family"])
            unrelated = episode(3)
            output = result("actual observed answer", 1)
            output["trace"]["events"].append(dict(type="model_input", payload="PREVIOUS PROMPT"))
            version, _ = writer.update(MemoryVersion(empty_state()), source,
                                       [result("longer alternative observed answer", 1), output])
            legacy, _ = harness.writer.update(version, episode(4), [result("legacy answer", 1)])
            failed, _ = writer.update(legacy, episode(5), [result("wrong answer", 0)])
            self.assertEqual(writer.model.calls, [])
            runtime.system = ExpeLSystem(pool, Embedder(), root / "vectors.sqlite", demonstration_format="trajectory")
            self.assertEqual(runtime.system.recall(failed.state, shared["question"], episode=shared), [])
            self.assertEqual(runtime.system.recall(failed.state, source["question"], episode=source), [])
            recalled = runtime.system.recall(failed.state, unrelated["question"], episode=unrelated)
            self.assertEqual(len(recalled), 1)
            content = recalled[0].fields["Content"]
            self.assertEqual(content, "Past successful example\nQuestion: Question 1\nAnswer: actual observed answer")
            task = LongMemTask(unrelated, {}, Judge(), trajectory_examples=True)
            full = runtime.capture(failed, unrelated, task)
            self.assertIn(content, full.original_observation.prepared.payload["messages"][-1]["content"])
            truncated = runtime.capture(replace(failed, policy=ContextPolicy(memory_chars=len(content) - 1)), unrelated, task)
            self.assertNotIn("Past successful example", truncated.original_observation.prepared.payload["messages"][-1]["content"])
            self.assertEqual(len(truncated.retrieval.view.native["expel_retrieved"]), 1)

    def test_failure_only_and_unknown_feedback_never_invent_success(self):
        with TemporaryDirectory() as tmp:
            writer = ExpeLWriter(Model(), TrajectoryPool(tmp), success_batch_size=2)
            initial = MemoryVersion(empty_state())
            after, details = writer.update(initial, episode(), [result()])
            self.assertEqual(after.state.U, ())
            self.assertEqual(writer.model.calls, [])
            self.assertEqual(len(after.state.native["attempts"]), 1)
            unknown, _ = writer.update(after, episode(2), [result(score=None)])
            self.assertEqual(unknown, after)
            self.assertEqual(details["native_operations"], [])

    def test_success_chunks_and_successful_demonstrations_are_distinct_memories(self):
        with TemporaryDirectory() as tmp:
            pool = TrajectoryPool(Path(tmp) / "pool")
            writer = ExpeLWriter(Model(), pool, success_batch_size=2)
            one, _ = writer.update(MemoryVersion(empty_state()), episode(), [result("correct", 1)])
            self.assertFalse(one.state.U)
            two, details = writer.update(one, episode(2), [result("correct", 1)])
            self.assertEqual(len(two.state.U), 1)
            self.assertEqual(two.state.U[0].native["importance"], 2)
            self.assertEqual(two.state.native["pending_successes"], [])
            self.assertEqual(details["native_operations"][0]["kind"], "ADD")
            recalled = ExpeLSystem(pool, Embedder(), Path(tmp) / "vectors.sqlite").recall(two.state, "new question")
            self.assertEqual(len(recalled), 3)
            self.assertTrue(all(u.native["immutable"] for u in recalled[1:]))
            self.assertNotIn("PRIVATE GOLD", json.dumps([pool.read(k) for k in two.state.native["attempts"]]))
            self.assertNotIn("PRIVATE HISTORY", json.dumps(plain(recalled)))
            archive = MemoryArchive(Path(tmp) / "versions")
            self.assertEqual(archive.read(archive.save(two)), two)

    def test_contrasts_require_the_same_question_and_context(self):
        with TemporaryDirectory() as tmp:
            writer = ExpeLWriter(Model(), TrajectoryPool(tmp), success_batch_size=100)
            failed, _ = writer.update(MemoryVersion(empty_state()), episode(), [result()])
            unrelated, _ = writer.update(failed, episode(2), [result("correct", 1)])
            self.assertFalse(unrelated.state.U)
            changed_history = dict(episode(), history=["OTHER CONTEXT"])
            unrelated, _ = writer.update(unrelated, changed_history, [result("correct", 1)])
            self.assertFalse(unrelated.state.U)
            alias = dict(episode(), id="replay:task-1")
            paired, details = writer.update(unrelated, alias, [result("correct", 1)])
            self.assertEqual(len(paired.state.U), 1)
            self.assertEqual(len(paired.state.native["compared_pairs"]), 1)
            self.assertEqual(len(details["native_operations"]), 1)

    def test_maintenance_rejects_factual_demo_partial_and_policy_edits(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            harness = harness_at(tmp, initial)
            captured = harness.runtime.run(initial, episode(), 42)
            raw = harness.policy.decide(captured["snapshot"], {}, {})
            decision = parse_decision(raw)
            candidate = apply_rule_decision(initial, captured["snapshot"], decision)
            self.assertEqual(candidate.state.U[0].fields["Content"], GOOD)
            self.assertEqual(candidate.state.native, initial.state.native)
            for key in ("history:1", "expel:demo:1", "expel:rule:missing"):
                bad = deepcopy(decision)
                bad["proposal"]["operations"][0]["id"] = key
                with self.assertRaises(ValueError):
                    apply_rule_decision(initial, captured["snapshot"], bad)
            partial = replace(initial, policy=ContextPolicy(memory_chars=10))
            snapshot = harness.runtime.run(partial, episode(), 42)["snapshot"]
            with self.assertRaisesRegex(ValueError, "complete snapshot"):
                apply_rule_decision(partial, snapshot, decision)
            with self.assertRaises(ValueError):
                parse_decision(dict(decision="operate", rationale="expand", must_preserve=[],
                                    proposal=dict(kind="context_policy_change", memory_chars=20000)))
            # A native update to a target rule cannot be overwritten by a stale patch.
            current, _ = apply_operations(initial.state, [dict(kind="UPVOTE", id=initial.state.U[0].id)], "newer")
            with self.assertRaisesRegex(ValueError, "changed since"):
                transplant(initial, candidate, replace(initial, state=current))


class ExpeLExperimentTests(TestCase):
    def test_native_cost_receipts_survive_interruption_without_double_counting(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "experience.json.expel"
            nested.mkdir()
            call = dict(id="one-actual-call", role="experience_writer", model_calls=1, total_tokens=12)
            (nested / "reflection-0.json").write_text(json.dumps(dict(calls=[call], expel_native_call=True)))
            # An interrupted learner has no experience.json, but its completed call costs remain.
            first = study_cost(root)
            self.assertEqual(first["experience_writer"]["model_calls"], 1)
            self.assertEqual(first["experience_writer"]["total_tokens"], 12)
            (root / "experience.json").write_text(json.dumps(dict(calls=[call])))
            self.assertEqual(study_cost(root), first)

    def test_real_cli_wires_expel_and_exports_all_three_arms_without_external_calls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text(json.dumps({role: dict(model="fixture", endpoint="http://fixture/chat", protocol="openai")
                for role in ("task", "trajectory_judge", "decision", "experience_writer")}))
            tasks = [episode(i) for i in range(1, 4)]
            refs = {t["question_id"]: {} for t in tasks}
            with patch("memory_harness.longmemeval_offline.data._fetch"), \
                 patch("memory_harness.longmemeval_offline.data._rows", side_effect=lambda path: iter([])), \
                 patch("memory_harness.longmemeval_offline.data._longmem_split", return_value=({}, None)), \
                 patch("memory_harness.longmemeval_offline.build_study", return_value=(tasks, [], refs, dict(counts=dict(tasks=3)))), \
                 patch("memory_harness.longmemeval_offline.prepare_rubric", return_value=root / "rubric.py"), \
                 patch("memory_harness.benchmark_prefix_validation.prepare_tokenizer"), \
                 patch("memory_system.bounded_reasoningbank.LengthBoundedBge", side_effect=lambda embedder: embedder), \
                 patch("memory_harness.longmemeval_offline.make_embedder", return_value=Embedder()), \
                 patch("memory_harness.longmemeval_offline.make_chat", side_effect=lambda cfg, role, seed: Model(role)), \
                 patch("memory_harness.longmemeval_offline.AnswerJudge", return_value=Judge()), \
                 patch("memory_harness.longmemeval_offline.TrajectoryQualityScorer", return_value=Scorer(False)):
                main(["--config", str(config), "--root", str(root / "study"), "--data-dir", str(root / "data"),
                      "--memory-system", "expel", "--maintenance-every", "2", "--seeds", "42"])
            plan = json.loads((root / "study/study-plan.json").read_text())
            self.assertEqual(plan["memory_system"], "expel")
            self.assertEqual(plan["backend_settings"], configuration({}))
            report = json.loads((root / "study/report.json").read_text())
            self.assertEqual(report["memory_system"], "expel")
            self.assertEqual(len(report["rows"]), 9)
            self.assertTrue((root / "study/longmemeval-summary.json").is_file())

    def test_vote_only_candidate_is_rejected_without_committing_count(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            harness = harness_at(tmp, initial)
            key = initial.state.U[0].id
            harness.policy.decide = lambda *args: dict(decision="operate", rationale="New support hypothesis",
                must_preserve=[], proposal=dict(kind="expel_operations", operations=[dict(kind="UPVOTE", id=key)]))
            report = run_periodic(harness, [episode()], initial, every=1, seeds=(42,))
            self.assertEqual(report["cycles"][0]["repairs"][0]["status"], "rejected")
            final = harness.archive.read(report["final_heads"]["42"]["harness"])
            self.assertEqual(final.state.U[0].native["importance"], 2)

    def test_periodic_repair_transfers_to_future_tasks_and_resume_reuses_calls(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            harness = harness_at(tmp, initial)
            tasks = [episode(i) for i in range(1, 6)]
            original = deepcopy(initial)
            report = run_periodic(harness, tasks, initial, every=2, seeds=(42,))
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["memory_system"], "expel")
            self.assertEqual(initial, original)
            rows = {(r["ordinal"], r["arm"]): r for r in report["rows"]}
            self.assertEqual(rows[1, "harness"]["score"], 0)
            self.assertEqual(rows[3, "native"]["score"], 0)
            self.assertEqual(rows[3, "harness"]["score"], 1)
            self.assertEqual(report["cycles"][0]["repairs"][0]["status"], "accepted")
            self.assertTrue(report["cycles"][0]["replay_control"])
            refs = report["final_heads"]["42"]
            native, maintained = (harness.archive.read(refs[k]) for k in ("native", "harness"))
            self.assertEqual(native.state.U[0].fields["Content"], BAD)
            self.assertEqual(maintained.state.U[0].fields["Content"], GOOD)
            self.assertEqual(len(native.state.native["attempts"]), 5)
            self.assertEqual(len(maintained.state.native["attempts"]), 5)
            summary = export_periodic_results(tmp, report)
            self.assertEqual(summary["memory_system"], "expel")
            self.assertEqual(len((Path(tmp)/"predictions/harness-42.jsonl").read_text().splitlines()), 5)
            counts = [len(m.calls) for m in (harness.runtime.task_model, harness.writer.model, harness.policy.model)]
            self.assertEqual(run_periodic(harness, tasks, initial, every=2, seeds=(42,)), report)
            self.assertEqual(counts, [len(m.calls) for m in (harness.runtime.task_model, harness.writer.model, harness.policy.model)])
            harness.native_retries = 1
            with self.assertRaisesRegex(ValueError, "binding differs"):
                run_periodic(harness, tasks, initial, every=2, seeds=(42,))

    def test_native_retry_keeps_first_score_and_reflections_do_not_persist(self):
        with TemporaryDirectory() as tmp:
            initial = MemoryVersion(empty_state())
            harness = harness_at(tmp, initial, native_retries=1, repair=False)
            report = run_periodic(harness, [episode(i) for i in range(1, 4)], initial, every=2, seeds=(42,))
            self.assertEqual(report["rows"][0]["score"], 0)
            learned = json.loads((Path(tmp)/"seed-42/stream/0001/common/experience.json").read_text())
            self.assertEqual(learned["native_retries"], 1)
            self.assertEqual(learned["original_stream_score"], 0)
            self.assertEqual(learned["native_operations"][0]["kind"], "ADD")
            after = harness.archive.read(learned["memory_ref"])
            self.assertEqual(len(after.state.native["attempts"]), 2)
            self.assertNotIn("active_reflections", after.state.native)
            self.assertTrue(all(row["score"] == 1 for row in report["rows"] if row["ordinal"] > 1))
            reflected_calls = [c for c in harness.writer.model.calls if c["request"][0]["content"].startswith("Reflect")]
            self.assertEqual(len(reflected_calls), 1)

    def test_interrupted_retry_resumes_without_regenerating_reflection(self):
        with TemporaryDirectory() as tmp:
            initial = MemoryVersion(empty_state())
            harness = harness_at(tmp, initial, native_retries=1, repair=False)
            execute = harness.runtime.run
            interrupted = []
            def run(version, task, seed):
                if "active_reflections" in version.state.native and not interrupted:
                    interrupted.append(True)
                    raise KeyboardInterrupt("fixture interruption")
                return execute(version, task, seed)
            harness.runtime.run = run
            with self.assertRaises(KeyboardInterrupt):
                run_periodic(harness, [episode()], initial, every=2, seeds=(42,))
            report = run_periodic(harness, [episode()], initial, every=2, seeds=(42,))
            self.assertEqual(report["status"], "completed")
            self.assertEqual(sum(c["request"][0]["content"].startswith("Reflect") for c in harness.writer.model.calls), 1)
