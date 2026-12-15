import copy
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch

from traceevo.alfworld_adapter import (
    ALF_COMMIT,
    TYPES,
    inventory,
    make_manifest,
    validate_manifest,
)
from traceevo.audit import audit
from traceevo.cli import load_config
from traceevo.core import AgentTraceRecorder, Artifacts, MemoryStore, TaskInput, publish
from traceevo.memory import InvalidMemoryOutput, MemoryDelivery, MemoryRanker, eligible, memory_object
from traceevo.models import MaaSClient, ModelError, validate_vectors
from traceevo.runner import EpisodeRunner, make_policy, usage_from

ROOT = Path(__file__).resolve().parents[1]


class FakeEnv:
    def __init__(
        self, score=1, error=False, initial="Visible cabinet. Your task is to organize a simulated room."
    ):
        self.value = score
        self.error = error
        self.initial = initial
        self.seed_applied = True
        self.closed = False

    def reset(self):
        return "organize a simulated room", self.initial

    def step(self, action):
        if self.error:
            raise RuntimeError("environment failure")
        return "Public observation: command acknowledged.", True

    def score(self):
        return self.value

    def close(self):
        self.closed = True


class FakeModel:
    def __init__(self, mode="valid", missing_usage=False):
        self.mode = mode
        self.missing_usage = missing_usage
        self.inputs = []
        self.n = 0

    def chat(self, messages, role, rec):
        self.inputs.append((role, copy.deepcopy(messages)))
        self.n += 1
        cid = f"fake-{self.n}"
        rec.emit(
            "model_request",
            call_id=cid,
            logical_call_id=cid,
            attempt=1,
            role=role,
            request={"messages": copy.deepcopy(messages)},
        )
        if self.mode == "timeout" and role == "task":
            rec.emit("model_error", call_id=cid, role=role, error_type="timeout", usage=None)
            raise ModelError("timeout")
        if role == "task":
            text = "look"
        else:
            if self.mode == "bad_extract":
                text = "not JSON"
            else:
                seq = next(
                    e["sequence"]
                    for e in json.loads(messages[-1]["content"])["events"]
                    if e["event_type"] == "observation"
                )
                item = dict(
                    title="Check feedback",
                    applicable_conditions="After issuing a command",
                    strategy="Read the returned observation before choosing another command",
                    failure_warnings="Do not assume an action succeeded",
                    source_event_sequences=[seq],
                    evidence_status="observed",
                )
                if self.mode == "bad_source":
                    item["source_event_sequences"] = [9999]
                if self.mode == "hypothesis":
                    item["evidence_status"] = "hypothesis"
                text = json.dumps({"items": [] if self.mode == "empty" else [item]})
        rec.emit(
            "model_response",
            call_id=cid,
            role=role,
            actual_model="fake",
            content=text,
            usage={} if self.missing_usage else dict(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        )
        return text


class FakeEmbed:
    def __init__(self):
        self.calls = []

    def embed(self, texts, rec):
        self.calls.extend(texts)
        return [[1.0, 0.0] for _ in texts]


class BaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a = Artifacts(self.root / "artifacts")
        self.store = MemoryStore(self.a, "scope")
        self.empty = self.store.empty()
        self.cfg, self.texts = load_config(ROOT / "configs/base.json")
        self.cfg["embedding"]["dimensions"] = 2
        self.cfg["max_steps"] = 2
        self.policy = make_policy(self.a, self.cfg, *self.texts)
        self.model = FakeModel()
        self.emb = FakeEmbed()
        self.runner = EpisodeRunner(self.a, self.store, self.model, self.emb, self.cfg, self.policy)

    def run_task(self, i, bank=None, phase="learn", arm="B", env=None, runner=None, case=None, expected=None):
        key = f"{i:03d}-{arm}"
        folder = self.root / phase / "attempts" / key / f"attempt-{i}-{arm}"
        r = (runner or self.runner).run(
            env or FakeEnv(),
            dict(
                task_id=f"t{i}",
                task_type=TYPES[i % 6],
                split="valid_seen" if phase == "dev" else "train",
                dataset_revision="fake-data",
                case_fingerprint=case or f"case{i}",
            ),
            i,
            bank or self.empty,
            phase=phase,
            arm=arm,
            run_id="fake-run",
            attempt_dir=folder,
            expected_initial_ref=expected,
        )
        publish(folder / "result.json", r)
        if r["score"] is not None and r["learning_status"] != "error":
            publish(self.root / phase / "receipts" / (key + ".json"), r)
        return r

    def test_immutable_and_integrity(self):
        ref = self.a.put("raw_trajectory", {"x": 1})
        self.assertEqual(ref, self.a.put("raw_trajectory", {"x": 1}))
        path = self.a.root / (ref + ".json")
        self.assertRaises(ValueError, publish, path, {"x": 2})
        self.assertEqual(self.a.get(ref), {"x": 1})
        path.write_text('{"x":2}')
        self.assertRaises(ValueError, self.a.get, ref)

    def test_success_failure_unknown_and_reuse(self):
        first = self.run_task(0)
        self.assertEqual(first["score"], 1)
        self.assertEqual(first["B"], [])
        self.assertEqual(first["D"], [])
        self.assertEqual(first["learning_status"], "written")
        next_ = self.run_task(1, first["bank_after_ref"], env=FakeEnv(score=0))
        self.assertEqual(next_["score"], 0)
        self.assertEqual(len(next_["D"]), 1)
        self.assertEqual(next_["learning_status"], "written")
        third = self.run_task(2, next_["bank_after_ref"], env=FakeEnv(error=True))
        self.assertIsNone(third["score"])
        self.assertEqual(third["bank_after_ref"], next_["bank_after_ref"])
        self.assertEqual(third["learning_status"], "skipped_unknown")
        self.assertEqual(len(self.store.items(self.empty)), 0)
        self.assertEqual(len(self.store.items(first["bank_after_ref"])), 1)
        self.assertEqual(len(self.store.items(next_["bank_after_ref"])), 2)
        self.assertFalse(audit(self.root, "learn")["consistency_errors"])

    def test_freeze_eval_and_equal_prompt(self):
        tr = self.run_task(0)
        bank = tr["bank_after_ref"]
        start = len(self.model.inputs)
        a = self.run_task(60, self.empty, phase="dev", arm="A")
        b = self.run_task(60, bank, phase="dev", arm="B", expected=a["initial_ref"])
        self.assertEqual(a["D"], [])
        self.assertEqual(len(b["D"]), 1)
        self.assertEqual(b["bank_after_ref"], bank)
        self.assertEqual(a["bank_after_ref"], self.empty)
        am, bm = [m for role, m in self.model.inputs[start:] if role == "task"]
        self.assertEqual(am[0], bm[0])
        self.assertEqual(
            am[1]["content"].split("End historical experience.")[1],
            bm[1]["content"].split("End historical experience.")[1],
        )
        self.assertEqual(len(self.model.inputs[start:]), 2)
        self.assertFalse(audit(self.root, "dev")["consistency_errors"])

    def test_paired_mismatch_stops_before_api(self):
        r = self.run_task(60, phase="dev", arm="B", expected="bad")
        self.assertIsNone(r["score"])
        self.assertEqual(self.model.inputs, [])

    def test_future_same_case_hypothesis_filters(self):
        r = self.run_task(5)
        item = self.store.items(r["bank_after_ref"])[0]
        task = TaskInput("other", 4, "scope", "train", "x", "x", "d", "other")
        self.assertFalse(eligible(item, task))
        self.assertFalse(eligible(item, TaskInput("other", 6, "scope", "train", "x", "x", "d", "case5")))
        self.assertFalse(
            eligible(
                dict(item, evidence_status="hypothesis"),
                TaskInput("other", 6, "scope", "train", "x", "x", "d", "different"),
            )
        )
        rec = AgentTraceRecorder(self.root / "retrieval.jsonl", {}, self.a)
        batch = self.runner.retriever.retrieve(task, r["bank_after_ref"], rec)
        rec.seal()
        self.assertEqual(batch["C"], [])
        self.assertEqual(self.emb.calls, [])

    def test_source_rejection_and_idempotent_commit(self):
        r = self.run_task(0)
        sr = self.a.get(r["system_trace_ref"])
        receipt_ref = next(
            self.a.get(e["output_ref"])["extraction_ref"] for e in sr["events"] if e.get("stage") == "extract"
        )
        items = self.a.get(receipt_ref)["items"]
        self.assertEqual(
            self.store.commit(self.empty, items, r["raw_ref"], receipt_ref, r["attempt_id"]),
            r["bank_after_ref"],
        )
        bad = copy.deepcopy(items)
        bad[0]["source_trajectory_ids"] = ["unknown"]
        bad_receipt = self.a.put("extraction", dict(raw_ref=r["raw_ref"], items=bad))
        self.assertRaises(ValueError, self.store.commit, self.empty, bad, r["raw_ref"], bad_receipt, "bad")
        self.assertRaises(
            ValueError, self.store.commit, r["bank_after_ref"], items, r["raw_ref"], receipt_ref, "bad"
        )

    def test_bad_extraction_is_not_committed(self):
        for i, mode in enumerate(["bad_source", "bad_extract"]):
            runner = EpisodeRunner(self.a, self.store, FakeModel(mode), self.emb, self.cfg, self.policy)
            r = self.run_task(i, runner=runner)
            self.assertEqual(r["learning_status"], "error")
            self.assertEqual(r["bank_after_ref"], self.empty)
            self.assertIsNotNone(r["raw_ref"])

    def test_quarantine_keeps_score_and_stops_on_non_parser_errors(self):
        cfg = dict(self.cfg, quarantine_invalid=True)
        for i, mode in enumerate(("bad_source", "bad_extract")):
            runner = EpisodeRunner(self.a, self.store, FakeModel(mode), self.emb, cfg, self.policy)
            row = self.run_task(i, runner=runner)
            self.assertEqual((row["score"], row["learning_status"]), (1, "quarantined"))
            self.assertEqual(row["bank_after_ref"], self.empty)
            self.assertEqual(row["system_cost"]["logical_calls"], 1)
        self.assertFalse(audit(self.root, "learn")["consistency_errors"])
        runner = EpisodeRunner(self.a, self.store, self.model, self.emb, cfg, self.policy)
        with patch.object(self.store, "commit", side_effect=ValueError("wrong scope")):
            self.assertEqual(self.run_task(2, runner=runner)["learning_status"], "error")
        with patch.object(runner.extractor, "extract", side_effect=ModelError("HTTP_429")):
            self.assertEqual(self.run_task(3, runner=runner)["learning_status"], "error")

    def test_alias_keeps_evidence_and_rejects_ambiguous_fields(self):
        raw = self.run_task(0)["raw_ref"]
        writer = self.runner.extractor
        initial = next(
            e["sequence"] for e in self.a.get(raw)["events"] if e["event_type"] == "initial_observation"
        )
        item = dict(
            title="x",
            applicable_conditions="x",
            strategy="x",
            failure_warnings="x",
            source_sequences=[initial],
            evidence_status="observed",
        )

        def parse(items):
            view = self.a.put("learning_view", writer.learning_view(raw, True))
            text = "```json\n" + json.dumps(dict(items=items)) + "\n```"
            ref = self.a.put("extraction_response", dict(text=text))
            return writer.from_response(raw, view, ref, Mock())

        results, ref = parse([dict(item, title=str(i)) for i in range(4)])
        self.assertEqual([x["title"] for x in results], ["0", "1", "2"])
        self.assertEqual(self.a.get(ref)["normalized_indices"], [0, 1, 2, 3])
        self.assertEqual(results[0]["source_event_sequences"], [initial])
        self.assertNotIn("source_sequences", results[0])
        for invalid in [
            dict(item, source_event_sequences=[initial]),
            dict(item, source_sequences=[99999]),
            dict(item, source_sequences=[True]),
            dict(item, extra="x"),
        ]:
            with self.assertRaises(InvalidMemoryOutput):
                parse([item] * 3 + [invalid])
        with self.assertRaises(InvalidMemoryOutput):
            memory_object('{"items":[],"items":[]}')

    def test_no_experience(self):
        r = self.run_task(
            0, runner=EpisodeRunner(self.a, self.store, FakeModel("empty"), self.emb, self.cfg, self.policy)
        )
        self.assertEqual(r["learning_status"], "no_items")
        self.assertEqual(r["bank_after_ref"], self.empty)

    def test_failure_timeout_and_missing_usage(self):
        r = self.run_task(
            0, runner=EpisodeRunner(self.a, self.store, FakeModel("timeout"), self.emb, self.cfg, self.policy)
        )
        self.assertIsNone(r["score"])
        self.assertIsNone(r["agent_cost"]["total_tokens"])
        self.assertEqual(r["agent_cost"]["error_count"], 1)
        r = self.run_task(
            1,
            runner=EpisodeRunner(
                self.a, self.store, FakeModel(missing_usage=True), self.emb, self.cfg, self.policy
            ),
        )
        self.assertIsNone(r["agent_cost"]["total_tokens"])
        self.assertEqual(r["agent_cost"]["total_tokens_known_sum"], 0)

    def test_feedback_gate_and_no_private_fields(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["feedback_to_extractor"] = False
        p = make_policy(self.a, cfg, *self.texts)
        m = FakeModel()
        self.run_task(0, runner=EpisodeRunner(self.a, self.store, m, self.emb, cfg, p))
        view = json.loads([x for role, x in m.inputs if role == "extractor"][0][-1]["content"])
        self.assertNotIn("authorized_outcome", view)
        self.assertNotIn("task_id", view)
        self.assertNotIn("model_request", str(view))
        self.assertNotEqual(self.policy, p)

    def test_ranking_budget_unicode_and_actual_payload(self):
        rows = [
            dict(
                experience_id=k,
                version=1,
                score=1.0,
                item=dict(
                    title="经验" + k, applicable_conditions="条件", strategy="策略", failure_warnings="警告"
                ),
            )
            for k in ("c", "b", "a", "d")
        ]
        ranked = MemoryRanker(3).rank({"C": rows})
        self.assertEqual(ranked["after"], ["a", "b", "c", "d"])
        task = TaskInput("t", 1, "scope", "train", "x", "obs", "d", "x")
        p = MemoryDelivery(0).prepare(task, ranked, "prompt", "fewshot")
        self.assertEqual(p["prepared_ids"], [])
        self.assertEqual(len(p["omitted"]), 3)
        p = MemoryDelivery(1000).prepare(task, ranked, "prompt", "fewshot")
        self.assertEqual(MemoryDelivery.verify(p["messages"], p), ["a", "b", "c"])
        m = copy.deepcopy(p["messages"])
        m[1]["content"] = "corrupt"
        self.assertEqual(MemoryDelivery.verify(m, p), [])

    def test_scope_isolation(self):
        self.assertRaises(ValueError, MemoryStore(self.a, "smoke").open, self.empty)

    def test_vector_contract(self):
        for vec in ([[0, 0]], [[float("nan"), 1]], [[True, 1]], [[1]], [[1, 2], [3, 4]]):
            self.assertRaises(ValueError, validate_vectors, vec, 1, 2)
        self.assertEqual(validate_vectors([[1, 2]], 1, 2), [[1, 2]])

    def test_restart_bank_read_and_trace_open_exclusive(self):
        r = self.run_task(0)
        other = MemoryStore(Artifacts(self.a.root), "scope")
        self.assertEqual(other.items(r["bank_after_ref"]), self.store.items(r["bank_after_ref"]))
        path = self.root / "x.jsonl"
        rec = AgentTraceRecorder(path, {}, self.a)
        rec.emit("start")
        rec.close()
        self.assertRaises(FileExistsError, AgentTraceRecorder, path, {}, self.a)


class ProviderTests(unittest.TestCase):
    def test_maas_request_retry_redaction_and_seed(self):
        cfg, _ = load_config(ROOT / "configs/base.json")
        bodies = []
        secret = "FAKE_SECRET_TEST_ONLY"
        n = [0]

        def open_(req, timeout):
            bodies.append(json.loads(req.data))
            n[0] += 1
            if n[0] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "rate limit", {"Retry-After": "0"}, None)
            return io.BytesIO(
                json.dumps(
                    {
                        "id": "fake",
                        "model": cfg["chat"]["model"],
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": "look", "reasoning_content": "HIDDEN_SENTINEL"},
                            }
                        ],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                    }
                ).encode()
            )

        with tempfile.TemporaryDirectory() as t:
            rec = AgentTraceRecorder(Path(t) / "trace.jsonl", {}, Artifacts(Path(t) / "a"))
            c = MaaSClient(cfg["chat"], key=secret, opener=open_, sleeper=lambda _: None)
            self.assertEqual(c.chat([{"role": "user", "content": "test"}], "task", rec), "look")
            rec.seal()
            self.assertEqual(bodies[0], bodies[1])
            self.assertNotIn("seed", bodies[0])
            self.assertEqual(bodies[0]["thinking"], {"type": "disabled"})
            self.assertNotIn(secret, str(rec.events))
            self.assertNotIn("HIDDEN_SENTINEL", str(rec.events))
            self.assertEqual(usage_from(rec.events)["attempts"], 2)
            self.assertIsNone(usage_from(rec.events)["total_tokens"])

    def test_wrong_model_rejected(self):
        cfg, _ = load_config(ROOT / "configs/base.json")
        with tempfile.TemporaryDirectory() as t:
            rec = AgentTraceRecorder(Path(t) / "trace.jsonl", {}, Artifacts(Path(t) / "a"))
            c = MaaSClient(
                cfg["chat"], key="test", opener=lambda *a, **k: io.BytesIO(b'{"model":"unexpected"}')
            )
            self.assertRaises(ModelError, c.chat, [], "task", rec)
            rec.seal()


class ManifestTests(unittest.TestCase):
    def test_balanced_nonoverlap_selection(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for split, n in [("train", 13), ("valid_seen", 6)]:
                for typ in TYPES:
                    for i in range(n):
                        p = root / "json_2.1.1" / split / typ / str(i)
                        p.mkdir(parents=True)
                        (p / "traj_data.json").write_text(
                            json.dumps({"task_type": typ, "private": "SENTINEL"})
                        )
                        (p / "game.tw-pddl").write_text(
                            json.dumps({"solvable": True, "tag": f"{split}/{typ}/{i}"})
                        )
            with patch(
                "traceevo.alfworld_adapter.verify_install",
                return_value={"commit": ALF_COMMIT, "alfworld": "mock", "textworld": "mock"},
            ):
                m = make_manifest(root, root, root / "manifest.json")
                m2 = make_manifest(root, root, root / "manifest2.json")
                with self.assertRaisesRegex(ValueError, "Full Valid Seen"):
                    make_manifest(root, root, root / "full.json", eval_set="full")
                with patch("traceevo.alfworld_adapter.FULL_SEEN_COUNTS", dict.fromkeys(TYPES, 6)):
                    full = make_manifest(root, root, root / "full.json", eval_set="full")
                    validate_manifest(full)
                    self.assertEqual(len(full["groups"]["dev"]), 36)
                    self.assertEqual(m["groups"]["learn"], full["groups"]["learn"])
                    full["groups"]["dev"].pop()
                    self.assertRaises(ValueError, validate_manifest, full)
                self.assertEqual(m, m2)
                validate_manifest(m)
                self.assertEqual([len(m["groups"][g]) for g in ("smoke", "learn", "dev")], [12, 60, 30])
                self.assertNotIn("SENTINEL", str(m))
                self.assertRaises(ValueError, inventory, root, "valid_unseen")
                bad = copy.deepcopy(m)
                bad["groups"]["learn"][0] = bad["groups"]["smoke"][0]
                self.assertRaises(ValueError, validate_manifest, bad)

    def test_insufficient_counts_report(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for split in ("train", "valid_seen"):
                (root / "json_2.1.1" / split).mkdir(parents=True)
            with patch("traceevo.alfworld_adapter.verify_install", return_value={"commit": ALF_COMMIT}):
                self.assertRaises(ValueError, make_manifest, root, root, root / "manifest.json")
                self.assertTrue((root / "manifest.insufficient.json").exists())


if __name__ == "__main__":
    unittest.main()
