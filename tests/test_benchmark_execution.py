from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness import benchmark_execution as run
from memory_harness import benchmark_native as native
from memory_harness.records import plain
from memory_system.reasoningbank.retrieval import BgeConfig


class Embeddings:
    model = "bge-m3"
    endpoint = BgeConfig.endpoint

    def __init__(self, requests):
        self.requests = requests
        self.calls = []

    def embed(self, texts):
        self.requests.append(list(texts))
        self.calls.append(
            dict(
                id=str(len(self.requests)),
                request={"input": texts},
                role="embedding",
                input_tokens=1,
                output_tokens=0,
                total_tokens=1,
            )
        )
        return [[1.0, 0.2 if "blue" in text else 0.1] for text in texts]


class ExecutionTests(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.settings = dict(
            rank="native",
            recall="native",
            extraction="native",
            top_n=2,
            context_strategy="plain-fields-v1",
            memory_chars=340,
        )
        chat = dict(model="fixture", endpoint="http://local.invalid/api/chat", protocol="ollama")
        self.cfg = dict(
            memory_embedding=plain(BgeConfig()), memory_chat=chat, task=chat, max_attempts=2, task_calls=1
        )
        self.case = dict(
            benchmark="longmemeval",
            split="dev",
            id="q1",
            group="g",
            category="multi-session",
            question="Which cat was blue?",
            history=[
                "Session 1\nuser: The cat was blue.\nassistant: OK",
                "Session 2\nuser: The garden was green.",
            ],
        )
        self.embed_calls = []
        self.stack.enter_context(
            mock.patch.object(native, "_memory_model", side_effect=lambda *args: Embeddings(self.embed_calls))
        )
        self.http = self.stack.enter_context(
            mock.patch(
                "memory_harness.agents.post_json",
                return_value=dict(
                    model="fixture",
                    message={"role": "assistant", "content": "blue cat"},
                    prompt_eval_count=7,
                    eval_count=2,
                ),
            )
        )

    def formal(self, case, arm, seed=42, system="reasoningbank"):
        qid = sha256(case["id"].encode()).hexdigest()[:20]
        return self.root / "predictions" / case["split"] / case["benchmark"] / system / qid / str(seed) / arm

    def test_prefix_passages_preserves_first_source_and_runs_without_a_proposer(self):
        from memory_system import prefix_passages

        history = ["Session 1\nuser: The denominator is 100.\nassistant: " + "Here is the blue guide. " * 20,
                   "Session 2\nuser: The numerator is 20."]
        config = dict(self.cfg, qwen_digest="fixture", task=dict(self.cfg["task"], timeout=120))
        directory = self.root / "ordinary"
        with mock.patch.object(prefix_passages, "verify_ollama_model", return_value="fixture"):
            answer = prefix_passages.answer(history, "What is the blue numerator?", config, self.settings, 42, directory)
            capture = native.read_json(directory / "capture.json")["snapshot"]
            units = capture["memory"]["U"]
            self.assertTrue(units[0]["fields"]["Content"].startswith("Session 1\nuser: The denominator is 100."))
            self.assertIn("The numerator is 20.", units[1]["fields"]["Content"])
            self.assertEqual(capture["retrieval"]["hits"][0]["native"]["strategy"], prefix_passages.VERSION)
            self.assertEqual(answer["task_usage"]["model_calls"], 1)
            (directory / "answer.json").unlink()
            self.http.side_effect = AssertionError("Recover the existing native QA receipt")
            self.assertEqual(prefix_passages.answer(history, "What is the blue numerator?", config,
                                                    self.settings, 42, directory), answer)
            self.http.assert_called_once()

    def test_bounded_validation_runs_registered_native_control_and_distinct_frozen_candidate(self):
        from types import SimpleNamespace
        from memory_harness.records import ref
        from memory_system import bounded_reasoningbank as rb, frozen, prefix_passages

        class CharacterTokenizer:
            def encode(self, text):
                offsets = [(i, i + 1) for i in range(len(text))]
                return SimpleNamespace(ids=[0] * (len(text) + 2), offsets=[(0, 0), *offsets, (0, 0)],
                                       special_tokens_mask=[1, *([0] * len(text)), 1])

        self.stack.enter_context(mock.patch.object(rb, "tokenizer", return_value=CharacterTokenizer()))
        value, change = rb.embedding_input("蓝" * 8191)
        self.assertEqual((len(value), change["input_tokens"], change["sent_tokens"]), (8190, 8193, 8192))
        self.assertEqual(rb.embedding_input(" cat  blue "), (" cat  blue ", None))
        history = [self.case["history"][0] + "\nassistant: " + "The blue cat was nearby. " * 24, self.case["history"][1]]
        case = dict(self.case, split="validation", history=history)
        changed = dict(self.settings, rank=prefix_passages.VERSION)
        a, b = self.formal(case, "A"), self.formal(case, "B")
        self.assertFalse(rb.registered_control(a, case, self.cfg, self.settings))
        native.bind(self.root / "registration.json", {"original": 1})
        native.bind(self.root / "bounded-reasoningbank.json", dict(parent=ref({"original": 1}), versions={
            "A": rb.version_for("reasoningbank", self.cfg, self.settings)}))
        self.assertTrue(rb.registered_control(a, case, self.cfg, self.settings))
        frozen.normal_prediction(a, case, "reasoningbank", self.cfg, self.settings, 42, "A")
        # The full-size protocol also runs identity B when validation retained A.
        with mock.patch.object(rb, "predict", return_value={}) as identity:
            frozen.normal_prediction(b, case, "reasoningbank", self.cfg, self.settings, 42, "B")
            identity.assert_called_once()
        score = frozen.normal_prediction(b, case, "reasoningbank", self.cfg, changed, 42, "B")
        a_capture, b_capture = [native.read_json(d / "capture.json")["snapshot"] for d in (a, b)]
        self.assertNotEqual(a_capture["original_observation"]["prepared"]["payload"], b_capture["original_observation"]["prepared"]["payload"])
        self.assertEqual(b_capture["retrieval"]["hits"][0]["native"]["strategy"], prefix_passages.VERSION)
        (b / "answer.json").unlink()
        self.http.side_effect = AssertionError("recovery must use the completed native answer")
        self.assertEqual(frozen.normal_prediction(b, case, "reasoningbank", self.cfg, changed, 42, "B"), score)

    def test_multi_passages_and_exported_native_control_use_the_registered_budget(self):
        from types import SimpleNamespace

        from memory_harness import benchmark_multi_passages as multi
        from memory_harness.context import ContextPipeline
        from memory_harness.core import Unit
        from memory_harness.records import ref, restore_decision
        from memory_harness.stages import CandidateBatch, native_rank, retrieve_snapshot
        from memory_system import bounded_reasoningbank as rb, frozen

        def encode(text):
            return SimpleNamespace(ids=[0] * len(text), offsets=[(i, i + 1) for i in range(len(text))],
                                   special_tokens_mask=[0] * len(text))

        self.stack.enter_context(mock.patch.object(rb, "tokenizer", return_value=SimpleNamespace(encode=encode)))
        self.stack.enter_context(mock.patch.object(frozen, "verify_ollama_model", return_value="fixture"))
        cfg = dict(self.cfg, qwen_digest="fixture", seeds=[42, 43], task=dict(self.cfg["task"], timeout=120))
        case = dict(self.case, split="validation", question="Which blue cat did we pay for?",
                    history=[self.case["history"][0] + "x" * 8300, "Session 2\nuser: We paid for the blue cat."])
        plan = {"experiment": "fixture"}
        version = frozen.system_version("reasoningbank", cfg, self.settings, bounded=True)
        native.bind(self.root / "registration.json", plan)
        native.bind(self.root / "bounded-reasoningbank.json", dict(parent=ref(plan), versions={"A": version}))
        a, b = self.formal(case, "A"), self.formal(case, "B")
        frozen.normal_prediction(a, case, "reasoningbank", cfg, self.settings, 42, "A")
        frozen.normal_prediction(b, case, "reasoningbank", cfg, dict(self.settings, rank=multi.VERSION), 42, "B")
        control = native.read_json(a / "capture.json")
        snapshot = restore_decision(control["snapshot"])
        saved = run._gzip_json(a / control["trace"])["native_candidates"]
        raw = CandidateBatch(snapshot.retrieval.query, tuple(Unit(**u) for u in saved["units"]), saved["store_ref"])
        top = snapshot.retrieval.top_n
        policy = snapshot.original_observation.prepared.policy
        selected = multi.select_passages(raw, top, policy.memory_chars)
        expected = ContextPipeline().prepare_retrieval(
            retrieve_snapshot(selected, native_rank(selected, top), top), snapshot.context_seed, policy
        )
        observed = restore_decision(native.read_json(b / "capture.json")["snapshot"])
        self.assertEqual(observed.original_observation.prepared.payload, expected.payload)
        self.assertEqual(len(raw.units[0].fields["Content"]), len(case["history"][0]))

        manifest = frozen.export_runtime(
            self.root / "runtime.json",
            dict(system="reasoningbank", selected="A", settings=self.settings, version=version), cfg,
        )
        self.assertEqual(manifest["version"]["bge_limit"], 8192)
        validation_embeddings = self.embed_calls[:len(self.embed_calls) // 2]
        self.embed_calls.clear()
        frozen.answer(manifest, case["question"], case["history"], self.root / "standalone")
        self.assertEqual(self.embed_calls, validation_embeddings)
        self.assertTrue(any(len(value) == 8192 for call in self.embed_calls for value in call))

    def test_separate_native_and_candidate_predictions_with_durable_recovery(self):
        cfg = self.cfg
        opt = dict(self.settings, rank="dialogue-passages-v1")
        self.assertEqual(
            run.version_for("reasoningbank", cfg, self.settings),
            native.system_version("reasoningbank", cfg, self.settings),
        )
        self.assertIn(
            "memory_harness/benchmark_candidates.py", run.version_for("reasoningbank", cfg, opt)["sources"]
        )
        with self.assertRaises(ValueError):
            run.version_for("memagent", cfg, opt)
        with mock.patch.object(native, "normal_prediction", wraps=native.normal_prediction) as baseline:
            a = run.predict(self.root / "A", self.case, "reasoningbank", cfg, self.settings, 42, "A")
            baseline.assert_called_once()
            b = run.predict(self.root / "B", self.case, "reasoningbank", cfg, opt, 42, "B")
        self.assertEqual((a["answer"], b["answer"]), ("blue cat", "blue cat"))
        # Independently indexed both stores; the candidate never uses the original's recall.
        self.assertEqual(self.embed_calls[:2], self.embed_calls[2:])
        b_dir = self.root / "B"
        raw = native.read_json(b_dir / "capture.json")
        source = run._gzip_json(b_dir / raw["trace"])
        self.assertEqual(len(source["native_candidates"]["units"]), 2)
        self.assertEqual(source["native_candidates"]["query"]["text"], self.case["question"])
        self.assertEqual(raw["snapshot"]["retrieval"]["hits"][0]["native"]["strategy"], opt["rank"])
        expected_payload = raw["snapshot"]["original_observation"]["prepared"]["payload"]
        self.assertEqual(run._gzip_json(b_dir / b["task_trace"])["events"][0]["payload"], expected_payload)
        (b_dir / "answer.json").unlink()
        self.http.side_effect = AssertionError("must recover the completed task call")
        self.assertEqual(run.predict(b_dir, self.case, "reasoningbank", cfg, opt, 42, "B"), b)
        with self.assertRaisesRegex(ValueError, "binding"):
            run.predict(
                b_dir, dict(self.case, question="different question"), "reasoningbank", cfg, opt, 42, "B"
            )
        with self.assertRaisesRegex(ValueError, "binding"):
            run.predict(b_dir, self.case, "reasoningbank", cfg, opt, 42, "A")

    def test_orphan_preserved_and_new_capture_uses_newly_published_trace(self):
        directory = self.root / "B"
        opt = dict(self.settings, rank="dialogue-passages-v1")
        directory.mkdir()
        name = native.write_trace(directory, "memory-success-1", {"calls": [], "process": {"old": True}})
        old_hash = run._sha(directory / name)
        result = run.predict(directory, self.case, "reasoningbank", self.cfg, opt, 42, "B")
        orphan = list(directory.glob("orphan-*-memory-success-1.json.gz"))
        self.assertEqual(len(orphan), 1)
        self.assertEqual(run._sha(orphan[0]), old_hash)
        self.assertNotEqual(run._sha(directory / name), old_hash)
        self.assertEqual(native.read_json(directory / "capture.json")["trace"], name)
        self.assertTrue((directory / result["task_trace"]).is_file())
        self.assertEqual(run.recover_capture(directory), [])

    def test_history_only_cache_reuses_within_arm_and_seed_repeats_query(self):
        first = dict(self.case, benchmark="locomo", split="external", id="c:1")
        second = dict(first, id="c:2", question="Which garden was green?")
        for case, arm, seed, hit in (
            (first, "A", 42, False),
            (second, "A", 42, True),
            (second, "B", 42, False),
            (second, "A", 43, False),
        ):
            directory = self.formal(case, arm, seed)
            run.predict(directory, case, "reasoningbank", self.cfg, self.settings, seed, arm)
            process = native.read_json(directory / "capture.json")["process"]
            self.assertIs(process["history_cache"]["hit"], hit)
            self.assertEqual(process["history_cache"]["saved_model_calls"], int(hit))
            self.assertEqual(process["usage"]["model_calls"], 1 if hit else 2)
            self.assertEqual(self.embed_calls[-1], [case["question"]])
        self.assertEqual(self.embed_calls.count(list(first["history"])), 3)
        caches = list(self.root.glob("history-cache/*/state/manifest.json"))
        self.assertEqual(len(caches), 3)
        import sqlite3

        for manifest in caches:
            con = sqlite3.connect(manifest.parent / "bank.sqlite")
            try:
                keys = {row[0] for row in con.execute("select text_sha from query_embeddings")}
            finally:
                con.close()
            self.assertEqual(keys, {sha256(text.encode()).hexdigest() for text in first["history"]})

    def test_memochat_caches_writes_but_memagent_repeats_its_query_conditioned_read(self):
        first = dict(self.case, benchmark="locomo", split="external", id="c:1")
        second = dict(first, id="c:2", question="Which garden was green?")

        def fixture_reply(endpoint, body, **kwargs):
            text = body["messages"][0]["content"]
            if "Task Introduction:" in text and "Select one or more topics" in text:
                answer = "2"
            elif "Task Introduction:" in text and "Conclude all possible topics" in text:
                answer = '[{"topic":"pets","summary":"blue cat","start":1,"end":2}]'
            else:
                answer = "blue cat"
            return dict(
                model="fixture",
                message={"role": "assistant", "content": answer},
                prompt_eval_count=7,
                eval_count=2,
            )

        self.http.side_effect = fixture_reply
        with mock.patch.object(
            native,
            "_memory_model",
            side_effect=lambda system, cfg, seed: native.make_chat(
                cfg["memory_chat"], "memory_pipeline", seed
            ),
        ):
            for system in ("memochat", "memagent"):
                for index, case in enumerate((first, second)):
                    directory = self.formal(case, "A", system=system)
                    run.predict(directory, case, system, self.cfg, self.settings, 42, "A")
                    process = native.read_json(directory / "capture.json")["process"]
                    if system == "memochat":
                        self.assertEqual(process["usage"]["model_calls"], 2 - index)
                        self.assertEqual(process["history_cache"]["saved_model_calls"], index)
                    else:
                        self.assertEqual(process["usage"]["model_calls"], len(case["history"]))
                        self.assertNotIn("history_cache", process)
