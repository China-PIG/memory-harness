"""Offline checks of the registered benchmark runner and its scoring boundary."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from memory_harness import benchmark_experiment as experiment
from memory_harness import benchmark_judging as judging
from memory_harness import benchmark_native as native
from memory_harness.records import ref


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(root):
    config = native.read_json(experiment.DEFAULT_CONFIG)
    config["systems"] = ["memagent"]
    config["development"]["discovery_per_category"] = 1
    # All model transports are mocked. Avoid even a host Keychain lookup.
    for role in ("decision", "memory_chat", "task"):
        config[role]["endpoint"] = "http://fixture.invalid"
    members = {
        "longmemeval": {
            "d": dict(group="development", split="dev", category="a"),
            "v1": dict(group="validation-1", split="validation", category="a"),
            "v2": dict(group="validation-2", split="validation", category="b"),
            "t": dict(group="test", split="test", category="a"),
        },
        "locomo": {"c:0": dict(group="c", split="external", category=1)},
    }
    manifest = dict(members=members, sources={}, membership_sha256=ref(members))
    write(root / "data/manifest.json", manifest)
    write(root / "config.json", config)
    return config, experiment.register(root, root / "config.json")


def candidate(root, plan):
    baseline = plan["config"]["baseline"]
    settings = dict(baseline, rank="reverse")
    artifact = dict(
        plan_ref=ref(plan),
        system="memagent",
        settings=settings,
        version=native.system_version("memagent", plan["config"], settings),
    )
    name = ref(artifact)
    write(root / "candidates/memagent" / (name + ".json"), artifact)
    return name


def scores(root, config, name, values, track="qwen_ollama"):
    rows = [
        dict(
            id=qid,
            seed=seed,
            score=score,
            track=track,
            benchmark="longmemeval",
            system="memagent",
            arm=name,
            split="validation",
            status="completed",
        )
        for (qid, seed), score in zip(
            ((qid, seed) for seed in config["seeds"] for qid in ("v1", "v2")), values
        )
    ]
    write(
        root / "scores/qwen_ollama/validation/longmemeval/memagent" / (name + ".json"),
        rows,
    )


class BenchmarkExperimentTests(TestCase):
    def test_native_development_probe_keeps_candidate_score_when_original_exhausted(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, plan = fixture(root)
            name = candidate(root, plan)
            qid = plan["development_ids"][0]
            seed = cfg["seeds"][0]
            failed = experiment.work_directory(root, "dev", "longmemeval", "memagent", qid, seed, "discovery")
            write(failed / "error-terminal.json", dict(attempt=cfg["max_attempts"]))
            case = dict(id=qid)
            with (mock.patch.object(experiment, "iter_cases", return_value=[case]),
                  mock.patch.object(experiment, "iter_gold", return_value=[case]),
                  mock.patch.object(experiment, "normal_prediction", return_value=dict(answer="Friday")) as predict,
                  mock.patch.object(judging, "judge_answer", return_value=dict(score=1, track="qwen_ollama", trace="grade")) as grade):
                experiment.probe_candidate(root, "memagent", name, [qid])
            predict.assert_called_once()
            grade.assert_called_once()
            path, = (root / "candidate-dev/memagent" / name).rglob("comparison-*.json")
            arms = native.read_json(path)["comparison"]
            self.assertIsNone(arms["original"]["score"])
            self.assertTrue((root / arms["original"]["execution_error"]).is_file())
            self.assertEqual(arms["candidate"]["score"], 1)

    def test_only_two_dispatched_judge_failures_can_close_an_ungraded_answer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = dict(track="qwen_ollama", id="v1", prediction="May 5")
            folder = root / "judge/longmemeval" / judging._fingerprint(source)
            write(folder / "input.json", source)
            write(folder / "exhausted.json", dict(track="qwen_ollama", score=None, status="exhausted"))
            row = dict(id="v1", status="judge_error", judge_trace=str(folder), prediction_ref=ref("May 5"))
            receipt = {"status": "error", "generation_dispatched": True}
            p = folder / "judge-journal.jsonl"
            p.write_text(json.dumps(receipt) + "\n" + json.dumps(dict(receipt, generation_dispatched=False)) + "\n")
            self.assertFalse(experiment.verified_judge_failure(root, row))
            p.write_text((json.dumps(receipt) + "\n") * 2)
            self.assertTrue(experiment.verified_judge_failure(root, row))
            self.assertFalse(experiment.verified_judge_failure(root, dict(row, prediction_ref=ref("May 6"))))

    def test_standalone_frozen_native_entry_uses_only_history_and_model_roles(self):
        from memory_system import frozen

        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg, _ = fixture(root)
            settings = cfg["baseline"]
            selection = dict(system="memagent", selected="A", settings=settings,
                             version=frozen.system_version("memagent", cfg, settings))
            manifest = frozen.export_runtime(root / "runtime.json", selection, cfg)
            self.assertEqual(set(manifest["runtime"]), {"task", "memory_chat", "task_calls", "max_attempts"})
            with mock.patch.object(frozen, "verify_ollama_model", return_value=cfg["qwen_digest"]) as check, mock.patch(
                "memory_harness.agents.post_json",
                return_value={"message": {"role": "assistant", "content": "Friday"}, "model": cfg["task"]["model"],
                              "prompt_eval_count": 5, "eval_count": 1},
            ) as service:
                for _ in range(2):
                    output = frozen.answer(manifest, "When?", ["The meeting is Friday."], root / "answers")
                    self.assertEqual(output["answer"], "Friday")
                self.assertEqual(service.call_count, 2)
                check.assert_called_once()

    def test_shared_completed_judgment_resolves_earlier_pending_identical_answer(self):
        from memory_harness.benchmark_results import reconcile_judgments

        pending = dict(id="q1", prediction_ref="answer", track="qwen_ollama", judge_trace="same-request",
                       status="pending_score", score=None, reason="transport", judge_usage={"model_calls": 1})
        scored = dict(pending, status="scored", score=0)
        different = dict(pending, prediction_ref="other-answer")
        reconcile_judgments({"A": [pending, different], "B": [scored]})
        self.assertEqual((pending["status"], pending["score"]), ("scored", 0))
        self.assertNotIn("reason", pending)
        self.assertEqual(pending["judge_usage"], {"model_calls": 1})
        self.assertEqual(different["status"], "pending_score")

    def test_freeze_requires_complete_pairs_and_consistency_across_seeds(self):
        for proposed, identity in (([1, 1, 0, 0], True), ([1, 1, 1, 0], False)):
            with self.subTest(proposed=proposed), TemporaryDirectory() as directory:
                root = Path(directory)
                cfg, plan = fixture(root)
                self.assertEqual(plan["development_ids"], ["d"])
                self.assertEqual(
                    experiment.member_ids(
                        plan,
                        native.read_json(root / "data/manifest.json"),
                        "locomo",
                        "external",
                    ),
                    ["c:0"],
                )
                with self.assertRaises(ValueError):
                    experiment.member_ids(plan, {}, "locomo", "dev")
                name = candidate(root, plan)
                self.assertEqual(
                    set(experiment.arms_for(root, plan, "validation", "memagent")),
                    {"A", name},
                )
                with self.assertRaises((FileNotFoundError, ValueError)):
                    experiment.arms_for(root, plan, "test", "memagent")
                scores(root, cfg, "A", [0, 0, 1, 0])
                scores(root, cfg, name, proposed[:-1])
                with self.assertRaises(ValueError):
                    experiment.freeze_system(root, "memagent")
                scores(root, cfg, name, proposed, track="official_openai")
                with self.assertRaises(ValueError):
                    experiment.freeze_system(root, "memagent")
                scores(root, cfg, name, proposed)
                frozen = experiment.freeze_system(root, "memagent")
                self.assertEqual(frozen["identity_control"], identity)
                self.assertEqual(frozen["selected"], "A" if identity else name)
                self.assertEqual(experiment.freeze_system(root, "memagent"), frozen)
                arms = experiment.arms_for(root, plan, "test", "memagent")
                self.assertEqual(arms["A"] == arms["B"], identity)
                from memory_harness.benchmark_results import validation_report

                scores(root, cfg, name, [0, 0, 0, 0])
                audit = validation_report(root, "memagent", root / "reports/validation/memagent")
                stats = audit["candidates"][name]["paired_micro"]
                self.assertEqual((stats["n_scored"], stats["mean_b"]), (4, sum(proposed) / 4))

    def test_registration_and_candidate_reject_held_out_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            settings = root / "override.json"
            write(settings, {"rank": "reverse"})
            leaked = root / "predictions/test/longmemeval/memagent/known.json"
            write(leaked, {"id": "t", "split": "test"})
            with self.assertRaisesRegex(ValueError, "development"):
                experiment.add_candidate(root, "memagent", settings, leaked, "example")
            manifest = native.read_json(root / "data/manifest.json")
            manifest["members"]["longmemeval"]["t"]["split"] = "dev"
            write(root / "data/manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                experiment.registration(root)

    def test_native_resume_reuses_answer_and_never_sends_gold_or_calls_proposer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg, _ = fixture(root)
            case = dict(
                id="t",
                benchmark="longmemeval",
                group="test",
                category="a",
                split="test",
                question="Which date?",
                history=["The date is Friday."],
                answer="DELIBERATE_GOLD_SENTINEL",
            )
            with mock.patch(
                "memory_harness.agents.post_json",
                return_value={
                    "message": {"role": "assistant", "content": "Friday"},
                    "model": "fixture",
                    "prompt_eval_count": 5,
                    "eval_count": 1,
                },
            ) as api:
                args = [
                    root / "task-A",
                    case,
                    "memagent",
                    cfg,
                    cfg["baseline"],
                    42,
                    "A",
                ]
                answer = native.normal_prediction(*args)
                self.assertEqual(answer["answer"], "Friday")
                self.assertEqual(answer["status"], "predicted")
                self.assertEqual(
                    api.call_count, 2
                )  # one native recurrent update and one answer
                for call in api.call_args_list:
                    self.assertNotIn(
                        case["answer"], json.dumps(call.args[1]["messages"])
                    )
                self.assertEqual(native.normal_prediction(*args), answer)
                self.assertEqual(api.call_count, 2)
                changed = dict(case, history=["Other history"])
                with self.assertRaisesRegex(ValueError, "binding"):
                    native.normal_prediction(args[0], changed, *args[2:])
                self.assertEqual(api.call_count, 2)

    def test_official_tracks_cache_only_identical_questions_answers_and_judges(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg, _ = fixture(root)
            gold = dict(
                id="q",
                raw=dict(
                    question_id="q",
                    question_type="single-session-user",
                    question="Which date?",
                    answer="Friday",
                ),
            )
            locomo = dict(
                id="c:0", raw=dict(category=1, question="Which date?", answer="Friday")
            )
            with (
                mock.patch.object(
                    judging, "_longmem_entry", return_value=(1.0, None)
                ) as longmem,
                mock.patch.object(
                    judging.scorer, "score_locomo", return_value=0.5
                ) as local,
            ):
                official = judging.judge_answer(
                    root / "judges", gold, "longmemeval", "Friday"
                )
                self.assertEqual(
                    (official["track"], official["score"]), ("official_openai", 1.0)
                )
                fixed = judging.judge_answer(
                    root / "judges",
                    gold,
                    "longmemeval",
                    "Friday",
                    judge_config=cfg["development_judge"],
                )
                self.assertEqual(fixed["track"], "qwen_ollama")
                self.assertNotEqual(fixed["trace"], official["trace"])
                same = judging.judge_answer(
                    root / "judges", gold, "longmemeval", "Friday"
                )
                self.assertTrue(same["cached"])
                self.assertEqual(longmem.call_count, 2)
                partial = judging.judge_answer(
                    root / "judges", locomo, "locomo", "Friday"
                )
                self.assertEqual(
                    (partial["track"], partial["score"]), ("official_locomo", 0.5)
                )
                self.assertEqual(longmem.call_count, 2)
                local.assert_called_once()

    def test_scoring_scheduler_reads_only_frozen_predictions_and_uses_benchmark_track(
        self,
    ):
        from memory_harness import benchmark_results as results

        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg, plan = fixture(root)
            system = "memagent"
            with mock.patch.object(results, "iter_gold") as references:
                with self.assertRaisesRegex(ValueError, "frozen"):
                    results.score_phase(root, "external", [system], "official", prime=True)
                references.assert_not_called()
            # Only the first A slot was predicted; all other slots are pending work.
            for bench, phase, qid in (
                ("longmemeval", "test", "t"),
                ("locomo", "external", "c:0"),
            ):
                dest = experiment.work_directory(
                    root, phase, bench, system, qid, cfg["seeds"][0], "A"
                )
                write(
                    dest / "answer.json",
                    dict(
                        id=qid,
                        system=system,
                        seed=cfg["seeds"][0],
                        arm="A",
                        split=phase,
                        benchmark=bench,
                        answer="Friday",
                        memory_usage={},
                        task_usage={},
                    ),
                )
            name = candidate(root, plan)
            experiment.arms_for(root, plan, "validation", system)
            scores(root, cfg, "A", [0, 0, 1, 0])
            scores(root, cfg, name, [1, 1, 1, 0])
            experiment.freeze_system(root, system)

            def gold(_location, bench, *, split):
                raw = dict(
                    question_id="t",
                    question="When?",
                    question_type="single-session-user",
                    answer="Friday",
                    hidden_eval_metadata="private",
                )
                return [
                    dict(
                        id="t" if bench == "longmemeval" else "c:0",
                        raw=raw
                        if bench == "longmemeval"
                        else dict(category=1, question="When?", answer="Friday"),
                    )
                ]

            def judge(_folder, case, bench, answer, *, judge_config, upstream):
                self.assertEqual(answer, "Friday")
                if bench == "longmemeval":
                    self.assertNotIn("hidden_eval_metadata", case["raw"])
                    self.assertEqual(judge_config["model_digest"], cfg["qwen_digest"])
                    name, score = "qwen_ollama", 1.0
                else:
                    self.assertIsNone(judge_config)
                    name, score = "official_locomo", 0.5
                return dict(track=name, score=score, trace="fixture", usage={})

            with (
                mock.patch.object(results, "iter_gold", gold),
                mock.patch.object(results, "judge_answer", judge),
            ):
                for phase, bench, track, expected in (
                    ("test", "longmemeval", "qwen", "qwen_ollama"),
                    ("external", "locomo", "official", "official_locomo"),
                ):
                    base = root / "scores" / expected / phase / bench / system
                    self.assertEqual(results.score_phase(root, phase, [system], track, prime=True), expected)
                    self.assertFalse(base.exists())
                    self.assertEqual(
                        results.score_phase(root, phase, [system], track), expected
                    )
                    self.assertEqual(
                        [r["status"] for r in native.read_json(base / "A.json")],
                        ["scored", "not_run"],
                    )
                    self.assertTrue(
                        all(
                            r["score"] is None
                            for r in native.read_json(base / "B.json")
                        )
                    )
