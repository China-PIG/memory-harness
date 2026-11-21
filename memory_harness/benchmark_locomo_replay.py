"""Replay saved native answers through the pinned LoCoMo CLI, without model inference."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import os
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import benchmark_scoring as scoring
from .benchmark_data import _source_and_members, CHOICE_SEED
from .benchmark_experiment import DEFAULT_ROOT, registration, work_directory
from .benchmark_native import read_json
from .benchmark_results import atomic_json
from .records import ref


def run_driver(upstream, samples, entries):
    """The injected task backend returns an existing answer only for its exact QA prompt."""
    scoring._locomo_evaluator(upstream)  # load scientific dependencies before replacing unused providers
    driver = scoring._source(upstream, "locomo/task_eval/evaluate_qa.py")
    for relative in ("task_eval/gpt_utils.py", "task_eval/evaluation_stats.py"):
        scoring._source(upstream, "locomo/" + relative)
    answers = iter(entries)
    draws = [0.25 if e["choices"]["a"] == scoring.ABSTENTION else 0.75 for e in entries if e["choices"]]

    def saved_answer(query, **kwargs):
        entry = next(answers)
        if not query.strip().endswith(entry["prompt"]):
            raise ValueError(f"LoCoMo replay prompt differs for {entry['id']}")
        return entry["answer"]

    def offline():
        pass

    providers = {
        "global_methods": SimpleNamespace(run_chatgpt=saved_answer, set_openai_key=offline,
                                          set_anthropic_key=offline, set_gemini_key=offline),
        "tiktoken": SimpleNamespace(encoding_for_model=lambda _: SimpleNamespace(encode=list)),
        "task_eval.rag_utils": SimpleNamespace(get_embeddings=None),
        "task_eval.claude_utils": SimpleNamespace(get_claude_answers=None),
        "task_eval.gemini_utils": SimpleNamespace(get_gemini_answers=None),
        "task_eval.hf_llm_utils": SimpleNamespace(init_hf_model=None, get_hf_answers=None),
        "google.generativeai": SimpleNamespace(),
    }
    providers["google"] = SimpleNamespace(generativeai=providers["google.generativeai"])
    # The GPT branch in the released CLI supplies its single-question presentation
    # and option decoder. Only stored responses are handed to that branch.
    model_key = "gpt-3.5-turbo"
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        atomic_json(folder / "data.json", samples)
        args = [str(driver), "--model", model_key, "--batch-size", "1",
                "--data-file", str(folder / "data.json"), "--out-file", str(folder / "native.json")]
        with (patch.dict(sys.modules, providers), patch.object(sys, "argv", args),
              patch.object(sys, "path", list(sys.path)), patch("random.random", side_effect=draws),
              open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet)):
            runpy.run_path(str(driver), run_name="__main__")
        if next(answers, None) is not None:
            raise ValueError("The official driver omitted a saved answer")
        verified = []
        for sample in read_json(folder / "native.json"):
            for row in sample["qa"]:
                verified.append(dict(id=row["replay_id"], score=row[model_key + "_f1"],
                                     decoded_answer=row[model_key + "_prediction"]))
        return verified, read_json(folder / "native_stats.json")[model_key]


def verify(root, system):
    from .benchmark_formal_panel import output_root
    report_root = output_root(root, "external")
    plan, _ = registration(root)
    frozen = read_json(root / "frozen" / (system + ".json"))
    if frozen["plan_ref"] != ref(plan):
        raise ValueError("The native system freeze does not match this registration")
    scores = report_root / "scores/official_locomo/external/locomo" / system
    source, _ = _source_and_members(root / "data", "locomo", "external")
    conversations = read_json(source)
    result = dict(system=system, freeze=ref(frozen), scorer_commit=scoring.SOURCES["locomo"][1], panels=[])
    for arm in ("A", "B"):
        panel = read_json(scores / (arm + ".json"))
        for seed in plan["config"]["seeds"]:
            scored = {r["id"]: r for r in panel if r["seed"] == seed and r["status"] == "scored"}
            if not scored:
                continue
            samples, entries = [], []
            for conversation in conversations:
                sample_id = conversation["sample_id"]
                questions = []
                for idx, raw in enumerate(conversation["qa"]):
                    qid = f"{sample_id}:{idx}"
                    if qid not in scored:
                        continue
                    row = scored[qid]
                    path = work_directory(root, "external", "locomo", system, qid, seed, arm) / "answer.json"
                    answer = read_json(path)
                    if (row["arm"], row["track"], row["prediction_file"], row["prediction_ref"]) != (
                            arm, "official_locomo", str(path.relative_to(root)), ref(answer["answer"])):
                        raise ValueError("LoCoMo adapter score differs from its raw native prediction")
                    prompt, choices = scoring.locomo_question(raw, qid, CHOICE_SEED, upstream=root / "upstream")
                    questions.append(dict(raw, replay_id=qid, answer=scoring._locomo_answer(raw)))
                    entries.append(dict(id=qid, prompt=prompt, choices=choices, answer=answer["answer"]))
                if questions:
                    samples.append(dict(sample_id=sample_id, qa=questions, conversation=conversation["conversation"]))
            actual, statistics = run_driver(root / "upstream", samples, entries)
            if len(actual) != len(scored) or {item["id"] for item in actual} != set(scored):
                raise ValueError("The official driver returned different questions")
            for item in actual:
                original = scored[item["id"]]
                item.update(adapter_score=original["score"], prediction_file=original["prediction_file"])
                if item["score"] != item["adapter_score"]:
                    raise ValueError(f"Official score differs for {arm}/{seed}/{item['id']}: {item}")
            result["panels"].append(dict(arm=arm, seed=seed, n=len(actual), rows=actual, stats=statistics))
    if not result["panels"]:
        raise ValueError("No scored native LoCoMo predictions available to replay")
    atomic_json(report_root / "reports/official-locomo-replay" / (system + ".json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--system", required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.system)
    print([(p["arm"], p["seed"], p["n"]) for p in report["panels"]])
