"""Grade first answers from two-arm LongMemEval studies outside maintenance."""

import argparse
import ast
from copy import deepcopy
from hashlib import sha256
import json
from functools import cache
from pathlib import Path
from urllib.request import urlopen

from . import benchmark_scoring as scoring
from ._http import MaaSRateLimitExhausted
from .benchmark_native import bind, locked, read_json
from .model_output import VERSION as OUTPUT_VERSION, OutputValidationError, validated_completion
from .records import plain, publish_json, ref
from .server_models import make_chat

ANSWER_TRACK = "original-rubric-custom-judge-not-official-gpt4o"


def answer_judge_config(config):
    """Keep the configured provider's options; do not inject GPT-OSS options into cloud calls."""
    values = deepcopy(config.get("answer_judge", config["trajectory_judge"]))
    if "gpt-oss" in values.get("model", "").lower() or "reasoning_effort" in values.get("request_options", {}):
        values.setdefault("request_options", {})["reasoning_effort"] = "low"
    return values


def prepare_rubric(root, download):
    relative = "LongMemEval/src/evaluation/evaluate_qa.py"
    target = Path(root) / relative
    if not target.exists() and download:
        repository, revision = scoring.SOURCES["LongMemEval"]
        url = repository.replace("https://github.com/", "https://raw.githubusercontent.com/") + "/" + revision + "/src/evaluation/evaluate_qa.py"
        with urlopen(url, timeout=120) as response:
            content = response.read()
        if sha256(content).hexdigest() != scoring.HASHES[relative]:
            raise ValueError("Downloaded LongMemEval rubric differs from the pinned release")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(content)
    return scoring._source(root, relative)


@cache
def load_rubric(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_anscheck_prompt"]
    if len(functions) != 1:
        raise ValueError("Pinned evaluator has no unique answer-check prompt")
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["get_anscheck_prompt"]


class AnswerJudge:
    def __init__(self, model, rubric_path, root):
        self.model, self.rubric_path, self.root = model, Path(rubric_path), Path(root)

    def score(self, reference, answer):
        prompt = load_rubric(str(self.rubric_path))(reference["question_type"], reference["question"],
            reference["answer"], answer, abstention="_abs" in reference["question_id"])
        key = ref(dict(prompt=prompt, model=plain(self.model.config),
                       options=self.model.request_options, output_version=OUTPUT_VERSION,
                       output_retry=getattr(self.model, "output_retry", None),
                       rubric=scoring.HASHES["LongMemEval/src/evaluation/evaluate_qa.py"]))
        path = self.root / (key + ".json")
        with locked(self.root):
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
            else:
                start = len(self.model.calls)
                try:
                    def validate(output):
                        output = output.strip().lower()
                        if output not in {"yes", "no"}:
                            raise ValueError("Answer judge must return exactly yes or no")
                        return output
                    output, _, attempts = validated_completion(self.model,
                        [dict(role="user", content=prompt)], validate)
                    result = dict(status="scored", score=int(output == "yes"), response=output,
                                  output_attempts=attempts)
                except OutputValidationError as exc:
                    result = dict(status="judge_error", score=None, error=str(exc),
                                  failure_type=exc.failure_type, output_attempts=exc.attempts)
                except MaaSRateLimitExhausted:
                    raise
                except Exception as exc:
                    result = dict(status="judge_error", score=None, error=f"{type(exc).__name__}: {exc}")
                result.update(input_ref=key, question_id=reference["question_id"],
                    track=ANSWER_TRACK, judge_model=self.model.config.model,
                    calls=deepcopy(self.model.calls[start:]))
                publish_json(path, result)
        if result["score"] is None:
            raise ValueError(result["error"])
        return result["score"]


def write_predictions(path, predictions):
    from tempfile import NamedTemporaryFile
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Saved prediction export differs from recorded runs")
        return
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def evaluate(root, data, judge):
    report = read_json(root / "report.json")
    index = read_json(root / "benchmark-index.json")
    registration = read_json(root / "registration.json")
    if registration["stream_ref"] != index["stream_ref"] or report["protocol"] != index["protocol"]:
        raise ValueError("Prediction report and evaluation index belong to different streams")
    from .benchmark_data import _rows
    from .reasoningbank_periodic import observed_task
    mapping = {qid: task for task, qid in index["tasks"].items()}
    references, public = {}, {}
    for row in _rows(data):
        qid = row["question_id"]
        if qid in references:
            raise ValueError("Duplicate LongMemEval question ID")
        references[qid] = {key: row[key] for key in ("question_id", "question_type", "question", "answer")}
        if qid in mapping:
            public[qid] = observed_task(row, mapping[qid], expel_trajectories=index.get("expel_trajectories", False))
    if set(references) != set(index["tasks"].values()) or len(references) != len(index["tasks"]):
        raise ValueError("The benchmark does not match the recorded question IDs")
    stream_ref = ref(tuple(public[qid] for qid in index["tasks"].values()))
    if stream_ref != registration["stream_ref"]:
        raise ValueError("The supplied benchmark content differs from the run")
    reference_ref = (registration.get("configuration") or {}).get("reference_ref")
    if reference_ref and ref({task: references[qid] for task, qid in index["tasks"].items()}) != reference_ref:
        raise ValueError("Benchmark references differ from those used during native learning")
    totals, rows, groups = {}, [], {}
    for row in report["rows"]:
        qid, answer = index["tasks"][row["task_id"]], row["answer"]
        key = row["arm"], row["seed"]
        groups.setdefault(key, [])
        if answer is not None:
            groups[key].append(dict(question_id=qid, hypothesis=answer))
        score, error = None, None
        if answer is not None:
            try:
                score = judge.score(references[qid], answer)
            except (ValueError, RuntimeError, OSError) as exc:
                error = str(exc)
        rows.append(dict(arm=row["arm"], seed=row["seed"], question_id=qid, ordinal=row["ordinal"],
                         score=score, error=error))
    for arm, seed in groups:
        scores = [r["score"] for r in rows if r["arm"] == arm and r["seed"] == seed]
        n = sum(score is not None for score in scores)
        correct = sum(score == 1 for score in scores)
        totals.setdefault(str(seed), {})[arm] = dict(correct=correct, scored=n, total=len(scores),
                                                    accuracy=correct / n if n else None)
    paired = {}
    for seed, arms in totals.items():
        table = {(r["arm"], r["ordinal"]): r["score"] for r in rows if str(r["seed"]) == seed}
        pairs = [(table.get(("native", i)), table.get(("harness", i))) for i in range(1, report["task_count"] + 1)]
        def summary(items):
            complete = [(a, b) for a, b in items if a is not None and b is not None]
            return dict(scored_pairs=len(complete), total_pairs=len(items),
                        harness_only_correct=sum(a == 0 and b == 1 for a, b in complete),
                        native_only_correct=sum(a == 1 and b == 0 for a, b in complete),
                        native_accuracy=sum(a for a, _ in complete) / len(complete) if complete else None,
                        harness_accuracy=sum(b for _, b in complete) / len(complete) if complete else None,
                        delta=sum(b - a for a, b in complete) / len(complete) if complete else None)
        paired[seed] = dict(full=summary(pairs), after_first_maintenance=summary(pairs[registration["every"]:]))
    return dict(protocol=report["protocol"], track=ANSWER_TRACK, maintenance_every=registration["every"],
                by_seed=totals, paired=paired, rows=rows), groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True, help="Directory containing pinned LongMemEval/")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    if args.out.resolve().is_relative_to(args.root.resolve()) or args.root.resolve().is_relative_to(args.out.resolve()):
        parser.error("Use a separate evaluation directory outside the study root")
    rubric = prepare_rubric(args.upstream, args.download)
    model = make_chat(answer_judge_config(read_json(args.config)), "answer_judge", 0)
    judge = AnswerJudge(model, rubric, args.out / "answer-checks")
    with locked(args.out):
        bind(args.out / "input.json", dict(report_ref=ref(read_json(args.root / "report.json")),
             model=plain(model.config), request_options=model.request_options, output_retry=model.output_retry))
        summary, predictions = evaluate(args.root, args.data, judge)
        for (arm, seed), values in predictions.items():
            write_predictions(args.out / "predictions" / f"{arm}-{seed}.jsonl", values)
        bind(args.out / "longmemeval-summary.json", summary)
    print(json.dumps(summary["paired"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except MaaSRateLimitExhausted as exc:
        raise SystemExit(str(exc)) from None
