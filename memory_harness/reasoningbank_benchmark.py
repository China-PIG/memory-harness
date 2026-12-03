"""Grade first answers from two-arm LongMemEval studies outside maintenance."""

import ast
from copy import deepcopy
from hashlib import sha256
import json
from functools import cache
from pathlib import Path
from urllib.request import urlopen

from . import benchmark_scoring as scoring
from .benchmark_native import locked
from .model_output import VERSION as OUTPUT_VERSION, OutputValidationError, validated_completion
from .records import plain, publish_json, ref

ANSWER_TRACK = "original-rubric-custom-judge-not-official-gpt4o"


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
                except Exception as exc:
                    result = dict(status="judge_error", score=None, error=f"{type(exc).__name__}: {exc}")
                result.update(input_ref=key, question_id=reference["question_id"],
                    track=ANSWER_TRACK, judge_model=self.model.config.model,
                    calls=deepcopy(self.model.calls[start:]))
                publish_json(path, result)
        if result["score"] is None:
            raise ValueError(result["error"])
        return result["score"]
