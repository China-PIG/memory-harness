"""Pinned official QA scorers. The LongMemEval judge runs in a separate CLI process."""

import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
import fcntl
from functools import cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit, urlunsplit

from .agents import ChatModel, ModelConfig
from .benchmark_transport import verify_ollama_model


UPSTREAM = Path(__file__).resolve().parents[1] / "runs/local/official-bench/upstream"
SOURCES = {
    "locomo": ("https://github.com/snap-research/locomo", "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"),
    "LongMemEval": ("https://github.com/xiaowu0162/LongMemEval", "9e0b455f4ef0e2ab8f2e582289761153549043fc"),
}
HASHES = {
    "locomo/task_eval/gpt_utils.py": "5fc977375878199735acd28fba5ae6f4d657fa0e000c0d2918a90c07b6035793",
    "locomo/task_eval/evaluation.py": "8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd",
    "locomo/task_eval/evaluate_qa.py": "dde7c1c6b5501486f96ce31398d6e49de76abbfa656e980b137e54fc69e9f6ee",
    "locomo/task_eval/evaluation_stats.py": "d36bf596de05ea6f1c355e433167a8cd704bea3a3745277c650ac0c464bba139",
    "LongMemEval/src/evaluation/evaluate_qa.py": "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251",
    "LongMemEval/src/evaluation/print_qa_metrics.py": "e9283933a0cefb7a0ded7365e436ae3d1be5aac41853325e6155d83bf07607f0",
}
JUDGE = "gpt-4o-2024-08-06"
ABSTENTION = "Not mentioned in the conversation"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def generation_sent(record):
    if "generation_dispatched" in record:
        return record["generation_dispatched"]
    return not (record.get("judge_track") == "qwen_ollama" and record.get("status") == "error"
                and record.get("error_type") == "CalledProcessError")


def _source(root, relative):
    path = Path(root) / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m memory_harness.benchmark_scoring prepare")
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[relative]:
        raise ValueError(f"Unexpected contents of pinned official source: {path}")
    return path


def prepare(upstream=UPSTREAM):
    root = Path(upstream)
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in SOURCES.items():
        dest = root / name
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                checkout = Path(temp) / name
                subprocess.run(["git", "init", "-q", checkout], check=True)
                subprocess.run(["git", "-C", checkout, "remote", "add", "origin", url], check=True)
                subprocess.run(
                    ["git", "-C", checkout, "fetch", "-q", "--depth=1", "origin", commit], check=True
                )
                subprocess.run(["git", "-C", checkout, "checkout", "-q", "--detach", commit], check=True)
                checkout.rename(dest)
        head = subprocess.check_output(["git", "-C", dest, "rev-parse", "HEAD"], text=True).strip()
        if head != commit:
            raise ValueError(f"Expected {name}@{commit}, found {head} in {dest}")
    for relative in HASHES:
        _source(root, relative)


@cache
def _locomo_protocol(upstream):
    # These standalone definitions have no imports. Loading only them avoids
    # importing Google/Anthropic clients and retrieval backends into the task agent.
    path = _source(upstream, "locomo/task_eval/gpt_utils.py")
    tree = ast.parse(path.read_text(), filename=str(path))
    definitions = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_cat_5_answer":
            definitions.append(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"QA_PROMPT", "QA_PROMPT_CAT_5"}:
                definitions.append(node)
    namespace = {}
    exec(compile(ast.Module(definitions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _locomo_answer(qa):
    if "answer" in qa:
        return qa["answer"]
    if qa["category"] == 5:
        # 444 of 446 public category-5 rows call the native distractor
        # adversarial_answer. get_gpt_answers/eval_question_answering require answer.
        return qa["adversarial_answer"]
    raise ValueError("A non-adversarial LoCoMo reference is missing its answer")


def locomo_question(qa, question_id, seed=0, *, upstream=UPSTREAM):
    """Return the official single-QA prompt and its private choice decoding map."""
    protocol = _locomo_protocol(upstream)
    question = qa["question"]
    category = qa["category"]
    if category == 5:
        distractor = _locomo_answer(qa)
        # Use the official 50:50 draw, fixed per question across systems, arms,
        # retries, and traversal order.
        rng = random.Random(_digest([seed, question_id]))
        a, b = (ABSTENTION, distractor) if rng.random() < 0.5 else (distractor, ABSTENTION)
        question += f" Select the correct answer: (a) {a} (b) {b}. "
        return protocol["QA_PROMPT_CAT_5"].format(question).strip(), {"a": a, "b": b}
    if category == 2:
        question += " Use DATE of CONVERSATION to answer with an approximate date."
    return protocol["QA_PROMPT"].format(question).strip(), None


@cache
def _locomo_evaluator(upstream):
    path = _source(upstream, "locomo/task_eval/evaluation.py")
    spec = importlib.util.spec_from_file_location("official_locomo_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.eval_question_answering


def score_locomo(qa, raw_prediction, choice_map=None, *, upstream=UPSTREAM):
    """Score a fixed raw model answer with LoCoMo's released default QA metric."""
    if not isinstance(raw_prediction, str):
        raise TypeError("LoCoMo requires a text prediction")
    answer = _locomo_answer(qa)
    prediction = raw_prediction.strip()
    if qa["category"] == 5:
        if (
            not choice_map
            or set(choice_map) != {"a", "b"}
            or Counter(choice_map.values()) != Counter([answer, ABSTENTION])
        ):
            raise ValueError("Category 5 requires the original question's matching a/b choice map")
        prediction = _locomo_protocol(upstream)["get_cat_5_answer"](raw_prediction, choice_map).strip()
    row = dict(qa, answer=answer, prediction=prediction)
    scores, _, _ = _locomo_evaluator(upstream)([row], "prediction")
    # task_eval/evaluate_qa.py persists this per-question rounding before aggregation.
    return float(round(scores[0], 3))


def _read_rows(path):
    content = Path(path).read_text()
    if content.lstrip().startswith("["):
        rows = json.loads(content)
    else:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty input: {path}")
    return rows


def _json_file(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


class _JudgePending(RuntimeError):
    pass


class _OpenAIJudge:
    model = JUDGE
    track = "official_openai"

    def __init__(self, factory):
        self.factory = factory
        self.client = None

    def request(self, kwargs):
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            raise _JudgePending("OPENAI_API_KEY is unavailable for the official OpenAI judge")
        if self.client is None:
            self.client = self.factory(base_url="https://api.openai.com/v1", max_retries=2, timeout=60.0)
        reply = self.client.chat.completions.create(**kwargs)
        if reply.model != self.model:
            raise ValueError("Unexpected official judge model")
        return dict(
            judge_response=reply.choices[0].message.content,
            completion_id=reply.id,
            request_id=getattr(reply, "_request_id", None),
            usage=reply.usage.model_dump() if reply.usage else None,
        )


class _QwenJudge:
    track = "qwen_ollama"

    def __init__(self, config):
        fields = dict(config)
        self.expected_digest = fields.pop("model_digest", None)
        cfg = ModelConfig(**{"max_tokens": 10, "seed": 0, **fields})
        parts = urlsplit(cfg.endpoint)
        if cfg.protocol != "ollama" or "qwen" not in cfg.model.lower():
            raise ValueError("Qwen judge configuration must identify an Ollama Qwen model")
        if (
            parts.scheme not in {"http", "https"}
            or parts.path != "/api/chat"
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Provide an Ollama /api/chat endpoint without embedded credentials")
        if cfg.temperature != 0 or cfg.max_tokens != 10 or type(cfg.seed) is not int or cfg.timeout <= 0:
            raise ValueError("Qwen rubric requires temperature=0, max_tokens=10 and a fixed integer seed")
        self.tags_url = urlunsplit((parts.scheme, parts.netloc, "/api/tags", "", ""))
        self.dispatch_lock = Path.home() / ".cache/memory-harness" / ("ollama-judge-" + _digest(self.tags_url) + ".lock")
        self.client = ChatModel(cfg, "qwen_judge")
        self.model = cfg.model
        self.digest = None
        self.config = dict(asdict(cfg), model_digest=self.expected_digest)

    def request(self, kwargs):
        # Independent scoring processes share the same physical Ollama server.
        # Queue admission happens before the registered HTTP timeout starts.
        self.generation_dispatched = False
        self.dispatch_lock.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.dispatch_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._request(kwargs)

    def _request(self, kwargs):
        if self.digest is None:
            self.digest = verify_ollama_model(self.client.config.endpoint, self.model,
                                              self.expected_digest, self.client.config.timeout)
        self.generation_dispatched = True
        answer = self.client.invoke({"messages": kwargs["messages"]})
        event = self.client.calls.pop()
        if event["actual_model"] != self.model:
            raise ValueError("Unexpected Ollama judge model")
        return dict(
            judge_response=answer.get("content"),
            model_digest=self.digest,
            provider_request=event["request"],
            request_id=event["id"],
            request_id_source="harness",
            finish_reason=event["finish_reason"],
            usage=dict(
                prompt_tokens=event["input_tokens"],
                completion_tokens=event["output_tokens"],
                total_tokens=event["total_tokens"],
            ),
        )


class _MaaSJudge:
    track = "maas_rubric"

    def __init__(self, config):
        from .benchmark_native import make_chat

        cfg = ModelConfig(**config)
        if cfg.protocol != "openai" or cfg.endpoint != "https://api.modelarts-maas.com/v2/chat/completions":
            raise ValueError("Use the Huawei MaaS OpenAI-compatible endpoint")
        if cfg.temperature != 0 or type(cfg.seed) is not int:
            raise ValueError("MaaS rubric requires temperature=0 and a fixed integer seed")
        self.client = make_chat(asdict(cfg), "maas_judge", cfg.seed)
        self.model = cfg.model
        self.config = asdict(cfg)

    def request(self, kwargs):
        message = self.client.invoke({"messages": kwargs["messages"]})
        event = self.client.calls.pop()
        if event["actual_model"] != self.model:
            raise ValueError("MaaS judge reported a different model")
        content = message.get("content") or ""
        if content.strip().casefold() not in {"yes", "no"}:
            raise ValueError("MaaS rubric requires exactly yes or no")
        return dict(
            judge_response=content, provider_request=event["request"], request_id=event["id"],
            request_id_source="harness", finish_reason=event["finish_reason"],
            usage=dict(prompt_tokens=event["input_tokens"], completion_tokens=event["output_tokens"],
                       total_tokens=event["total_tokens"]),
        )


class _JudgeTransport:
    """Record actual SDK replies or replay the same authenticated reply by request hash."""

    def __init__(self, questions, directory, judge):
        self.question_ids = iter(questions)
        self.path = directory / "judge-journal.jsonl"
        self.saved = {}
        self.failed_generations = Counter()
        if self.path.exists():
            for row in _read_rows(self.path):
                if row["status"] == "ok":
                    self.saved[row["question_id"], row["request_sha256"]] = row
                elif row["status"] == "error" and generation_sent(row):
                    self.failed_generations[row["question_id"], row["request_sha256"]] += 1
        self.judge = judge
        if isinstance(judge, _QwenJudge):
            digests = {entry["model_digest"] for entry in self.saved.values()}
            if len(digests) > 1 or judge.expected_digest and digests and judge.expected_digest not in digests:
                raise ValueError("Inconsistent Ollama model digests in the saved Qwen judge journal")
            if digests:
                judge.expected_digest = next(iter(digests))
        self.replayed = 0
        self.new_replies = 0
        self.chat = SimpleNamespace(completions=self)

    def _record(self, row):
        with self.path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def create(self, **kwargs):
        qid = next(self.question_ids)
        fingerprint = _digest(kwargs)
        record = {
            "question_id": qid,
            "model": self.judge.model,
            "judge_track": self.judge.track,
            "request": kwargs,
            "request_sha256": fingerprint,
        }
        saved = self.saved.get((qid, fingerprint))
        if saved:
            self.replayed += 1
            content = saved["judge_response"]
        else:
            if isinstance(self.judge, (_QwenJudge, _MaaSJudge)) and self.failed_generations[qid, fingerprint] >= 2:
                raise _JudgePending("Both registered rubric generation attempts were exhausted")
            started = time.monotonic()
            try:
                reply = self.judge.request(kwargs)
                content = reply["judge_response"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Missing judge response content")
            except _JudgePending:
                raise
            except Exception as exc:
                if isinstance(self.judge, _QwenJudge):
                    record["generation_dispatched"] = self.judge.generation_dispatched
                self._record(
                    dict(
                        record,
                        status="error",
                        error_type=type(exc).__name__,
                        http_status=getattr(exc, "status_code", None),
                        request_id=getattr(exc, "request_id", None),
                        elapsed_s=time.monotonic() - started,
                    )
                )
                # Upstream's backoff is unbounded, including permanent API errors.
                # The SDK already applied bounded retries. Preserve the pending item.
                raise _JudgePending(
                    f"{self.judge.track} judge failed on {qid} ({type(exc).__name__})"
                ) from None
            self._record(dict(record, **reply, status="ok", elapsed_s=time.monotonic() - started))
            self.new_replies += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _run_script(path, args, log):
    with patch.object(sys, "argv", [str(path), *map(str, args)]), redirect_stdout(log):
        runpy.run_path(str(path), run_name="__main__")


def _qwen_run(script, transport, hyps, refs, path):
    prompt = runpy.run_path(str(script))["get_anscheck_prompt"]
    with path.open("w") as output:
        for hyp, ref in zip(hyps, refs, strict=True):
            qid = ref["question_id"]
            text = prompt(
                ref["question_type"],
                ref["question"],
                ref["answer"],
                hyp["hypothesis"],
                abstention="_abs" in qid,
            )
            config = transport.judge.config
            reply = transport.create(
                model=config["model"],
                messages=[{"role": "user", "content": text}],
                temperature=0,
                seed=config["seed"],
                max_tokens=config["max_tokens"],
            )
            raw = reply.choices[0].message.content.strip()
            label = {
                "model": config["model"],
                "label": "yes" in raw.lower(),
                "strict_yes_no": raw.lower() in {"yes", "no"},
            }
            track = transport.judge.track
            label_key = "qwen_label" if track == "qwen_ollama" else "maas_label"
            output.write(json.dumps(dict(hyp, judge_track=track, **{label_key: label})) + "\n")


def _longmemeval_locked(predictions, references, directory, upstream, judge):
    import openai

    script = _source(upstream, "LongMemEval/src/evaluation/evaluate_qa.py")
    metrics = _source(upstream, "LongMemEval/src/evaluation/print_qa_metrics.py")
    hyps = [
        {"question_id": row["question_id"], "hypothesis": row["hypothesis"]}
        for row in _read_rows(predictions)
    ]
    refs = [
        {k: row[k] for k in ("question_id", "question_type", "question", "answer")}
        for row in _read_rows(references)
    ]
    qids = [row["question_id"] for row in hyps]
    refmap = {row["question_id"]: row for row in refs}
    if len(set(qids)) != len(qids) or len(refmap) != len(refs) or not set(qids) <= refmap.keys():
        raise ValueError("Duplicated question IDs or predictions without corresponding references")
    if any(not isinstance(row["hypothesis"], str) for row in hyps):
        raise ValueError("LongMemEval requires a text hypothesis")
    refs = [refmap[qid] for qid in qids]
    manifest = {
        "upstream_commit": SOURCES["LongMemEval"][1],
        "judge": judge.model,
        "judge_track": judge.track,
        "predictions_sha256": _digest(hyps),
        "references_sha256": _digest(refs),
    }
    if isinstance(judge, (_QwenJudge, _MaaSJudge)):
        manifest["judge_config"] = judge.config
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("This judge directory belongs to different inputs or a different judge version")
    _json_file(manifest_path, manifest)
    transport = _JudgeTransport(qids, directory, judge)
    status = {
        "status": "complete",
        "requested": len(qids),
        "model": judge.model,
        "judge_track": judge.track,
        "output_dir": str(directory.resolve()),
    }
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        hyp_file = Path(temp) / "predictions.jsonl"
        ref_file = Path(temp) / "references.json"
        hyp_file.write_text("".join(json.dumps(row) + "\n" for row in hyps))
        _json_file(ref_file, refs)
        # The pinned upstream main builds the full request, chooses the
        # abstention prompt, interprets the raw reply, and writes official labels.
        try:
            if isinstance(judge, (_QwenJudge, _MaaSJudge)):
                name = "qwen-results.jsonl" if judge.track == "qwen_ollama" else "maas-results.jsonl"
                results = Path(temp) / name
                target = directory / results.name
                _qwen_run(script, transport, hyps, refs, results)
            else:
                results = Path(str(hyp_file) + ".eval-results-gpt-4o")
                target = directory / "official-results.jsonl"
                with patch.object(openai, "OpenAI", lambda **_: transport), open(os.devnull, "w") as quiet:
                    _run_script(script, ["gpt-4o", hyp_file, ref_file], quiet)
        except _JudgePending as exc:
            status.update(status="pending", reason=str(exc))
        results.replace(target)
        if status["status"] == "complete" and isinstance(judge, _OpenAIJudge):
            with (directory / "official-metrics.txt").open("w") as log:
                _run_script(metrics, [directory / "official-results.jsonl", ref_file], log)
    journal = _read_rows(transport.path) if transport.path.exists() else []
    completed = transport.replayed + transport.new_replies
    status.update(
        completed=completed,
        pending=len(qids) - completed,
        replayed=transport.replayed,
        new_replies=transport.new_replies,
        failed_calls=sum(row["status"] == "error" for row in journal),
        elapsed_s=time.monotonic() - started,
        usd_cost=None,
        usage={
            key: sum((row.get("usage") or {}).get(key) or 0 for row in journal)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        usage_rows_unavailable=sum(
            row["status"] == "ok" and (row.get("usage") or {}).get("total_tokens") is None for row in journal
        ),
    )
    _json_file(directory / "status.json", status)
    return status


def score_longmemeval(predictions, references, out_dir, *, upstream=UPSTREAM, judge_config=None):
    """CLI process entry; reuse the same output directory to resume judging."""
    import openai

    directory = Path(out_dir)
    if judge_config is None:
        judge = _OpenAIJudge(openai.OpenAI)
    else:
        config = asdict(judge_config) if isinstance(judge_config, ModelConfig) else judge_config
        if config["protocol"] == "ollama":
            judge = _QwenJudge(config)
            directory /= "qwen-" + _digest(judge.config)[:16]
        else:
            judge = _MaaSJudge(config)
            directory /= "maas-" + _digest(judge.config)[:16]
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".judge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _longmemeval_locked(predictions, references, directory, upstream, judge)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    judge = commands.add_parser("longmemeval")
    judge.add_argument("--predictions", type=Path, required=True)
    judge.add_argument("--references", type=Path, required=True)
    judge.add_argument("--out-dir", type=Path, required=True)
    judge.add_argument("--judge-config", type=Path, help="Explicit independent Qwen/Ollama judge JSON config")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.upstream)
        return 0
    config = json.loads(args.judge_config.read_text()) if args.judge_config else None
    status = score_longmemeval(
        args.predictions, args.references, args.out_dir, upstream=args.upstream, judge_config=config
    )
    print(json.dumps(status, indent=2))
    return 0 if status["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
