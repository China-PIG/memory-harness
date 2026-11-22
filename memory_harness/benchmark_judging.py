"""Blind, content-addressed single-question scoring shared across experimental arms."""

from dataclasses import asdict, fields
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic
from urllib.parse import urlsplit

from . import benchmark_scoring as scorer
from .benchmark_scoring import generation_sent
from .agents import ModelConfig
from .records import publish_json

TRACKS = {"qwen": "qwen_ollama", "maas": "maas_rubric", "official": "official_openai"}


def rubric_config(cfg, track):
    if track == "qwen":
        return {**cfg["development_judge"], "model_digest": cfg["qwen_digest"]}
    if track == "maas":
        return cfg["maas_judge"]
    return None


def _request(gold, benchmark, answer, config):
    if not isinstance(answer, str):
        raise TypeError("A benchmark prediction must be a string")
    raw = gold["raw"]
    qid = gold["id"]
    if benchmark == "longmemeval":
        if qid != raw["question_id"]:
            raise ValueError("LongMemEval ID differs from its reference")
        reference = {k: raw[k] for k in ("question_id", "question_type", "question", "answer")}
        release = scorer.SOURCES["LongMemEval"][1]
        if config is None:
            track = "official_openai"
            judge = dict(model=scorer.JUDGE, temperature=0, n=1, max_tokens=10)
        else:
            judge = asdict(config) if isinstance(config, ModelConfig) else dict(config)
            maas = judge.get("protocol") == "openai"
            track = TRACKS["maas" if maas else "qwen"]
            if set(judge) - {f.name for f in fields(ModelConfig)} - {"model_digest"}:
                raise ValueError("Unexpected Qwen judge configuration field")
            parts = urlsplit(judge["endpoint"])
            if parts.username or parts.password or parts.query or parts.fragment:
                raise ValueError("Judge URLs must not contain credentials, query strings, or fragments")
            digest = judge.pop("model_digest", None)
            judge = asdict(ModelConfig(**{"max_tokens": 10, "seed": 0, **judge}))
            if not maas:
                judge["model_digest"] = digest
    elif benchmark == "locomo":
        track = "official_locomo"
        release = scorer.SOURCES["locomo"][1]
        judge = None
        reference = {k: raw[k] for k in ("category", "question")}
        key = "answer" if "answer" in raw else "adversarial_answer"
        reference[key] = raw[key]
    else:
        raise ValueError(f"Unknown benchmark {benchmark!r}")
    return dict(version=1, benchmark=benchmark, id=qid, prediction=answer,
                reference=reference, choice_map=gold.get("choice_map") if benchmark == "locomo" else None,
                track=track, judge=judge, scorer_commit=release)


def _fingerprint(request):
    content = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(content.encode()).hexdigest()


def _journal(directory):
    journals = list(directory.rglob("judge-journal.jsonl"))
    if len(journals) > 1:
        raise ValueError("Multiple judge journals found for a single immutable input")
    if not journals:
        return []
    return [json.loads(line) for line in journals[0].read_text().splitlines() if line.strip()]


def _usage(records, elapsed):
    # The Qwen digest check uses check_output; a failed check never sends a generation.
    preflight = sum(not generation_sent(row) for row in records)
    records = [row for row in records if generation_sent(row)]
    usage = {"model_calls": len(records), "tool_calls": 0,
             "preflight_failures": preflight,
             "model_retries": None if records else 0, "wall_clock_ms": round(elapsed * 1000),
             "cost_usd": None if records else 0.0, "cost_cny": None if records else 0.0}
    for key, target in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"),
                        ("total_tokens", "total_tokens")):
        values = [(r.get("usage") or {}).get(key) for r in records]
        usage[target] = sum(values) if all(isinstance(v, int) for v in values) else None
    return usage


def _longmem_entry(path, request, upstream):
    refs = path / "reference.json"
    hyps = path / "prediction.json"
    work = path / "upstream"
    if not refs.exists():
        publish_json(refs, [request["reference"]])
    if not hyps.exists():
        publish_json(hyps, [dict(question_id=request["id"], hypothesis=request["prediction"])])
    args = [sys.executable, "-m", "memory_harness.benchmark_scoring", "--upstream", str(Path(upstream).resolve()),
            "longmemeval", "--references", str(refs), "--predictions", str(hyps), "--out-dir", str(work)]
    if request["track"] in {"qwen_ollama", "maas_rubric"}:
        cfg = path / "judge-config.json"
        if not cfg.exists():
            publish_json(cfg, request["judge"])
        args.extend(["--judge-config", str(cfg)])
    # Upstream mutates sys.argv, stdout and the OpenAI factory. Isolate it from
    # concurrent evaluations and the task model in the parent process.
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode not in (0, 2):
        last_line = proc.stderr.strip().splitlines()[-1:] or [f"Scorer process exited {proc.returncode}"]
        return None, last_line[0][:500]
    state = json.loads(proc.stdout)
    if state["status"] != "complete":
        return None, state.get("reason", "Upstream judge is pending")
    prefix, label_key = {
        "qwen_ollama": ("qwen", "qwen_label"), "maas_rubric": ("maas", "maas_label"),
        "official_openai": ("official", "autoeval_label"),
    }[request["track"]]
    output = Path(state["output_dir"]) / (prefix + "-results.jsonl")
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    if len(rows) != 1 or rows[0]["question_id"] != request["id"] or rows[0]["hypothesis"] != request["prediction"]:
        raise ValueError("Completed judge output differs from its immutable prediction")
    label = rows[0][label_key]["label"]
    if not isinstance(label, bool):
        raise ValueError("Unexpected LongMemEval judge label")
    return float(label), None


def judge_answer(directory, gold, benchmark, answer, *, judge_config=None, upstream=scorer.UPSTREAM,
                 cached_only=False):
    """Return score, status, track, incremental usage, trace and cache-hit flag.

    The same input directory can serve concurrent workers and repeated runs.
    Pending entries retry from the same upstream journal on their next invocation.
    """
    request = _request(gold, benchmark, answer, judge_config)
    path = Path(directory).resolve() / benchmark / _fingerprint(request)
    complete = path / "complete.json"
    exhausted = path / "exhausted.json"
    if cached_only:
        arguments = path / "input.json"
        if arguments.exists() and json.loads(arguments.read_text()) != request:
            raise ValueError("Immutable judge input does not match its cache key")
        if complete.exists() or exhausted.exists():
            if not arguments.exists():
                raise ValueError("Completed judgment has no immutable input")
            final = complete if complete.exists() else exhausted
            return dict(json.loads(final.read_text()), trace=str(path), usage=_usage([], 0), cached=True)
        attempts = sorted((path / "attempts").glob("*.json"))
        reason = json.loads(attempts[-1].read_text()).get("reason") if attempts else None
        return dict(score=None, status="pending", track=request["track"],
                    reason=reason or "No completed judgment for this input",
                    trace=str(path) if attempts else None, usage=_usage([], 0), cached=False)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        arguments = path / "input.json"
        if arguments.exists():
            if json.loads(arguments.read_text()) != request:
                raise ValueError("Immutable judge input does not match its cache key")
        else:
            publish_json(arguments, request)
        if complete.exists() or exhausted.exists():
            result = json.loads((complete if complete.exists() else exhausted).read_text())
            return dict(result, trace=str(path), usage=_usage([], 0), cached=True)
        start = monotonic()
        before = len(_journal(path))
        if benchmark == "locomo":
            try:
                score = scorer.score_locomo(request["reference"], answer, request["choice_map"], upstream=upstream)
                reason = None
            except (FileNotFoundError, ImportError, LookupError) as exc:
                score, reason = None, type(exc).__name__ + ": " + str(exc)[:500]
        else:
            score, reason = _longmem_entry(path, request, upstream)
        journal = _journal(path)
        usage = _usage(journal[before:], monotonic() - start)
        result = dict(score=score, status="complete" if score is not None else "pending",
                      track=request["track"], reason=reason)
        if (score is None and request["track"] in {"qwen_ollama", "maas_rubric"} and not any(r["status"] == "ok" for r in journal)
                and sum(r["status"] == "error" and generation_sent(r) for r in journal) >= 2):
            result.update(status="exhausted", reason="Both registered rubric generation attempts failed")
        attempts = path / "attempts"
        attempts.mkdir(exist_ok=True)
        index = 1 + len(list(attempts.glob("*.json")))
        publish_json(attempts / f"{index:06d}.json", dict(result, usage=usage))
        if score is not None:
            publish_json(complete, result)
        elif result["status"] == "exhausted":
            publish_json(exhausted, result)
        return dict(result, trace=str(path), usage=usage, cached=False)
