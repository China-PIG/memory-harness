"""Test a memory-delivery header on two previously diagnosed development questions."""

import argparse
from dataclasses import replace
from pathlib import Path
from random import Random

from .agents import HttpAgentClient
from .benchmark_data import iter_gold
from .benchmark_development import _run_task
from .benchmark_experiment import DEFAULT_ROOT, identifier, registration
from .benchmark_judging import judge_answer
from .benchmark_native import bind, locked, make_chat, read_json
from .benchmark_results import atomic_json
from .context import ContextPipeline
from .records import ref, restore_decision

QUESTIONS = ("6aeb4375_abs", "gpt4_2ba83207")
HEADERS = {
    "repeat": "Retrieved memories:\n",
    "format": "Retrieved dialogue text. The following passages are displayed in plain text:\n",
    "scope": "Selected dialogue excerpts. Other turns from these conversations are omitted:\n",
}


def conditions(raw):
    snapshot = restore_decision(raw)
    base = snapshot.original_observation.prepared
    if snapshot.context_seed.prefix != HEADERS["repeat"]:
        raise ValueError("Unexpected native delivery header")
    variants = {}
    for arm, prefix in HEADERS.items():
        prepared = ContextPipeline().prepare_retrieval(
            snapshot.retrieval,
            replace(snapshot.context_seed, prefix=prefix),
            base.policy,
        )
        payload = prepared.payload
        if len(payload["messages"]) != 1 or len(base.payload["messages"]) != 1:
            raise ValueError("Expected a single native QA message")
        original = base.payload["messages"][0]
        expected = prefix + original["content"].removeprefix(HEADERS["repeat"])
        if not original["content"].startswith(HEADERS["repeat"]) or payload != dict(
            base.payload, messages=[dict(original, content=expected)]
        ):
            raise ValueError("The header intervention changed other task input")
        variants[arm] = prepared
    return snapshot, variants


def run(root, candidate):
    plan, _ = registration(root)
    config = plan["config"]
    if not set(QUESTIONS).issubset(plan["development_ids"]):
        raise ValueError(
            "Scope probe is restricted to the registered development panel"
        )
    version = read_json(root / "candidates" / "reasoningbank" / (candidate + ".json"))
    if (
        ref(version) != candidate
        or version["settings"]["rank"] != "dialogue-passages-v1"
    ):
        raise ValueError("Expected registered passage-delivery candidate")
    inputs = {}
    order = []
    for qid in QUESTIONS:
        for seed in config["seeds"]:
            source = (
                root
                / "candidate-dev"
                / "reasoningbank"
                / candidate
                / identifier(qid)
                / str(seed)
            )
            records = list(source.glob("comparison-*.json"))
            if len(records) != 1:
                raise ValueError(
                    "A diagnosed original/candidate comparison is required"
                )
            capture = read_json(source / "capture.json")
            if capture["snapshot"]["retrieval"]["query"]["id"] != qid:
                raise ValueError(
                    "Captured question differs from the registered question"
                )
            snapshot, variants = conditions(capture["snapshot"])
            inputs[qid, seed] = (
                snapshot,
                variants,
                ref(capture),
                ref(read_json(records[0])),
            )
            arms = list(variants)
            Random(ref([qid, seed])).shuffle(arms)
            order.extend((qid, seed, arm) for arm in arms)
    gold = {
        g["id"]: g
        for g in iter_gold(root / "data", "longmemeval", split="dev")
        if g["id"] in QUESTIONS
    }
    out = root / "candidate-dev" / "reasoningbank" / candidate / "excerpt-scope-probe"
    rows = []
    with locked(out):
        bind(
            out / "plan.json",
            {
                "source_ref": ref(Path(__file__).read_text()),
                "parent": ref(plan),
                "candidate": candidate,
                "task": config["task"],
                "model_digest": config["qwen_digest"],
                "judge": config["development_judge"],
                "max_attempts": config["max_attempts"],
                "task_order": order,
                "headers": HEADERS,
                "scope": "Post-diagnostic development only; both questions informed this test. No validation or test inputs.",
                "prediction": "Scope may restore abstention while retaining spending answers. Compare against both a repeat and the similar-length formatting header.",
                "inputs": [
                    {"id": q, "seed": s, "capture": v[2], "diagnosis": v[3]}
                    for (q, s), v in inputs.items()
                ],
            },
        )
        for qid, seed, arm in order:
            directory = out / identifier(qid) / str(seed) / arm
            snapshot, variants, *_ = inputs[qid, seed]
            prepared = variants[arm]
            for attempt in range(1, config["max_attempts"] + 1):
                path = directory / f"attempt-{attempt}.json"
                if not path.exists():
                    model = make_chat(config["task"], "task", seed)
                    agent = HttpAgentClient(model, max_calls=config["task_calls"])
                    trace = _run_task(
                        prepared, snapshot, None, agent, ref([qid, seed]), arm
                    )
                    bind(path, trace)
                trace = read_json(path)
                if not trace["retryable"]:
                    break
            request = trace["calls"][0]["request"] if trace["calls"] else {}
            verified = all(request.get(k) == v for k, v in prepared.payload.items())
            row = {
                "id": qid,
                "seed": seed,
                "arm": arm,
                "trace": str(path.relative_to(out)),
                "verified": verified,
                "score": None,
                "status": trace["status"],
            }
            if verified and trace["status"] == "completed":
                judge = judge_answer(
                    root / "judge",
                    gold[qid],
                    "longmemeval",
                    trace["answer"],
                    judge_config=dict(
                        config["development_judge"], model_digest=config["qwen_digest"]
                    ),
                    upstream=root / "upstream",
                )
                row.update(
                    score=judge["score"],
                    judge_trace=judge["trace"],
                    status=judge["status"],
                )
            rows.append(row)
            atomic_json(out / "results.json", {"planned": len(order), "rows": rows})
            print(qid, seed, arm, row["status"], row["score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.candidate)
