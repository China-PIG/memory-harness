"""Command line entry point for the four-backend LongMemEval comparison."""

import argparse
from collections import defaultdict
from pathlib import Path
from hashlib import sha256

from memory_system.expel.mpnet import MpnetFaiss

from ..benchmark_data import _history_keys, _longmem_history, _longmem_split, _rows
from ..benchmark_native import read_json
from ..reasoningbank_benchmark import ANSWER_TRACK, AnswerJudge, prepare_rubric
from ..records import ref
from ..server_models import make_chat, make_embedder
from .backends import ExpeL, ReasoningBank
from .contracts import Task
from .controller import Diagnoser, Runtime
from .native_stores import Mem0, OpenViking
from .study import EXPEL_FEEDBACK, MODES, run_study, validate_study


SYSTEMS = ("reasoningbank", "expel", "mem0", "openviking")


def load_longmemeval(path, learning_limit=None, future_limit=None, *, guard_limit=None):
    rows = list(_rows(Path(path)))
    members, _ = _longmem_split(rows)
    partitions, references = defaultdict(list), {}
    # Deterministic category rotation gives small smoke samples both recent
    # and multi-session questions without ranking by reference answers.
    by_split = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["question_id"]
        split = members[key]["split"]
        if split in {"dev", "validation", "test"}:
            partition = {"test": "future", "dev": "learning", "validation": "guard"}[split]
            by_split[partition][row["question_type"]].append(row)
    for partition, categories in by_split.items():
        grouped = [sorted(v, key=lambda row: ref(row["question_id"])) for _, v in sorted(categories.items())]
        for i in range(max(map(len, grouped))):
            for group in grouped:
                if i >= len(group):
                    continue
                row = group[i]
                key = row["question_id"]
                task = Task(key, row["question"], tuple(_longmem_history(row)),
                            tuple(sorted(ref(pair) for pair in _history_keys(row))))
                partitions[partition].append(task)
                references[key] = {k: row[k] for k in ("question", "question_id", "question_type", "answer")}
    learning = partitions["learning"][:learning_limit]
    guard = partitions["guard"][:guard_limit]
    future = partitions["future"][:future_limit]
    return learning, guard, future, {t.id: references[t.id] for t in (*learning, *guard, *future)}


class LongMemEvalJudge:
    def __init__(self, judge, references):
        self.judge, self.model, self.references = judge, judge.model, references

    def __call__(self, task, answer):
        return self.judge.score(self.references[task.id], answer)


def backend_for(name, out, config, options):
    if name == "openviking":
        return OpenViking(config[name], workspace=out / "openviking", **options)
    embedder = make_embedder(config.get("memory_embedding"))
    if name == "mem0":
        return Mem0(config.get(name, {}), embedder, workspace=out / "mem0", **options)
    writer = make_chat(config["experience_writer"], "experience_writer", None)
    if name == "expel":
        settings = config.get("expel", {})
        retriever = settings.get("demonstration_retriever", "bge")
        if retriever not in {"bge", "mpnet-faiss"}:
            raise ValueError("Unsupported ExpeL demonstration retriever")
        retries = settings.get("native_retries", 1)
        if type(retries) is not int or retries < 0:
            raise ValueError("ExpeL native retries must be nonnegative")
        return ExpeL(out, embedder, writer, demo_retriever=MpnetFaiss() if retriever == "mpnet-faiss" else None,
                     native_retries=retries, **options)
    return ReasoningBank(out, embedder, writer, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--maintenance-every", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43))
    parser.add_argument("--replay-seeds", type=int, nargs="+", default=(42, 43))
    parser.add_argument("--arms", nargs="+", choices=MODES, default=("native", "full"))
    parser.add_argument("--learning-limit", type=int)
    parser.add_argument("--future-limit", type=int)
    parser.add_argument("--guard-limit", type=int)
    parser.add_argument("--expel-feedback", choices=EXPEL_FEEDBACK, default="disabled")
    parser.add_argument("--download-rubric", action="store_true")
    args = parser.parse_args(argv)
    if any(value is not None and value < 1 for value in (args.learning_limit, args.guard_limit, args.future_limit)):
        parser.error("Limits must be positive")
    config = read_json(args.config)
    rubric = prepare_rubric(args.upstream, args.download_rubric)
    learning, guard, future, references = load_longmemeval(
        args.data, args.learning_limit, args.future_limit, guard_limit=args.guard_limit)
    # Only environment variable names belong in experiment configuration.
    def check_secrets(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in {"api_key", "root_key", "secret_key", "password", "token"}:
                    raise ValueError("Keep credentials out of the study configuration")
                check_secrets(v)
        elif isinstance(value, list):
            for v in value:
                check_secrets(v)
    check_secrets(config)
    if len(set(args.system)) != len(args.system):
        parser.error("Systems must be unique")
    try:
        validate_study(learning, future, args.maintenance_every, args.seeds, args.replay_seeds, args.arms, guard=guard)
    except ValueError as exc:
        parser.error(str(exc))
    source_files = (*Path(__file__).parent.glob("*.py"), *Path(__file__).parents[1].glob("*.py"),
                    *(Path(__file__).parents[2] / "memory_system").rglob("*.py"))
    source_ref = ref({str(p.relative_to(Path(__file__).parents[2])): sha256(p.read_bytes()).hexdigest()
                      for p in source_files})
    options = dict(top_n=config.get("top_n", 5), experience_n=config.get("experience_n", 2))
    if any(type(v) is not int or v < 1 for v in (*options.values(), config.get("memory_chars", 12000))):
        parser.error("Context budget and retrieval limits must be positive integers")
    models = dict(task=make_chat(config["task"], "task", None),
                  diagnosis=make_chat(config["diagnosis"], "diagnosis", None),
                  judge=make_chat(config["answer_judge"], "answer_judge", 0))
    for name in args.system:
        out = args.out / name
        backend = backend_for(name, out / "native-cache", config, options)
        try:
            score_tasks = (*future, *learning) if name == "expel" and args.expel_feedback == "oracle" else future
            scoring_references = {task.id: references[task.id] for task in score_tasks}
            judge = LongMemEvalJudge(AnswerJudge(models["judge"], rubric, out / "grade-cache"), scoring_references)
            run_study(out, learning, future, Runtime(backend, models["task"]), Diagnoser(models["diagnosis"]),
                      judge, every=args.maintenance_every, seeds=args.seeds, replay_seeds=args.replay_seeds,
                      modes=args.arms, guard=guard, memory_chars=config.get("memory_chars", 12000),
                      expel_feedback=args.expel_feedback,
                      registration=dict(config=config, source_ref=source_ref, reference_ref=ref(scoring_references), scoring=ANSWER_TRACK,
                                        rubric_ref=ref(rubric.read_text(encoding="utf-8"))),
                      progress=lambda seed, arm, phase, n: print(name, seed, arm, phase, n, flush=True))
        finally:
            if isinstance(backend, OpenViking):
                backend.close()


if __name__ == "__main__":
    main()
