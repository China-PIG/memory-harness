"""ExpeL's online learner and rule operations for the staged LongMemEval study."""

from memory_system.expel import ExpeLSystem

from .expel import learn_episode, recall_guidance
from .expel_intervention import INSTRUCTIONS, apply, parse, record
from .longmemeval_offline import LongMemTask
from .reasoningbank_components import LongMemRetrieval
from .reasoningbank_controller import WindowController, artifact
from .reasoningbank_stages import StagedReasoningBank
from .records import ref


class ExpeLRetrieval(LongMemRetrieval):
    def __init__(self, embedder, cache_path, pool, demonstration_format, demonstration_retriever):
        super().__init__(embedder, cache_path)
        self.backend = ExpeLSystem(pool, embedder, cache_path, demonstration_top_n=self.experience_top_n,
            demonstration_format=demonstration_format, demonstration_retriever=demonstration_retriever)

    def guidance(self, version, query, episode):
        return recall_guidance(self.backend, version, query, episode)


class StagedExpeL(StagedReasoningBank):
    system = "expel"
    recall_strategy = "expel-ranked-rules-and-demonstrations"

    def __init__(self, embedder, task_model, cache_path, pool, *, demonstration_format, demonstration_retriever=None,
                 recall_search=False):
        super().__init__(embedder, task_model, cache_path, recall_search=recall_search)
        self.retrieval = ExpeLRetrieval(embedder, cache_path, pool, demonstration_format, demonstration_retriever)
        self.trajectory_examples = demonstration_format == "trajectory"

    def context_seed(self, query):
        return LongMemTask.prompt(query, trajectory_examples=self.trajectory_examples)


EXPEL_MEMORY_OPERATION_PROMPT = INSTRUCTIONS + """
In periodic maintenance, use the observed answer, delivered evidence and feedback to identify
a reusable change to the ExpeL rule bank. If relevant evidence was delivered but mishandled,
look for a missing or misleading transferable rule. Add a missing method, refine a conflicting
rule, or remove one that should never apply. Preserve unrelated working rules. If evidence
was lost before reaching the task agent, leave that problem to System Operation.
Treat learned_guidance as optional advice within this fixed rule-operation protocol.
"""


class ExpeLWindowController(WindowController):
    memory_operation_prompt = EXPEL_MEMORY_OPERATION_PROMPT

    def propose(self, row, snapshot, historical, assessment, path, guidance=()):
        trajectory = record(historical, row["task"], dict(row["result"], snapshot=snapshot))
        suffix = f"-{ref(guidance)[:16]}" if guidance else ""
        options = {"guidance": guidance} if guidance else {}
        proposal = artifact(path / f"proposal{suffix}.json", [ref(trajectory), ref(assessment), guidance],
                            lambda: self.operation.decide(trajectory, assessment, **options))
        decision = parse(proposal)
        candidate, receipts = apply(historical, trajectory, decision, origin="expel-system-periodic")
        artifact(path / f"rule-operations{suffix}.json", [ref(trajectory), ref(decision)], lambda: receipts)
        return decision, candidate


class OnlineExpeL:
    """Grade observed answers for native learning. The controller receives the ungraded run."""

    def __init__(self, writer, runtime, judge, references, native_retries):
        self.writer, self.runtime, self.judge = writer, runtime, judge
        self.references, self.native_retries = references, native_retries

    def learn_online(self, path, version, episode, result):
        reference = self.references[episode["id"]]
        seed = result["seed"]

        def scored(attempt):
            trace = attempt["trace"]
            if not trace.get("delivery_verified"):
                return dict(attempt, score=None)
            try:
                score = self.judge.score(reference, trace["answer"])
                if type(score) is not int or score not in (0, 1):
                    raise ValueError("Answer judge must supply a binary result")
                return dict(attempt, score=score)
            except (ValueError, RuntimeError, OSError) as exc:
                return dict(attempt, score=None, judge_error=str(exc))

        original = scored(result)
        if original["score"] is None:
            return version, dict(status="judge_error", error=original.get("judge_error"))

        binding = [ref(version), ref(episode), ref(result["trace"]), seed]

        def retry(index, retry_version):
            attempt = artifact(path / f"native-learning/retry-{index}/run.json", [binding, ref(retry_version)],
                               lambda: self.runtime.run(retry_version, episode, seed))
            return scored(attempt)

        return learn_episode(self.writer, self.native_retries, version, episode, original,
            lambda name, compute: artifact(path / "native-learning" / name, binding, compute), retry)
