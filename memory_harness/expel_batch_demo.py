"""Deterministic HGEL smoke experiment. Synthetic outputs are NOT research results."""
import argparse
from copy import copy, deepcopy
from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from memory_system.expel import TrajectoryPool, empty_state
from .agents import ModelConfig
from .expel import ExpeLWriter
from .expel_batch import HGELHarness, run_hgel
from .expel_intervention import OperationPolicy
from .longmemeval_offline import ExpeLLongMemRuntime, LongMemTask
from .maintenance_memory import MemoryVersion
from .trajectory_v3 import DIMENSIONS

BAD = 'Always prefer the earlier statement.'
GOOD = 'Check the applicable time and explicit updates before answering.'


class MockModel:
    config = ModelConfig('synthetic-mock', 'http://unused.invalid', 'openai')
    request_options = {}

    def __init__(self, role):
        self.role, self.calls = role, []

    def with_seed(self, seed):
        model = copy(self)
        model.config = replace(self.config, seed=seed)
        return model

    def log(self, messages):
        self.calls.append(dict(id=str(uuid4()), role=self.role, request=deepcopy(messages),
                               input_tokens=0, output_tokens=0, total_tokens=0, synthetic=True))

    def invoke(self, payload):
        self.log(payload)
        return dict(role='assistant', content='correct' if GOOD in json.dumps(payload) else 'wrong')

    def complete(self, messages):
        self.log(messages)
        prompt = messages[0]['content']
        if self.role == 'decision':
            trajectory = json.loads(messages[1]['content'])['trajectory']
            key = next(i['id'] for i in trajectory['memory']['expel_items'] if i['complete'] and i['type'] == 'Insight')
            return json.dumps(dict(decision='operate', rationale='The earlier-only rule ignores explicit updates',
                must_preserve=[], proposal=dict(kind='expel_operations', operations=[dict(kind='EDIT', id=key, content=GOOD)])))
        if prompt.startswith('Reflect'):
            return json.dumps(dict(reflection=GOOD))
        if prompt.startswith('Abstract'):
            return json.dumps(dict(demonstration='Read evidence and verify applicability before answering.'))
        # Bootstrap intentionally learns a flawed rule, so the synthetic intervention is exercised.
        return json.dumps(dict(operations=[dict(kind='ADD', content=GOOD if 'Intervention-aware' in prompt else BAD)]))


class MockEmbedder:
    model, endpoint = 'synthetic-vectors', 'http://unused.invalid'

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        return [[1.0, 0.1] for _ in texts]


class MockAnswerJudge:
    def score(self, reference, answer):
        return int(answer == 'correct')


class MockQuality:
    profile, version, accepts_snapshot = 'trajectory-quality-v3', 'synthetic-v1', True

    def score(self, question, trace, snapshot=None):
        score = 4 if trace['answer'] == 'correct' else 2
        return dict(status='scored', overall_score=score, quality=score/4,
            dimensions={d: score for d in DIMENSIONS}, reason='Synthetic behavior oracle',
            observed_issue='', selection_version=self.profile)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('batch', 'stream'), default='batch')
    parser.add_argument('--root', type=Path, default=Path('runs/local/hgel-batch-mock'))
    args = parser.parse_args(argv)
    pool = TrajectoryPool(args.root / 'expel-trajectories')
    runtime = ExpeLLongMemRuntime(MockEmbedder(), MockModel('task'),
        lambda task: LongMemTask(task, {}, MockAnswerJudge()), pool=pool, cache_path=args.root/'vectors.sqlite')
    harness = HGELHarness(runtime, MockQuality(), OperationPolicy(MockModel('decision')),
        ExpeLWriter(MockModel('experience_writer'), pool), args.root, replay_seeds=(42, 43))
    def task(index):
        return dict(id=f'synthetic-{index}', question_id=f'synthetic-{index}',
                    question='Which statement applies?', history=[f'Isolated synthetic context {index}'],
                    evaluation_scope='independent')
    registration = dict(synthetic=True, purpose='pipeline validation; not evidence of generalization')
    if args.mode == 'stream':
        from .expel_stream import run_hgel_stream
        report = run_hgel_stream(harness, [task(i) for i in range(30)], MemoryVersion(empty_state()),
            seeds=(42, 43), registration=registration)
        summary = dict(stream_tasks=report['task_count'],
            replay_control_attempts=sum(c['replay_control_attempts'] for c in report['cycles']))
    else:
        report = run_hgel(harness, [task(i) for i in range(30)], [task(i) for i in range(100, 102)],
            MemoryVersion(empty_state()), learning_size=30, seeds=(42, 43), registration=registration)
        summary = dict(future_rows=len(report['future']))
    print(json.dumps(dict(status=report['status'], synthetic=True, cycles=len(report['cycles']),
        feedback_tasks=sum(len(c['feedback_tasks']) for c in report['cycles']),
        report=str(args.root/'report.json'), **summary), indent=2))
    return report


if __name__ == '__main__':
    main()
