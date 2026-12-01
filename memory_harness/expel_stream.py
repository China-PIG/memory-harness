"""Prequential HGEL over the entire task stream, with ReasoningBank-style controls.

Every original answer is graded before batch learning. Replay never replaces a
stream prediction. Only collection is frozen: later batches continue adapting.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from memory_system.expel import validate_state
from .benchmark_native import bind, locked
from .expel_batch import HGELHarness, stage_cost
from .expel_intervention import SCHEMA, record
from .longitudinal import study_cost
from .records import plain, ref
from .trajectory_v3 import DIMENSIONS

ARMS = ('native', 'replay', 'without_feedback', 'harness')
PROTOCOL = 'hgel-stream-v1'


def summarize(rows):
    """Use only original stream outcomes, never retrospective repair scores."""
    arms = {}
    for arm in ARMS:
        selected = [r for r in rows if r['arm'] == arm]
        scores = [r['score'] for r in selected if r['score'] is not None]
        diagnoses = [r.get('diagnosis', {}) for r in selected]
        quality = [d['quality'] for d in diagnoses if d.get('status') == 'scored' and d.get('quality') is not None]
        dimensions = {}
        for key in DIMENSIONS:
            values = [d.get('dimensions', {}).get(key) for d in diagnoses if d.get('status') == 'scored']
            values = [v for v in values if v is not None]
            dimensions[key] = sum(values)/len(values) if values else None
        arms[arm] = dict(planned=len(selected), scored=len(scores), errors=len(selected)-len(scores),
            accuracy=sum(scores)/len(scores) if scores else None,
            zero_for_failure=sum(scores)/len(selected) if selected else None,
            trajectory_quality=sum(quality)/len(quality) if quality else None,
            quality_scored=len(quality), dimensions=dimensions)
    by_key = {(r['id'], r['seed'], r['arm']): r for r in rows}
    comparisons = {}
    for control in ARMS[:-1]:
        pairs = [(by_key[q, s, control], row) for (q, s, arm), row in by_key.items() if arm == 'harness']
        complete = [(a['score'], b['score']) for a, b in pairs if a['score'] is not None and b['score'] is not None]
        comparisons[control] = dict(planned=len(pairs), paired=len(complete),
            delta=sum(b-a for a, b in complete)/len(complete) if complete else None,
            wrong_to_right=sum(a == 0 and b == 1 for a, b in complete),
            right_to_wrong=sum(a == 1 and b == 0 for a, b in complete))
    return dict(arms=arms, harness_vs=comparisons)


def replay_control(harness, prefix, source_prefix, frozen, tasks):
    """Match ALL completed harness task pairs, including rejected and merge replays.

    Like the ReasoningBank control, this redoes tasks with the control arm's own
    memory. It never imports the operation, patched memory or modified trajectory.
    """
    schedule = []
    by_id = {t['id']: t for t in tasks}
    for path in sorted((harness.root/source_prefix).rglob('pair.json')):
        pair = json.loads(path.read_text())
        if pair['task_id'] not in by_id:
            raise ValueError('Replay pair belongs to a different batch')
        for repetition in range(2):
            schedule.append(dict(task_id=pair['task_id'], seed=pair['seed'], repetition=repetition,
                source_pair=str(path.relative_to(harness.root))))
    bind(harness.root/(prefix + '/schedule.json'), schedule)
    experiences = []
    for index, entry in enumerate(schedule):
        task = by_id[entry['task_id']]
        path = prefix + f'/{index:05d}/run.json'
        result = harness.execute(path, deepcopy(frozen), task, entry['seed'])
        experiences.append(dict(task=task, result=result, artifact=path, source_pair=entry['source_pair']))
    return experiences


def run_hgel_stream(harness, tasks, initial, *, bootstrap_size=10, batch_size=10,
                    seeds=(42, 43), quality_weight=1.0, registration=None, initialized=False):
    if not isinstance(harness, HGELHarness):
        raise ValueError('HGEL stream requires ExpeL')
    if type(batch_size) is not int or batch_size < 2 or type(bootstrap_size) is not int or bootstrap_size < 0:
        raise ValueError('Use batch_size >= 2 and bootstrap_size >= 0')
    size = 0 if initialized else bootstrap_size
    if not tasks or size >= len(tasks):
        raise ValueError('Provide tasks after bootstrap')
    if any(not isinstance(t.get('id'), str) or not t['id'].strip() or
           not isinstance(t.get('question'), str) or not t['question'].strip() for t in tasks):
        raise ValueError('Tasks require IDs and objectives')
    if len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate stream task IDs')
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Use unique integer seeds')
    if type(quality_weight) not in (int, float) or not math.isfinite(quality_weight) or quality_weight <= 0:
        raise ValueError('Use a fixed positive quality weight')
    validate_state(initial.state)
    root = harness.root
    base = Path(__file__).parents[1]
    sources = {str(p.relative_to(base)): ref(p.read_text()) for folder in ('memory_harness', 'memory_system')
               for p in (base/folder).rglob('*.py')}
    with locked(root):
        bind(root/'registration.json', dict(protocol=PROTOCOL, tasks=tasks, arms=ARMS,
            bootstrap_size=bootstrap_size, effective_bootstrap_size=size, initialized=initialized,
            batch_size=batch_size, seeds=list(seeds), replay_seeds=list(harness.replay_seeds),
            quality_weight=quality_weight, threshold=harness.threshold, operation_schema=SCHEMA,
            initial_ref=harness.archive.save(initial), sources=sources, configuration=registration,
            scorer_profile=getattr(harness.scorer, 'profile', None), scorer_version=getattr(harness.scorer, 'version', None),
            native_retries_bootstrap=harness.native_retries, success_batch_size=harness.writer.success_batch_size,
            models={role: dict(config=plain(getattr(model, 'config', None)), options=getattr(model, 'request_options', {}))
                for role, model in (('task', harness.runtime.task_model), ('judge', getattr(harness.scorer, 'model', None)),
                                    ('operation', harness.policy.model), ('writer', harness.writer.model))},
            runtime=dict(budgets=harness.runtime.budgets, top_n=harness.runtime.top_n,
                experience_top_n=harness.runtime.experience_top_n, experience_chars=harness.runtime.experience_chars),
            acceptance='paired input/state/evidence valid; every seed dS>=0,dQ>=0; positive aggregate gain; batch regression',
            replay_control='own frozen memory; two calls per completed harness candidate or merge pair, including rejected pairs',
            evaluation='first stream answers only; ongoing learning; no frozen future split'))
        rows, cycles, heads = [], [], {}
        for seed in seeds:
            current = deepcopy(initial)
            for index, task in enumerate(tasks[:size]):
                prefix = f'seed-{seed}/bootstrap/{index:04d}'
                before = harness.archive.save(current)
                result = harness.execute(prefix+'/run.json', current, task, seed)
                trajectory = record(current, task, result)
                bind(root/(prefix+'/trajectory.json'), trajectory)
                diagnosis = harness.diagnose(prefix+'/diagnosis.json', task, result)
                current = harness.learn(prefix+'/experience.json', current, task, result)
                for arm in ARMS:
                    rows.append(dict(id=task['id'], seed=seed, arm=arm, ordinal=index+1, batch=0,
                        phase='bootstrap', shared_prefix=True, score=result['score'], status=result['trace']['status'],
                        memory_before_ref=before, memory_after_ref=harness.archive.save(current), diagnosis=diagnosis,
                        artifact=prefix+'/run.json', evaluation_scope=task.get('evaluation_scope', 'online')))
            if not current.state.U and not any(harness.writer.pool.read(k).get('demonstration') for k in current.state.native['attempts']):
                raise ValueError('Bootstrap produced no rules/demonstrations; import memory or increase bootstrap')
            bind(root/f'seed-{seed}/bootstrap/M0.json', dict(memory_ref=harness.archive.save(current)))
            versions = {arm: deepcopy(current) for arm in ARMS}
            for number, start in enumerate(range(size, len(tasks), batch_size), 1):
                batch = tasks[start:start+batch_size]
                prefix = f'seed-{seed}/batches/{number:04d}'
                before = {arm: harness.archive.save(v) for arm, v in versions.items()}
                frozen = {arm: deepcopy(v) for arm, v in versions.items()}
                experiences, diagnoses, batch_rows = {}, {}, []
                for arm in ARMS:
                    arm_prefix = prefix+'/'+arm
                    bind(root/(arm_prefix+'/frozen-memory.json'), dict(memory_ref=before[arm], memory=plain(frozen[arm])))
                    experiences[arm] = []
                    for offset, task in enumerate(batch):
                        path = f'seed-{seed}/stream/{start+offset+1:04d}/{arm}'
                        result = harness.execute(path+'/run.json', deepcopy(frozen[arm]), task, seed)
                        bind(root/(path+'/trajectory.json'), record(frozen[arm], task, result))
                        experiences[arm].append(dict(task=task, result=result))
                        batch_rows.append(dict(id=task['id'], seed=seed, arm=arm, ordinal=start+offset+1,
                            batch=number, phase='learning', shared_prefix=False, score=result['score'], status=result['trace']['status'],
                            memory_before_ref=before[arm], artifact=path+'/run.json',
                            evaluation_scope=task.get('evaluation_scope', 'online')))
                # The entire collection window is finished before any diagnosis, operation or learning.
                for arm in ARMS:
                    diagnoses[arm] = [harness.diagnose(
                        f'seed-{seed}/stream/{start+i+1:04d}/{arm}/diagnosis.json', e['task'], e['result'])
                        for i, e in enumerate(experiences[arm])]
                maintenance = len(batch) == batch_size
                merged, accepted, proposals = dict(frozen), {}, {}
                for arm in ('without_feedback', 'harness'):
                    merged[arm], accepted[arm], proposals[arm] = frozen[arm], [], []
                    if maintenance:
                        merged[arm], accepted[arm], proposals[arm] = harness.intervene(
                            prefix+'/'+arm, frozen[arm], experiences[arm], weight=quality_weight, diagnoses=diagnoses[arm])
                controls = replay_control(harness, prefix+'/replay-control', prefix+'/harness', frozen['replay'], batch)
                for arm in ARMS:
                    versions[arm] = harness.batch_learn(prefix+'/'+arm, merged[arm], experiences[arm],
                        accepted.get(arm, []) if arm == 'harness' else [],
                        control_experiences=controls if arm == 'replay' else ())
                after = {arm: harness.archive.save(v) for arm, v in versions.items()}
                for row in batch_rows:
                    row['diagnosis'] = diagnoses[row['arm']][row['ordinal']-start-1]
                    row['memory_after_ref'] = after[row['arm']]
                rows.extend(batch_rows)
                cycle = dict(seed=seed, batch=number, start=start+1, end=start+len(batch),
                    ids=[t['id'] for t in batch], maintenance=maintenance, before=before, after=after,
                    repairs=proposals, feedback_tasks=[i['task_id'] for i in accepted['harness']],
                    selected_tasks={arm: [i['task_id'] for i in items] for arm, items in accepted.items()},
                    operation_counts={arm: {kind: sum(r['kind'] == kind for i in items for r in i['receipts'])
                        for kind in ('ADD', 'EDIT', 'DELETE')} for arm, items in accepted.items()},
                    replay_control_attempts=len(controls), replay_control_sources=[e['source_pair'] for e in controls],
                    affects_later_scored_tasks=start+len(batch) < len(tasks),
                    information_cutoff=start+len(batch))
                bind(root/(prefix+'/checkpoint.json'), cycle)
                cycles.append(cycle)
                print(f"HGEL batch {number}: tasks {cycle['start']}..{cycle['end']}; maintenance={maintenance}; "
                      f"feedback={len(cycle['feedback_tasks'])}; replay_control={len(controls)}", flush=True)
            heads[str(seed)] = {arm: harness.archive.save(v) for arm, v in versions.items()}
            bind(root/f'seed-{seed}/final-memory.json', heads[str(seed)])
        learning = [r for r in rows if r['phase'] == 'learning']
        memory_metrics = {seed: {arm: dict(rules=len(harness.archive.read(key).state.U),
            committed_harness_operations={kind: sum(c['operation_counts'].get(arm, {}).get(kind, 0)
                for c in cycles if c['seed'] == int(seed)) for kind in ('ADD', 'EDIT', 'DELETE')},
            successful_demonstrations=sum(bool(harness.writer.pool.read(k).get('demonstration'))
                for k in harness.archive.read(key).state.native['attempts']),
            semantic_audit=harness.memory_audit(f'seed-{seed}/{arm}/final-memory-audit', harness.archive.read(key)))
            for arm, key in arms.items()} for seed, arms in heads.items()}
        diagnosis_errors = any(r['diagnosis'].get('status') != 'scored' for r in rows)
        report = dict(protocol=PROTOCOL, memory_system='expel',
            status='completed_with_errors' if diagnosis_errors or any(r['score'] is None for r in rows) else 'completed',
            task_count=len(tasks), bootstrap_size=size, learning_task_count=len(tasks)-size, batch_size=batch_size,
            seeds=list(seeds), arms=list(ARMS), rows=rows, cycles=cycles, final_heads=heads,
            summary=summarize(learning), all_tasks=summarize(rows),
            after_first_maintenance=summarize([r for r in learning if r['ordinal'] > size+batch_size]),
            by_batch={str(i): summarize([r for r in learning if r['batch'] == i])
                for i in sorted({r['batch'] for r in learning})},
            by_history_scope={scope: summarize([r for r in learning if r['evaluation_scope'] == scope])
                for scope in sorted({r['evaluation_scope'] for r in learning})},
            memory_metrics=memory_metrics, cost=study_cost(root), stage_cost=stage_cost(root),
            limitations=['Prequential stream evaluation, not an independent frozen future test.',
                'Bootstrap is shared and excluded from primary summary; all_tasks includes its original scores.',
                'Replay control matches all completed harness task pairs, including merged regression; not total model compute.',
                'Replay variants keep their task identity and do not inflate independent-success batch counts.',
                'The final batch intervention has no measured downstream benefit without subsequent tasks.',
                'Semantic rule safety and memory audits are model estimates, not guaranteed truth.'])
        bind(root/'report.json', report)
        return report
