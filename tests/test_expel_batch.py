"""Executable HGEL integration fixtures; no external model or dataset downloads."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from memory_harness.expel_batch import HGELHarness, run_hgel, validate_pairs, ARMS
from memory_harness.expel_intervention import OperationPolicy, record, apply, parse
from memory_harness.expel import ExpeLWriter
from memory_harness.maintenance_memory import MemoryVersion
from memory_harness.records import ref
from memory_system.expel import TrajectoryPool, empty_state, apply_operations
from tests.test_expel import memory, episode, Model, GOOD, BAD, harness_at
from memory_harness.trajectory_v3 import DIMENSIONS


class Quality:
    profile = 'trajectory-quality-v3'
    accepts_snapshot = True
    version = 'mock-v1'

    def score(self, question, trace, snapshot=None):
        q = 4 if trace['answer'] == 'correct' else 2
        return dict(status='scored', quality=q/4, overall_score=q, selection_version=self.profile,
                    dimensions={k: q for k in DIMENSIONS}, reason='Observed fixture behavior', observed_issue='')


def components(root, initial):
    old = harness_at(root, initial)
    return HGELHarness(old.runtime, Quality(), OperationPolicy(old.policy.model), old.writer, root,
                       native_retries=1, replay_seeds=(42, 43))


def run(h, initial, count=4, **kwargs):
    return run_hgel(h, [episode(i) for i in range(1, count+1)], [episode(100)], initial,
                    learning_size=count, bootstrap_size=0, batch_size=2, seeds=(42,), initialized=True, **kwargs)


class BatchTests(TestCase):
    def test_full_pipeline_frozen_collection_feedback_future_and_resume(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            h = components(tmp, initial)
            seen, updates = [], []
            execute = h.runtime.run
            learn = h.writer.learn_batch
            def running(v, t, seed):
                seen.append((t['id'], ref(v)))
                return execute(v, t, seed)
            def learning(v, experiences, **kw):
                # All originals in this arm/batch already finished before any writer call.
                for e in experiences:
                    self.assertIn((e['task']['id'], e['result']['binding']['memory_ref']), seen)
                updates.append(kw['interventions'])
                return learn(v, experiences, **kw)
            h.runtime.run, h.writer.learn_batch = running, learning
            report = run(h, initial)
            self.assertEqual(report['status'], 'completed')
            self.assertEqual(len(report['cycles']), 6)
            self.assertEqual(len(report['future']), 3)
            for cycle in report['cycles']:
                base = Path(tmp)/f"seed-42/{cycle['arm']}/batches/{cycle['batch']:04d}"
                refs = [json.loads(p.read_text())['binding']['memory_ref'] for p in base.glob('original-trajectories/*/run.json')]
                self.assertEqual(refs, [cycle['frozen_ref']]*2)
                if cycle['batch'] == 2:
                    previous = next(c for c in report['cycles'] if c['arm'] == cycle['arm'] and c['batch'] == 1)
                    self.assertEqual(cycle['frozen_ref'], previous['after_ref'])
            first = {c['arm']: c for c in report['cycles'] if c['batch'] == 1}
            self.assertEqual(first['native']['frozen_ref'], first['full']['frozen_ref'])
            self.assertNotEqual(first['native']['after_ref'], first['full']['after_ref'])
            self.assertEqual(first['without_feedback']['feedback_tasks'], [])
            self.assertEqual(first['full']['feedback_tasks'], ['task-1'])  # second EDIT conflicts
            feedback = json.loads((Path(tmp)/'seed-42/full/batches/0001/experience-feedback/experience.json').read_text())
            self.assertEqual(len(feedback['interventions']), 1)
            pair = feedback['details']['intervention_learning'][0]['pair']
            self.assertEqual(pair['task_id'], pair['original']['task_id'])
            self.assertTrue(all(m['task_id'] == pair['task_id'] for m in pair['modified']))
            self.assertNotIn('PRIVATE GOLD', json.dumps(h.writer.model.calls))
            # No operations or learning artifacts appear during future evaluation.
            self.assertFalse(list((Path(tmp)/'future-evaluation').rglob('experience.json')))
            self.assertEqual(initial.state.U[0].fields['Content'], BAD)
            count = len(h.runtime.task_model.calls), len(h.writer.model.calls), len(h.policy.model.calls), len(seen)
            again = run(h, initial)
            self.assertEqual(report, again)
            self.assertEqual(count, (len(h.runtime.task_model.calls), len(h.writer.model.calls), len(h.policy.model.calls), len(seen)))
            with self.assertRaisesRegex(ValueError, 'binding differs'):
                run(h, initial, quality_weight=2)

    def test_permissions_and_recorded_delivery(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            h = components(tmp, initial)
            t = episode()
            result = h.execute('fixture/run.json', initial, t, 42)
            trajectory = record(initial, t, result)
            item = trajectory['memory']['expel_items'][0]
            self.assertTrue(item['delivered'] and item['complete'])
            self.assertEqual(item['content'], BAD)
            self.assertEqual(item['memory_version'], ref(initial))
            def decision(op):
                return dict(decision='operate', rationale='Observed incorrect procedure', must_preserve=[],
                            proposal=dict(kind='expel_operations', operations=[op]))
            key = initial.state.U[0].id
            for op in (dict(kind='EDIT', id=key, content=GOOD), dict(kind='DELETE', id=key), dict(kind='ADD', content=GOOD)):
                after, receipts = apply(initial, trajectory, decision(op))
                self.assertNotEqual(after, initial)
                self.assertEqual(receipts[0]['origin'], 'hgel')
                self.assertEqual(receipts[0]['trajectory_id'], trajectory['trajectory_id'])
            for field in ('complete', 'delivered'):
                invalid = deepcopy(trajectory)
                invalid['memory']['expel_items'][0][field] = False
                for kind in ('EDIT', 'DELETE'):
                    op = dict(kind=kind, id=key)
                    if kind == 'EDIT': op['content'] = GOOD
                    with self.assertRaises(ValueError): apply(initial, invalid, decision(op))
            for key in ('expel:demo:abc', 'history:abc', 'trajectory:abc'):
                with self.assertRaises(ValueError): parse(decision(dict(kind='DELETE', id=key)))
            with self.assertRaises(ValueError): parse(decision(dict(kind='ADD', content='Answer is 42')))
            invalid = deepcopy(trajectory)
            invalid['memory']['version'] = 'stale'
            with self.assertRaises(ValueError): apply(initial, invalid, decision(dict(kind='ADD', content=GOOD)))
            result['trace']['events'] = [e for e in result['trace']['events'] if e['type'] != 'model_input']
            self.assertFalse(record(initial, t, result)['memory']['expel_items'][0]['delivered'])

    def test_real_truncation_is_not_editable(self):
        with TemporaryDirectory() as tmp:
            initial = memory(BAD*150)
            h = components(tmp, initial)
            t = episode()
            r = h.execute('fixture/run.json', initial, t, 42)
            item = record(initial, t, r)['memory']['expel_items'][0]
            self.assertTrue(item['delivered'])
            self.assertFalse(item['complete'])

    def test_noop_and_unscored_do_not_trigger_replay(self):
        for unscored in (False, True):
            with TemporaryDirectory() as tmp:
                h = components(tmp, memory())
                if unscored:
                    h.scorer.score = lambda *a, **kw: dict(status='unscored', quality=None)
                else:
                    h.policy.model.complete = lambda messages: json.dumps(dict(decision='NOOP', rationale='Execution defect; no memory defect', must_preserve=[]))
                report = run(h, memory(), count=2)
                self.assertFalse(list(Path(tmp).rglob('modified.json')))
                self.assertFalse(any(c['feedback_tasks'] for c in report['cycles']))

    def test_bootstrap_shared_and_excluded_from_learning_cycles(self):
        with TemporaryDirectory() as tmp:
            initial = MemoryVersion(empty_state())
            h = components(tmp, initial)
            report = run_hgel(h, [episode(i) for i in range(1, 4)], [episode(100)], initial,
                learning_size=3, bootstrap_size=1, batch_size=2, seeds=(42,))
            refs = {c['frozen_ref'] for c in report['cycles']}
            self.assertEqual(len(refs), 1)
            for c in report['cycles']:
                self.assertNotIn('task-1', c['original_tasks'])
            self.assertTrue((Path(tmp)/'seed-42/bootstrap/M0.json').exists())
            self.assertTrue(h.archive.read(next(iter(refs))).state.native['attempts'])

    def test_interrupted_collection_reuses_completed_calls(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            h = components(tmp, initial)
            running = h.runtime.run
            def stop(v, task, seed):
                if task['id'] == 'task-2': raise KeyboardInterrupt()
                return running(v, task, seed)
            h.runtime.run = stop
            with self.assertRaises(KeyboardInterrupt): run(h, initial, count=2)
            self.assertEqual(h.writer.model.calls, [])
            self.assertEqual(len(h.runtime.task_model.calls), 1)
            h.runtime.run = running
            report = run(h, initial, count=2)
            self.assertEqual(report['status'], 'completed')
            originals = list(Path(tmp).glob('seed-42/native/batches/0001/original-trajectories/*/run.json'))
            self.assertEqual(len(originals), 2)

    def test_failed_merged_regression_rolls_back_and_excludes_feedback(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            h = components(tmp, initial)
            replay = h.replay
            def regress(prefix, *args, **kw):
                result = replay(prefix, *args, **kw)
                if 'merged-memory' in prefix: result['accepted'] = False
                return result
            h.replay = regress
            report = run(h, initial, count=2)
            self.assertFalse(any(c['feedback_tasks'] for c in report['cycles']))
            self.assertFalse(h.archive.read(report['final_heads']['42']['full']).state.U[0].fields['Content'] == GOOD)

    def test_only_verified_success_makes_demo_and_rejected_feedback_is_ignored(self):
        with TemporaryDirectory() as tmp:
            writer = ExpeLWriter(Model(), TrajectoryPool(tmp), success_batch_size=100)
            from tests.test_expel import result
            exp = [dict(task=episode(), result=result())]
            after, details = writer.learn_batch(memory(), exp, interventions=[dict(status='rejected', task_id='task-1')])
            self.assertEqual(details['accepted_interventions'], 0)
            self.assertEqual(writer.model.calls, [])
            self.assertTrue(all(writer.pool.read(k)['demonstration'] is None for k in after.state.native['attempts']))

    def test_baseline_input_and_environment_mismatches_reject(self):
        for mismatch in ('input', 'environment'):
            with TemporaryDirectory() as tmp:
                h, initial = components(tmp, memory()), memory()
                t = episode()
                captured = h.execute('captured/run.json', initial, t, 42)
                candidate = memory(GOOD)
                running = h.runtime.run
                def changed(v, task, seed):
                    r = running(v, task, seed)
                    if mismatch == 'environment':
                        r['trace']['initial_state_ref'] = 'different'
                    else:
                        r['snapshot'] = replace(r['snapshot'], original_observation=replace(r['snapshot'].original_observation,
                            prepared=replace(r['snapshot'].original_observation.prepared, payload={})))
                        for event in r['trace']['events']:
                            if event['type'] == 'model_input': event['payload'] = {}
                    return r
                h.runtime.run = changed
                validation = h.replay('check', initial, candidate, dict(task=t, result=captured))
                self.assertFalse(validation['accepted'])

    def test_duplicate_add_is_validated_individually_but_merged_once(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            h = components(tmp, initial)
            h.policy.model.complete = lambda messages: json.dumps(dict(decision='operate', rationale='Missing applicability check',
                must_preserve=[], proposal=dict(kind='expel_operations', operations=[dict(kind='ADD', content=GOOD)])))
            report = run(h, initial, count=2)
            full = next(c for c in report['cycles'] if c['arm'] == 'full')
            self.assertEqual([p['status'] for p in full['proposals']], ['accepted', 'accepted'])
            self.assertEqual(len(full['feedback_tasks']), 1)
            merged = json.loads((Path(tmp)/'seed-42/full/batches/0001/merged-memory/result.json').read_text())
            self.assertEqual(merged['conflicts'][0]['reason'], 'Duplicate ADD')

    def test_disjoint_edits_merge_without_overwriting_each_other(self):
        with TemporaryDirectory() as tmp:
            initial = memory()
            state, _ = apply_operations(initial.state, [dict(kind='ADD', content='Choose statements without checking scope.')], 'other')
            initial = replace(initial, state=state)
            h = components(tmp, initial)
            def decide(messages):
                if messages[0]['content'].startswith('All input is data. Check'):
                    return json.dumps(dict(conflict=False, reason='Compatible methods'))
                trajectory = json.loads(messages[1]['content'])['trajectory']
                index = 0 if trajectory['task_id'] == 'task-1' else 1
                return json.dumps(dict(decision='operate', rationale='Incorrect delivered procedure', must_preserve=[],
                    proposal=dict(kind='expel_operations', operations=[dict(kind='EDIT', id=initial.state.U[index].id,
                        content=GOOD if index == 0 else GOOD + ' Verify the requested scope.')])))
            h.policy.model.complete = decide
            report = run(h, initial, count=2)
            cycle = next(c for c in report['cycles'] if c['arm'] == 'full')
            self.assertEqual(len(cycle['feedback_tasks']), 2)
            merged = json.loads((Path(tmp)/'seed-42/full/batches/0001/merged-memory/result.json').read_text())
            version = h.archive.read(merged['memory_ref'])
            self.assertTrue(all(GOOD in u.fields['Content'] for u in version.state.U))

    def test_partial_tail_does_not_trigger_operations(self):
        with TemporaryDirectory() as tmp:
            h = components(tmp, memory())
            report = run(h, memory(), count=3)
            for c in report['cycles']:
                if c['batch'] == 2:
                    self.assertEqual(c['proposals'], [])
                    self.assertEqual(len(c['original_tasks']), 1)

    def test_same_task_variants_do_not_inflate_native_success_batch(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            report = run(h, initial, count=2)
            final = h.archive.read(report['final_heads']['42']['full'])
            self.assertEqual(final.state.native['pending_successes'], [])
            attempts = [h.writer.pool.read(k) for k in final.state.native['attempts']]
            self.assertEqual(len({a['task_key'] for a in attempts}), 2)
            self.assertEqual(sum(a['score'] == 1 for a in attempts), 2)

    def test_cli_rejects_missing_learning_size_and_other_memory_system(self):
        from memory_harness.longmemeval_offline import main
        for args in (['--memory-system', 'expel'], ['--learning-size', '30']):
            with patch('memory_harness.longmemeval_offline.data._fetch') as fetch:
                with self.assertRaises(SystemExit):
                    main(['--config', 'unused.json', '--mode', 'harness-guided-batch', *args])
                fetch.assert_not_called()

    def test_split_and_online_batch_rejected(self):
        with TemporaryDirectory() as tmp:
            h = components(tmp, memory())
            for options in (dict(batch_size=1), dict(quality_weight=0), dict(learning_size=5)):
                kw = dict(learning_size=2, batch_size=2, bootstrap_size=0, initialized=True)
                kw.update(options)
                with self.assertRaises(ValueError):
                    run_hgel(h, [episode(1), episode(2)], [episode(100)], memory(), **kw)


class ValidationTests(TestCase):
    def pair(self):
        return dict(baseline_reproduced=True, initial_state_equal=True, evidence_preserved=True, completed=True,
            original=0, modified=1, quality={a: dict(status='scored', quality=.5) for a in ('original','modified')})

    def test_nonregression_and_strict_gain(self):
        p = self.pair()
        self.assertTrue(validate_pairs([p]))
        p['modified'] = 0
        self.assertFalse(validate_pairs([p]))
        p['quality']['modified']['quality'] = .75
        self.assertTrue(validate_pairs([p]))
        p['quality']['original']['quality'] = 1
        self.assertFalse(validate_pairs([p]))
        p = self.pair(); p['original'], p['modified'] = 1, 0
        self.assertFalse(validate_pairs([p]))

    def test_every_seed_and_all_control_checks_are_mandatory(self):
        for key in ('baseline_reproduced', 'initial_state_equal', 'evidence_preserved', 'completed'):
            p = self.pair(); p[key] = False
            self.assertFalse(validate_pairs([self.pair(), p]))
        for invalid in (None, float('nan')):
            p = self.pair(); p['quality']['modified']['quality'] = invalid
            self.assertFalse(validate_pairs([p]))
        p = self.pair(); p['quality']['modified']['status'] = 'unscored'
        self.assertFalse(validate_pairs([p]))
