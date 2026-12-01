import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from memory_harness.expel_stream import ARMS, run_hgel_stream
from memory_harness.longmemeval_offline import main
from memory_harness.maintenance_memory import MemoryVersion
from memory_system.expel import empty_state
from tests.test_expel import memory, episode, GOOD, BAD
from tests.test_expel_batch import components


def run(h, initial, count=4, **kwargs):
    return run_hgel_stream(h, [episode(i) for i in range(1, count+1)], initial,
        bootstrap_size=0, batch_size=2, seeds=(42,), initialized=True, **kwargs)


class StreamTests(TestCase):
    def test_four_controls_continual_learning_and_original_scores(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            report = run(h, initial)
            self.assertEqual(report['status'], 'completed')
            self.assertEqual(report['arms'], list(ARMS))
            self.assertEqual(len(report['rows']), 16)
            self.assertEqual(len(report['cycles']), 2)
            self.assertNotIn('future', report)
            rows = {(r['ordinal'], r['arm']): r for r in report['rows']}
            # Retrospective repair must never rewrite either original failure.
            self.assertEqual([rows[i, 'harness']['score'] for i in (1, 2)], [0, 0])
            self.assertEqual([rows[i, 'harness']['score'] for i in (3, 4)], [1, 1])
            self.assertEqual(report['cycles'][0]['feedback_tasks'], ['task-1'])
            self.assertEqual(report['cycles'][1]['feedback_tasks'], [])
            self.assertTrue(report['cycles'][1]['maintenance'])
            self.assertFalse(report['cycles'][1]['affects_later_scored_tasks'])
            self.assertEqual(report['summary']['arms']['harness']['accuracy'], .5)
            self.assertEqual(report['after_first_maintenance']['arms']['harness']['accuracy'], 1)
            for arm in ARMS:
                for ordinal in (1, 2):
                    self.assertEqual(rows[ordinal, arm]['memory_before_ref'], report['cycles'][0]['before'][arm])
                self.assertEqual(rows[3, arm]['memory_before_ref'], report['cycles'][0]['after'][arm])
            # Match candidate AND final-merge pairs, never the other ablation's pairs.
            pairs = list((Path(tmp)/'seed-42/batches/0001/harness').rglob('pair.json'))
            controls = list((Path(tmp)/'seed-42/batches/0001/replay-control').glob('*/run.json'))
            self.assertEqual(len(controls), 2*len(pairs))
            self.assertGreater(len(controls), 0)
            control_feedback = json.loads((Path(tmp)/'seed-42/batches/0001/replay/experience-feedback/experience.json').read_text())
            self.assertEqual(control_feedback['interventions'], [])
            self.assertEqual(control_feedback['details']['control_attempts'], len(controls))
            self.assertTrue(all(e['task']['id'] in ('task-1', 'task-2') for e in control_feedback['control_experiences']))
            self.assertTrue(all(json.loads(p.read_text())['binding']['memory_ref'] == report['cycles'][0]['before']['replay'] for p in controls))
            for arm in ('native', 'replay'):
                final = h.archive.read(report['final_heads']['42'][arm])
                self.assertEqual(final.state.U[0].fields['Content'], BAD)
            self.assertEqual(initial.state.U[0].fields['Content'], BAD)
            self.assertFalse(list(Path(tmp).rglob('future-evaluation')))

    def test_all_original_collection_precedes_writer_and_operation(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            learn, intervene = h.batch_learn, h.intervene
            def assert_collected():
                for i in (1, 2):
                    self.assertEqual(len(list((Path(tmp)/f'seed-42/stream/{i:04d}').glob('*/run.json'))), 4)
                self.assertEqual(h.archive.save(initial), initial_ref)
            initial_ref = h.archive.save(initial)
            def learning(*args, **kw):
                assert_collected()
                return learn(*args, **kw)
            def operation(*args, **kw):
                assert_collected()
                return intervene(*args, **kw)
            h.batch_learn, h.intervene = learning, operation
            run(h, initial, count=2)

    def test_bootstrap_shared_scores_excluded_from_primary(self):
        with TemporaryDirectory() as tmp:
            h = components(tmp, memory())
            report = run_hgel_stream(h, [episode(i) for i in range(1, 6)], MemoryVersion(empty_state()),
                bootstrap_size=1, batch_size=2, seeds=(42,))
            self.assertEqual(len(report['rows']), 20)
            self.assertEqual(report['learning_task_count'], 4)
            for arm in ARMS:
                self.assertEqual(report['summary']['arms'][arm]['planned'], 4)
                self.assertEqual(report['all_tasks']['arms'][arm]['planned'], 5)
            bootstrap = [r for r in report['rows'] if r['phase'] == 'bootstrap']
            self.assertEqual(len({r['artifact'] for r in bootstrap}), 1)
            self.assertEqual(len(set(report['cycles'][0]['before'].values())), 1)
            self.assertEqual(report['cycles'][-1]['end'], 5)

    def test_resume_reuses_results_and_refuses_changed_protocol(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            original = run(h, initial)
            counts = [len(m.calls) for m in (h.runtime.task_model, h.writer.model, h.policy.model)]
            again = run(h, initial)
            self.assertEqual(original, again)
            self.assertEqual(counts, [len(m.calls) for m in (h.runtime.task_model, h.writer.model, h.policy.model)])
            with self.assertRaisesRegex(ValueError, 'binding differs'):
                run(h, initial, quality_weight=2)

    def test_interrupted_collection_resumes_without_repeating_success(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            original = h.runtime.run
            seen, interrupted = [], []
            def running(v, t, seed):
                if t['id'] == 'task-2' and not interrupted:
                    interrupted.append(True)
                    raise KeyboardInterrupt()
                seen.append(t['id'])
                return original(v, t, seed)
            h.runtime.run = running
            with self.assertRaises(KeyboardInterrupt):
                run(h, initial, count=2)
            self.assertEqual(h.writer.model.calls, [])
            report = run(h, initial, count=2)
            self.assertEqual(report['status'], 'completed')
            self.assertEqual(len(list((Path(tmp)/'seed-42/stream/0001').glob('*/run.json'))), 4)

    def test_partial_tail_keeps_learning_without_early_maintenance(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            report = run(h, initial, count=3)
            last = report['cycles'][-1]
            self.assertFalse(last['maintenance'])
            self.assertEqual(last['repairs'], dict(without_feedback=[], harness=[]))
            self.assertEqual(last['replay_control_attempts'], 0)
            for arm in ARMS:
                self.assertTrue((Path(tmp)/f'seed-42/batches/0002/{arm}/experience-feedback/experience.json').exists())

    def test_control_matches_rejected_pairs_and_never_imports_patch(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            replay = h.replay
            def reject(*args, **kw):
                result = replay(*args, **kw)
                result['accepted'] = False
                return result
            h.replay = reject
            report = run(h, initial, count=2)
            self.assertFalse(report['cycles'][0]['feedback_tasks'])
            self.assertGreater(report['cycles'][0]['replay_control_attempts'], 0)
            final = h.archive.read(report['final_heads']['42']['replay'])
            self.assertEqual(final.state.U[0].fields['Content'], BAD)

    def test_unscored_does_not_abort_or_trigger_operations(self):
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            h.scorer.score = lambda *a, **kw: dict(status='unscored', quality=None)
            report = run(h, initial)
            self.assertEqual(report['status'], 'completed_with_errors')
            self.assertEqual(len(report['rows']), 16)
            self.assertFalse(any(c['feedback_tasks'] for c in report['cycles']))
            self.assertFalse(any(c['replay_control_attempts'] for c in report['cycles']))

    def test_stream_can_keep_learning_after_previous_learning_cutoff(self):
        # More tasks than the old learning split; no disjoint-Future requirement.
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            tasks = [dict(episode(i), history=['Shared source conversation']) for i in range(1, 7)]
            report = run_hgel_stream(h, tasks, initial, bootstrap_size=0, batch_size=2, initialized=True, seeds=(42,))
            self.assertEqual(len(report['cycles']), 3)
            self.assertTrue(all(c['maintenance'] for c in report['cycles']))
            self.assertEqual(report['cycles'][-1]['information_cutoff'], 6)
            self.assertEqual(report['task_count'], 6)

    def test_prediction_export_uses_original_answers_only(self):
        from memory_harness.longmemeval_offline import export_hgel_stream_results
        with TemporaryDirectory() as tmp:
            h, initial = components(tmp, memory()), memory()
            report = run(h, initial)
            summary = export_hgel_stream_results(tmp, report)
            self.assertEqual(len(summary['prediction_files']), 4)
            rows = [json.loads(line) for line in (Path(tmp)/'predictions/harness-42.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual([r['hypothesis'] for r in rows], ['wrong', 'wrong', 'correct', 'correct'])
            self.assertEqual(export_hgel_stream_results(tmp, report), summary)
            self.assertNotIn('PRIVATE GOLD', json.dumps(h.writer.model.calls))

    def test_cli_rejects_invalid_stream_combinations_before_download(self):
        for args in (['--memory-system', 'reasoningbank'],
                     ['--memory-system', 'expel', '--learning-size', '100'],
                     ['--memory-system', 'expel', '--batch-size', '1']):
            with patch('memory_harness.longmemeval_offline.data._fetch') as fetch:
                with self.assertRaises(SystemExit):
                    main(['--config', 'unused.json', '--mode', 'harness-guided-stream', *args])
                fetch.assert_not_called()
