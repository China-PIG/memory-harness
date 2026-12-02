import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from memory_harness.expel import ExpeLWriter
from memory_harness.expel_stream import run_hgel_stream
from memory_harness.model_output import OutputValidationError
from memory_system.expel import TrajectoryPool
from tests.test_expel import GOOD, memory, episode, result
from tests.test_expel_batch import components
from tests.test_model_output import Model


class ExpeLOutputTests(TestCase):
    def test_stream_bootstrap_accepts_unescaped_control_characters(self):
        with TemporaryDirectory() as tmp:
            initial = memory(GOOD)
            h = components(tmp, initial)
            demonstration = 'Read the evidence.\n\tCheck applicability before answering.'
            raw = '{"demonstration":"' + demonstration + '"}'
            valid = json.dumps(dict(demonstration=demonstration))
            model = Model([(raw, 'stop'), *[(valid, 'stop')] * 4])
            model.output_retry = None
            h.writer.model = model

            report = run_hgel_stream(h, [episode(1), episode(2)], initial,
                                     bootstrap_size=1, batch_size=2, seeds=(42,))

            self.assertEqual(report['status'], 'completed')
            self.assertEqual(len(model.calls), 5)
            bootstrap = Path(tmp) / 'seed-42/bootstrap/0000'
            learned = json.loads((bootstrap / 'experience.json').read_text(encoding='utf-8'))
            saved = h.archive.read(learned['memory_ref'])
            item = h.writer.pool.read(saved.state.native['attempts'][0])
            self.assertEqual(item['demonstration'], demonstration)
            writer_receipt = bootstrap / 'experience.json.expel/demonstration-0.json'
            receipt = json.loads(writer_receipt.read_text(encoding='utf-8'))
            self.assertEqual(receipt['raw'], raw)

    def test_demonstration_empty_truncation_retries_and_never_invents_success(self):
        with TemporaryDirectory() as tmp:
            model = Model([(None, 'length'), ('{"demonstration":"Check applicability before answering."}', 'stop')])
            writer = ExpeLWriter(model, TrajectoryPool(tmp), success_batch_size=100)
            after, details = writer.update(memory(), episode(), [result('correct', 1)])
            self.assertEqual(len(model.calls), 2)
            self.assertEqual(model.calls[1]['request']['max_tokens'], 16384)
            self.assertEqual(details['output_validation'][0]['attempts'][0]['failure_type'], 'output_truncated')
            item = writer.pool.read(after.state.native['attempts'][0])
            self.assertEqual(item['score'], 1)
            self.assertEqual(item['demonstration'], 'Check applicability before answering.')
            self.assertEqual(model.calls[0]['request']['messages'], model.calls[1]['request']['messages'])

    def test_exhaustion_never_adds_a_demonstration_or_mutates_memory(self):
        with TemporaryDirectory() as tmp:
            model = Model([(None, 'length'), (None, 'length')])
            writer = ExpeLWriter(model, TrajectoryPool(tmp), success_batch_size=100)
            original = memory()
            with self.assertRaises(OutputValidationError):
                writer.update(original, episode(), [result('correct', 1)])
            self.assertEqual(original.state.native['attempts'], [])
            self.assertEqual(list(Path(tmp).glob('*.json')), [])
            self.assertEqual(len(model.calls), 2)

    def test_schema_invalid_output_retries_and_network_error_does_not(self):
        with TemporaryDirectory() as tmp:
            model = Model([('{"wrong":"field"}', 'stop'), ('{"reflection":"Check the scope."}', 'stop')])
            writer = ExpeLWriter(model, TrajectoryPool(tmp))
            record = writer.reflection(episode(), result(), [])
            self.assertEqual(len(record['output_attempts']), 2)
            self.assertIn('Check the scope', record['raw'])
            model = Model([(RuntimeError('HTTP 403'), None)])
            writer = ExpeLWriter(model, TrajectoryPool(tmp))
            with self.assertRaises(OutputValidationError) as error:
                writer.reflection(episode(), result(), [])
            self.assertEqual(error.exception.failure_type, 'request_error')
            self.assertEqual(len(model.calls), 1)

    def test_control_characters_do_not_make_incomplete_json_valid(self):
        with TemporaryDirectory() as tmp:
            model = Model([('{"reflection":"Read the evidence.\nCheck the scope."', 'stop')] * 2)
            writer = ExpeLWriter(model, TrajectoryPool(tmp))
            with self.assertRaises(OutputValidationError) as error:
                writer.reflection(episode(), result(), [])
            self.assertEqual(error.exception.failure_type, 'invalid_output')
            self.assertEqual(len(model.calls), 2)

    def test_native_rule_generation_is_validated_before_applying_operations(self):
        with TemporaryDirectory() as tmp:
            model = Model([('{"demonstration":"Check applicability."}', 'stop'),
                ('{"operations":[{"kind":"DELETE","id":"expel:rule:x"}]}', 'stop'),
                ('{"operations":[]}', 'stop')])
            writer = ExpeLWriter(model, TrajectoryPool(tmp), success_batch_size=1)
            after, details = writer.update(memory(), episode(), [result('correct', 1)])
            self.assertEqual(after.state.U, memory().state.U)
            self.assertEqual(len(details['output_validation'][-1]['attempts']), 2)

    def test_cached_failed_and_successful_attempts_do_not_repeat_on_resume(self):
        with TemporaryDirectory() as tmp:
            h, original = components(tmp, memory()), memory()
            model = Model([(None, 'length'), ('{"demonstration":"Check applicability."}', 'stop')])
            h.writer.model = model
            task = episode()
            # Use an independently verified successful fixture result, preserving binding.
            captured = h.execute('original/run.json', original, task, 42)
            captured['score'] = 1
            captured['trace']['answer'] = 'correct'
            exp = [dict(task=task, result=captured)]
            after = h.batch_learn('batch', original, exp, [])
            self.assertEqual(len(model.calls), 2)
            self.assertTrue(list(Path(tmp).rglob('*output-retry-1.json')))
            before = len(model.calls)
            self.assertEqual(h.batch_learn('batch', original, exp, []), after)
            self.assertEqual(len(model.calls), before)

    def test_bootstrap_reflection_and_writer_use_the_same_retry_cache(self):
        with TemporaryDirectory() as tmp:
            h, original = components(tmp, memory()), memory()
            h.writer.model = Model([(None, 'length'), ('{"reflection":"Read the evidence.\nCheck the scope."}', 'stop')])
            # Runtime fixture still fails; valid reflection becomes no persistent rule.
            task = episode()
            captured = h.execute('original/run.json', original, task, 42)
            after = h.learn('bootstrap/experience.json', original, task, captured)
            self.assertEqual(after.state.U, original.state.U)
            self.assertEqual(len(h.writer.model.calls), 2)
            self.assertEqual(h.learn('bootstrap/experience.json', original, task, captured), after)
            self.assertEqual(len(h.writer.model.calls), 2)
