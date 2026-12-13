"""Read-only source capture and real, tiny CPU child-process regression tests."""
import contextlib
import hashlib
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import frozen_worker
import shutdown_diagnostics as sd
from cpu_shutdown_fixture import FakeApp
from worker_runtime import run_worker, validate_completion

ROOT = Path(__file__).resolve().parent
SCRATCH = Path('/workspace/flux-review/native-smoke-v9-20261213/cpu-test-scratch')
SCRATCH.mkdir(parents=True, exist_ok=True)


class CaptureTests(unittest.TestCase):
    def test_actual_close_source_hash(self):
        app = FakeApp('normal_return')
        result = sd.capture_shutdown(app)
        source = inspect.getsource(app.close)
        self.assertTrue(result['source_available'])
        self.assertEqual(result['close_source'], source)
        self.assertEqual(result['close_source_sha256'], hashlib.sha256(source.encode()).hexdigest())

    def test_no_close_or_configuration_mutation(self):
        app = FakeApp('normal_return')
        with patch.object(app, 'close', wraps=app.close) as close:
            sd.capture_shutdown(app)
            close.assert_not_called()
        self.assertEqual(app.config, {'fast_shutdown': True})

    def test_unrelated_config_not_copied(self):
        app = FakeApp('normal_return')
        app.config['private_field'] = 'SYNTHETIC_UNRELATED_VALUE'
        self.assertNotIn('SYNTHETIC_UNRELATED_VALUE', json.dumps(sd.capture_shutdown(app)))

    def test_defaults_are_not_effective_configuration(self):
        class App:
            DEFAULT_LAUNCHER_CONFIG = {'fast_shutdown': True}
            def close(self):
                pass
        record = sd.capture_shutdown(App())
        self.assertEqual(record['instance_flags'], [])
        self.assertEqual(len(record['default_flags']), 1)
        self.assertFalse(record['effective_fast_shutdown_known'])

    def test_unknown_flags_not_assumed_true(self):
        class App:
            def close(self):
                pass
        record = sd.capture_shutdown(App())
        self.assertEqual(record['instance_flags'], [])
        self.assertFalse(record['effective_fast_shutdown_known'])

    def test_observed_false_is_preserved_not_interpreted_as_missing(self):
        app = FakeApp('normal_return')
        app.config['fast_shutdown'] = False
        record = sd.capture_shutdown(app)
        self.assertEqual(record['instance_flags'], [
            {'origin': 'instance.config.fast_shutdown', 'value': False}])
        self.assertFalse(record['effective_fast_shutdown_known'])

    def test_non_boolean_flag_is_not_coerced(self):
        app = FakeApp('normal_return')
        app.config['fast_shutdown'] = 1
        self.assertEqual(sd.capture_shutdown(app)['instance_flags'], [])

    def test_conflicting_instance_flags_visible(self):
        app = FakeApp('normal_return')
        app._config = {'fast_shutdown': False}
        record = sd.capture_shutdown(app)
        self.assertFalse(record['instance_flags_consistent'])
        self.assertFalse(record['effective_fast_shutdown_known'])

    def test_source_unavailable_explicit(self):
        with patch.object(sd.inspect, 'getsource', side_effect=OSError('CPU fake unavailable')):
            record = sd.capture_shutdown(FakeApp('normal_return'))
        self.assertFalse(record['source_available'])
        self.assertEqual(record['source_error'], 'OSError')

    def test_oversized_source_not_printed(self):
        with patch.object(sd.inspect, 'getsource', return_value='x' * (sd.MAX_SOURCE_BYTES + 1)):
            record = sd.capture_shutdown(FakeApp('normal_return'))
        self.assertFalse(record['source_available'])
        self.assertNotIn('close_source', record)
        self.assertEqual(record['source_error'], 'source_exceeds_capture_limit')

    def test_worker_has_startup_and_environment_close_boundaries(self):
        source = inspect.getsource(frozen_worker)
        self.assertIn("'startup-shutdown-context.json'", source)
        self.assertIn("session.set_phase('environment_close_enter')", source)
        self.assertIn("session.set_phase('environment_close_returned')", source)


class SubprocessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.out = Path(self.temp.name)
        self.console = io.StringIO()

    def tearDown(self):
        self.temp.cleanup()

    def child(self, mode):
        with contextlib.redirect_stdout(self.console):
            return run_worker([
                sys.executable, '-u', str(ROOT / 'cpu_shutdown_fixture.py'),
                '--output-dir', str(self.out), '--mode', mode],
                ROOT, self.out, time.time() + 5, ['fixture'], console=self.console)

    def read(self, name):
        return json.loads((self.out / name).read_text())

    def test_normal_return_all_boundaries_and_receipts(self):
        self.assertTrue(self.child('normal_return')['complete'])
        self.assertTrue(self.read('shutdown-context.json')['source_available'])
        self.assertEqual(self.read('shutdown-entered.json')['where'], 'normal_shutdown')
        self.assertEqual(self.read('shutdown-returned.json')['where'], 'normal_shutdown')
        self.assertTrue(validate_completion(self.out, ['fixture'])['complete'])
        exit_record = self.read('process-exit.json')
        self.assertEqual(exit_record['returncode'], 0)
        self.assertTrue(exit_record['exit_ready_present'])

    def test_native_like_hard_zero_exit_remains_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'normal shutdown was not confirmed'):
            self.child('hard_exit_zero')
        exit_record = self.read('process-exit.json')
        self.assertEqual(exit_record['returncode'], 0)
        self.assertTrue(exit_record['completion_present'])
        self.assertTrue(exit_record['shutdown_entered_present'])
        self.assertFalse(exit_record['shutdown_returned_present'])
        self.assertFalse(exit_record['exit_ready_present'])
        self.assertIn('app_close_enter', self.console.getvalue())
        self.assertNotIn('worker_normal_exit', self.console.getvalue())

    def test_systemexit_zero_not_normalized_to_success(self):
        with self.assertRaisesRegex(RuntimeError, 'nonzero exit: 1'):
            self.child('systemexit_zero')
        self.assertEqual(self.read('failure.json')['exception_type'], 'SystemExit')
        self.assertFalse((self.out / 'exit-ready.json').exists())

    def test_close_exception_persisted_at_enter_boundary(self):
        with self.assertRaisesRegex(RuntimeError, 'nonzero exit: 1'):
            self.child('raise_close')
        failure = self.read('failure.json')
        self.assertEqual(failure['phase'], 'app_close_enter')
        self.assertEqual(failure['where'], 'normal_shutdown')
        self.assertFalse((self.out / 'shutdown-returned.json').exists())

    def test_primary_body_failure_survives_hard_native_exit(self):
        with self.assertRaisesRegex(RuntimeError, 'failure receipt present'):
            self.child('body_error_hard_exit')
        self.assertEqual(self.read('failure.json')['exception_type'], 'ValueError')
        self.assertEqual(self.read('shutdown-entered.json')['where'], 'close_after_failure')
        self.assertEqual(self.read('process-exit.json')['returncode'], 0)

    def test_missing_completion_still_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'nonzero exit: 1'):
            self.child('missing_completion')
        self.assertFalse((self.out / 'exit-ready.json').exists())

    def test_receipt_write_failure_not_mistaken_for_close_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'nonzero exit: 1'):
            self.child('marker_write_error')
        exit_record = self.read('process-exit.json')
        self.assertTrue(exit_record['shutdown_returned_present'])
        self.assertFalse(exit_record['exit_ready_present'])
        self.assertIn('exit_receipt_write', self.console.getvalue())
        self.assertIn('CPU fake receipt write failure', self.console.getvalue())


if __name__ == '__main__':
    unittest.main(verbosity=2)