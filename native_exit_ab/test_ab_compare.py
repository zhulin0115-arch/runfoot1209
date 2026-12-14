"""CPU fixtures only; no IsaacLab, GPU, network, signals causing a native crash."""
import ast
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import ab_compare as m
import control_worker
from exit_probe import instrumented_session

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'native-smoke11432-v11'
SCRATCH = HERE / 'cpu-scratch'
SCRATCH.mkdir(exist_ok=True)


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.out = Path(self.temp.name)
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.calls = []

    def tearDown(self):
        self.stack.close()
        self.temp.cleanup()

    def put(self, name, value):
        (self.out / name).write_text(json.dumps(value))

    def receipts(self, case='A_minimal_app'):
        marks = [{'phase': phase, 'case': case, 'returncode': 0}
                 for phase in ('session_close_enter', 'session_close_returned',
                               'session_run_returned', 'worker_main_returned', 'python_atexit_reached')]
        (self.out / 'exit-probe.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in marks))
        self.put('shutdown-returned.json', {'where': 'normal_shutdown'})
        self.put('exit-ready.json', {'normal_exit': True, 'ppo_updates': 0})
        self.put('shutdown-request-readback.json', {
            'requested_fast_shutdown': False, 'observed_python_fast_shutdown': False,
            'observed_native_fast_shutdown': False, 'configuration_readback_verified': True})
        if case == 'A_minimal_app':
            self.put('completion.json', {'schema': 'minimal_app_control_v1', 'complete': True,
                'robot_loaded': False, 'policy_loaded': False, 'training_updates': 0,
                'quality_evaluation': False})
        else:
            data = b'CPU-only result fixture'; name = 'smoke_P.pt'
            (self.out / name).write_bytes(data)
            self.put('case-summaries.json', [{'id': 'smoke_P', 'valid': True}])
            self.put('completion.json', {'complete': True, 'cases': 1, 'ppo_updates': 0,
                'checkpoint_unchanged': True, 'retained_iteration': 11432,
                'candidate_promoted': False, 'smoke_only': True,
                'case_files': [{'id': 'smoke_P', 'name': name, 'bytes': len(data),
                                'sha256': hashlib.sha256(data).hexdigest()}]})

    def fake(self, command, cwd, out, deadline, case, baseline):
        self.calls.append((case, command, deadline))
        return {'case': case, 'returncode': 0, 'clean_exit_verified': True}

    def compare(self, **overrides):
        args = dict(commands={c: ['cpu-fixture', '--case', c] for c in m.CASES},
                    baseline_root=BASE, out=self.out, deadline=250,
                    run_one=self.fake, clock=lambda: 0)
        args.update(overrides)
        return m.run_comparison(**args)

    def child(self, program, timeout=2):
        return m.run_child([sys.executable, '-c', program], HERE, self.out,
                           time.time() + timeout, 'A_minimal_app', BASE)

    def test_both_fixture_successes_collected(self):
        result = self.compare()
        self.assertTrue(result['all_native_exits_verified'])
        self.assertTrue(result['diagnostic_observations_collected'])
        self.assertEqual([x[0] for x in self.calls], list(m.CASES))

    def test_first_failure_still_collects_distinct_second_not_retry(self):
        def fail_a(*args):
            row = self.fake(*args)
            if row['case'] == m.CASES[0]:
                row.update(returncode=-11, clean_exit_verified=False)
            return row
        result = self.compare(run_one=fail_a)
        self.assertFalse(result['all_native_exits_verified'])
        self.assertTrue(result['diagnostic_observations_collected'])
        self.assertEqual([x[0] for x in self.calls], list(m.CASES))
        self.assertEqual(result['cases'][0]['returncode'], -11)

    def test_second_failure_cannot_pass(self):
        def fail_b(*args):
            row = self.fake(*args)
            if row['case'] == m.CASES[1]:
                row['clean_exit_verified'] = False
            return row
        self.assertFalse(self.compare(run_one=fail_b)['all_native_exits_verified'])

    def test_child_setup_error_preserved_without_retry(self):
        def broken(*args):
            self.calls.append(args[4])
            raise OSError('CPU fake spawn error')
        result = self.compare(run_one=broken)
        self.assertEqual(self.calls, list(m.CASES))
        self.assertFalse(result['all_native_exits_verified'])

    def test_insufficient_budget_starts_no_child(self):
        result = self.compare(deadline=90)
        self.assertEqual(self.calls, [])
        self.assertFalse(result['diagnostic_observations_collected'])

    def test_a_has_90s_cap_and_b_reserves_15s(self):
        self.compare()
        self.assertEqual([x[2] for x in self.calls], [90, 235])

    def test_elapsed_a_prevents_b_when_budget_exhausted(self):
        clock = iter([0, 0, 230, 230])
        result = self.compare(clock=lambda: next(clock))
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(result['diagnostic_observations_collected'])

    def test_invalid_deadlines_rejected(self):
        for deadline in (301, float('nan'), float('inf')):
            with self.subTest(deadline=deadline), self.assertRaises(ValueError):
                self.compare(deadline=deadline)

    def test_reordered_cases_rejected(self):
        with self.assertRaises(ValueError):
            self.compare(commands={c: [] for c in reversed(m.CASES)})

    def test_wrong_child_identity_rejected(self):
        with self.assertRaises(ValueError):
            self.compare(run_one=lambda *unused: {'case': 'wrong'})

    def test_reuse_of_existing_output_refused(self):
        (self.out / m.CASES[0]).mkdir()
        with self.assertRaises(FileExistsError):
            self.compare()

    def test_no_quality_or_training_claim(self):
        result = self.compare()
        self.assertFalse(result['quality_evaluation'])
        self.assertFalse(result['candidate_promoted'])
        self.assertEqual(result['automatic_retries'], 0)
        self.assertEqual(result['training_updates'], 0)

    def test_missing_receipts_reject_zero_exit(self):
        row = self.child('pass')
        self.assertEqual(row['returncode'], 0)
        self.assertFalse(row['clean_exit_verified'])

    def test_nonzero_exit_rejected_even_with_all_success_receipts(self):
        self.receipts()
        row = self.child('raise SystemExit(7)')
        self.assertEqual(row['returncode'], 7)
        self.assertFalse(row['clean_exit_verified'])

    def test_negative11_is_not_normalized_even_with_receipts(self):
        self.receipts()
        with patch.object(m.subprocess, 'Popen') as spawn, patch.object(m.os, 'killpg'):
            child = spawn.return_value
            child.pid = 123456789
            child.wait.return_value = -11
            child.poll.return_value = -11
            row = self.child('not executed; CPU mock')
        self.assertEqual(row['returncode'], -11)
        self.assertFalse(row['clean_exit_verified'])

    def test_valid_minimal_receipts_and_real_zero_exit(self):
        self.receipts()
        self.assertTrue(self.child('pass')['clean_exit_verified'])

    def test_timeout_stops_only_owned_cpu_child(self):
        started = time.time()
        row = self.child('import time; time.sleep(20)', timeout=.1)
        self.assertTrue(row['timed_out'])
        self.assertFalse(row['clean_exit_verified'])
        self.assertLess(time.time() - started, 3)

    def test_missing_close_return_rejected(self):
        self.receipts()
        (self.out / 'shutdown-returned.json').rename(self.out / 'other.json')
        with self.assertRaises(ValueError):
            m.receipt_check(self.out, m.CASES[0], BASE)

    def test_failure_receipt_wins(self):
        self.receipts(); self.put('failure.json', {'error': 'CPU fixture'})
        with self.assertRaises(ValueError):
            m.receipt_check(self.out, m.CASES[0], BASE)

    def test_missing_atexit_marker_rejected_even_with_zero_process_exit(self):
        self.receipts()
        path = self.out / 'exit-probe.jsonl'
        path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
        self.assertFalse(self.child('pass')['clean_exit_verified'])

    def test_wrong_case_marker_rejected(self):
        self.receipts()
        path = self.out / 'exit-probe.jsonl'
        path.write_text(path.read_text().replace('A_minimal_app', 'wrong'))
        with self.assertRaises(ValueError):
            m.receipt_check(self.out, m.CASES[0], BASE)

    def test_reversed_exit_markers_rejected(self):
        self.receipts()
        path = self.out / 'exit-probe.jsonl'
        path.write_text('\n'.join(reversed(path.read_text().splitlines())) + '\n')
        with self.assertRaises(ValueError):
            m.receipt_check(self.out, m.CASES[0], BASE)

    def test_nonzero_worker_return_marker_rejected(self):
        self.receipts()
        path = self.out / 'exit-probe.jsonl'
        path.write_text(path.read_text().replace('"returncode": 0', '"returncode": 7'))
        with self.assertRaises(ValueError):
            m.receipt_check(self.out, m.CASES[0], BASE)

    def test_fast_shutdown_unknown_true_or_numeric_zero_rejected(self):
        for value in (None, True, 0):
            self.receipts()
            flags = m.read(self.out / 'shutdown-request-readback.json')
            flags['observed_native_fast_shutdown'] = value
            self.put('shutdown-request-readback.json', flags)
            with self.subTest(value=value), self.assertRaises(ValueError):
                m.receipt_check(self.out, m.CASES[0], BASE)

    def test_minimal_control_must_not_claim_robot_or_policy_load(self):
        self.receipts()
        record = m.read(self.out / 'completion.json'); record['policy_loaded'] = True
        self.put('completion.json', record)
        with self.assertRaises(ValueError):
            m.receipt_check(self.out, m.CASES[0], BASE)

    def test_b_uses_original_strict_v11_completion_validator(self):
        self.receipts('B_v11_P')
        m.receipt_check(self.out, m.CASES[1], BASE)
        (self.out / 'smoke_P.pt').write_bytes(b'corrupt fixture')
        with self.assertRaises(RuntimeError):
            m.receipt_check(self.out, m.CASES[1], BASE)

    def test_fault_excerpt_bounded_and_missing_explicit(self):
        self.assertFalse(m.fault_excerpt(self.out)['present'])
        (self.out / 'python-fault.log').write_bytes(b'x' * 50000)
        excerpt = m.fault_excerpt(self.out)
        self.assertEqual(excerpt['bytes'], 50000)
        self.assertLessEqual(len(excerpt['tail']), 24000)

    def test_child_never_runs_without_execution_switch(self):
        with patch.object(m.subprocess, 'Popen') as spawn, self.assertRaises(ValueError):
            control_worker.main(['--baseline-root', str(BASE), '--case', m.CASES[0],
                '--output-dir', str(self.out), '--deadline-unix', str(time.time() + 200)])
        spawn.assert_not_called()

    def test_parent_never_runs_without_execution_switch(self):
        with patch.object(m.subprocess, 'Popen') as spawn, self.assertRaises(ValueError):
            m.main(['--baseline-root', str(BASE), '--task-id', 'TASK_20261214_999',
                '--input-archive', 'unused', '--checkpoint', 'unused',
                '--output-dir', str(self.out), '--deadline-unix', str(time.time() + 200)])
        spawn.assert_not_called()

    def test_b_requires_inputs_before_importing_any_native_module(self):
        with self.assertRaisesRegex(ValueError, 'B requires'):
            control_worker.main(['--execute-native', '--baseline-root', str(BASE),
                '--case', m.CASES[1], '--output-dir', str(self.out),
                '--deadline-unix', str(time.time() + 200)])

    def test_minimal_path_has_no_explicit_robot_policy_imports(self):
        import inspect
        names = [node.module for node in ast.walk(ast.parse(inspect.getsource(control_worker.run_minimal)))
                 if isinstance(node, ast.ImportFrom)]
        self.assertNotIn('frozen_worker', names)
        self.assertNotIn('rsl_rl.runners', names)
        self.assertNotIn('limx_rl_forge.tasks', names)

    def test_probe_atexit_marker_is_real_but_not_clean_exit_proof(self):
        program = ('from exit_probe import ExitProbe; '
                   'p=ExitProbe(' + repr(str(self.out)) + ", 'CPU_fixture'); "
                   "p.mark('worker_main_returned', returncode=0)")
        result = subprocess.run([sys.executable, '-c', program], cwd=HERE,
                                capture_output=True, timeout=3)
        self.assertEqual(result.returncode, 0)
        events = [json.loads(line) for line in (self.out / 'exit-probe.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['phase'], 'python_atexit_reached')
        self.assertFalse(self.child('pass')['clean_exit_verified'])

    def test_instrumentation_keeps_return_code_and_close_order(self):
        events = []
        class Probe:
            def rearm(self, where): events.append(where)
            def mark(self, phase, **fields): events.append((phase, fields))
        class Base:
            def close_app(self, where): events.append('original_close'); return 9
            def run(self, function): return function()
        Session = instrumented_session(Base, Probe())
        session = Session()
        self.assertEqual(session.close_app('normal'), 9)
        self.assertEqual(session.run(lambda: 7), 7)
        self.assertEqual(events[0], 'immediately_before_app_close')
        self.assertEqual(events[2], 'original_close')

    def test_original_package_bytes_match_published_manifest(self):
        manifest = m.read(BASE / 'package-manifest.json')
        for name, metadata in manifest.items():
            self.assertEqual(hashlib.sha256((BASE / name).read_bytes()).hexdigest(), metadata['sha256'], name)


if __name__ == '__main__':
    unittest.main(verbosity=2)