import argparse
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest
import frozen_worker
from graceful_shutdown_request import request_graceful_shutdown, verify_graceful_shutdown


class GracefulRequestTests(unittest.TestCase):
    def app(self, value=False):
        return SimpleNamespace(config={'fast_shutdown': value})

    def test_request_changes_only_one_field(self):
        args = argparse.Namespace(device='cuda:0', seed=4243, headless=True)
        request_graceful_shutdown(args)
        self.assertEqual(vars(args), {'device': 'cuda:0', 'seed': 4243,
                                     'headless': True, 'fast_shutdown': False})

    def test_both_boolean_false_values_required(self):
        self.assertTrue(verify_graceful_shutdown(self.app(), False)['configuration_readback_verified'])

    def test_ignored_python_request_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'SimulationApp.config'):
            verify_graceful_shutdown(self.app(True), False)

    def test_missing_python_config_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'SimulationApp.config'):
            verify_graceful_shutdown(SimpleNamespace(), False)

    def test_native_true_rejected(self):
        with self.assertRaisesRegex(RuntimeError, '/app/fastShutdown'):
            verify_graceful_shutdown(self.app(), True)

    def test_unknown_native_flag_rejected(self):
        with self.assertRaises(RuntimeError):
            verify_graceful_shutdown(self.app(), None)

    def test_numeric_native_zero_not_coerced(self):
        with self.assertRaises(RuntimeError):
            verify_graceful_shutdown(self.app(), 0)

    def test_numeric_python_zero_not_coerced(self):
        with self.assertRaises(RuntimeError):
            verify_graceful_shutdown(self.app(0), False)

    def test_readback_does_not_claim_close_or_causality(self):
        result = verify_graceful_shutdown(self.app(), False)
        self.assertFalse(result['native_close_return_verified'])
        self.assertFalse(result['root_cause_confirmed'])

    def test_request_before_start_and_readback_before_native_rollout_imports(self):
        source = inspect.getsource(frozen_worker)
        self.assertLess(source.index('request_graceful_shutdown(args)'),
                        source.index('session.app=AppLauncher(args).app'))
        self.assertLess(source.index('shutdown_request=verify_graceful_shutdown'),
                        source.index('import torch,gymnasium'))

    def test_runtime_acceptance_gates_byte_unchanged(self):
        current = Path(__file__).resolve().parent
        previous = Path('/workspace/flux-review/native-smoke11432-v9')
        self.assertEqual((current / 'worker_runtime.py').read_bytes(),
                         (previous / 'worker_runtime.py').read_bytes())

    def test_policy_body_and_case_plan_unchanged(self):
        import ast
        current = Path(__file__).resolve().parent
        previous = Path('/workspace/flux-review/native-smoke11432-v9')
        for name in ('case_plan.py', 'task-plan.json',
                     'isolated_smoke_workers.py', 'task_entry.py'):
            self.assertEqual((current / name).read_bytes(), (previous / name).read_bytes(), name)
        old=next(n for n in ast.parse((previous/'native_smoke_loop.py').read_text()).body
                 if isinstance(n,ast.FunctionDef) and n.name=='run_smoke')
        new=next(n for n in ast.parse((current/'native_smoke_loop.py').read_text()).body
                 if isinstance(n,ast.FunctionDef) and n.name=='run_smoke')
        # v11 changes only owned-hook installation/restoration. Keep every
        # policy/setup/rollout/result statement identical, ignoring line numbers.
        old_try=old.body[-1];new_scope=new.body[-1]
        self.assertIsInstance(old_try,ast.Try);self.assertIsInstance(new_scope,ast.With)
        def syntax(nodes):return [ast.dump(n,include_attributes=False) for n in nodes]
        self.assertEqual(syntax(old.body[:-4]),syntax(new.body[:-1]))
        self.assertEqual(syntax(old_try.body),syntax(new_scope.body[6:]))


if __name__ == '__main__':
    unittest.main(verbosity=2)