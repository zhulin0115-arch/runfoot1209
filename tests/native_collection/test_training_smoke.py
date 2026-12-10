"""CPU-only real-vendor PPO regressions; no Isaac, GPU, network or task APIs."""
import ast
import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE/'fixtures'), str(REPO/'flux')]
import _handoff as handoff
import _lifecycle as life
from smoke_default_ast import default_mode_tree
import training_smoke as smoke


def fixture(**kwargs):
    # Reuse the prior real-vendor CPU harness. Do NOT use its 500->2 limiter:
    # execute exactly the iteration count requested by production smoke code.
    f = handoff.fixture(**kwargs)
    f.requested.clear()
    native_learn = type(f.runner).__mro__[1].learn
    def learn(num_learning_iterations, init_at_random_ep_len):
        f.requested.append((num_learning_iterations, init_at_random_ep_len))
        return native_learn(f.runner, num_learning_iterations, init_at_random_ep_len)
    f.runner.learn = learn
    f.scope = f.runner.log.__globals__
    f.clock = f.scope['time']
    external = Path(tempfile.mkdtemp(prefix='smoke-toy-input-'))/'input.pt'
    external.write_bytes(f.checkpoint.read_bytes())
    f.checkpoint = external
    f.scope['checkpoint'] = external
    return f


def run(f, **overrides):
    values = dict(runner=f.runner, wrapped=f.env, env=f.env, out=f.out,
                  checkpoint=f.checkpoint, expected_input_sha=f.before,
                  worker_deadline=f.clock.now+900, event=f.scope['event'], clock=f.clock)
    values.update(overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        return smoke.run_two_update_smoke(**values)


def dispatch(f):
    tree = ast.parse((REPO/'flux/pilot.py').read_text())
    block = next(n for n in tree.body if isinstance(n, ast.If)
                 and ast.unparse(n.test) == 'args.smoke_two_updates')
    f.scope['args'].smoke_two_updates = True
    f.scope['args'].worker_deadline = f.clock.now+900
    original = smoke.run_two_update_smoke
    def with_test_clock(**kwargs):
        return original(**kwargs, clock=f.clock)
    with patch.object(smoke, 'run_two_update_smoke', with_test_clock), \
            contextlib.redirect_stdout(io.StringIO()):
        life.compile_nodes([copy.deepcopy(block)], f.scope, REPO/'flux/pilot.py')


def bootstrap_fixture(enabled):
    """Execute actual bootstrap main with inert process/signal/input doubles."""
    root = Path(tempfile.mkdtemp(prefix='smoke-bootstrap-'))
    source = root/'source'
    source.mkdir()
    archive = root/'toy-input.tar.gz'
    archive.write_bytes(b'trusted test archive stub')
    sha = 'a'*40
    commands, alarms, events = [], [], []
    def unpack(archive, destination):
        destination.mkdir()
        (destination/'humanoid-description').mkdir()
        return 1
    def popen(command, **kwargs):
        commands.append(command)
        output = Path(command[command.index('--output-dir')+1])
        (output/'completion.json').write_text(json.dumps({'completed': True}))
        return NS(poll=lambda: 0, returncode=0)
    scope = dict(argparse=argparse, hashlib=hashlib, json=json, re=__import__('re'),
        Path=Path, sys=sys, os=NS(environ={}, path=os.path, pathsep=os.pathsep),
        signal=NS(SIGALRM=14, signal=lambda *args: None, alarm=alarms.append),
        time=NS(time=lambda: 100., sleep=lambda value: None),
        subprocess=NS(DEVNULL=None, STDOUT=None, check_output=lambda *args, **kwargs: sha,
                      Popen=popen, TimeoutExpired=TimeoutError),
        ROOT=source, INPUT=archive, OUTPUT_ROOT=source/'logs/feet10500',
        INPUT_CACHE_ROOT=root/'inputs', START=100., DEADLINE=2500.,
        ARCHIVE_SHA=hashlib.sha256(archive.read_bytes()).hexdigest(),
        CHECKPOINT_SHA='b'*64,
        emit_event=lambda name, **fields: events.append(dict(event=name, **fields)),
        unpack_verified=unpack,
        RuntimeDiagnostics=lambda event: NS(heartbeat=lambda *args, **kwargs: None),
        LogMirror=lambda *args: NS(poll=lambda **kwargs: False),
        enable_fault_diagnostics=lambda event: None,
        install_worker_signal_handlers=lambda event: None,
        restore_worker_signal_handlers=lambda old: None,
        child_exit_details=lambda code: {'exit_code': code},
        WorkerInterrupted=type('WorkerInterrupted', (Exception,), {}))
    tree = ast.parse((REPO/'flux/personal_bootstrap.py').read_text())
    life.compile_nodes([life.named(tree, 'main')], scope, REPO/'flux/personal_bootstrap.py')
    argv = ['bootstrap', '--expected-commit', sha, '--task-id', 'TASK_20990101_900']
    if enabled:
        argv.append('--smoke-two-updates')
    with patch.object(sys, 'argv', argv):
        result = scope['main']()
    return NS(result=result, root=root, commands=commands, alarms=alarms, events=events)


class SmokeTests(unittest.TestCase):
    def assert_no_pass(self, f):
        self.assertFalse((f.out/'completion.json').exists())
        self.assertEqual(handoff.events(f, 'training_smoke_completed'), [])

    def test_real_two_updates_both_saves_and_no_quality_claim(self):
        f = fixture()
        result = run(f)
        self.assertEqual(f.requested, [(2, True)])
        self.assertEqual(f.runner.completed, 2)
        self.assertEqual(len(f.losses), 2)
        self.assertEqual(f.update_modes, [(True, False)]*2)
        self.assertTrue(all(mode == (False, False) for mode in f.env.collection_modes))
        self.assertTrue(any(not torch.equal(value, f.initial[key])
                            for key, value in f.policy.state_dict().items()))
        self.assertEqual([row['update'] for row in handoff.events(f, 'training_update_completed')], [1, 2])
        self.assertEqual(handoff.events(f, 'evaluation_completed'), [])
        self.assertEqual(handoff.events(f, 'pilot_completed'), [])
        self.assertTrue(result['smoke_only'] and result['not_for_deployment'])
        self.assertFalse(result['quality_evaluation_performed'])
        self.assertFalse(result['platform_download_verified'])
        self.assertEqual(result['updates'], 2)
        self.assertEqual(hashlib.sha256(f.checkpoint.read_bytes()).hexdigest(), f.before)
        self.assertTrue(torch.equal(f.term.calls[0], torch.arange(4)))
        self.assertEqual(f.env.last_seed, 42)
        self.assertEqual(len(result['checkpoints']), 2)
        for receipt in result['checkpoints']:
            data = (f.out/receipt['file']).read_bytes()
            self.assertEqual(receipt['bytes'], len(data))
            self.assertEqual(receipt['sha256'], hashlib.sha256(data).hexdigest())
            value = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
            self.assertEqual(value['iter'], 10502)
            self.assertTrue(value['infos']['not_for_deployment'])
            self.assertTrue(smoke._same_state(value['model_state_dict'], f.policy.state_dict()))
            self.assertTrue(smoke._same_state(value['optimizer_state_dict'], f.runner.alg.optimizer.state_dict()))

    def test_one_update_cannot_pass(self):
        f = fixture()
        learn = f.runner.learn
        f.runner.learn = lambda **kwargs: learn(1, True)
        with self.assertRaisesRegex(RuntimeError, 'exactly two'):
            run(f)
        self.assert_no_pass(f)

    def test_three_updates_cannot_pass(self):
        f = fixture()
        learn = f.runner.learn
        f.runner.learn = lambda **kwargs: learn(3, True)
        with self.assertRaisesRegex(RuntimeError, 'exactly two'):
            run(f)
        self.assert_no_pass(f)

    def test_soft_stop_is_failure_not_partial_success(self):
        f = fixture(soft_stop=True)
        with self.assertRaises(f.scope['StopPilot']):
            run(f)
        self.assertEqual(f.runner.completed, 1)
        self.assert_no_pass(f)

    def test_insufficient_time_rejected_before_training(self):
        f = fixture()
        with self.assertRaisesRegex(RuntimeError, 'deadline reserve'):
            run(f, worker_deadline=f.clock.now+200)
        self.assertEqual(f.requested, [])
        self.assert_no_pass(f)

    def test_wrong_input_hash_rejected_before_training(self):
        f = fixture()
        with self.assertRaisesRegex(RuntimeError, 'SHA256 mismatch'):
            run(f, expected_input_sha='0'*64)
        self.assertEqual(f.requested, [])
        self.assert_no_pass(f)

    def test_changed_input_after_updates_rejected(self):
        f = fixture()
        learn = f.runner.learn
        def changed(**kwargs):
            learn(**kwargs)
            f.checkpoint.write_bytes(b'changed test-owned input')
        f.runner.learn = changed
        with self.assertRaisesRegex(RuntimeError, 'original input changed'):
            run(f)
        self.assert_no_pass(f)

    def test_nonfinite_policy_rejected_by_real_logger(self):
        f = fixture(poison=True)
        with self.assertRaisesRegex(RuntimeError, 'Nonfinite policy'):
            run(f)
        self.assert_no_pass(f)

    def test_corrupt_serialized_optimizer_cannot_pass(self):
        f = fixture()
        save = f.runner.save
        def corrupt(path, infos=None):
            save(path, infos=infos)
            # Do not alter the vendor's own unmarked periodic saves.
            if infos:
                data = torch.load(path, map_location='cpu', weights_only=True)
                data['optimizer_state_dict']['param_groups'][0]['lr'] = 999.
                torch.save(data, path)
        f.runner.save = corrupt
        with self.assertRaisesRegex(RuntimeError, 'state/load verification failed'):
            run(f)
        self.assert_no_pass(f)

    def test_existing_output_is_not_overwritten(self):
        f = fixture()
        path = f.out/'final_checkpoint.pt'
        path.write_bytes(b'KEEP test-owned marker')
        with self.assertRaisesRegex(RuntimeError, 'refuse to overwrite'):
            run(f)
        self.assertEqual(path.read_bytes(), b'KEEP test-owned marker')
        self.assertEqual(f.requested, [])
        self.assert_no_pass(f)

    def test_input_inside_output_tree_rejected(self):
        f = fixture()
        # The reusable harness deliberately keeps its toy input in the test
        # output. Production smoke requires the external input cache instead.
        with self.assertRaisesRegex(RuntimeError, 'outside the output tree'):
            smoke.run_two_update_smoke(runner=f.runner, wrapped=f.env, env=f.env,
                out=f.out, checkpoint=f.out/'toy-input.pt', expected_input_sha=f.before,
                worker_deadline=f.clock.now+900, event=f.scope['event'], clock=f.clock)
        self.assertEqual(f.requested, [])

    def test_native_output_outside_output_tree_rejected(self):
        f = fixture()
        f.runner.log_dir = str(f.checkpoint.parent)
        with self.assertRaisesRegex(RuntimeError, 'inside the output tree'):
            run(f)
        self.assertEqual(f.requested, [])
        self.assert_no_pass(f)

    def test_smoke_bootstrap_propagates_flag_900s_and_isolated_output(self):
        f = bootstrap_fixture(True)
        self.assertEqual(f.result, 0)
        self.assertEqual(f.alarms, [900, 0])
        self.assertEqual(len(f.commands), 1)
        command = f.commands[0]
        self.assertIn('--smoke-two-updates', command)
        self.assertEqual(command[command.index('--worker-deadline')+1], '1000.0')
        self.assertEqual(command[command.index('--num-envs')+1], '4096')
        output = Path(command[command.index('--output-dir')+1])
        self.assertEqual(output.parent, f.root/'source/logs/training_smoke')
        status = json.loads((output/'worker-status.json').read_text())
        self.assertEqual(status['worker_hard_seconds'], 900)
        self.assertTrue(status['success'])

    def test_default_bootstrap_keeps_2400s_and_original_output(self):
        f = bootstrap_fixture(False)
        self.assertEqual(f.result, 0)
        self.assertEqual(f.alarms, [2400, 0])
        command = f.commands[0]
        self.assertNotIn('--smoke-two-updates', command)
        self.assertEqual(command[command.index('--worker-deadline')+1], '2500.0')
        output = Path(command[command.index('--output-dir')+1])
        self.assertEqual(output.parent, f.root/'source/logs/feet10500')

    def test_top_entry_propagates_smoke_flag_without_changing_default(self):
        path = REPO/'ppo_entry.py'
        node = life.named(ast.parse(path.read_text()), 'main')
        for enabled in (False, True):
            calls = []
            scope = dict(argparse=argparse, re=__import__('re'), sys=sys,
                         ROOT=REPO, diagnostics=lambda task: None,
                         bootstrap=NS(main=lambda: calls.append(list(sys.argv)) or 0))
            life.compile_nodes([copy.deepcopy(node)], scope, path)
            argv = ['ppo_entry', '--pilot-task', 'TASK_20990101_900', '--source-revision', 'a'*40]
            if enabled:
                argv.append('--smoke-two-updates')
            with patch.object(sys, 'argv', argv):
                self.assertEqual(scope['main'](), 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual('--smoke-two-updates' in calls[0], enabled)
            self.assertEqual(calls[0][calls[0].index('--num-envs')+1], '4096')

    def test_production_dispatch_exits_before_default_training_and_closes(self):
        f = fixture()
        with self.assertRaises(SystemExit) as caught:
            dispatch(f)
        self.assertEqual(caught.exception.code, 0)
        self.assertEqual(f.requested, [(2, True)])
        self.assertEqual(f.closed, ['raw', 'app'])
        self.assertEqual(len(handoff.events(f, 'training_smoke_completed')), 1)
        self.assertEqual(handoff.events(f, 'evaluation_completed'), [])

    def test_production_dispatch_failure_closes_without_pass(self):
        f = fixture(poison=True)
        with self.assertRaisesRegex(RuntimeError, 'Nonfinite policy'):
            dispatch(f)
        self.assertEqual(f.closed, ['raw', 'app'])
        self.assert_no_pass(f)

    def test_default_whole_module_asts_match_pinned_pre_smoke_commit(self):
        expected = {
            'ppo_entry.py': '56ca4dbd6fe5caf89eb0e643fe04153aa9aa85c9761bdda56c22a413ffa9861e',
            'flux/personal_bootstrap.py': 'b4e1c565432e6f7608133cfccd55b375ecf5d0b52d1d3cba5220d6bb99fe6fc6',
            'flux/pilot.py': 'c77ddc0731dafe1b47b1ddf32523f096913e8c84c888edb389f949d37ee828e1',
        }
        for filename, digest in expected.items():
            with self.subTest(filename=filename):
                tree = default_mode_tree(ast.parse((REPO/filename).read_text()))
                self.assertEqual(hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(), digest)

    def test_three_cli_flags_are_opt_in(self):
        import argparse
        for filename in ('ppo_entry.py', 'flux/personal_bootstrap.py', 'flux/pilot.py'):
            tree = ast.parse((REPO/filename).read_text())
            call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                        and ast.unparse(n.func) == 'parser.add_argument'
                        and n.args and isinstance(n.args[0], ast.Constant)
                        and n.args[0].value == '--smoke-two-updates')
            parser = argparse.ArgumentParser()
            exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.Expr(value=copy.deepcopy(call))],
                                                              type_ignores=[])), filename, 'exec'), {'parser': parser})
            self.assertFalse(parser.parse_args([]).smoke_two_updates)
            self.assertTrue(parser.parse_args(['--smoke-two-updates']).smoke_two_updates)

    def test_changed_python_parses_as_python310(self):
        for filename in ('ppo_entry.py', 'flux/personal_bootstrap.py', 'flux/pilot.py',
                         'flux/training_smoke.py', 'tests/native_collection/smoke_default_ast.py',
                         'tests/native_collection/test_training_smoke.py'):
            ast.parse((REPO/filename).read_text(), feature_version=(3, 10))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)