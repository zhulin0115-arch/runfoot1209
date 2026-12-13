"""CPU only: real vendor PPO + extracted native wrapper, fake Isaac manager APIs."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

HERE = Path(__file__).resolve()
PUBLISHED = HERE.parent.name == 'offline'
R = HERE.parent if not PUBLISHED else HERE.parents[2]
ROOT = R / 'diagnostics-only-11432' if not PUBLISHED else R
BASE = R/'low-lr80-guardfix-11432'
OUT = R/'diagnostics-only-attempt' if not PUBLISHED else ROOT/'.diagnostics-cpu'
OUT.mkdir(exist_ok=True)
VENDOR = R/'v2/baseline/rsl_rl_lib' if not PUBLISHED else ROOT/'rsl_rl_lib'
WRAPPER = R/'kl-integrity11432-attempt/verified-wrapper.py' if not PUBLISHED else ROOT/'scripts/rsl_rl/wrappers.py'
sys.path[:0] = [str(VENDOR), str(ROOT/'flux')]
torch.set_num_threads(2)
try:
    import git
except ModuleNotFoundError:
    sys.modules['git'] = types.SimpleNamespace(Repo=lambda *a, **k: (_ for _ in ()).throw(AssertionError('No git in CPU test')))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


from rsl_rl.modules import ActorCritic
from rsl_rl.algorithms import PPO
cls = next(n for n in ast.parse(WRAPPER.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'LimxDrlEnvWrapper')
nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('step', 'reset_idx')]
ns = {'torch': torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]+nodes, type_ignores=[])), 'actual-wrapper', 'exec'), ns)
fixture = types.SimpleNamespace(ActorCritic=ActorCritic, PPO=PPO, ns=ns)
diag = load('reward_diagnostics_under_test', ROOT/'flux/reward_diagnostics.py')
ri = load('diagnostic_snapshot', ROOT/'flux/rollout_integrity.py')
guard = load('diagnostic_guard', ROOT/'flux/ppo_update_guard.py')


class RewardManager:
    active_terms = ['tracking', 'penalty']

    def __init__(self, n, dt):
        self.n, self.dt, self.calls, self.mode = n, dt, 0, 'rate'
        self.values = torch.tensor([[2., -3.], [2., -.5], [200., -1.], [1., -1.]]).repeat((n+3)//4, 1)[:n]

    def compute(self, dt=None):
        self.calls += 1
        self._step_reward = self.values.clone()
        self.result = self.values.sum(-1)*self.dt
        if self.mode == 'integrated':
            self._step_reward *= self.dt
        if self.mode == 'invalid':
            self._step_reward += 123.
        if self.mode == 'missing':
            self._step_reward = None
        if self.mode == 'shape':
            self._step_reward = torch.zeros(self.n, 3)
        return self.result


class TerminationManager:
    active_terms = ['contact', 'orientation', 'time_out']

    def __init__(self, n):
        self.calls = 0
        self.masks = torch.zeros(n, 3, dtype=torch.bool)

    def get_term_cfg(self, name):
        return types.SimpleNamespace(time_out=name == 'time_out')

    def get_term(self, name):
        return self.cache[:, self.active_terms.index(name)]

    def compute(self):
        self.calls += 1
        self.cache = self.masks.clone()
        self.terminated = self.cache[:, :2].any(-1)
        self.time_outs = self.cache[:, 2].clone()
        return self.terminated | self.time_outs


def make_env(n=4, dt=1.):
    env = types.SimpleNamespace(num_envs=n, device='cpu', step_dt=dt, episode_length_buf=torch.zeros(n, dtype=torch.long))
    env.reward_manager = RewardManager(n, dt)
    env.termination_manager = TerminationManager(n)
    env.data_cache = types.SimpleNamespace(reset=lambda ids: None)
    env.unwrapped = env
    env.native_steps = 0
    env.poison_caches = True

    def native_step(actions):
        env.native_steps += 1
        env.termination_manager.compute()
        reward = env.reward_manager.compute(dt=dt)
        t, u = env.termination_manager.terminated.clone(), env.termination_manager.time_outs.clone()
        env.episode_length_buf += 1
        env.episode_length_buf[t | u] = 0
        obs = {'policy': actions.detach().clone(), 'critic': torch.zeros(n, 3)}
        if env.poison_caches:
            env.termination_manager.cache.zero_()
            env.termination_manager.terminated.zero_()
            env.termination_manager.time_outs.zero_()
            if torch.is_tensor(env.reward_manager._step_reward):
                env.reward_manager._step_reward.zero_()
        env.last_native = (obs, reward, t, u, {})
        return env.last_native

    env.step = native_step
    wrapped = types.SimpleNamespace(env=env, obs_hist=torch.zeros(n, 10), num_obs=2, num_obs_hist=5,
                                    clip_reward=100., unwrapped=types.SimpleNamespace(cfg=types.SimpleNamespace(is_finite_horizon=False)))
    wrapped.reset_idx = types.MethodType(fixture.ns['reset_idx'], wrapped)
    wrapped.step = types.MethodType(fixture.ns['step'], wrapped)
    curriculum = types.SimpleNamespace(cohort=torch.zeros(n, dtype=torch.long), ramp_stop=torch.zeros(n, dtype=torch.bool),
                                       command=types.SimpleNamespace(vel_command_b=torch.zeros(n, 3)))
    return env, wrapped, curriculum


def assert_same(test, a, b):
    if torch.is_tensor(a):
        test.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k in a:
            assert_same(test, a[k], b[k])
    elif isinstance(a, (tuple, list)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_same(test, x, y)
    else:
        test.assertEqual(a, b)


class DiagnosticTests(unittest.TestCase):
    def make(self, n=4, dt=1., sink=None):
        env, w, c = make_env(n, dt)
        events = []
        p = diag.install_reward_diagnostics(w, env, c, sink or (lambda name, **fields: events.append({'event': name, **fields})))
        p.begin('smoke')
        return env, w, c, p, events

    def test_pre_reset_capture_and_original_reward_return_identity(self):
        env, w, c, p, events = self.make()
        env.termination_manager.masks[0, :2] = True
        env.termination_manager.masks[1, 2] = True
        env.termination_manager.masks[2, :] = True
        out = w.step(torch.zeros(4, 2))
        self.assertIs(out[1], env.reward_manager.result)
        self.assertIs(out[3], env.last_native[4])
        self.assertTrue(torch.equal(out[1], torch.tensor([0., 1.5, 100., 0.])))
        self.assertEqual(env.reward_manager.calls, 1)
        self.assertEqual(env.termination_manager.calls, 1)
        data = p.export(); row = dict(zip(diag.COLUMNS, data['phase_totals'][0]))
        self.assertEqual(row['raw_reward_sum'], 199.5)
        self.assertEqual(row['clipped_reward_sum'], 101.5)
        self.assertEqual(row['negative_total_count'], 1)
        self.assertEqual(row['upper_clipped_count'], 1)
        self.assertEqual(row['non_timeout_terminations'], 1)
        self.assertEqual(row['truncations'], 2)
        self.assertEqual(row['termination_and_timeout'], 1)
        self.assertEqual(row['clip_contract_mismatches'], 0)
        self.assertEqual(data['termination_cause_counts'][0], [2., 2., 2.])
        self.assertEqual(data['weighted_term_sums'][0], [205., -5.5])
        self.assertFalse(env.termination_manager.cache.any())

    def test_cached_term_unit_reconciliation_and_no_second_reward_call(self):
        for mode, expected in [('rate', 'rate_times_dt'), ('integrated', 'dt_integrated')]:
            with self.subTest(mode=mode):
                env, w, c, p, _ = self.make(dt=.01)
                env.reward_manager.mode = mode
                w.step(torch.zeros(4, 2))
                self.assertEqual(env.reward_manager.calls, 1)
                d = p.export()
                self.assertEqual(d['term_unit_sample_counts'][expected], 4)
                self.assertAlmostEqual(sum(d['weighted_term_sums'][0]), 1.995, places=6)

    def test_invalid_missing_shape_terms_are_explicitly_unavailable(self):
        for mode in ('invalid', 'missing', 'shape'):
            with self.subTest(mode=mode):
                env, w, c, p, _ = self.make()
                env.reward_manager.mode = mode
                out = w.step(torch.zeros(4, 2))
                self.assertTrue(p.enabled)
                d = p.export()
                self.assertEqual(d['term_unit_sample_counts']['unavailable'], 4)
                self.assertEqual(sum(d['weighted_term_valid_env_steps']), 0)
                self.assertEqual(sum(map(sum, d['weighted_term_sums'])), 0)
                self.assertEqual(out[1][2], 100.)

    def test_all_phase_boundaries(self):
        t = torch.tensor([0., 6., 0., 6., 10., 0., 6., 10., 14., 0., 4., 9., 14., 0.])
        c = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 99])
        ramp = torch.tensor([False]*5 + [True]*4 + [False]*5)
        self.assertTrue(torch.equal(diag.phase_ids(t, c, ramp), torch.arange(14)))

    def test_smoke_formal_separate_but_history_preserved(self):
        env, w, c, p, _ = self.make()
        w.step(torch.zeros(4, 2)); p.safe_flush(2, final=True)
        p.active = False; w.step(torch.zeros(4, 2))
        self.assertEqual(p.steps, 1)
        p.begin('formal'); w.step(torch.zeros(4, 2)); p.safe_flush(1)
        self.assertEqual(p.export()['env_steps'], 4)
        self.assertEqual({x['training_phase'] for x in p.history}, {'smoke', 'formal'})

    def test_initial_survival_and_new_episode_phase_entries(self):
        env, w, c, p, _ = self.make()
        env.termination_manager.masks[0, 0] = True
        w.step(torch.zeros(4, 2))
        env.termination_manager.masks.zero_()
        w.step(torch.zeros(4, 2))
        row = dict(zip(diag.COLUMNS, p.export()['phase_totals'][0]))
        self.assertEqual(row['initial_survivor_env_steps'], 7)
        self.assertEqual(row['phase_entries'], 5)
        self.assertEqual(row['initial_survivor_phase_entries'], 4)
        self.assertEqual(row['ended_episode_seconds_sum'], 1.)

    def test_full_issued_sequence_not_physical_success_and_no_false_fast_start(self):
        env, w, c, p, _ = self.make(n=1)
        env.episode_length_buf[:] = 6; c.command.vel_command_b[:, 0] = 1.
        w.step(torch.zeros(1, 2)); self.assertEqual(p.chain.item(), 0)
        for cohort, ramp, seconds, vx, wz in ((0, False, 6, 2.5, 0), (1, True, 10, 2.5, 0),
                (1, True, 14, 0, 0), (2, False, 4, .2, .25), (2, False, 9, .2, -.25), (2, False, 14, 0, 0)):
            c.cohort[:] = cohort; c.ramp_stop[:] = ramp; env.episode_length_buf[:] = seconds
            c.command.vel_command_b[:] = torch.tensor([vx, 0, wz])
            w.step(torch.zeros(1, 2))
        self.assertEqual(p.export()['ordered_issued_chain_completed'], 1)
        w.step(torch.zeros(1, 2)); self.assertEqual(p.chain_completed.item(), 1)
        self.assertIn('not physical task success', p.export()['coverage_caveat'])

    def test_diagnostic_capture_failure_and_broken_sink_do_not_change_native_step(self):
        env, w, c, p, _ = self.make(sink=lambda *a, **k: (_ for _ in ()).throw(OSError('sink failure')))
        with patch.object(p, 'capture_reward', side_effect=ValueError('bad diagnostic')):
            out = w.step(torch.zeros(4, 2))
        self.assertFalse(p.enabled)
        self.assertEqual(env.native_steps, 1)
        self.assertEqual(env.reward_manager.calls, 1)
        self.assertEqual(out[1][2], 100.)

    def test_original_step_exception_propagates_once(self):
        env, w, c, p, _ = self.make()
        expected = RuntimeError('original environment failure')
        def bad(*args, **kwargs):
            env.native_steps += 1
            raise expected
        env.step = bad
        with self.assertRaises(RuntimeError) as caught:
            w.step(torch.zeros(4, 2))
        self.assertIs(caught.exception, expected)
        self.assertEqual(env.native_steps, 1)
        self.assertIsNone(p.pending)

    def test_flush_failure_is_contained(self):
        _, _, _, p, events = self.make()
        with patch.object(p, 'export', side_effect=ValueError('export failure')):
            p.safe_flush(1)
        self.assertFalse(p.enabled)
        self.assertEqual(events[-1]['event'], 'training_diagnostics_disabled')

    def test_after_step_diagnostic_failure_does_not_retry_native_step(self):
        env, w, c, p, events = self.make()
        with patch.object(p, 'after_step', side_effect=ValueError('aggregation failed')):
            out = w.step(torch.zeros(4, 2))
        self.assertFalse(p.enabled)
        self.assertEqual((env.native_steps, env.reward_manager.calls, env.termination_manager.calls), (1, 1, 1))
        self.assertEqual(out[1][2], 100.)
        self.assertEqual(events[-1]['event'], 'training_diagnostics_disabled')

    def test_original_manager_exception_is_not_swallowed_or_retried(self):
        env, w, c, p, _ = self.make()
        with patch.object(env.reward_manager, 'values', None):
            # Failure comes from the saved native compute, not a diagnostic callback.
            with self.assertRaises(AttributeError):
                w.step(torch.zeros(4, 2))
        self.assertEqual(env.reward_manager.calls, 1)
        self.assertTrue(p.enabled)
        self.assertIsNone(p.pending)

    def test_mixed_available_steps_keep_phase_specific_valid_denominators(self):
        env, w, c, p, _ = self.make()
        w.step(torch.zeros(4, 2))
        env.reward_manager.mode = 'invalid'
        w.step(torch.zeros(4, 2)); p.safe_flush(2)
        term = next(x for x in p.history if x['event'] == 'reward_term_diagnostic')
        self.assertEqual(term['reconciled_env_steps'], 4)
        self.assertEqual(term['unavailable_env_steps'], 4)
        self.assertEqual(sum(term['weighted_term_sums'].values()), 199.5)

    def test_nonfinite_totals_are_flagged_not_reported_as_finite_means(self):
        env, w, c, p, _ = self.make()
        env.reward_manager.values[0, 0] = float('nan')
        out = w.step(torch.zeros(4, 2)); p.safe_flush(1)
        self.assertTrue(torch.isnan(out[1][0]))
        row = next(x for x in p.history if x['event'] == 'reward_phase_diagnostic')
        self.assertEqual(row['nonfinite_rewards'], 1)
        self.assertIsNone(row['raw_mean'])
        self.assertIsNone(row['clipped_mean'])

    def test_uninstall_restores_bound_callables(self):
        env, w, c = make_env()
        originals = env.reward_manager.compute, env.termination_manager.compute, w.step
        p = diag.install_reward_diagnostics(w, env, c, lambda *a, **k: None)
        p.uninstall()
        self.assertEqual((env.reward_manager.compute, env.termination_manager.compute, w.step), originals)

    def test_rng_unchanged_including_flush(self):
        env, w, c, p, _ = self.make()
        before = torch.get_rng_state().clone()
        w.step(torch.zeros(4, 2)); p.safe_flush(1)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_weights_only_result_roundtrip_and_bounded_console_records(self):
        env, w, c, p, _ = self.make()
        w.step(torch.zeros(4, 2)); p.safe_flush(1)
        data = p.export(); stream = io.BytesIO(); torch.save(data, stream); stream.seek(0)
        self.assertEqual(data, torch.load(stream, weights_only=True))
        self.assertTrue(all(len(json.dumps(x)) < 4500 for x in p.history))

    def run_ppo(self, diagnostic):
        torch.manual_seed(712)
        env, w, c = make_env(n=2, dt=.01)
        p = diag.install_reward_diagnostics(w, env, c, lambda *a, **k: None) if diagnostic else None
        if p:
            p.begin('formal')
        policy = fixture.ActorCritic(10, 3, 2, actor_hidden_dims=[8], critic_hidden_dims=[8], activation='elu', init_noise_std=.2)
        alg = fixture.PPO(policy, device='cpu', learning_rate=5e-6, schedule='fixed', num_learning_epochs=2, num_mini_batches=2)
        alg.init_storage('rl', 2, 4, [10], [3], [2])
        guard.install_update_guard(alg, lambda *a, **k: None, 'formal', expected_learning_rate=5e-6)
        ri.install_rollout_integrity(alg, lambda *a, **k: None, 'formal', OUT, snapshot=True)
        trace, updates = [], []
        for update in range(2):
            with torch.no_grad():
                for j in range(4):
                    env.termination_manager.masks.zero_()
                    env.termination_manager.masks[0, 0] = j == 2
                    actions = alg.act(w.obs_hist, torch.zeros(2, 3))
                    out = w.step(actions)
                    trace.append((actions.clone(), out[0].clone(), out[1].clone(), out[2].clone()))
                    alg.process_env_step(out[1], out[2], out[3])
                alg.compute_returns(torch.zeros(2, 3))
            losses = alg.update()
            if p:
                p.safe_flush(update + 1)
            updates.append((copy.deepcopy(policy.state_dict()), copy.deepcopy(alg.optimizer.state_dict()), losses))
        return dict(trace=trace, updates=updates, rng=torch.get_rng_state().clone(),
                    calls=(env.native_steps, env.reward_manager.calls, env.termination_manager.calls)), p

    def test_two_actual_native_ppo_updates_bitwise_equal_on_and_off(self):
        baseline, _ = self.run_ppo(False)
        observed, p = self.run_ppo(True)
        self.assertTrue(p.enabled)
        self.assertEqual(p.steps, 8)
        self.assertEqual(observed['calls'], (8, 8, 8))
        assert_same(self, baseline, observed)


class SourceContract(unittest.TestCase):
    def test_only_worker_diagnostic_wiring_changed(self):
        before = BASE
        if PUBLISHED:
            baseline = HERE.parent/'reward_diagnostics_fixtures'
            hashes = json.loads((baseline/'baseline-source-sha256.json').read_text())
            for name, expected in hashes.items():
                if name != 'flux/curriculum_worker.py':
                    self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), expected, name)
            original_worker = (baseline/'curriculum_worker_157.txt').read_text()
        else:
            for f in before.rglob('*'):
                if f.is_file() and '__pycache__' not in f.parts and f.name != 'curriculum_worker.py':
                    self.assertEqual(f.read_bytes(), (ROOT/f.relative_to(before)).read_bytes(), str(f))
            original_worker = (before/'flux/curriculum_worker.py').read_text()
        s = (ROOT/'flux/curriculum_worker.py').read_text()
        for line in ("from reward_diagnostics import install_reward_diagnostics\n",
                     '    reward_probe=install_reward_diagnostics(wrapped,env,curriculum,event)\n',
                     '            if self.completed%10==0 or (self.phase==\'smoke\' and self.completed==SMOKE_UPDATES):\n                reward_probe.safe_flush(self.completed)\n',
                     '        reward_probe.active=False\n', '        reward_probe.begin(phase)\n',
                     '    reward_probe.safe_flush(runner.completed,final=True)\n', '    reward_probe.active=False\n',
                     "            'training_diagnostics':reward_probe.safe_export(),\n"):
            self.assertIn(line, s)
            s = s.replace(line, '', 1)
        self.assertEqual(s, original_worker)

    def test_all_sources_compile(self):
        for f in [ROOT/'ppo_entry.py', *list((ROOT/'flux').glob('*.py'))]:
            compile(f.read_bytes(), str(f), 'exec')


if __name__ == '__main__':
    unittest.main()