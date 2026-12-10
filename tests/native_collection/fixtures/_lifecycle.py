"""CPU boundary regressions using real vendor PPO/storage/runner method ASTs.

Isaac is replaced by a deliberately lazy, mutable-cache fake environment. This
is a code regression, NOT simulator validation or a trained-model experiment.
Only imports/runner construction/logging are bypassed; PPO.act/process/returns/
update, RolloutStorage, ActorCritic, runner.learn and pilot.evaluate execute
their actual source. No GPU, Flux, network, model provider or W&B calls.
"""
import ast
from collections import deque
import contextlib
import copy
import hashlib
import io
from itertools import chain
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest

import torch

R = Path(__file__).resolve().parent
BASE = Path(__file__).resolve().parents[3]
FLUX = BASE / 'flux'
VENDOR = BASE / 'rsl_rl_lib/rsl_rl'
sys.path.insert(0, str(FLUX))
import feet_safety
import runtime_diagnostics


def parsed(path):
    return ast.parse(path.read_text())


def named(tree, name):
    return copy.deepcopy(next(n for n in tree.body if getattr(n, 'name', None) == name))


def compile_nodes(nodes, scope, path):
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(module, str(path), 'exec'), scope)


def collection_context(node, to):
    matches = [i.context_expr for n in ast.walk(node) if isinstance(n, ast.With)
               for i in n.items if isinstance(i.context_expr, ast.Call)
               and ast.unparse(i.context_expr.func) == 'torch.no_grad']
    assert len(matches) == 1, 'Unexpected source: do not silently normalize new contexts'
    matches[0].func.attr = to
    return node


def vendor_code(old_rollout=False):
    scope = dict(torch=torch, nn=torch.nn, optim=torch.optim, chain=chain,
                 Normal=torch.distributions.Normal, deque=deque, time=time)
    utils = VENDOR / 'utils/utils.py'
    compile_nodes([named(parsed(utils), 'resolve_nn_activation'),
                   named(parsed(utils), 'split_and_pad_trajectories')], scope, utils)
    for relative, name in [('modules/actor_critic.py', 'ActorCritic'),
                           ('storage/rollout_storage.py', 'RolloutStorage'),
                           ('algorithms/ppo.py', 'PPO')]:
        path = VENDOR / relative
        compile_nodes([named(parsed(path), name)], scope, path)
    path = VENDOR / 'runners/on_policy_runner.py'
    runner_node = named(parsed(path), 'OnPolicyRunner')
    methods = [copy.deepcopy(n) for n in runner_node.body
               if isinstance(n, ast.FunctionDef) and n.name in ['learn', 'train_mode', 'eval_mode']]
    if old_rollout:
        collection_context(next(n for n in methods if n.name == 'learn'), 'inference_mode')
    runner_node.body = methods
    compile_nodes([runner_node], scope, path)
    return scope


class LazyCacheEnv:
    """Reproduces a cached tensor materialized during step and written by reset."""
    num_envs = 4
    num_actions = 31
    max_episode_length = 100
    device = 'cpu'
    step_dt = 4.5  # Only four synthetic steps per 18-second evaluation.

    def __init__(self):
        self.root_state = None
        self.reset_calls = 0
        self.step_calls = 0
        self.collection_modes = []
        self.command = NS(vel_command_b=torch.zeros((self.num_envs, 3)),
                          time_left=torch.zeros(self.num_envs))
        self.command.reset = lambda: self.command.vel_command_b.zero_()
        self.command_manager = NS(get_term=lambda name: self.command)
        self.original_events = ['synthetic interval event']
        self.event_manager = NS(_mode_term_cfgs={'interval': self.original_events})
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.scene = {'feet_pair': NS(data=NS(force_matrix_w=torch.zeros((self.num_envs, 1, 1, 3))))}
        self.scene = Scene(self.scene, env_origins=torch.zeros((self.num_envs, 3)))
        self.robot = NS(data=NS(root_lin_vel_b=torch.ones((self.num_envs, 3)),
                               projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(self.num_envs, 1),
                               root_pos_w=torch.ones((self.num_envs, 3))))

    def seed(self, seed):
        self.last_seed = seed

    def reset(self):
        self.reset_calls += 1
        if self.root_state is not None:
            ids = torch.arange(self.num_envs)
            self.root_state[ids, :7] = torch.zeros((self.num_envs, 7)).clone()
        return self.get_observations()

    def get_observations(self):
        obs = torch.zeros((self.num_envs, 510))
        if self.root_state is not None:
            obs[:, :13] = self.root_state
        return obs, {'observations': {}}

    def step(self, actions):
        self.collection_modes.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        self.step_calls += 1
        self.root_state = torch.cat((actions[:, :7].clone(), actions[:, 7:13].clone()), dim=-1)
        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        # Exercise an in-step automatic reset as well as the external reset.
        if self.step_calls % 3 == 0:
            dones[0] = True
            self.root_state[0, :7] = 0
        obs, extra = self.get_observations()
        rewards = 1.0 - actions.square().sum(-1) * 0.001
        return obs, rewards, dones, extra


class Scene(dict):
    def __init__(self, data, **kw):
        super().__init__(data)
        self.__dict__.update(kw)


def fixture(old_rollout=False, old_evaluation=False):
    code = vendor_code(old_rollout)
    torch.manual_seed(7)
    with contextlib.redirect_stdout(io.StringIO()):
        policy = code['ActorCritic'](510, 510, 31, actor_hidden_dims=[16], critic_hidden_dims=[16])
    alg = code['PPO'](policy, learning_rate=1e-5, num_learning_epochs=2, num_mini_batches=2,
                      schedule='adaptive', desired_kl=0.01)
    alg.init_storage('rl', 4, 4, [510], [510], [31])
    runner = object.__new__(code['OnPolicyRunner'])
    env = LazyCacheEnv()
    runner.__dict__.update(env=env, alg=alg, cfg={'entropy_decay': False}, log_dir=None,
                           writer=None, training_type='rl', device='cpu',
                           privileged_obs_type=None, empirical_normalization=False,
                           obs_normalizer=torch.nn.Identity(), num_steps_per_env=4,
                           current_learning_iteration=10500, is_distributed=False,
                           disable_logs=True)
    initial = {k: v.clone() for k, v in policy.state_dict().items()}
    losses, update_modes = [], []
    original_update = alg.update

    def checked_update():
        update_modes.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        row = original_update()
        losses.append(row)
        return row

    alg.update = checked_update
    records = []
    emit = lambda name, **kw: records.append({'event': name, **kw})
    scope = dict(runner=runner, wrapped=env, env=env, robot=env.robot,
                 torch=torch, time=time, json=json, event=emit,
                 args=NS(worker_deadline=time.time()+2400, num_envs=4),
                 OUT=Path(tempfile.mkdtemp(prefix='no-grad-lifecycle-')),
                 _diagnostics=runtime_diagnostics.RuntimeDiagnostics(emit),
                 capture_active_exception=runtime_diagnostics.capture_active_exception,
                 safety=NS(pair_force_cost=feet_safety.pair_force_cost,
                           geometry=lambda env: (None, None, torch.ones(env.num_envs))))
    evaluate = named(parsed(FLUX / 'pilot.py'), 'evaluate')
    if old_evaluation:
        collection_context(evaluate, 'inference_mode')
    compile_nodes([evaluate], scope, FLUX / 'pilot.py')
    return NS(runner=runner, env=env, policy=policy, initial=initial,
              losses=losses, update_modes=update_modes, records=records,
              evaluate=scope['evaluate'])


class NoGradLifecycleTests(unittest.TestCase):
    def test_original_evaluation_reproduces_second_speed_reset_error(self):
        f = fixture(old_evaluation=True)
        with self.assertRaisesRegex(RuntimeError, 'Inplace update to inference tensor outside InferenceMode'):
            f.evaluate('baseline10500')
        self.assertEqual(f.env.reset_calls, 2)
        self.assertEqual(len([r for r in f.records if r['event'] == 'evaluation_completed']), 1)
        self.assertIs(f.env.event_manager._mode_term_cfgs['interval'], f.env.original_events)

    def test_fixing_only_evaluation_leaves_post_rollout_reset_broken(self):
        f = fixture(old_rollout=True)
        self.assertEqual(len(f.evaluate('baseline10500')), 3)
        f.env.reset()
        torch.manual_seed(42)
        f.runner.learn(1, init_at_random_ep_len=True)
        self.assertEqual(len(f.losses), 1)
        with self.assertRaisesRegex(RuntimeError, 'Inplace update to inference tensor outside InferenceMode'):
            f.evaluate('finetuned')

    def test_fixed_full_lifecycle_keeps_update_gradients_and_writable_cache(self):
        f = fixture()
        self.assertEqual(len(f.evaluate('baseline10500')), 3)
        self.assertTrue(all(torch.equal(v, f.initial[k]) for k, v in f.policy.state_dict().items()))
        torch.manual_seed(42)
        f.env.seed(42)
        f.env.reset()
        f.env.command.reset()
        f.runner.learn(2, init_at_random_ep_len=True)
        self.assertEqual(len(f.losses), 2)
        self.assertTrue(any(not torch.equal(v, f.initial[k]) for k, v in f.policy.state_dict().items()))
        self.assertTrue(all(torch.isfinite(v).all() for v in f.policy.state_dict().values()))
        self.assertEqual(f.update_modes, [(True, False), (True, False)])
        before_eval = {k: v.clone() for k, v in f.policy.state_dict().items()}
        self.assertEqual(len(f.evaluate('finetuned')), 3)
        self.assertTrue(all(torch.equal(v, before_eval[k]) for k, v in f.policy.state_dict().items()))
        self.assertEqual(f.env.reset_calls, 7)
        self.assertTrue(all(m == (False, False) for m in f.env.collection_modes))
        self.assertFalse(f.env.root_state.is_inference())
        f.env.reset()
        self.assertIs(f.env.event_manager._mode_term_cfgs['interval'], f.env.original_events)

    def test_original_and_fixed_rollout_have_identical_cpu_ppo_updates(self):
        outcomes = []
        for old in [True, False]:
            f = fixture(old_rollout=old)
            torch.manual_seed(42)
            f.runner.learn(2, init_at_random_ep_len=True)
            outcomes.append(({k: v.clone() for k, v in f.policy.state_dict().items()},
                             f.losses, [p.grad.clone() for p in f.policy.parameters()]))
        old, fixed = outcomes
        self.assertEqual(old[1], fixed[1])
        self.assertTrue(all(torch.equal(v, fixed[0][k]) for k, v in old[0].items()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(old[2], fixed[2], strict=True)))

    def test_runner_only_change_is_one_rollout_context(self):
        path = VENDOR / 'runners/on_policy_runner.py'
        restored = collection_context(parsed(path), 'inference_mode')
        # Pinned full-AST hash from the same original git revision above;
        # preserve the exact comparison without requiring repository history.
        self.assertEqual(hashlib.sha256(ast.dump(restored, include_attributes=False).encode()).hexdigest(),
                         '10fd72548f5e4d0840dab597a385bbe6297b93e9461ee3694987b52c9f54f22e')

    def test_candidate_source_parses_as_python310(self):
        for path in [FLUX / 'pilot.py', VENDOR / 'runners/on_policy_runner.py']:
            ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)