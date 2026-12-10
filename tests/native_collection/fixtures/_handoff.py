"""CPU source-level integration of the actual pilot top-level lifecycle.

Fake lazy-cache environment, 4 envs/510 obs/31 actions and 16-hidden networks.
Execute unchanged pilot evaluate/PilotRunner.log/top-level try/finally, actual
vendor learn/PPO/storage/save, and public pinned CommandTerm reset/_resample.
Runner construction, TensorBoard writer and git snapshot integrations are
bypassed. Only the test harness limits the requested500updates to2tiny updates.
No original checkpoint, GPU, Isaac runtime, publication or network calls.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import time as real_time
import unittest
from types import SimpleNamespace as NS

import torch
import _lifecycle as life
from _command_term import make_term

R=Path(__file__).resolve().parent
REPO=Path(__file__).resolve().parents[3]
PILOT=REPO/'flux/pilot.py'
RUNNER=REPO/'rsl_rl_lib/rsl_rl/runners/on_policy_runner.py'


class Clock:
    def __init__(self): self.now=1_000_000.
    def time(self):
        value=self.now;self.now+=.01
        return value
    strftime=staticmethod(real_time.strftime)
    gmtime=staticmethod(real_time.gmtime)


class RecordingWriter:
    """CPU logger double: records actual native add_scalar calls, no TB installed."""
    def __init__(self): self.scalars=[];self.flushes=0
    def add_scalar(self,key,value,step): self.scalars.append((key,float(value),step))
    def flush(self): self.flushes+=1


def fixture(old_reset=False,old_rollout=False,soft_stop=False,reserve=2400,poison=False):
    f=life.fixture(old_rollout=old_rollout)
    clock=Clock()
    out=Path(tempfile.mkdtemp(prefix='pilot-handoff-cpu-'))
    (out/'train').mkdir()
    checkpoint=out/'toy-input.pt'
    torch.save({'model_state_dict':f.policy.state_dict()},checkpoint)
    before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    term=make_term()
    term.vel_command_b=f.env.command.vel_command_b
    term.time_left=f.env.command.time_left
    f.env.command=term
    term.cfg.resampling_time_range=(10.,10.)
    closed=[];snapshots=[];requested=[]
    def snapshot(logdir,repos):
        snapshots.append((logdir,repos))
        return []
    scope=dict(torch=torch,os=os,json=json,hashlib=hashlib,time=clock,
        OnPolicyRunner=type(f.runner),env=f.env,wrapped=f.env,robot=f.env.robot,
        command=term,args=NS(num_envs=4,worker_deadline=clock.now+reserve),
        OUT=out,checkpoint=checkpoint,before=before,
        _diagnostics=life.runtime_diagnostics.RuntimeDiagnostics(
            lambda name,**kw:f.records.append(dict(event=name,**kw))),
        capture_active_exception=life.runtime_diagnostics.capture_active_exception,
        event=lambda name,**kw:f.records.append(dict(event=name,**kw)),
        safety=NS(pair_force_cost=life.feet_safety.pair_force_cost,
                  geometry=lambda env:(None,None,torch.ones(env.num_envs))),
        raw=NS(close=lambda:closed.append('raw')),app=NS(close=lambda:closed.append('app')))
    tree=ast.parse(PILOT.read_text())
    life.compile_nodes([life.named(tree,'StopPilot'),life.named(tree,'PilotRunner')],scope,PILOT)
    cls=scope['PilotRunner']
    runner=object.__new__(cls)
    runner.__dict__.update(f.runner.__dict__)
    runner.__dict__.update(log_dir=str(out/'train'),writer=NS(),disable_logs=False,
        logger_type='tensorboard',save_interval=50,tot_timesteps=0,tot_time=0.,gpu_world_size=1,
        completed=0,git_status_repos=['CPU-test-no-git-snapshot'])
    runner.writer=RecordingWriter()
    base_node=life.named(ast.parse(RUNNER.read_text()),'OnPolicyRunner')
    log_scope=dict(torch=torch,statistics=statistics,time=clock)
    native_log=next(copy.deepcopy(n) for n in base_node.body
                    if isinstance(n,ast.FunctionDef) and n.name=='log')
    life.compile_nodes([native_log],log_scope,RUNNER)
    type(f.runner).log=log_scope['log']
    save_node=next(copy.deepcopy(n) for n in base_node.body
                   if isinstance(n,ast.FunctionDef) and n.name=='save')
    life.compile_nodes([save_node],scope,RUNNER)
    cls.save=scope['save']
    learn=type(f.runner).learn
    # Optional integrations bypassed explicitly, never changed in production.
    learn.__globals__['os']=os
    learn.__globals__['time']=clock
    learn.__globals__['store_code_state']=snapshot
    original_update=runner.alg.update
    def checked_update():
        row=original_update()
        if poison:
            with torch.no_grad(): next(runner.alg.policy.parameters()).flatten()[0]=float('nan')
        if soft_stop: clock.now+=1501.
        return row
    runner.alg.update=checked_update
    def cpu_limited_learn(num_learning_iterations,init_at_random_ep_len):
        requested.append((num_learning_iterations,init_at_random_ep_len))
        assert num_learning_iterations==500 and init_at_random_ep_len is True
        return learn(runner,2,init_at_random_ep_len=init_at_random_ep_len)
    runner.learn=cpu_limited_learn
    scope['runner']=runner
    life.compile_nodes([life.named(tree,'evaluate')],scope,PILOT)
    top=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.Try)
        and n.body and isinstance(n.body[0],ast.Expr)
        and ast.unparse(n.body[0]).startswith("evaluate('baseline10500')")))
    if old_reset:
        call=next(n for n in ast.walk(top) if isinstance(n,ast.Call)
                  and ast.unparse(n.func)=='command.reset')
        call.args=[]
    def run(): life.compile_nodes([top],scope,PILOT)
    return NS(run=run,runner=runner,env=f.env,policy=f.policy,records=f.records,
              initial=f.initial,losses=f.losses,update_modes=f.update_modes,
              term=term,closed=closed,snapshots=snapshots,requested=requested,
              out=out,checkpoint=checkpoint,before=before)


def events(f,name): return [e for e in f.records if e['event']==name]


class PilotHandoffTests(unittest.TestCase):
    def test_unpatched_top_level_reproduces_005_after_all_baselines(self):
        f=fixture(old_reset=True)
        with self.assertRaisesRegex(TypeError,"object of type 'slice' has no len"):
            f.run()
        self.assertEqual(len(events(f,'evaluation_completed')),3)
        self.assertEqual(events(f,'training_started'),[])
        self.assertEqual(f.losses,[])
        self.assertEqual(f.closed,['raw','app'])

    def test_fixed_top_level_runs_real_updates_log_save_and_final_eval(self):
        f=fixture();f.run()
        self.assertEqual(f.requested,[(500,True)])
        self.assertEqual(f.runner.completed,2)
        self.assertEqual(f.update_modes,[(True,False)]*2)
        self.assertTrue(all(mode==(False,False) for mode in f.env.collection_modes))
        self.assertEqual(len(events(f,'evaluation_completed')),6)
        self.assertEqual(len(events(f,'training_started')),1)
        self.assertEqual(events(f,'training_update_completed')[0]['update'],1)
        rows=[json.loads(line) for line in (f.out/'updates.jsonl').read_text().splitlines()]
        self.assertEqual([r['update'] for r in rows],[1,2])
        self.assertEqual([r['samples'] for r in rows],[16,32])
        self.assertEqual([r['update'] for r in events(f,'training_update_completed')],[1,2])
        self.assertGreaterEqual(f.runner.writer.flushes,2)
        self.assertTrue({'Loss/value_function','Loss/surrogate','Train/mean_reward',
                         'Train/mean_episode_length','Perf/total_fps','Policy/mean_noise_std',
                         'Pilot/reward_scale'}.issubset({v[0] for v in f.runner.writer.scalars}))
        self.assertEqual([r['reward_scale'] for r in rows],[.01,.02])
        self.assertEqual(len(f.snapshots),1)
        saved=torch.load(f.out/'final_checkpoint.pt',map_location='cpu',weights_only=True)
        self.assertTrue(saved['optimizer_state_dict']['state'])
        self.assertTrue(all(torch.equal(v,saved['model_state_dict'][k]) for k,v in f.policy.state_dict().items()))
        self.assertTrue(any(not torch.equal(v,f.initial[k]) for k,v in f.policy.state_dict().items()))
        self.assertEqual(hashlib.sha256(f.checkpoint.read_bytes()).hexdigest(),f.before)
        self.assertEqual(events(f,'pilot_completed')[0]['updates'],2)
        self.assertEqual(f.closed,['raw','app'])
        self.assertTrue(torch.equal(f.term.calls[0],torch.arange(4)))

    def test_real_log_soft_deadline_preserves_one_update_and_saves(self):
        f=fixture(soft_stop=True);f.run()
        self.assertEqual(f.runner.completed,1)
        self.assertEqual(len(f.losses),1)
        self.assertEqual(len(events(f,'training_soft_deadline_reached')),1)
        self.assertTrue((f.out/'latest.pt').is_file())
        self.assertTrue((f.out/'final_checkpoint.pt').is_file())
        self.assertEqual(len(events(f,'evaluation_completed')),6)
        self.assertEqual(events(f,'pilot_completed')[0]['updates'],1)

    def test_short_deadline_aborts_before_any_ppo_update(self):
        f=fixture(reserve=350)
        with self.assertRaisesRegex(RuntimeError,'No meaningful training time left'):
            f.run()
        self.assertEqual(len(events(f,'evaluation_completed')),3)
        self.assertEqual(events(f,'training_started'),[])
        self.assertEqual(f.losses,[])
        self.assertEqual(f.closed,['raw','app'])

    def test_nonfinite_policy_is_rejected_by_actual_log_guard(self):
        f=fixture(poison=True)
        with self.assertRaisesRegex(RuntimeError,'Nonfinite policy after PPO update'):
            f.run()
        self.assertEqual(len(f.losses),1)
        self.assertEqual(events(f,'training_update_completed'),[])
        self.assertFalse((f.out/'final_checkpoint.pt').exists())
        self.assertEqual(f.closed,['raw','app'])

    def test_reset_fix_does_not_hide_old_rollout_context_failure(self):
        f=fixture(old_rollout=True)
        with self.assertRaisesRegex(RuntimeError,'Inplace update to inference tensor outside InferenceMode'):
            f.run()
        self.assertEqual(f.runner.completed,2)
        self.assertEqual(len(events(f,'evaluation_completed')),3)
        self.assertEqual(events(f,'pilot_completed'),[])
        self.assertEqual(f.closed,['raw','app'])


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)