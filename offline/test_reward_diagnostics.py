"""CPU-only tests, actual wrapper methods and actual vendorPPO. No remote jobs."""
import ast,copy,hashlib,importlib.util,io,json,sys,types,unittest
from pathlib import Path
import torch
R=Path('/workspace/flux-review')
HERE=Path(__file__).resolve()
ROOT=HERE.parents[1] if HERE.parent.name=='offline' else R/'diagnostics-only-11432'
BASE=R/'v2/baseline' if (R/'v2/baseline').is_dir() else ROOT
REFERENCE=ROOT/'offline/diagnostics_reference_worker.txt'
sys.path.insert(0,str(ROOT/'flux'))
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
diag=load('tested_reward_diagnostics',ROOT/'flux/reward_diagnostics.py')
cc=load('tested_command_curriculum',ROOT/'flux/command_curriculum.py')
guard=load('tested_ppo_guard',ROOT/'flux/ppo_update_guard.py')
integrity=load('tested_integrity',ROOT/'flux/rollout_integrity.py')
tree=ast.parse((BASE/'scripts/rsl_rl/wrappers.py').read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LimxDrlEnvWrapper')
methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('step','reset_idx')]
ns={'torch':torch};exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+methods,type_ignores=[])),'exact-native-wrapper','exec'),ns)
sys.path.insert(0,str(BASE/'rsl_rl_lib'))
try:import git
except ModuleNotFoundError:sys.modules['git']=types.SimpleNamespace(Repo=lambda *a,**k:None)
from rsl_rl.modules import ActorCritic
from rsl_rl.algorithms import PPO
torch.set_num_threads(2)

class RewardManager:
    active_terms=['track','cost']
    def __init__(self,env):self.env=env;self._step_reward=torch.zeros(env.num_envs,2);self.calls=0
    def compute(self,dt):
        self.calls+=1;self._step_reward=self.env.next_terms.clone()
        return self._step_reward.sum(1)*dt

class TerminationManager:
    active_terms=['base_contact','bad_orientation','time_out']
    def __init__(self,env):self.env=env;self.masks=torch.zeros(env.num_envs,3,dtype=torch.bool)
    def get_term_cfg(self,n):return types.SimpleNamespace(time_out=n=='time_out')
    def get_term(self,n):return self.masks[:,self.active_terms.index(n)]
    def compute(self):
        self.masks=self.env.next_causes.clone();self.terminated=self.masks[:,:2].any(1);self.time_outs=self.masks[:,2].clone()
        return self.terminated|self.time_outs

def fixture(n=4,instrument=True,terms=None,causes=None):
    env=types.SimpleNamespace(num_envs=n,device='cpu',step_dt=.01,episode_length_buf=torch.zeros(n,dtype=torch.long),cfg=types.SimpleNamespace(is_finite_horizon=False))
    env.unwrapped=env;env.reward_manager=RewardManager(env);env.termination_manager=TerminationManager(env)
    env.next_terms=torch.tensor(terms,dtype=torch.float32) if terms is not None else torch.tensor([[2.,-1.]]*n)
    env.next_causes=torch.tensor(causes,dtype=torch.bool) if causes is not None else torch.zeros(n,3,dtype=torch.bool)
    env.steps=0;env.data_cache=types.SimpleNamespace(reset=lambda ids:None)
    def native_step(actions):
        env.steps+=1;done=env.termination_manager.compute();raw=env.reward_manager.compute(env.step_dt)
        terminal=env.termination_manager.terminated.clone();timeout=env.termination_manager.time_outs.clone()
        obs={'policy':actions.detach().clone()*.1,'critic':torch.zeros(n,3)}
        env.episode_length_buf+=1;env.episode_length_buf[done]=0
        # Simulate manager.reset clearing ephemeral buffers before env.step returns.
        env.reward_manager._step_reward[done]=0;env.termination_manager.masks[done]=False
        return obs,raw,terminal,timeout,{}
    env.step=native_step
    wrapper=types.SimpleNamespace(env=env,unwrapped=env,obs_hist=torch.zeros(n,10),num_obs=2,num_obs_hist=5,clip_reward=100.)
    wrapper.reset_idx=types.MethodType(ns['reset_idx'],wrapper);wrapper.step=types.MethodType(ns['step'],wrapper)
    cur=types.SimpleNamespace(cohort=torch.zeros(n,dtype=torch.long),ramp_stop=torch.zeros(n,dtype=torch.bool),command=types.SimpleNamespace(vel_command_b=torch.zeros(n,3)))
    cur.command.vel_command_b[:,0]=2.5
    events=[];probe=diag.install_reward_diagnostics(wrapper,env,cur,lambda name,**kw:events.append({'event':name,**kw})) if instrument else None
    if probe:probe.begin('formal')
    return wrapper,env,cur,probe,events

def equal_tree(test,a,b):
    if isinstance(a,torch.Tensor):test.assertTrue(torch.equal(a,b));return
    if isinstance(a,dict):
        test.assertEqual(a.keys(),b.keys())
        for k in a:equal_tree(test,a[k],b[k])
    elif isinstance(a,(list,tuple)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):equal_tree(test,x,y)
    else:test.assertEqual(a,b)

class DiagnosticTests(unittest.TestCase):
    def test_original_wrapper_outputs_identical(self):
        a=fixture(instrument=False);b=fixture(instrument=True)
        for _ in range(3):equal_tree(self,a[0].step(torch.ones(4,2)),b[0].step(torch.ones(4,2)))
    def test_negative_and_upper_clipping_observed_not_changed(self):
        w,e,c,p,v=fixture(terms=[[-300,0],[-100,0],[100,0],[20000,0]])
        result=w.step(torch.zeros(4,2));self.assertEqual(result[1].tolist(),[0,0,1,100])
        self.assertEqual(float(p.stats[:,3].sum()),2);self.assertEqual(float(p.stats[:,4].sum()),1)
        self.assertAlmostEqual(float(p.stats[:,1].sum()),197.,places=5)
    def test_captures_components_before_reset(self):
        w,e,c,p,v=fixture(causes=[[1,0,0],[0,0,0],[0,0,0],[0,0,0]])
        w.step(torch.zeros(4,2));self.assertEqual(p.term_valid_samples,4)
        self.assertAlmostEqual(float(p.components.sum()),.04,places=7)
        self.assertEqual(float(p.causes[:,0].sum()),1)
    def test_non_timeout_vs_timeout_and_overlap(self):
        w,e,c,p,v=fixture(causes=[[1,0,0],[1,1,0],[1,0,1],[0,0,0]])
        w.step(torch.zeros(4,2));self.assertEqual(float(p.stats[:,5].sum()),2)
        self.assertEqual(float(p.stats[:,6].sum()),1);self.assertEqual(float(p.stats[:,9].sum()),3)
        self.assertEqual(p.causes.sum(0).tolist(),[3.,1.,1.]);self.assertEqual(int(p.initial_alive.sum()),1)
    def test_rng_untouched_by_diagnostics(self):
        w,e,c,p,v=fixture();old=torch.get_rng_state().clone();w.step(torch.zeros(4,2));p.safe_flush(1)
        self.assertTrue(torch.equal(old,torch.get_rng_state()))
    def test_reward_functions_not_reexecuted(self):
        w,e,c,p,v=fixture();w.step(torch.zeros(4,2));self.assertEqual(e.reward_manager.calls,1)
    def test_bad_component_cache_marked_unavailable(self):
        w,e,c,p,v=fixture();original=e.reward_manager.compute
        # install outer compute mutator only to test incorrect cached-term adapter.
        def poison(raw):p.pending['terms']=torch.ones(4,2)*123
        old=p.capture_reward
        def capture(raw):old(raw);poison(raw)
        p.capture_reward=capture;w.step(torch.zeros(4,2))
        self.assertTrue(p.enabled);self.assertEqual(p.term_unavailable_samples,4);self.assertEqual(p.term_valid_samples,0)
    def test_weighted_step_cache_auto_detected(self):
        w,e,c,p,v=fixture();old=p.capture_reward
        def capture(raw):old(raw);p.pending['terms']*=e.step_dt
        p.capture_reward=capture;w.step(torch.zeros(4,2));self.assertEqual(p.term_unit,'weighted_step')
    def test_zero_reward_does_not_guess_cache_units(self):
        w,e,c,p,v=fixture(terms=[[0,0]]*4);w.step(torch.zeros(4,2));self.assertIsNone(p.term_unit)
        self.assertEqual(p.term_unavailable_samples,4)
    def test_observer_failure_does_not_change_wrapper_output(self):
        a=fixture(instrument=False);b=fixture();b[3].capture_reward=lambda raw:(_ for _ in ()).throw(ValueError('probe only'))
        equal_tree(self,a[0].step(torch.ones(4,2)),b[0].step(torch.ones(4,2)))
        self.assertFalse(b[3].enabled);self.assertEqual(b[4][-1]['event'],'training_diagnostics_disabled')
    def test_stages_separate_and_history_preserved(self):
        w,e,c,p,v=fixture();w.step(torch.zeros(4,2));p.safe_flush(1);old=len(p.history)
        p.begin('smoke');self.assertEqual(float(p.stats.sum()),0);self.assertEqual(len(p.history),old)
    def test_cumulative_flush_not_additive_duplicate_samples(self):
        w,e,c,p,v=fixture();w.step(torch.zeros(4,2));p.safe_flush(1);p.safe_flush(1,final=True)
        rows=[x for x in v if x['event']=='training_diagnostic_status'];self.assertEqual([x['env_steps'] for x in rows],[4,4])
        self.assertTrue(all(x['cumulative'] for x in rows))
    def test_initial_survival_not_revived_after_reset(self):
        w,e,c,p,v=fixture(causes=[[1,0,0]]+[[0,0,0]]*3);w.step(torch.zeros(4,2))
        e.next_causes.zero_();w.step(torch.zeros(4,2));self.assertEqual(int(p.initial_alive.sum()),3)
    def test_phase_boundaries(self):
        t=torch.tensor([5.99,6,9.99,10,13.99,14,3.99,4,9,14])
        cohort=torch.tensor([0,0,1,1,1,1,2,2,2,2]);ramp=torch.tensor([0,0,0,0,1,1,0,0,0,0],dtype=torch.bool)
        self.assertEqual(diag.phase_ids(t,cohort,ramp).tolist(),[0,1,3,4,8,9,10,11,12,13])
    def test_unknown_cohort_is_explicit(self):
        self.assertEqual(diag.phase_ids(torch.tensor([1.]),torch.tensor([99]),torch.tensor([False])).item(),14)
    def test_stop_cohort_not_all_counted_as_braking(self):
        w,e,c,p,v=fixture();c.cohort.fill_(1)
        e.episode_length_buf.fill_(700);w.step(torch.zeros(4,2))
        e.episode_length_buf.fill_(1100);w.step(torch.zeros(4,2))
        self.assertEqual(p.stats[3,0].item(),4);self.assertEqual(p.stats[4,0].item(),4)
    def test_no_complete_chain_from_isolated_phase_exposure(self):
        w,e,c,p,v=fixture()
        for cohort,t,vx,wz in [(0,700,2.5,0),(1,1100,0,0),(1,1500,0,0),(2,500,.2,.25),(2,1000,.2,-.25),(2,1500,0,0)]:
            # Force a reset before each isolated phase: never one complete trajectory.
            p.chain.zero_();c.cohort.fill_(cohort);e.episode_length_buf.fill_(t)
            c.command.vel_command_b[:]=torch.tensor([vx,0,wz]);w.step(torch.zeros(4,2))
        self.assertEqual(p.chain_completed,0)
    def test_ordered_command_chain_and_terminal_exclusion(self):
        w,e,c,p,v=fixture()
        for cohort,t,vx,wz in [(0,700,2.5,0),(1,1100,0,0),(1,1500,0,0),(2,500,.2,.25),(2,1000,.2,-.25),(2,1500,0,0)]:
            c.cohort.fill_(cohort);e.episode_length_buf.fill_(t)
            c.command.vel_command_b[:]=torch.tensor([vx,0,wz]);w.step(torch.zeros(4,2))
        self.assertEqual(p.chain_completed,4)
        w.step(torch.zeros(4,2));self.assertEqual(p.chain_completed,4)
    def test_low_speed_hold_does_not_count_as_fast_walk(self):
        w,e,c,p,v=fixture();e.episode_length_buf.fill_(700);c.command.vel_command_b[:,0]=1.
        w.step(torch.zeros(4,2));self.assertEqual(p.chain.tolist(),[0]*4)
    def test_terminal_on_last_chain_phase_is_not_completed(self):
        w,e,c,p,v=fixture();p.chain.fill_(5);c.cohort.fill_(2);e.episode_length_buf.fill_(1500)
        c.command.vel_command_b.zero_();e.next_causes[:,0]=True;w.step(torch.zeros(4,2))
        self.assertEqual(p.chain_completed,0);self.assertEqual(p.chain.tolist(),[0]*4)
    def test_events_json_and_weights_only_roundtrip(self):
        w,e,c,p,v=fixture();w.step(torch.zeros(4,2));p.safe_flush(1)
        self.assertTrue(all(len(json.dumps(x))<4500 for x in v));json.dumps(v,allow_nan=False)
        f=io.BytesIO();torch.save({'diagnostics':p.history},f);f.seek(0)
        self.assertEqual(torch.load(f,weights_only=True)['diagnostics'],p.history)
    def test_bootstrap_rewards_and_command_files_unchanged(self):
        expected=json.loads((ROOT/'offline/diagnostics_unchanged_sha256.json').read_text())
        for name,sha in expected.items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),sha)
    def test_worker_only_diagnostic_additions(self):
        before=ast.parse(REFERENCE.read_text())
        after=ast.parse((ROOT/'flux/curriculum_worker.py').read_text())
        def rewards(tree):return sorted(ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='RewardTermCfg')
        self.assertEqual(rewards(before),rewards(after))
        for p in (ROOT/'flux').glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    def test_worker_training_ast_identical_after_removing_only_probe_wiring(self):
        before=ast.parse(REFERENCE.read_text())
        after=ast.parse((ROOT/'flux/curriculum_worker.py').read_text())
        class StripProbe(ast.NodeTransformer):
            def visit_ImportFrom(self,node):return None if node.module=='reward_diagnostics' else node
            def visit_Assign(self,node):
                if any(isinstance(t,ast.Name) and t.id=='reward_probe' or isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name) and t.value.id=='reward_probe' for t in node.targets):return None
                return self.generic_visit(node)
            def visit_Expr(self,node):
                f=node.value.func if isinstance(node.value,ast.Call) else None
                if isinstance(f,ast.Attribute) and isinstance(f.value,ast.Name) and f.value.id=='reward_probe':return None
                return self.generic_visit(node)
            def visit_If(self,node):
                node=self.generic_visit(node)
                return None if not node.body and not node.orelse else node
            def visit_Dict(self,node):
                pairs=[(k,v) for k,v in zip(node.keys,node.values) if not isinstance(k,ast.Constant) or k.value!='training_diagnostics']
                node.keys=[k for k,v in pairs];node.values=[v for k,v in pairs];return self.generic_visit(node)
        self.assertEqual(ast.dump(before),ast.dump(StripProbe().visit(after)))
    def test_two_actual_ppo_updates_bitwise_identical(self):
        def run(enabled):
            torch.manual_seed(443)
            w,e,c,p,v=fixture(instrument=enabled)
            policy=ActorCritic(10,3,2,actor_hidden_dims=[8],critic_hidden_dims=[8],activation='elu',init_noise_std=.2)
            a=PPO(policy,device='cpu',learning_rate=5e-6,schedule='fixed',num_learning_epochs=10,num_mini_batches=4)
            a.init_storage('rl',4,4,[10],[3],[2]);guard.install_update_guard(a,lambda *a,**k:None,'test',expected_learning_rate=5e-6)
            # Native reset mutates history; snapshot fix must remain active for both paths.
            out=ROOT/'logs/diagnostics_cpu_test';out.mkdir(parents=True,exist_ok=True)
            integrity.install_rollout_integrity(a,lambda *a,**k:None,'test',out,snapshot=True)
            obs=w.obs_hist;losses=[]
            for update in range(2):
                with torch.no_grad():
                    for j in range(4):
                        e.next_causes.zero_();e.next_causes[0,0]=(j==2)
                        actions=a.act(obs,torch.zeros(4,3));obs,reward,done,info=w.step(actions)
                        a.process_env_step(reward,done,info)
                    a.compute_returns(torch.zeros(4,3))
                losses.append(a.update())
                if p:p.safe_flush(update+1)
            return copy.deepcopy(policy.state_dict()),copy.deepcopy(a.optimizer.state_dict()),losses,torch.get_rng_state()
        equal_tree(self,run(False),run(True))

if __name__=='__main__':unittest.main()
