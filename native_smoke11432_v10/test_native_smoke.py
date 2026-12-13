import inspect,time,types,unittest
from unittest.mock import patch
import torch
import native_smoke_loop as s
import frozen_worker,task_entry

class FakeEnv:
    def __init__(self):
        self.num_envs=16;self.step_dt=.01;self.terms=types.SimpleNamespace(
            terminated=torch.zeros(16,dtype=torch.bool),time_outs=torch.zeros(16,dtype=torch.bool),compute=lambda:None)
        self.termination_manager=self.terms
        self.term=types.SimpleNamespace(_update_command=lambda:None,vel_command_b=torch.zeros(16,3),
            time_left=torch.ones(16),is_heading_env=torch.zeros(16,dtype=torch.bool),is_standing_env=torch.zeros(16,dtype=torch.bool))
        self.command_manager=types.SimpleNamespace(get_term=lambda n:self.term,compute=lambda:self.term._update_command())
        self.observation_manager=types.SimpleNamespace(compute=lambda:{'policy':torch.zeros(16,102),'critic':torch.zeros(16,167)})
    def seed(self,x):pass
    def _reset_idx(self):pass
    def step(self,actions):
        self.termination_manager.compute()
        self._reset_idx()
        self.command_manager.compute()
        return self.observation_manager.compute()

class SmokeTests(unittest.TestCase):
    def fixture(self):
        env=FakeEnv()
        wrapped=types.SimpleNamespace(unwrapped=env,num_envs=16,num_actions=31,num_obs=102,num_obs_hist=5,obs_hist=torch.zeros(16,510))
        wrapped.reset=lambda:wrapped.obs_hist.zero_()
        def step(action):
            obs=env.step(action);wrapped.obs_hist=torch.cat((obs['policy'],wrapped.obs_hist[:,:408]),dim=1)
            return wrapped.obs_hist,None,None,None
        wrapped.step=step
        robot=types.SimpleNamespace(data=types.SimpleNamespace(root_quat_w=torch.tensor([[1.,0.,0.,0.]]).repeat(16,1),
            root_pos_w=torch.zeros(16,3),root_lin_vel_b=torch.zeros(16,3)))
        runner=types.SimpleNamespace(eval_mode=lambda:None,alg=types.SimpleNamespace(policy=types.SimpleNamespace(act_inference=lambda obs:torch.zeros(16,31))))
        return dict(runner=runner,wrapped=wrapped,env=env,robot=robot,safety=None,speed=2.5,slew_limited=False,
            deadline=time.time()+60,pair_sensor_positive_control_verified=True)
    def test_both_variants_exact50_steps_no_quality_metrics(self):
        for limited in (False,True):
            kw=self.fixture();kw['slew_limited']=limited
            with patch.object(s,'native_state',return_value=torch.zeros(16,10)):r=s.run_smoke(**kw)
            self.assertEqual(r['summary']['control_steps'],50);self.assertEqual(r['summary']['pre_reset_captures'],50)
            self.assertEqual(r['summary']['observation_updates'],51);self.assertFalse(r['summary']['quality_evaluation'])
            self.assertNotIn('mean_abs_body_vy_mps',r['summary'])
    def test_positive_control_must_pass(self):
        kw=self.fixture();kw['pair_sensor_positive_control_verified']=False
        with self.assertRaisesRegex(RuntimeError,'Positive control'):s.run_smoke(**kw)
    def test_full_scale_cannot_be_accidentally_launched(self):
        kw=self.fixture();kw['env'].num_envs=4096
        with self.assertRaisesRegex(RuntimeError,'dimensions'):s.run_smoke(**kw)
    def test_deadline_fails_without_extra_steps(self):
        kw=self.fixture();kw['deadline']=time.time()
        with self.assertRaises(TimeoutError):s.run_smoke(**kw)
    def test_nonfinite_actions_rejected(self):
        kw=self.fixture();kw['runner'].alg.policy.act_inference=lambda o:torch.full((16,31),float('nan'))
        with self.assertRaisesRegex(RuntimeError,'policy actions'):s.run_smoke(**kw)
    def test_worker_routes_only_to_small_smoke(self):
        source=inspect.getsource(frozen_worker)
        self.assertIn('from native_smoke_loop import SMOKE_CASES as CASES,run_smoke as evaluate_frozen_heading',source)
        self.assertIn('cfg.scene.num_envs=16',source);self.assertIn("'cases':len(CASES)",source)
        self.assertIn("case['id']==args.case_id",source)
        self.assertIn('run_isolated_smoke_cases',inspect.getsource(task_entry))
        self.assertNotIn('cfg.episode_length_s=45.',source)
    def test_parent_has300s_ceiling_and_smoke_receipt(self):
        source=inspect.getsource(task_entry)
        self.assertIn('<=300',source);self.assertIn('receipt.get(\'smoke_only\')',source)
    def test_events_preserved_both_cases(self):
        self.assertEqual(len(s.SMOKE_CASES),2)
        self.assertTrue(all(x['condition']=='configured_interval' for x in s.SMOKE_CASES))

if __name__=='__main__':unittest.main(verbosity=2)