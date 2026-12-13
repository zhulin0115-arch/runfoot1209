import inspect,types,unittest
import torch
from pair_probe import run_pair_probe
import pair_probe,feet_safety,frozen_worker

class ProbeTests(unittest.TestCase):
    def setup_fake(self,force=2.):
        calls=[];matrix=torch.zeros(2,1,1,3)
        sensor=types.SimpleNamespace(data=types.SimpleNamespace(force_matrix_w=matrix))
        def sensor_update(dt,**kw):
            calls.append(('sensor',dt,kw));sensor.data.force_matrix_w[:,0,0,0]=force
        sensor.update=sensor_update
        class Scene(dict):
            env_origins=torch.zeros(2,3)
            def write_data_to_sim(self):calls.append(('write',))
            def update(self,dt):calls.append(('scene_update',dt))
        scene=Scene(feet_pair=sensor)
        robot=types.SimpleNamespace(data=types.SimpleNamespace(default_root_state=torch.zeros(2,13),default_joint_pos=torch.zeros(2,4)))
        robot.find_joints=lambda *a,**kw:([1,2],['left','right'])
        def root_write(x,**kw):calls.append(('root',x.clone(),kw))
        def joints_write(x,v,**kw):calls.append(('joints',x.clone(),v.clone(),kw))
        def target_write(x,**kw):calls.append(('target',x.clone(),kw))
        robot.write_root_state_to_sim=root_write;robot.write_joint_state_to_sim=joints_write;robot.set_joint_position_target=target_write
        sim=types.SimpleNamespace(step=lambda **kw:calls.append(('step',kw)))
        env=types.SimpleNamespace(scene=scene,sim=sim,device='cpu',num_envs=2)
        return env,robot,calls
    def test_joint_target_and_force_refresh_in_original_order(self):
        env,robot,calls=self.setup_fake()
        r=run_pair_probe(env,robot,feet_safety,.002,lambda:None)
        self.assertEqual([x[0] for x in calls],['root','joints','target','write','step','scene_update','sensor'])
        self.assertEqual(calls[-1],('sensor',.002,{'force_recompute':True}))
        self.assertEqual(calls[4],('step',{'render':False}));self.assertEqual(r['steps'],1)
    def test_matching_written_joint_state_and_target(self):
        env,robot,calls=self.setup_fake();run_pair_probe(env,robot,feet_safety,.002,lambda:None)
        self.assertTrue(torch.equal(calls[1][1],calls[2][1]))
        self.assertEqual(calls[0][1][0,2].item(),torch.tensor(.3).item())
    def test_probe_only_addresses_env_zero(self):
        env,robot,calls=self.setup_fake();run_pair_probe(env,robot,feet_safety,.002,lambda:None)
        for index in (0,1,2):self.assertEqual(calls[index][-1]['env_ids'].tolist(),[0])
    def test_no_contact_fails_after_bounded_61_steps(self):
        env,robot,calls=self.setup_fake(force=0.)
        with self.assertRaisesRegex(RuntimeError,'positive control failed'):run_pair_probe(env,robot,feet_safety,.002,lambda:None)
        self.assertEqual(sum(x[0]=='sensor' for x in calls),61)
    def test_exact_threshold_is_not_positive_control(self):
        env,robot,_=self.setup_fake(force=1.)
        with self.assertRaises(RuntimeError):run_pair_probe(env,robot,feet_safety,.002,lambda:None)
    def test_nonfinite_force_fails_not_silently_ignored(self):
        env,robot,_=self.setup_fake(force=float('nan'))
        with self.assertRaisesRegex(RuntimeError,'Nonfinite'):run_pair_probe(env,robot,feet_safety,.002,lambda:None)
    def test_ambiguous_hips_fail_before_simulation(self):
        env,robot,calls=self.setup_fake();robot.find_joints=lambda *a,**k:([1,1],[])
        with self.assertRaises(RuntimeError):run_pair_probe(env,robot,feet_safety,.002,lambda:None)
        self.assertFalse(calls)
    def test_budget_reserve_error_preserved_before_step(self):
        env,robot,calls=self.setup_fake()
        def reserve():raise TimeoutError('reserve reached')
        with self.assertRaises(TimeoutError):run_pair_probe(env,robot,feet_safety,.002,reserve)
        self.assertFalse(calls)
    def test_invalid_timestep_rejected(self):
        env,robot,_=self.setup_fake()
        for dt in (0.,-1.,float('nan')):
            with self.assertRaises(RuntimeError):run_pair_probe(env,robot,feet_safety,dt,lambda:None)
    def test_worker_uses_shared_probe_not_old_inline_copy(self):
        source=inspect.getsource(frozen_worker)
        self.assertIn('run_pair_probe(env,robot,safety,cfg.sim.dt,reserve)',source)
        self.assertNotIn('env.scene.update(env.physics_dt)',source)
        self.assertNotIn('isaaclab',inspect.getsource(pair_probe))

if __name__=='__main__':unittest.main(verbosity=2)