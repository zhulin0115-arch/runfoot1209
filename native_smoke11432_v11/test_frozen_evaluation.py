import inspect
import math
import unittest
from types import SimpleNamespace
import torch
from contact_metrics import ContactMetrics
from heading_only_adapter import HeadingOnlyAdapter
from test_heading_adapter import frame
from pre_reset_telemetry import PreResetTelemetry,FIELDS
from frozen_heading_evaluation import (PreResetHook,verify_native_step_order,
    initial_policy_history,yaw_wxyz,native_state)


def state(n=2):
    s=torch.zeros(n,len(FIELDS),dtype=torch.float64);s[:,1]=2.5
    return s


class TelemetryTests(unittest.TestCase):
    def make(self,n=2,**kw):
        t=PreResetTelemetry(n,.01,**kw);t.initialize(torch.zeros(n,2),torch.zeros(n))
        return t
    def capture(self,t,s,ended=None,timeouts=None,measure=True):
        no=torch.zeros(t.n,dtype=torch.bool)
        t.capture(s,no if ended is None else ended,no if timeouts is None else timeouts,
                  measure=measure,target_speed=2.5)

    def test_ending_contact_and_last_position_retained(self):
        t=self.make();s=state();s[0,0]=5.;s[0,4]=3.;end=torch.tensor([True,False])
        self.capture(t,s,end);s.zero_();self.capture(t,s)
        r=t.result();self.assertEqual(r['summary']['contact_events'],1)
        self.assertEqual(float(r['per_environment']['last_state'][0,4]),3.)
        self.assertEqual(r['per_environment']['samples'].tolist(),[1,2])
        self.assertEqual(r['summary']['endings_on_contact_including_warmup'],1)

    def test_no_reset_episode_contamination(self):
        t=self.make();self.capture(t,state(),torch.tensor([True,False]))
        s=state();s[0,0]=100.;self.capture(t,s)
        self.assertEqual(t.result()['summary']['contact_events'],0)

    def test_warmup_excluded_but_warmup_ending_retained(self):
        t=self.make();s=state();s[:,0]=5.
        self.capture(t,s,torch.tensor([True,False]),measure=False)
        self.capture(t,s);r=t.result()['summary']
        self.assertEqual(r['contact_events'],1);self.assertEqual(r['terminated_without_timeout'],1)
        self.assertAlmostEqual(r['observed_env_seconds'],.01)
        self.assertEqual(r['left_censored_contact_events'],1)

    def test_contact_rate_denominator_and_duration(self):
        t=self.make();s=state();s[0,0]=2.
        self.capture(t,s);self.capture(t,s);r=t.result()['summary']
        self.assertAlmostEqual(r['observed_env_seconds'],.04)
        self.assertAlmostEqual(r['contact_duration_env_seconds'],.02)
        self.assertEqual(r['events_per_1000_env_seconds'],25000.)

    def test_timeout_precedes_overlapping_termination(self):
        t=self.make();mask=torch.tensor([True,False]);self.capture(t,state(),mask,mask)
        r=t.result()['summary'];self.assertEqual(r['timed_out'],1)
        self.assertEqual(r['terminated_without_timeout'],0);self.assertFalse(r['valid'])

    def test_invalid_force_excluded_and_case_invalid(self):
        for bad in (float('nan'),float('inf'),-1.):
            t=self.make();s=state();s[0,0]=bad;self.capture(t,s)
            r=t.result()['summary'];self.assertEqual(r['invalid_samples'],1)
            self.assertAlmostEqual(r['observed_env_seconds'],.01);self.assertFalse(r['valid'])

    def test_invalid_ended_sample_not_silently_reset(self):
        t=self.make();s=state();s[0,3]=float('nan')
        self.capture(t,s,torch.tensor([True,False]));self.assertFalse(bool(t.alive[0]))
        self.assertFalse(t.result()['summary']['valid'])

    def test_missing_observations_break_contact_continuity(self):
        t=self.make();s=state();s[0,0]=2.;self.capture(t,s)
        s[0,0]=float('nan');self.capture(t,s)
        s[0,0]=2.;self.capture(t,s)
        self.assertEqual(t.result()['summary']['contact_events'],2)
        self.assertEqual(t.result()['summary']['left_censored_contact_events'],2)

    def test_trace_is_pre_reset_and_clone_not_alias(self):
        t=self.make();s=state();s[0,0]=8.
        self.capture(t,s,torch.tensor([True,False]));s.zero_()
        r=t.result();self.assertEqual(float(r['trace'][0,0,0]),8.)
        self.assertTrue(bool(r['trace_ended'][0,0]));r['trace'].zero_()
        self.assertEqual(float(t.trace[0,0,0]),8.)

    def test_trace_size_bound_and_overflow(self):
        t=self.make(max_steps=1,trace_envs=1);self.capture(t,state())
        self.assertEqual(tuple(t.result()['trace'].shape),(1,1,len(FIELDS)))
        with self.assertRaises(RuntimeError):self.capture(t,state())

    def test_empty_case_is_unavailable_not_zero(self):
        r=self.make().result()['summary'];self.assertIsNone(r['max_pair_force_N'])
        self.assertIsNone(r['events_per_1000_env_seconds']);self.assertFalse(r['valid'])

    def test_absolute_lateral_metric_includes_ended_env(self):
        t=self.make();s=state();s[0,5]=-10.
        self.capture(t,s,torch.tensor([True,False]))
        self.assertAlmostEqual(t.result()['summary']['max_abs_lateral_p95_m'],9.5)

    def test_lateral_metric_reference_rotation(self):
        t=PreResetTelemetry(1,.01);t.initialize(torch.zeros(1,2),torch.tensor([math.pi/2],dtype=torch.float64))
        s=state(1);s[0,4]=-2.;s[0,3]=math.pi/2;self.capture(t,s)
        self.assertAlmostEqual(t.result()['summary']['max_abs_lateral_p95_m'],2.)
        self.assertAlmostEqual(t.result()['summary']['mean_abs_heading_error_rad'],0.)

    def test_parity_with_existing_offline_contact_oracle(self):
        t=self.make();old=ContactMetrics(2);alive=torch.ones(2,dtype=torch.bool)
        for force,ending in (([0.,2.],[False,False]),([3.,2.],[True,False]),([99.,0.],[False,False])):
            s=state();s[:,0]=torch.tensor(force);e=torch.tensor(ending)
            old.step(s[:,0],alive,e&alive);self.capture(t,s,e);alive &= ~e
        a=t.result()['summary'];b=old.summary()
        for key in ('observed_env_seconds','contact_events','left_censored_contact_events','contact_time_fraction','max_pair_force_N'):
            self.assertEqual(a[key],b[key])

    def test_capture_has_no_explicit_host_scalar_conversion(self):
        # Static contract only; this is NOT a CUDA performance measurement.
        src=inspect.getsource(PreResetTelemetry.capture)
        for word in ('.item(','.cpu(','.tolist('):self.assertNotIn(word,src)


class IntegrationContractTests(unittest.TestCase):
    def test_real_wrapper_source_uses_cached_history(self):
        # Source evidence is shipped separately; runtime init contract tested below.
        w=SimpleNamespace(num_envs=2,num_obs=102,num_obs_hist=5,obs_hist=torch.zeros(2,510))
        current=torch.ones(2,102)
        w.unwrapped=SimpleNamespace(observation_manager=SimpleNamespace(compute=lambda:{'policy':current}))
        history=initial_policy_history(w)
        self.assertTrue((history[:,:102]==1).all());self.assertTrue((history[:,102:]==0).all())
        current.zero_();self.assertTrue((history[:,:102]==1).all())

    def test_history_wrong_interface_rejected(self):
        w=SimpleNamespace(num_envs=1,num_obs=101,num_obs_hist=5,obs_hist=torch.zeros(1,505))
        w.unwrapped=SimpleNamespace(observation_manager=SimpleNamespace(compute=lambda:{'policy':torch.zeros(1,101)}))
        with self.assertRaises(RuntimeError):initial_policy_history(w)

    def test_pre_reset_hook_preserves_native_return_and_captures_before_reset(self):
        t=PreResetTelemetry(1,.01);t.initialize(torch.zeros(1,2),torch.zeros(1))
        s=state(1);s[0,0]=7.;answer=torch.tensor([True])
        m=SimpleNamespace(terminated=answer,time_outs=torch.tensor([False]),compute=lambda:answer)
        original=m.compute;h=PreResetHook(m,t,lambda:s,lambda:True,2.5)
        h.install();self.assertIs(m.compute(),answer)
        s.zero_() # Native auto-reset AFTER termination compute.
        self.assertEqual(float(t.result()['trace'][0,0,0]),7.)
        h.restore();self.assertIs(m.compute,original)

    def test_pre_reset_hook_does_not_overwrite_unowned_hook(self):
        m=SimpleNamespace(compute=lambda:None);h=PreResetHook(m,None,None,None,None)
        h.install();other=lambda:None;m.compute=other
        with self.assertRaises(RuntimeError):h.restore()
        self.assertIs(m.compute,other)

    def test_native_order_gate(self):
        source='self.termination_manager.compute();self._reset_idx(ids);self.command_manager.compute(dt);self.observation_manager.compute()'
        self.assertTrue(verify_native_step_order(source)['source_order_verified'])
        with self.assertRaises(RuntimeError):verify_native_step_order(source.replace('_reset_idx','unknown_reset'))
        with self.assertRaises(RuntimeError):verify_native_step_order('self._reset_idx(ids);'+source)

    def test_scalar_first_heading(self):
        q=torch.tensor([[math.cos(.4),0.,0.,math.sin(.4)]],dtype=torch.float64)
        self.assertAlmostEqual(float(yaw_wxyz(q)[0]),.8)

    def test_baseline_and_candidate_only_differ_by_slew(self):
        f=frame();a=HeadingOnlyAdapter(f.yaw,slew_limited=False);b=HeadingOnlyAdapter(f.yaw)
        a.apply(f);b.apply(f);f.yaw.fill_(.5)
        baseline=a.apply(f);candidate=b.apply(f)
        self.assertAlmostEqual(float(baseline[0,2]),-1/math.pi)
        self.assertAlmostEqual(float(candidate[0,2]),-.01)
        self.assertTrue(torch.equal(baseline[:,:2],candidate[:,:2]))

    def test_pair_matrix_exact_filter_shape_required(self):
        env=SimpleNamespace(num_envs=1,scene={'feet_pair':SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros(1,1,2,3)))})
        with self.assertRaises(RuntimeError):native_state(None,env,None)


if __name__=='__main__':unittest.main(verbosity=2)