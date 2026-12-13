import math
import unittest
import torch
from straight_control import StraightControl, ControlConfig
from contact_metrics import ContactMetrics


class ControlTests(unittest.TestCase):
    def make(self, mode='heading', n=1, yaw=0., **kw):
        return StraightControl(torch.zeros(n,2,dtype=torch.float64),
            torch.full((n,),yaw,dtype=torch.float64),mode=mode,config=ControlConfig(**kw))

    def request(self,c,yaw=0.,speed=2.5,on=True,xy=None):
        n=c.reference.numel()
        return c.request(torch.full((n,),yaw,dtype=torch.float64),
            torch.full((n,),speed,dtype=torch.float64),torch.full((n,),on,dtype=torch.bool),
            position_xy=torch.tensor(xy,dtype=torch.float64) if xy is not None else None)

    def test_centerline_no_turn(self):
        self.assertEqual(float(self.request(self.make('path'),xy=[[0.,0.]])),0.)

    def test_left_displacement_turns_right(self):
        self.assertLess(float(self.request(self.make('path'),xy=[[0.,1.]])),0.)

    def test_right_displacement_turns_left(self):
        self.assertGreater(float(self.request(self.make('path'),xy=[[0.,-1.]])),0.)

    def test_heading_only_does_not_claim_position_correction(self):
        c=self.make();self.assertEqual(float(self.request(c,xy=[[0.,10.]])),0.)

    def test_heading_error_sign(self):
        self.assertLess(float(self.request(self.make(),yaw=.1)),0.)

    def test_angle_wrap(self):
        self.assertGreater(float(self.request(self.make(yaw=-math.pi+.01),yaw=math.pi-.01)),0.)

    def test_rotation_invariance(self):
        c=self.make('path',yaw=math.pi/2)
        self.assertLess(float(self.request(c,yaw=math.pi/2,xy=[[-1.,0.]])),0.)

    def test_rate_and_acceleration_bounds(self):
        c=self.make();prev=0.
        for _ in range(120):
            v=float(self.request(c,yaw=-2.));self.assertLessEqual(abs(v),.5+1e-12)
            self.assertLessEqual(abs(v-prev),.01+1e-12);prev=v

    def test_direction_reversal_is_slew_limited(self):
        c=self.make()
        for _ in range(20):self.request(c,yaw=-1.)
        prev=float(c.last);new=float(self.request(c,yaw=1.))
        self.assertLessEqual(abs(new-prev),.01+1e-12)

    def test_large_lateral_offset_is_heading_limited(self):
        c=self.make('path')
        for _ in range(100):v=float(self.request(c,xy=[[0.,1000.]]))
        self.assertAlmostEqual(v,-c.cfg.heading_kp*.15,places=12)

    def test_stand_relinquishes(self):
        c=self.make();self.request(c,yaw=.2)
        self.assertEqual(float(self.request(c,yaw=.2,speed=0.)),0.)

    def test_reverse_relinquishes(self):
        self.assertEqual(float(self.request(self.make(),yaw=.2,speed=-1.)),0.)

    def test_manual_phase_relinquishes(self):
        self.assertEqual(float(self.request(self.make(),yaw=.2,on=False)),0.)

    def test_path_requires_position(self):
        with self.assertRaises(ValueError):self.request(self.make('path'))

    def test_nonfinite_active_rejected(self):
        with self.assertRaises(ValueError):self.request(self.make(),yaw=float('nan'))

    def test_nonfinite_inactive_does_not_poison(self):
        self.assertEqual(float(self.request(self.make(),yaw=float('nan'),on=False)),0.)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.make().request(torch.zeros(2),torch.ones(2),torch.ones(2,dtype=torch.bool))

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):self.make(dt=0.)
        with self.assertRaises(ValueError):self.make(heading_kp=float('nan'))

    def test_reset_only_selected_environment(self):
        c=self.make(n=2)
        c.reset(torch.tensor([[5.,6.],[7.,8.]],dtype=torch.float64),
            torch.tensor([.4,.5],dtype=torch.float64),torch.tensor([True,False]))
        self.assertEqual(c.reference.tolist(),[.4,0.]);self.assertEqual(c.origin[1].tolist(),[0.,0.])

    def test_reference_input_alias_not_retained(self):
        xy=torch.zeros(1,2,dtype=torch.float64);yaw=torch.zeros(1,dtype=torch.float64)
        c=StraightControl(xy,yaw);xy.fill_(3.);yaw.fill_(1.)
        self.assertEqual(float(c.reference),0.);self.assertEqual(float(c.origin.sum()),0.)

    def test_return_alias_not_retained(self):
        c=self.make();v=self.request(c,yaw=-1.);v.fill_(99.)
        self.assertLessEqual(float(c.last),.01+1e-12)

    def test_ideal_unicycle_sanity_only(self):
        # Toy dynamics are NOT robot stability, contact, or deployment evidence.
        c=self.make('path');xy=torch.tensor([[0.,1.]],dtype=torch.float64)
        yaw=torch.zeros(1,dtype=torch.float64);speed=torch.full((1,),2.5,dtype=torch.float64)
        for _ in range(2000):
            wz=c.request(yaw,speed,torch.tensor([True]),position_xy=xy)
            yaw+=wz*.01
            xy+=torch.stack((yaw.cos(),yaw.sin()),-1)*speed[:,None]*.01
        self.assertLess(abs(float(xy[0,1])),.1)


class MetricTests(unittest.TestCase):
    def step(self,c,forces,observed=None,ended=None):
        n=len(forces)
        c.step(torch.tensor(forces,dtype=torch.float64),
            torch.tensor(observed if observed is not None else [True]*n),
            torch.tensor(ended if ended is not None else [False]*n))

    def test_no_observation_is_missing_not_zero_rate(self):
        s=ContactMetrics(1).summary();self.assertIsNone(s['events_per_1000_env_seconds'])
        self.assertIsNone(s['max_pair_force_N'])

    def test_threshold_is_strict(self):
        c=ContactMetrics(1);self.step(c,[1.]);self.assertEqual(c.summary()['contact_events'],0)

    def test_continuous_contact_is_one_event(self):
        c=ContactMetrics(1)
        for _ in range(3):self.step(c,[2.])
        s=c.summary();self.assertEqual(s['contact_events'],1)
        self.assertAlmostEqual(s['contact_duration_env_seconds'],.03)

    def test_separated_contacts_count_twice(self):
        c=ContactMetrics(1)
        for f in (0.,2.,0.,2.):self.step(c,[f])
        self.assertEqual(c.summary()['contact_events'],2)

    def test_pre_reset_ending_sample_is_included(self):
        c=ContactMetrics(1);self.step(c,[0.]);self.step(c,[9.],ended=[True])
        s=c.summary();self.assertEqual(s['max_pair_force_N'],9.)
        self.assertEqual(s['endings_on_touching_sample'],1)
        self.assertFalse(s['causal_tripping_confirmed'])

    def test_episode_boundary_breaks_contact(self):
        c=ContactMetrics(1);self.step(c,[2.],ended=[True]);self.step(c,[2.])
        self.assertEqual(c.summary()['contact_events'],2)
        self.assertEqual(c.summary()['left_censored_contact_events'],2)

    def test_exposure_rate_not_raw_event_count(self):
        c=ContactMetrics(2);self.step(c,[2.,0.]);self.step(c,[0.,0.])
        self.assertAlmostEqual(c.summary()['events_per_1000_env_seconds'],25000.)
        self.assertAlmostEqual(c.summary()['contact_time_fraction'],.25)

    def test_unobserved_nan_is_excluded(self):
        c=ContactMetrics(2);self.step(c,[2.,float('nan')],observed=[True,False])
        self.assertEqual(c.summary()['observed_env_seconds'],.01)

    def test_observed_nan_rejected(self):
        with self.assertRaises(ValueError):self.step(ContactMetrics(1),[float('nan')])

    def test_negative_force_rejected(self):
        with self.assertRaises(ValueError):self.step(ContactMetrics(1),[-1.])

    def test_missing_final_sample_rejected(self):
        with self.assertRaises(ValueError):self.step(ContactMetrics(1),[0.],observed=[False],ended=[True])

    def test_invalid_timestep_rejected(self):
        with self.assertRaises(ValueError):ContactMetrics(1,dt=0.)


if __name__=='__main__':
    unittest.main(verbosity=2)