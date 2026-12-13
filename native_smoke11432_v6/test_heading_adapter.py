import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
import torch
from heading_only_adapter import CommandFrame,HeadingOnlyAdapter,NativeCommandHook


def frame(n=2):
    yes=torch.ones(n,dtype=torch.bool);no=~yes
    return CommandFrame(torch.zeros(n,dtype=torch.float64),torch.zeros(n,2,dtype=torch.float64),
        torch.tensor([[2.5,0.,0.]],dtype=torch.float64).repeat(n,1),
        yes,no,no,no,yes)


class HeadingAdapterTests(unittest.TestCase):
    def setUp(self):
        self.f=frame();self.a=HeadingOnlyAdapter(self.f.yaw)

    def test_first_entry_latches_actual_yaw_not_constructor(self):
        self.f.yaw.fill_(1.)
        self.assertEqual(self.a.apply(self.f)[:,2].tolist(),[0.,0.])

    def test_no_position_or_position_integration_input(self):
        self.a.apply(self.f);self.f.velocity_body.fill_(100.)
        self.assertEqual(self.a.apply(self.f)[:,2].tolist(),[0.,0.])
        self.assertFalse(self.a.summary()['uses_position_feedback'])
        self.assertFalse(self.a.summary()['uses_integrated_velocity_position'])

    def test_error_direction_and_slew(self):
        self.a.apply(self.f);self.f.yaw.fill_(.5)
        prev=torch.zeros(2,dtype=torch.float64)
        for _ in range(80):
            z=self.a.apply(self.f)[:,2]
            self.assertTrue((z<0).all());self.assertTrue((z.abs()<=.5).all())
            self.assertTrue(((z-prev).abs()<=.0100000001).all());prev=z

    def test_manual_priority_even_zero_manual_yaw(self):
        self.a.apply(self.f);self.f.yaw.fill_(.4);self.f.manual.fill_(True)
        self.f.commands[:,1]=.2
        self.assertTrue(torch.equal(self.a.apply(self.f),self.f.commands))

    def test_manual_turn_is_exactly_preserved(self):
        self.f.manual.fill_(True);self.f.commands[:,2]=torch.tensor([.25,-.25])
        self.assertTrue(torch.equal(self.a.apply(self.f),self.f.commands))

    def test_braking_preserves_upstream(self):
        self.a.apply(self.f);self.f.yaw.fill_(.2);self.f.braking.fill_(True)
        self.assertTrue(torch.equal(self.a.apply(self.f),self.f.commands))

    def test_low_speed_and_reverse_preserved(self):
        self.f.commands[:,0]=torch.tensor([.2,-1.]);self.f.commands[:,2]=.1
        self.assertTrue(torch.equal(self.a.apply(self.f),self.f.commands))

    def test_reentry_relatches_after_manual_turn(self):
        self.a.apply(self.f);self.f.manual.fill_(True);self.f.yaw.fill_(1.)
        self.a.apply(self.f);self.f.manual.fill_(False)
        self.assertEqual(self.a.apply(self.f)[:,2].tolist(),[0.,0.])
        self.assertEqual(self.a.control.reference.tolist(),[1.,1.])

    def test_selective_reset_preserves_other_environment_reference(self):
        self.a.apply(self.f);self.f.yaw.fill_(.5);self.f.reset[0]=True
        output=self.a.apply(self.f)
        self.assertEqual(output[0,2],0.);self.assertLess(output[1,2],0.)
        self.assertEqual(self.a.control.reference.tolist(),[.5,0.])

    def test_input_command_not_mutated_or_aliased(self):
        self.a.apply(self.f);self.f.yaw.fill_(.5)
        before=self.f.commands.clone();result=self.a.apply(self.f);result.fill_(10.)
        self.assertTrue(torch.equal(before,self.f.commands))

    def test_body_lateral_is_absolute_and_rms_not_signed_cancelled(self):
        self.f.velocity_body[:,1]=torch.tensor([.3,-.3]);self.a.apply(self.f)
        s=self.a.summary();self.assertAlmostEqual(s['mean_abs_body_vy_mps'],.3,places=6)
        self.assertAlmostEqual(s['rms_body_vy_mps'],.3,places=6)

    def test_rotated_heading_reference_velocity(self):
        self.a.apply(self.f);self.f.yaw.fill_(math.pi/2)
        self.f.velocity_body[:,0]=2.;self.f.measure[1]=False
        self.a.apply(self.f)
        # Two initial zero samples plus one measurement at +pi/2.
        self.assertAlmostEqual(self.a.summary()['mean_abs_reference_lateral_velocity_mps'],2/3)

    def test_only_measured_active_samples_count(self):
        self.f.measure[0]=False;self.f.manual[1]=True;self.a.apply(self.f)
        self.assertEqual(self.a.summary()['measured_active_samples'],0)
        self.assertIsNone(self.a.summary()['mean_abs_body_vy_mps'])

    def test_nan_active_measured_velocity_rejected_without_partial_commit(self):
        self.f.velocity_body[0,1]=float('nan')
        with self.assertRaises(ValueError):self.a.apply(self.f)
        self.assertFalse(self.a.active.any());self.assertEqual(int(self.a.count.sum()),0)

    def test_nan_unmeasured_inactive_values_do_not_poison(self):
        self.f.straight[1]=False;self.f.yaw[1]=float('nan')
        self.f.velocity_body[1]=float('nan');self.a.apply(self.f)
        self.assertEqual(self.a.summary()['mean_abs_body_vy_mps'],0.)

    def test_bad_masks_and_command_nonfinite_rejected(self):
        with self.assertRaises(ValueError):self.a.apply(replace(self.f,manual=torch.zeros(2)))
        self.f.commands[0,0]=float('nan')
        with self.assertRaises(ValueError):self.a.apply(self.f)


class NativeHookTests(unittest.TestCase):
    def setUp(self):
        self.f=frame();self.a=HeadingOnlyAdapter(self.f.yaw)
        self.calls=0
        def original():self.calls+=1
        self.original=original
        self.term=SimpleNamespace(_update_command=original,vel_command_b=torch.full((2,3),-99.,dtype=torch.float64),
            time_left=torch.zeros(2),is_heading_env=torch.ones(2,dtype=torch.bool),
            is_standing_env=torch.zeros(2,dtype=torch.bool))
        self.h=NativeCommandHook(self.term,self.a,lambda:self.f)

    def test_construction_does_not_install_or_touch_native_buffer(self):
        self.assertIs(self.term._update_command,self.original)
        self.assertTrue((self.term.vel_command_b==-99).all())

    def test_initial_prime_matches_first_observation_and_not_measurement(self):
        self.h.install();self.h.prime_before_initial_observation()
        first_observation=self.term.vel_command_b.clone()
        self.assertTrue(torch.equal(first_observation,self.f.commands))
        self.assertEqual(int(self.a.count.sum()),0)
        self.assertFalse(self.term.is_heading_env.any());self.assertEqual(self.calls,0)

    def test_fake_loop_observation_matches_latest_command(self):
        self.h.install();self.h.prime_before_initial_observation()
        self.f.yaw.fill_(.5)
        self.term._update_command()
        # Model of native order: update command, then build next observation.
        obs=self.term.vel_command_b.clone()
        self.assertTrue((obs[:,2]<0).all());self.assertTrue(torch.equal(obs,self.term.vel_command_b))
        self.assertEqual(int(self.a.count.sum()),2)

    def test_restore_returns_exact_original(self):
        self.h.install();self.h.restore();self.term._update_command()
        self.assertEqual(self.calls,1);self.assertIs(self.term._update_command,self.original)

    def test_unowned_hook_not_overwritten(self):
        self.h.install();other=lambda:None;self.term._update_command=other
        with self.assertRaises(RuntimeError):self.h.restore()
        self.assertIs(self.term._update_command,other)

    def test_double_install_and_uninstalled_prime_rejected(self):
        with self.assertRaises(RuntimeError):self.h.prime_before_initial_observation()
        self.h.install()
        with self.assertRaises(RuntimeError):self.h.install()

    def test_standing_and_turn_in_place_flags(self):
        self.f.commands.zero_();self.f.commands[1,2]=.25;self.f.manual.fill_(True)
        self.h.install();self.h.prime_before_initial_observation()
        self.assertEqual(self.term.is_standing_env.tolist(),[True,False])

    def test_native_buffer_mismatch_no_partial_commit(self):
        self.term.vel_command_b=torch.zeros(2,2,dtype=torch.float64);self.h.install()
        with self.assertRaises(ValueError):self.h.prime_before_initial_observation()
        self.assertFalse(self.a.active.any())

    def test_missing_native_flag_fails_before_controller_commit(self):
        self.term.is_heading_env=torch.zeros(1,dtype=torch.bool);self.h.install()
        with self.assertRaises(ValueError):self.h.prime_before_initial_observation()
        self.assertFalse(self.a.active.any())


if __name__=='__main__':unittest.main(verbosity=2)