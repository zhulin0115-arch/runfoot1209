import ast,inspect,unittest
from pathlib import Path
import torch
from collision_windows import CollisionWindows
from case_plan import CASES,validate_plan,BUDGET
import task_entry,frozen_worker


class CollisionWindowTests(unittest.TestCase):
    def make(self,**kw):return CollisionWindows(4,1,8,pre=2,post=2,**kw)
    def add(self,w,step,onsets=(),observed=None):
        state=torch.arange(4,dtype=torch.float32)[:,None]+10*step
        valid=torch.ones(4,dtype=torch.bool) if observed is None else observed
        onset=torch.zeros(4,dtype=torch.bool);onset[list(onsets)]=True
        w.capture(state,valid,onset)

    def test_trigger_outside_fixed_trace_subset_is_selected(self):
        w=self.make();self.add(w,0);self.add(w,1,(3,));self.add(w,2);self.add(w,3)
        r=w.result();self.assertEqual(r['env_ids'].tolist(),[3])
        self.assertEqual(r['states'][0,:,0].tolist(),[0.,3.,13.,23.,33.])
        self.assertEqual(r['observed'][0].tolist(),[False,True,True,True,True])

    def test_overflow_is_explicit_not_silent(self):
        w=self.make();self.add(w,0,(0,1,2,3));r=w.result()
        self.assertEqual(r['onsets_screened'],4);self.assertEqual(r['onsets_dropped_capacity'],2)
        self.assertEqual(r['env_ids'].tolist(),[0,1])

    def test_ended_environment_has_no_valid_post_reset_samples(self):
        w=self.make();self.add(w,0,(1,));alive=torch.tensor([True,False,True,True])
        self.add(w,1,observed=alive);self.add(w,2,observed=alive)
        self.assertEqual(w.result()['observed'][0].tolist(),[False,False,True,False,False])

    def test_late_trigger_tail_marked_unavailable(self):
        w=self.make();self.add(w,0,(2,));r=w.result()
        self.assertFalse(bool(r['observed'][0,3:].any()))

    def test_ring_wrap_keeps_chronological_pre_event_data(self):
        w=self.make()
        for i in range(6):self.add(w,i,(2,) if i==5 else ())
        self.assertEqual(w.result()['states'][0,:3,0].tolist(),[32.,42.,52.])

    def test_no_events_returns_empty_not_fabricated_window(self):
        w=self.make();self.add(w,0);r=w.result()
        self.assertEqual(len(r['env_ids']),0);self.assertEqual(r['onsets_screened'],0)

    def test_window_capture_has_no_explicit_host_scalar_readback(self):
        source=inspect.getsource(CollisionWindows.capture)
        for token in ('.cpu(','.item(','.tolist('):self.assertNotIn(token,source)


class PackageContractTests(unittest.TestCase):
    def test_six_cases_and_exact_pairs(self):
        self.assertEqual(len(CASES),6);self.assertTrue(validate_plan(list(CASES)))
        for i in range(0,6,2):
            a,b=CASES[i:i+2]
            self.assertFalse(a['slew_limited']);self.assertTrue(b['slew_limited'])
            self.assertEqual(a['seed'],b['seed']);self.assertEqual(a['speed'],b['speed'])
            self.assertEqual(a['condition'],b['condition'])

    def test_manifest_changes_rejected(self):
        with self.assertRaises(ValueError):validate_plan(list(CASES)[:-1])

    def test_budget_has_no_training_retry_or_implicit_approval(self):
        self.assertEqual(BUDGET['ppo_updates'],0);self.assertEqual(BUDGET['automatic_retries'],0)
        self.assertEqual(BUDGET['absolute_seconds_from_submission'],1800)
        self.assertEqual(BUDGET['approval_state'],'proposal_only_not_authorized')

    def test_worker_import_does_not_import_simulator(self):
        tree=ast.parse(inspect.getsource(frozen_worker))
        imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any('isaaclab' in ast.unparse(n) for n in imports))

    def test_no_training_or_remote_submission_calls(self):
        for module in (task_entry,frozen_worker):
            tree=ast.parse(inspect.getsource(module))
            calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
            self.assertNotIn('learn',calls);self.assertNotIn('backward',calls)
            self.assertNotIn('launch_add',calls)

    def test_termination_and_optimizer_guards_present(self):
        source=inspect.getsource(frozen_worker)
        self.assertIn('runner.alg.update=forbidden',source)
        self.assertIn('runner.alg.optimizer.step=forbidden',source)
        self.assertIn('checkpoint_unchanged',source)


if __name__=='__main__':unittest.main(verbosity=2)