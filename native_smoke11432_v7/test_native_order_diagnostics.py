import json,types,unittest
from native_order_diagnostics import verify_step_order,analyze_step,inspect_native_step

BASE='''def step(self, actions):
    self.termination_manager.compute()
    if len(self.recorder_manager.active_terms) > 0:
        self.observation_manager.compute()
        self.recorder_manager.record_post_step()
    if len(reset_env_ids) > 0:
        self._reset_idx(reset_env_ids)
    self.command_manager.compute(dt=self.step_dt)
    return self.observation_manager.compute(update_history=True)
'''

class OrderDiagnosticsTests(unittest.TestCase):
    def test_inactive_recorder_is_proven_exception_not_bypass(self):
        report=verify_step_order(BASE,recorder_active_terms=0)
        self.assertTrue(report['source_order_verified'])
        self.assertEqual(len(report['raw_calls']['observation_manager.compute']),2)
        self.assertEqual(len(report['effective_calls']['observation_manager.compute']),1)
        self.assertEqual(len(report['excluded_inactive_observations']),1)
    def test_unknown_recorder_state_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError,'Missing/duplicate.*raw_calls'):
            verify_step_order(BASE)
    def test_active_recorder_fails_closed(self):
        with self.assertRaises(RuntimeError):verify_step_order(BASE,recorder_active_terms=1)
    def test_boolean_not_accepted_as_observed_count(self):
        with self.assertRaises(RuntimeError):verify_step_order(BASE,recorder_active_terms=False)
    def test_direct_active_terms_guard_supported(self):
        text=BASE.replace('len(self.recorder_manager.active_terms) > 0','self.recorder_manager.active_terms')
        self.assertTrue(verify_step_order(text,recorder_active_terms=0)['source_order_verified'])
    def test_nonrecorder_branch_not_pruned(self):
        text=BASE.replace('len(self.recorder_manager.active_terms) > 0','self.other_condition')
        with self.assertRaises(RuntimeError):verify_step_order(text,recorder_active_terms=0)
    def test_inverse_guard_not_pruned(self):
        with self.assertRaises(RuntimeError):verify_step_order(BASE.replace('> 0','== 0'),recorder_active_terms=0)
    def test_else_observation_stays_visible(self):
        text=BASE.replace('    if len(reset_env_ids)',
            '    else:\n        self.observation_manager.compute()\n    if len(reset_env_ids)')
        with self.assertRaises(RuntimeError):verify_step_order(text,recorder_active_terms=0)
    def test_missing_termination_fails(self):
        with self.assertRaises(RuntimeError):verify_step_order(BASE.replace('self.termination_manager.compute()','pass'),recorder_active_terms=0)
    def test_duplicate_reset_fails(self):
        text=BASE.replace('    self.command_manager.compute','    self._reset_idx(reset_env_ids)\n    self.command_manager.compute')
        with self.assertRaises(RuntimeError):verify_step_order(text,recorder_active_terms=0)
    def test_wrong_order_fails(self):
        text=BASE.replace('    self.termination_manager.compute()','    self.command_manager.compute(dt=self.step_dt)').replace(
            '    self.command_manager.compute(dt=self.step_dt)\n    return','    self.termination_manager.compute()\n    return')
        with self.assertRaisesRegex(RuntimeError,'Unverified native'):verify_step_order(text,recorder_active_terms=0)
    def test_wrong_receiver_cannot_impersonate_native_call(self):
        text=BASE.replace('self.termination_manager.compute()','other.termination_manager.compute()')
        with self.assertRaises(RuntimeError):verify_step_order(text,recorder_active_terms=0)
    def test_control_stage_in_recorder_branch_fails(self):
        text=BASE.replace('        self.observation_manager.compute()','        self.command_manager.compute()')
        with self.assertRaisesRegex(RuntimeError,'inside recorder'):verify_step_order(text,recorder_active_terms=0)
    def test_nested_definition_is_not_order_evidence(self):
        text=BASE.replace('    self.termination_manager.compute()',
            '    def hidden():\n        self.termination_manager.compute()')
        with self.assertRaisesRegex(RuntimeError,'Nested definitions'):verify_step_order(text,recorder_active_terms=0)
    def test_ungated_duplicate_observation_fails(self):
        text=BASE+'    self.observation_manager.compute()\n'
        with self.assertRaises(RuntimeError):verify_step_order(text,recorder_active_terms=0)
    def test_diagnostics_exact_source_hash_and_locations(self):
        import hashlib
        report=analyze_step(BASE,recorder_active_terms=0)
        self.assertEqual(report['source_sha256'],hashlib.sha256(BASE.encode()).hexdigest())
        self.assertEqual(sorted(report['raw_calls']['observation_manager.compute']),[[4,8],[9,11]])
        json.dumps(report)

if __name__=='__main__':unittest.main(verbosity=2)