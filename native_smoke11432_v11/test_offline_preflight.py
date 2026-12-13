import unittest
from offline_preflight import explicit_events,audit_events

SOURCE="""
class VelocityEventCfg:
    push = EventTerm(func=mdp.push_by_setting_velocity, mode='interval',
        interval_range_s=(5.,15.), params={'asset_cfg':SceneEntityCfg('robot',body_names='base_link')})
"""

class OfflineAuditTests(unittest.TestCase):
    def captured(self):
        return {'push':{'func':'isaaclab.envs.mdp.events.push_by_setting_velocity',
            'mode':'interval','interval_range_s':[5.,15.],
            'params':{'asset_cfg':{'name':'robot','body_names':'base_link','preserve_order':False}}}}
    def test_only_explicit_arguments_compared_not_native_defaults(self):
        result=audit_events(SOURCE,self.captured())
        self.assertEqual(result['event_count'],1)
        self.assertFalse(result['native_defaults_checked'])
        self.assertFalse(result['full_callable_resolution_checked'])
    def test_real_explicit_value_mismatch_rejected(self):
        captured=self.captured();captured['push']['interval_range_s']=[5.,16.]
        with self.assertRaisesRegex(ValueError,'mismatch'):audit_events(SOURCE,captured)
    def test_missing_event_rejected(self):
        captured=self.captured();captured['unexpected']={}
        with self.assertRaisesRegex(ValueError,'inventory'):audit_events(SOURCE,captured)
    def test_nonliteral_argument_rejected_without_execution(self):
        with self.assertRaises((ValueError,TypeError)):
            explicit_events(SOURCE.replace("'interval'","unsupported_function()"))

if __name__=='__main__':unittest.main(verbosity=2)