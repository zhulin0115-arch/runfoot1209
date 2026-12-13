"""Pure CPU regression checks; no native simulator or GPU allocation."""
import gc,inspect,types,unittest,weakref
from unittest.mock import patch
from contextlib import ExitStack
from method_patch import MethodPatch
from heading_only_adapter import NativeCommandHook
from frozen_heading_evaluation import PreResetHook
import native_smoke_loop as smoke
import test_native_smoke as smoke_tests

class Owner:
    def compute(self):return 'native'
    def _update_command(self):return 'native'

class HookLifetimeTests(unittest.TestCase):
    def without_gc(self,build):
        enabled=gc.isenabled();gc.disable()
        try:
            refs=build()
            self.assertTrue(all(r() is None for r in refs))
        finally:
            if enabled:gc.enable()

    def test_inherited_method_restores_descriptor_not_instance_bound_method(self):
        owner=Owner();h=MethodPatch(owner,'compute',lambda:'patch').install()
        self.assertEqual(owner.compute(),'patch');h.restore()
        self.assertNotIn('compute',vars(owner));self.assertEqual(owner.compute(),'native')

    def test_existing_instance_callable_restored_by_identity(self):
        original=lambda:'local';owner=types.SimpleNamespace(compute=original)
        h=MethodPatch(owner,'compute',lambda:None).install();h.restore()
        self.assertIs(owner.compute,original)

    def test_unowned_override_is_not_overwritten(self):
        owner=Owner();h=MethodPatch(owner,'compute',lambda:None).install()
        other=lambda:None;owner.compute=other
        with self.assertRaisesRegex(RuntimeError,'unowned'):h.restore()
        self.assertIs(owner.compute,other)

    def test_restore_before_install_rejected(self):
        with self.assertRaises(RuntimeError):MethodPatch(Owner(),'compute',lambda:None).restore()

    def test_double_install_rejected(self):
        h=MethodPatch(Owner(),'compute',lambda:None).install()
        with self.assertRaises(RuntimeError):h.install()
        h.restore()

    def test_double_restore_rejected(self):
        h=MethodPatch(Owner(),'compute',lambda:None).install();h.restore()
        with self.assertRaises(RuntimeError):h.restore()

    def test_patch_releases_native_owner_and_callback_references(self):
        h=MethodPatch(Owner(),'compute',lambda:None).install();h.restore()
        for name in ('owner','replacement','original','local_value'):self.assertIsNone(getattr(h,name))

    def test_command_hook_has_no_constructor_self_cycle(self):
        def build():
            owner=Owner();hook=NativeCommandHook(owner,None,lambda:owner)
            return weakref.ref(hook),weakref.ref(owner)
        self.without_gc(build)

    def test_restored_command_hook_and_owner_die_without_cyclic_gc(self):
        def build():
            owner=Owner();hook=NativeCommandHook(owner,None,lambda:owner)
            hook.install();hook.restore()
            self.assertNotIn('_update_command',vars(owner))
            return weakref.ref(hook),weakref.ref(owner)
        self.without_gc(build)

    def test_restored_termination_hook_and_owner_die_without_cyclic_gc(self):
        def build():
            owner=Owner();hook=PreResetHook(owner,None,lambda:owner,lambda:False,2.5)
            hook.install();hook.restore()
            self.assertNotIn('compute',vars(owner))
            return weakref.ref(hook),weakref.ref(owner)
        self.without_gc(build)

    def test_restored_observation_override_dies_without_cyclic_gc(self):
        def build():
            owner=Owner();original=owner.compute
            def observation():return original()
            h=MethodPatch(owner,'compute',observation).install();h.restore()
            return (weakref.ref(owner),)
        self.without_gc(build)

    def test_command_hook_can_be_reinstalled_after_restore(self):
        owner=Owner();hook=NativeCommandHook(owner,None,None)
        for i in range(2):
            hook.install();hook.restore();self.assertNotIn('_update_command',vars(owner))

    def test_termination_hook_can_be_reinstalled_after_restore(self):
        owner=Owner();hook=PreResetHook(owner,None,None,None,None)
        for i in range(2):
            hook.install();hook.restore();self.assertNotIn('compute',vars(owner))

    def test_earlier_install_restored_if_later_install_fails(self):
        owner=Owner();hook=NativeCommandHook(owner,None,None)
        with self.assertRaisesRegex(ValueError,'later install'):
            with ExitStack() as cleanup:
                hook.install();cleanup.callback(hook.restore)
                raise ValueError('later install')
        self.assertNotIn('_update_command',vars(owner));self.assertIsNone(hook.bound)

    def test_real_smoke_restores_hooks_on_rollout_exception(self):
        kw=smoke_tests.SmokeTests().fixture();env=kw['env']
        original=(env.term._update_command,env.termination_manager.compute,env.observation_manager.compute)
        kw['runner'].alg.policy.act_inference=lambda obs:(_ for _ in ()).throw(ValueError('CPU rollout fault'))
        import torch
        with patch.object(smoke,'native_state',return_value=torch.zeros(16,10)):
            with self.assertRaisesRegex(ValueError,'CPU rollout fault'):smoke.run_smoke(**kw)
        self.assertIs(env.term._update_command,original[0])
        self.assertIs(env.termination_manager.compute,original[1])
        self.assertIs(env.observation_manager.compute,original[2])

    def test_process_exit_and_acceptance_gates_unchanged(self):
        import hashlib,json
        from pathlib import Path
        root=Path(__file__).resolve().parent
        expected=json.loads((root/'v10-unchanged-contract-hashes.json').read_text())
        for name,digest in expected.items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest,name)

    def test_nonzero_final_exit_rejected_even_with_all_success_receipts(self):
        import io,json,sys,tempfile,time
        from pathlib import Path
        from worker_runtime import run_worker
        root=Path(__file__).resolve().parent
        scratch=root.parent/'native-smoke-v11-cpu-20261213'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            out=Path(temporary)
            program='import cpu_shutdown_fixture as f;assert f.main()==0;raise SystemExit(7)'
            command=[sys.executable,'-u','-c',program,'--output-dir',str(out),'--mode','normal_return']
            with self.assertRaisesRegex(RuntimeError,'nonzero exit: 7'):
                run_worker(command,root,out,time.time()+5,['fixture'],console=io.StringIO())
            receipt=json.loads((out/'process-exit.json').read_text())
            self.assertTrue(receipt['completion_present']);self.assertTrue(receipt['exit_ready_present'])
            self.assertTrue(receipt['shutdown_returned_present']);self.assertEqual(receipt['returncode'],7)

if __name__=='__main__':unittest.main(verbosity=2)