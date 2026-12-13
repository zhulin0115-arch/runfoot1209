"""All subprocesses here are tiny local CPU fakes, never IsaacLab or GPU jobs."""
import contextlib,hashlib,inspect,io,json,sys,tempfile,time,types,unittest
from unittest.mock import patch
from pathlib import Path
from worker_runtime import WorkerSession,atomic_json,run_worker,validate_completion
import frozen_worker

ROOT=Path(__file__).resolve().parent
SCRATCH=Path('/workspace/flux-review/frozen-heading-v4-cpu-test-scratch')
SCRATCH.mkdir(exist_ok=True)
IDS=['case'+str(i) for i in range(6)]

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=SCRATCH)
        self.out=Path(self.temp.name);self.stdout=io.StringIO();self.stderr=io.StringIO()
        self.stack=contextlib.ExitStack()
        self.stack.enter_context(contextlib.redirect_stdout(self.stdout))
        self.stack.enter_context(contextlib.redirect_stderr(self.stderr))
    def tearDown(self):self.stack.close();self.temp.cleanup()
    def session(self,function,app=None):
        session=WorkerSession(self.out);session.app=app
        return session.run(function)
    def files(self):
        inventory=[]
        for name in IDS:
            data=('CPU fixture '+name).encode();(self.out/(name+'.pt')).write_bytes(data)
            inventory.append({'id':name,'name':name+'.pt','bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        atomic_json(self.out/'case-summaries.json',[{'id':name,'valid':True} for name in IDS])
        atomic_json(self.out/'completion.json',{'complete':True,'cases':6,'ppo_updates':0,
            'checkpoint_unchanged':True,'retained_iteration':11432,'candidate_promoted':False,'case_files':inventory})
        atomic_json(self.out/'exit-ready.json',{'normal_exit':True,'ppo_updates':0})
    def edit(self,name,change):
        path=self.out/name;v=json.loads(path.read_text());change(v);atomic_json(path,v)
    def child(self,program,timeout=3):
        return run_worker([sys.executable,'-u','-c',program],ROOT,self.out,
            time.time()+timeout,IDS,console=self.stdout)

    def test_zero_exit_without_completion_is_failure(self):
        with self.assertRaisesRegex(RuntimeError,'without completion'):self.child("print('startup only')")
        self.assertTrue((self.out/'parent-failure.json').is_file())
    def test_nonzero_exit_rejected_and_traceback_mirrored(self):
        with self.assertRaisesRegex(RuntimeError,'nonzero exit'):self.child("raise ValueError('native fake startup failure')")
        self.assertIn('ValueError: native fake startup failure',self.stdout.getvalue())
        self.assertIn(b'ValueError: native fake startup failure',(self.out/'worker.log').read_bytes())
    def test_worker_return_without_receipt_is_nonzero(self):
        self.assertEqual(self.session(lambda:None),1)
        self.assertEqual(json.loads((self.out/'failure.json').read_text())['exception_type'],'RuntimeError')
    def test_exception_before_app_creation_recorded(self):
        def fail():raise ImportError('fake native import')
        self.assertEqual(self.session(fail),1)
        self.assertIn('ImportError: fake native import',self.stderr.getvalue())
    def test_exception_after_app_creation_persisted_before_close(self):
        out=self.out;observed=[]
        class App:
            def close(self):observed.append(json.loads((out/'failure.json').read_text())['exception_type'])
        def fail():raise ValueError('case configuration failed')
        self.assertEqual(self.session(fail,App()),1);self.assertEqual(observed,['ValueError'])
    def test_systemexit_zero_in_worker_body_is_failure(self):
        def fail():raise SystemExit(0)
        self.assertEqual(self.session(fail),1)
        self.assertEqual(json.loads((self.out/'failure.json').read_text())['exception_type'],'SystemExit')
    def test_close_systemexit_zero_does_not_hide_body_failure(self):
        class App:
            def close(self):raise SystemExit(0)
        def fail():raise ValueError('primary error')
        self.assertEqual(self.session(fail,App()),1)
        primary=json.loads((self.out/'failure.json').read_text())
        self.assertEqual(primary['exception_type'],'ValueError')
        self.assertEqual(json.loads((self.out/'secondary-failure.json').read_text())['exception_type'],'SystemExit')
    def test_close_error_after_success_is_failure(self):
        self.files()
        class App:
            def close(self):raise RuntimeError('close failed')
        self.assertEqual(self.session(lambda:None,App()),1)
        with self.assertRaisesRegex(RuntimeError,'failure receipt'):validate_completion(self.out,IDS)
    def test_close_systemexit_zero_after_body_success_is_failure(self):
        self.files()
        class App:
            def close(self):raise SystemExit(0)
        self.assertEqual(self.session(lambda:None,App()),1)
        with self.assertRaises(RuntimeError):validate_completion(self.out,IDS)
    def test_normal_close_gets_final_receipt(self):
        self.files();called=[]
        class App:
            def close(self):called.append(True)
        self.assertEqual(self.session(lambda:None,App()),0)
        self.assertEqual(called,[True]);self.assertTrue(validate_completion(self.out,IDS)['complete'])
    def test_phase_and_case_in_failure(self):
        session=WorkerSession(self.out);session.set_phase('case_config',case='nominal_1')
        def fail():raise RuntimeError('bad config')
        self.assertEqual(session.run(fail),1)
        r=json.loads((self.out/'failure.json').read_text());self.assertEqual((r['phase'],r['case']),('case_config','nominal_1'))
    def test_no_exit_ready_rejected_even_with_full_completion(self):
        self.files();(self.out/'exit-ready.json').rename(self.out/'not-exit-ready.json')
        with self.assertRaisesRegex(RuntimeError,'shutdown'):validate_completion(self.out,IDS)
    def test_valid_six_case_fixture_accepted(self):
        self.files();self.assertEqual(validate_completion(self.out,IDS)['cases'],6)
    def test_partial_case_count_rejected(self):
        self.files();self.edit('completion.json',lambda r:r.update(cases=5))
        with self.assertRaises(RuntimeError):validate_completion(self.out,IDS)
    def test_nonzero_updates_rejected(self):
        self.files();self.edit('completion.json',lambda r:r.update(ppo_updates=1))
        with self.assertRaises(RuntimeError):validate_completion(self.out,IDS)
    def test_changed_checkpoint_rejected(self):
        self.files();self.edit('completion.json',lambda r:r.update(checkpoint_unchanged=False))
        with self.assertRaises(RuntimeError):validate_completion(self.out,IDS)
    def test_wrong_iteration_rejected(self):
        self.files();self.edit('completion.json',lambda r:r.update(retained_iteration=11433))
        with self.assertRaises(RuntimeError):validate_completion(self.out,IDS)
    def test_changed_result_bytes_rejected(self):
        self.files();(self.out/'case0.pt').write_bytes(b'changed fixture')
        with self.assertRaisesRegex(RuntimeError,'checksum'):validate_completion(self.out,IDS)
    def test_missing_result_rejected(self):
        self.files();(self.out/'case0.pt').rename(self.out/'not-case0.pt')
        with self.assertRaisesRegex(RuntimeError,'Missing'):validate_completion(self.out,IDS)
    def test_path_escape_rejected(self):
        self.files();self.edit('completion.json',lambda r:r['case_files'][0].update(name='../outside.pt'))
        with self.assertRaisesRegex(RuntimeError,'filename'):validate_completion(self.out,IDS)
    def test_reordered_inventory_rejected(self):
        self.files();self.edit('completion.json',lambda r:r['case_files'].reverse())
        with self.assertRaises(RuntimeError):validate_completion(self.out,IDS)
    def test_invalid_case_rejected(self):
        self.files();self.edit('case-summaries.json',lambda r:r[0].update(valid=False))
        with self.assertRaises(RuntimeError):validate_completion(self.out,IDS)
    def test_stderr_and_stdout_both_forwarded(self):
        self.files();self.child("import sys;print('stdout marker');print('stderr marker',file=sys.stderr)")
        self.assertIn('stdout marker',self.stdout.getvalue());self.assertIn('stderr marker',self.stdout.getvalue())
    def test_live_forwarding_happens_before_worker_exit(self):
        program="import time;from pathlib import Path;print('LIVE MARKER',flush=True);p=Path("+repr(str(self.out/'seen-live'))+");end=time.time()+2\nwhile not p.exists() and time.time()<end:time.sleep(.01)\nassert p.exists(),'log not forwarded live'"
        out=self.out;memory=io.StringIO()
        class Sink:
            def write(self,text):
                memory.write(text)
                if 'LIVE MARKER' in memory.getvalue():(out/'seen-live').touch()
            def flush(self):pass
        self.files()
        run_worker([sys.executable,'-u','-c',program],ROOT,self.out,time.time()+3,IDS,console=Sink())
        self.assertTrue((self.out/'seen-live').is_file())
    def test_absolute_timeout_stops_owned_child_without_retry(self):
        begin=time.time()
        with self.assertRaises(Exception):self.child('import time;time.sleep(20)',timeout=.15)
        self.assertLess(time.time()-begin,3)
        self.assertEqual(json.loads((self.out/'parent-failure.json').read_text())['automatic_retries'],0)
    def test_hard_process_exit_zero_cannot_fake_success(self):
        with self.assertRaisesRegex(RuntimeError,'without completion'):self.child('import os;os._exit(0)')
    def test_silent_native_close_after_partial_completion_rejected(self):
        self.files();(self.out/'exit-ready.json').rename(self.out/'earlier-exit.json')
        with self.assertRaisesRegex(RuntimeError,'shutdown'):self.child('import os;os._exit(0)')
    def test_failure_marker_wins_over_valid_receipts(self):
        self.files();atomic_json(self.out/'failure.json',{'exception_type':'Fake'})
        with self.assertRaisesRegex(RuntimeError,'failure receipt'):validate_completion(self.out,IDS)
    def test_worker_entry_returns_status_to_operating_system(self):
        source=inspect.getsource(frozen_worker)
        self.assertIn('raise SystemExit(main())',source)
        self.assertIn("session.set_phase('app_start')",source)
    def test_actual_worker_entry_catches_fake_launcher_failure_before_app_exists(self):
        class Launcher:
            @staticmethod
            def add_app_launcher_args(parser):pass
            def __init__(self,args):raise RuntimeError('CPU fake launcher failed')
        module=types.ModuleType('isaaclab.app');module.AppLauncher=Launcher
        args=['frozen_worker.py','--input-dir',str(self.out),'--checkpoint',str(self.out/'unused.pt'),
            '--output-dir',str(self.out),'--deadline-unix',str(time.time()+100),'--case-id','smoke_P']
        with patch.dict(sys.modules,{'isaaclab':types.ModuleType('isaaclab'),'isaaclab.app':module}),patch.object(sys,'argv',args),patch.object(sys,'path',list(sys.path)):
            self.assertEqual(frozen_worker.main(),1)
        failure=json.loads((self.out/'failure.json').read_text())
        self.assertEqual(failure['phase'],'app_start')
        self.assertIn('CPU fake launcher failed',failure['traceback'])
    def test_actual_worker_entry_catches_missing_native_import(self):
        args=['frozen_worker.py','--output-dir',str(self.out)]
        with patch.dict(sys.modules,{'isaaclab':None,'isaaclab.app':None}),patch.object(sys,'argv',args),patch.object(sys,'path',list(sys.path)):
            self.assertEqual(frozen_worker.main(),1)
        self.assertEqual(json.loads((self.out/'failure.json').read_text())['phase'],'app_launcher_import')

if __name__=='__main__':unittest.main(verbosity=2)