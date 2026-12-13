import hashlib,json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import isolated_smoke_workers as m
from worker_runtime import atomic_json

class IsolatedSmokeTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='v8-lifecycle-cpu-',dir='/workspace/flux-review'))
        self.out=self.root/'out';self.out.mkdir()
        self.checkpoint=self.root/'checkpoint.bin';self.checkpoint.write_bytes(b'cpu-fixture')
        self.hash=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.calls=[];self.deadline=time.time()+120
        self.kw=dict(command=['python','worker.py','--output-dir',str(self.out),'--deadline-unix',str(self.deadline)],
            root=self.root,out=self.out,deadline=self.deadline,checkpoint=self.checkpoint,
            case_ids=['smoke_P','smoke_slew'],run_child=self.child)
    def child(self,command,root,out,deadline,ids):
        self.assertEqual(deadline,self.deadline)
        self.assertEqual(command[-2:],['--case-id',ids[0]])
        self.assertEqual(command[command.index('--output-dir')+1],str(out.resolve()))
        self.assertEqual(len(ids),1);self.calls.append(ids[0])
        data=b'cpu-result-'+ids[0].encode();name=ids[0]+'.pt'
        (out/name).write_bytes(data)
        row={'id':ids[0],'name':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        atomic_json(out/'case-summaries.json',[{'id':ids[0],'valid':True,'smoke_only':True}])
        atomic_json(out/'completion.json',{'complete':True,'cases':1,'ppo_updates':0,'smoke_only':True,
            'checkpoint_unchanged':True,'candidate_promoted':False,'retained_iteration':11432,'case_files':[row]})
        atomic_json(out/'exit-ready.json',{'normal_exit':True,'ppo_updates':0})
    def run_cases(self):
        with patch.object(m,'CHECKPOINT_SHA',self.hash):return m.run_isolated_smoke_cases(**self.kw)
    def test_two_distinct_children_and_aggregate(self):
        receipt=self.run_cases()
        self.assertEqual(self.calls,['smoke_P','smoke_slew'])
        self.assertEqual(receipt['cases'],2)
        self.assertTrue(all(r['normal_shutdown_verified'] for r in receipt['isolated_workers']))
    def test_first_failure_never_starts_second_or_retries(self):
        def fail(*args):self.calls.append('failed');raise RuntimeError('native child failed')
        self.kw['run_child']=fail
        with self.assertRaisesRegex(RuntimeError,'native child failed'):self.run_cases()
        self.assertEqual(self.calls,['failed']);self.assertFalse((self.out/'completion.json').exists())
    def test_second_failure_cannot_create_complete_receipt(self):
        def fail_second(*args):
            if args[-1]==['smoke_slew']:raise RuntimeError('second child failed')
            return self.child(*args)
        self.kw['run_child']=fail_second
        with self.assertRaisesRegex(RuntimeError,'second child failed'):self.run_cases()
        self.assertEqual(self.calls,['smoke_P']);self.assertFalse((self.out/'completion.json').exists())
    def test_missing_normal_shutdown_never_accepted(self):
        def incomplete(command,root,out,deadline,ids):
            # Build a nominal completion with no exit-ready receipt.
            atomic_json(out/'completion.json',{'complete':True})
        self.kw['run_child']=incomplete
        with self.assertRaisesRegex(RuntimeError,'normal shutdown'):self.run_cases()
    def test_corrupt_child_file_rejected(self):
        def corrupt(*args):
            self.child(*args);out=args[2];(out/(args[-1][0]+'.pt')).write_bytes(b'corrupt')
        self.kw['run_child']=corrupt
        with self.assertRaisesRegex(RuntimeError,'checksum'):self.run_cases()
    def test_short_budget_starts_no_child(self):
        self.kw['deadline']=time.time()+20
        with self.assertRaises(TimeoutError):self.run_cases()
        self.assertEqual(self.calls,[])
    def test_checkpoint_mutation_prevents_aggregate_success(self):
        def mutate(*args):
            self.child(*args)
            if args[-1]==['smoke_slew']:self.checkpoint.write_bytes(b'changed')
        self.kw['run_child']=mutate
        with self.assertRaisesRegex(RuntimeError,'checkpoint changed'):self.run_cases()
        self.assertFalse((self.out/'completion.json').exists())
    def test_wrong_case_order_cannot_run(self):
        self.kw['case_ids']=['smoke_slew','smoke_P']
        with self.assertRaisesRegex(RuntimeError,'ordered smoke'):self.run_cases()
        self.assertEqual(self.calls,[])

if __name__=='__main__':unittest.main(verbosity=2)