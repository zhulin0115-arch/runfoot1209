"""CPU-only checks; all test files retained, no Isaac, network or task calls."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
import uuid

import torch

REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO/'flux'),str(Path(__file__).resolve().parent)]
import baseline_evaluation as baseline
from baseline_default_ast import baseline_default_tree


def fixture():
    root=REPO/'.baseline-evaluation-tests'/uuid.uuid4().hex
    root.mkdir(parents=True)
    checkpoint=root/'original.pt';checkpoint.write_bytes(b'original baseline test stub')
    out=root/'out';out.mkdir()
    policy=torch.nn.Linear(2,2)
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-5)
    forbidden=lambda *a,**k: (_ for _ in ()).throw(AssertionError('training called'))
    runner=NS(completed=0,current_learning_iteration=10500,
              alg=NS(policy=policy,optimizer=optimizer,update=forbidden),learn=forbidden)
    rows=[dict(phase='baseline10500',command_mps=s,num_envs=4096,survived_18s=4096,
               terminated_or_truncated_18s=0,mean_vx_survivor_samples=s,
               mean_tilt_rad_survivor_samples=0.04,pair_contact_events_control_sampled=1,
               pair_contact_duration_control_sampled_s=0.01,valid_sample_count=4096000,
               contact_sampling_dt_s=0.01,force_threshold_N=1.0) for s in (2.5,2.85,3.25)]
    scalars=[];closed=[];events=[]
    writer=NS(add_scalar=lambda *args:scalars.append(args),flush=lambda:None,close=lambda:closed.append(True))
    kwargs=dict(runner=runner,evaluate=lambda phase:copy.deepcopy(rows),out=out,checkpoint=checkpoint,
                expected_input_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                worker_deadline=1900,event=lambda name,**kw:events.append((name,kw)),
                writer_factory=lambda:writer,clock=NS(time=lambda:1000))
    return NS(**locals())


class BaselineTests(unittest.TestCase):
    def fail_run(self,f):
        with self.assertRaises(RuntimeError):baseline.run_baseline_evaluation(**f.kwargs)
        self.assertFalse((f.out/'completion.json').exists())

    def test_success_zero_updates_and_persistent_result(self):
        f=fixture();r=baseline.run_baseline_evaluation(**f.kwargs)
        self.assertEqual(r['updates'],0);self.assertTrue(r['model_unchanged'])
        self.assertEqual(json.loads((f.out/'completion.json').read_text()),r)
        self.assertEqual(len(r['evaluations']),3);self.assertTrue(f.closed)
        self.assertFalse(list(f.out.rglob('*.pt')))

    def test_chart_speed_axis_and_all_records(self):
        f=fixture();baseline.run_baseline_evaluation(**f.kwargs)
        points=[x for x in f.scalars if x[0]=='BaselineEval/mean_vx_survivor_samples']
        self.assertEqual(points,[('BaselineEval/mean_vx_survivor_samples',2.5,250),
                                 ('BaselineEval/mean_vx_survivor_samples',2.85,285),
                                 ('BaselineEval/mean_vx_survivor_samples',3.25,325)])

    def test_completed_training_rejected(self):
        f=fixture();f.runner.completed=1;self.fail_run(f)

    def test_wrong_initial_iteration(self):
        f=fixture();f.runner.current_learning_iteration=10501;self.fail_run(f)

    def test_bad_hash(self):
        f=fixture();f.kwargs['expected_input_sha']='a'*64;self.fail_run(f)

    def test_insufficient_deadline(self):
        f=fixture();f.kwargs['worker_deadline']=1300;self.fail_run(f)

    def test_existing_result_rejected(self):
        f=fixture();(f.out/'baseline_evaluation.json').write_text('{}');self.fail_run(f)

    def test_incomplete_speed_grid(self):
        f=fixture();f.rows.pop();self.fail_run(f)

    def test_wrong_environment_count(self):
        f=fixture();f.rows[0]['num_envs']=32;self.fail_run(f)

    def test_bad_survival_accounting(self):
        f=fixture();f.rows[0]['survived_18s']=4095;self.fail_run(f)

    def test_missing_metric(self):
        f=fixture();f.rows[0].pop('mean_vx_survivor_samples');self.fail_run(f)

    def test_nonfinite_metrics(self):
        f=fixture();f.rows[0]['mean_vx_survivor_samples']=float('nan');self.fail_run(f)

    def test_changed_sampling_rejected(self):
        f=fixture();f.rows[0]['contact_sampling_dt_s']=0.02;self.fail_run(f)

    def test_policy_mutation_detected(self):
        f=fixture()
        def evaluate(phase):
            with torch.no_grad():next(f.policy.parameters()).add_(1)
            return f.rows
        f.kwargs['evaluate']=evaluate;self.fail_run(f)

    def test_optimizer_mutation_detected(self):
        f=fixture()
        def evaluate(phase):
            f.optimizer.param_groups[0]['lr']=0.5;return f.rows
        f.kwargs['evaluate']=evaluate;self.fail_run(f)

    def test_input_mutation_detected(self):
        f=fixture()
        def evaluate(phase):
            f.checkpoint.write_bytes(b'corrupt test input');return f.rows
        f.kwargs['evaluate']=evaluate;self.fail_run(f)

    def test_training_methods_are_blocked_and_restored(self):
        for name in ('learn','update','step'):
            with self.subTest(name=name):
                f=fixture();obj={'learn':f.runner,'update':f.runner.alg,'step':f.optimizer}[name]
                before=getattr(obj,name)
                def evaluate(phase):getattr(obj,name)()
                f.kwargs['evaluate']=evaluate;self.fail_run(f)
                self.assertEqual(getattr(obj,name),before)

    def test_default_and_smoke_whole_module_ast_unchanged(self):
        expected={
            'ppo_entry.py':'d27e1ec5c0e6834fb762262761f37127f7378251fc84a87b9fdc16fb47d92756',
            'flux/personal_bootstrap.py':'eec02be99af1179661ffb8dcc0049c286868d519fed210af2c32a3ccc6ae5562',
            'flux/pilot.py':'6d871b5b5e2062a7ffa2d7298d0aee2c4d930dac813ae06d02c40b3ccc84b537'}
        for name,digest in expected.items():
            with self.subTest(name=name):
                new=baseline_default_tree(ast.parse((REPO/name).read_text()))
                self.assertEqual(hashlib.sha256(ast.dump(new,include_attributes=False).encode()).hexdigest(),digest)

    def test_evaluation_function_ast_unchanged(self):
        def evaluate_ast(path):
            return ast.dump(next(n for n in ast.parse(path.read_text()).body
                                 if isinstance(n,ast.FunctionDef) and n.name=='evaluate'))
        self.assertEqual(hashlib.sha256(evaluate_ast(REPO/'flux/pilot.py').encode()).hexdigest(),
                         '415bb888161d0140bc4034a3fb8479e6d3dbbb10ea7edd430a7c44db7e8fcd02')

    def test_python310_syntax(self):
        for name in ('ppo_entry.py','flux/pilot.py','flux/personal_bootstrap.py','flux/baseline_evaluation.py'):
            ast.parse((REPO/name).read_text(),feature_version=(3,10))


if __name__=='__main__':unittest.main(verbosity=2)