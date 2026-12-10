"""Offline-only layout and real-vendor CPU lifecycle regressions.

The simulator, constructor, writer and clock are replaced by the existing small
CPU harness. This does not invoke gm-run, Flux, a GPU or a model provider.
"""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
FIXTURES = ROOT/'fixtures'
PILOT = REPO/'flux/pilot.py'
BOOTSTRAP = REPO/'flux/personal_bootstrap.py'
sys.path.insert(0, str(FIXTURES))
import _handoff as handoff
import _lifecycle as life
from smoke_default_ast import default_mode_tree


def tree(path):
    return ast.parse(path.read_text())


def same(a, b):
    return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)


def layout(path):
    scope = {'Path': Path, '__file__': str(path)}
    for n in tree(path).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            if n.targets[0].id in {'ROOT', 'INPUT', 'OUTPUT_ROOT', 'INPUT_CACHE_ROOT'}:
                exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),scope)
    return scope


@contextlib.contextmanager
def candidate_lifecycle():
    compile_original = life.compile_nodes
    def compile_with_imports(nodes, scope, path):
        scope.setdefault('Path', Path)
        return compile_original(nodes, scope, path)
    with patch.object(handoff, 'PILOT', PILOT), patch.object(life, 'compile_nodes', compile_with_imports):
        yield


class NativeCollectionTests(unittest.TestCase):
    def test_outputs_are_inside_source_logs_like_the_example(self):
        cfg=layout(BOOTSTRAP)
        self.assertEqual(cfg['OUTPUT_ROOT'], cfg['ROOT']/'logs'/'feet10500')

    def test_extracted_baseline_is_outside_source_tree(self):
        cfg=layout(BOOTSTRAP)
        self.assertFalse(cfg['INPUT_CACHE_ROOT'].is_relative_to(cfg['ROOT']))
        self.assertEqual(cfg['INPUT'], Path('/personal/pilot-inputs.tar.gz'))

    def test_bootstrap_has_only_the_reviewed_layout_changes(self):
        old=tree(FIXTURES/'bootstrap-062.py')
        new=default_mode_tree(tree(BOOTSTRAP))
        old.body=old.body[1:]
        new.body=new.body[1:]
        old_out=next(n for n in old.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='OUTPUT_ROOT')
        new.body=[copy.deepcopy(old_out) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='OUTPUT_ROOT' else n
                  for n in new.body if not (isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='INPUT_CACHE_ROOT')]
        class RestoreInputs(ast.NodeTransformer):
            def visit_Assign(self,n):
                if ast.unparse(n.targets[0])=='inputs':
                    n.value=ast.parse("ROOT/'verified-personal-inputs'",mode='eval').body
                return self.generic_visit(n)
            def visit_Expr(self,n):
                if ast.unparse(n).startswith('inputs.parent.mkdir('): return None
                return self.generic_visit(n)
        new=RestoreInputs().visit(new)
        self.assertTrue(same(old,new),'Unreviewed bootstrap change')

    def test_input_verifier_is_identical_to_the_executed_062_version(self):
        old=next(n for n in tree(FIXTURES/'bootstrap-062.py').body
                 if isinstance(n,ast.FunctionDef) and n.name=='unpack_verified')
        new=next(n for n in tree(BOOTSTRAP).body if isinstance(n,ast.FunctionDef) and n.name=='unpack_verified')
        self.assertTrue(same(old,new))

    def test_pilot_has_only_layout_and_final_native_save_changes_from_logger_candidate(self):
        old=tree(FIXTURES/'logger-candidate-pilot.py')
        new=default_mode_tree(tree(PILOT))
        class RestorePilot(ast.NodeTransformer):
            def visit_Assign(self,n):
                target=ast.unparse(n.targets[0])
                if target=='OUT' and isinstance(n.value,ast.BinOp) and 'manual' in ast.unparse(n.value):
                    n.value=ast.parse("ROOT/'outputs/feet10500'",mode='eval').body
                if target=='platform_checkpoint': return None
                return self.generic_visit(n)
            def visit_Expr(self,n):
                code=ast.unparse(n)
                if code=='runner.save(str(platform_checkpoint))' or code.startswith("event('platform_checkpoint_local_saved'"):
                    return None
                return self.generic_visit(n)
        self.assertTrue(same(old,RestorePilot().visit(new)),'Unreviewed training change')

    def test_python310_syntax(self):
        for path in [BOOTSTRAP,PILOT,REPO/'ppo_entry.py',REPO/'flux/collection_probe.py']:
            ast.parse(path.read_text(),feature_version=(3,10))

    def test_final_native_checkpoint_on_normal_completion(self):
        with candidate_lifecycle(), contextlib.redirect_stdout(io.StringIO()):
            f=handoff.fixture(); f.run()
        native=f.out/'train'/f'model_{f.runner.current_learning_iteration}.pt'
        self.assertTrue(native.is_file())
        got=torch.load(native,map_location='cpu',weights_only=True)
        expected=torch.load(f.out/'final_checkpoint.pt',map_location='cpu',weights_only=True)
        self.assertTrue(all(torch.equal(v,expected['model_state_dict'][k]) for k,v in got['model_state_dict'].items()))
        self.assertEqual(hashlib.sha256(f.checkpoint.read_bytes()).hexdigest(),f.before)
        records=handoff.events(f,'platform_checkpoint_local_saved')
        self.assertEqual(len(records),1)
        self.assertFalse(records[0]['platform_download_verified'])
        self.assertEqual(records[0]['sha256'],hashlib.sha256(native.read_bytes()).hexdigest())

    def test_final_native_checkpoint_on_controlled_soft_stop(self):
        with candidate_lifecycle(), contextlib.redirect_stdout(io.StringIO()):
            f=handoff.fixture(soft_stop=True); f.run()
        self.assertEqual(f.runner.completed,1)
        self.assertTrue((f.out/'train'/f'model_{f.runner.current_learning_iteration}.pt').is_file())
        self.assertEqual(len(handoff.events(f,'training_soft_deadline_reached')),1)

    def test_existing_six_real_vendor_lifecycle_regressions(self):
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(handoff.PilotHandoffTests)
        stream=io.StringIO()
        with candidate_lifecycle(), contextlib.redirect_stdout(stream):
            result=unittest.TextTestRunner(stream=stream,verbosity=1).run(suite)
        self.assertTrue(result.wasSuccessful(),stream.getvalue()[-9000:])
        self.assertEqual(result.testsRun,6)


class ProbeTests(unittest.TestCase):
    def invoke(self,label,root,wait='0'):
        return subprocess.run([sys.executable,str(REPO/'flux/collection_probe.py'),
                               '--label',label,'--output-root',str(root),'--wait-seconds',wait],
                              env={'PATH':os.defpath,'HOME':str(ROOT),'TMPDIR':str(ROOT),
                                   'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1',
                                   'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'},
                              capture_output=True,text=True,timeout=25)

    def test_real_cpu_probe_receipt_matches_synthetic_checkpoint(self):
        work=Path(tempfile.mkdtemp(prefix='probe-cpu-'))
        p=self.invoke('PROBE_CPU_TEST',work)
        self.assertEqual(p.returncode,0,p.stderr[-3000:])
        receipt=json.loads((work/'PROBE_CPU_TEST/local-receipt.json').read_text())
        checkpoint=work/'PROBE_CPU_TEST/model_0.pt'
        self.assertEqual(receipt['sha256'],hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        self.assertGreater(receipt['bytes'],8000000)
        self.assertFalse(receipt['platform_download_verified'])
        value=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.assertTrue(value['probe_only'] and value['not_a_robot_policy'])
        self.assertEqual(list(value['model_state_dict']),['synthetic_probe_tensor'])
        self.assertFalse((work/'PROBE_CPU_TEST/checkpoint.pending').exists())

    def test_rejects_old_task_identity(self):
        work=Path(tempfile.mkdtemp(prefix='probe-label-'))
        p=self.invoke('TASK_20261210_062',work)
        self.assertNotEqual(p.returncode,0)
        self.assertEqual(list(work.iterdir()),[])

    def test_never_overwrites_existing_output(self):
        work=Path(tempfile.mkdtemp(prefix='probe-exclusive-'))
        target=work/'PROBE_EXISTING';target.mkdir()
        marker=target/'model_0.pt';marker.write_bytes(b'PRESERVE_EXISTING')
        p=self.invoke('PROBE_EXISTING',work)
        self.assertNotEqual(p.returncode,0)
        self.assertEqual(marker.read_bytes(),b'PRESERVE_EXISTING')

    def test_rejects_unbounded_observation_window(self):
        work=Path(tempfile.mkdtemp(prefix='probe-window-'))
        p=self.invoke('PROBE_BAD_WINDOW',work,wait='9999')
        self.assertNotEqual(p.returncode,0)
        self.assertEqual(list(work.iterdir()),[])


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)