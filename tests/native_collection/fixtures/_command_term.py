"""Public IsaacLab2.0 reset-method AST regression; no simulator/GPU/import."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch

R=Path(__file__).resolve().parent
PILOT=Path(__file__).resolve().parents[3]/'flux/pilot.py'


def make_term():
    source=R/'isaaclab-v2.0.0-command_manager.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='ca5545cdd62ca9ea1d663acb157ab8b1b955d18f3cd20a7b6c664e154797b901'
    tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CommandTerm')
    cls=copy.deepcopy(cls)
    cls.bases=[];cls.decorator_list=[]
    cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ['reset','_resample']]
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),cls],type_ignores=[])
    scope={'torch':torch}
    exec(compile(ast.fix_missing_locations(module),str(source),'exec'),scope)
    obj=scope['CommandTerm']()
    obj.metrics={'tracking':torch.arange(1,5,dtype=torch.float)}
    obj.command_counter=torch.full((4,),8,dtype=torch.long)
    obj.time_left=torch.zeros(4)
    obj.cfg=NS(resampling_time_range=(2.,3.))
    obj.calls=[]
    obj._resample_command=lambda ids:obj.calls.append(torch.as_tensor(ids).clone())
    return obj


def reset_node():
    return copy.deepcopy(next(n for n in ast.walk(ast.parse(PILOT.read_text()))
                             if isinstance(n,ast.Call) and ast.unparse(n.func)=='command.reset'))


class CommandResetTests(unittest.TestCase):
    def test_old_no_argument_call_reproduces_worker_typeerror(self):
        with self.assertRaisesRegex(TypeError,"object of type 'slice' has no len"):
            make_term().reset()

    def test_actual_new_pilot_call_resets_all_ids(self):
        term=make_term()
        module=ast.fix_missing_locations(ast.Module(body=[ast.Expr(value=reset_node())],type_ignores=[]))
        exec(compile(module,str(PILOT),'exec'),{'command':term,'torch':torch,'args':NS(num_envs=4),'env':NS(device='cpu')})
        self.assertTrue(torch.equal(term.calls[0],torch.arange(4)))
        self.assertTrue(torch.equal(term.command_counter,torch.ones(4,dtype=torch.long)))
        self.assertTrue(torch.equal(term.metrics['tracking'],torch.zeros(4)))
        self.assertTrue(((term.time_left>=2)&(term.time_left<=3)).all())

    def test_subset_reset_preserves_other_environments(self):
        term=make_term();term.reset(torch.tensor([1,3]))
        self.assertTrue(torch.equal(term.command_counter,torch.tensor([8,1,8,1])))
        self.assertTrue(torch.equal(term.metrics['tracking'],torch.tensor([1.,0.,3.,0.])))

    def test_empty_ids_do_not_resample(self):
        term=make_term();term.reset(torch.empty(0,dtype=torch.long))
        self.assertEqual(term.calls,[])
        self.assertTrue(torch.equal(term.command_counter,torch.full((4,),8,dtype=torch.long)))

    def test_explicit_all_ids_preserves_reset_rng_behavior(self):
        a,b=make_term(),make_term()
        torch.manual_seed(42);a.reset(torch.arange(4));after_a=torch.rand(5)
        torch.manual_seed(42);b.reset(list(range(4)));after_b=torch.rand(5)
        self.assertTrue(torch.equal(a.time_left,b.time_left))
        self.assertTrue(torch.equal(after_a,after_b))

    def test_pilot_only_diff_from_005_is_explicit_ids(self):
        raw=PILOT.read_text()
        new='command.reset(torch.arange(args.num_envs,device=env.device))'
        self.assertEqual(raw.count(new),1)
        restored=raw.replace(new,'command.reset()')
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(),
                         '050f64f81793aada26503b87dd0ba74031974a6819bc8f6dd260aa290d93d771')
        ast.parse(raw,feature_version=(3,10))


if __name__=='__main__':
    unittest.main(verbosity=2)