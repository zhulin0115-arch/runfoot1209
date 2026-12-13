"""Source-backed native order gate; only a proven-inactive recorder branch is pruned.

Does not change the environment or enable/disable recording. An unknown recorder
state cannot justify pruning. Actual per-step observation/command checks remain.
"""
import ast
import hashlib
import inspect
import json
import textwrap

MARKERS=('termination_manager.compute','_reset_idx','command_manager.compute','observation_manager.compute')
RECORDER='self.recorder_manager.active_terms'

def inactive_recorder_guard(test):
    if ast.unparse(test)==RECORDER:return True
    return (isinstance(test,ast.Compare) and len(test.ops)==1 and isinstance(test.ops[0],ast.Gt)
        and len(test.comparators)==1 and isinstance(test.comparators[0],ast.Constant)
        and type(test.comparators[0].value) is int and test.comparators[0].value==0
        and isinstance(test.left,ast.Call) and isinstance(test.left.func,ast.Name)
        and test.left.func.id=='len' and len(test.left.args)==1 and not test.left.keywords
        and ast.unparse(test.left.args[0])==RECORDER)

def marker(node):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
        name=ast.unparse(node.func)
        for key in MARKERS:
            if name=='self.'+key:return key
    return None

def analyze_step(source,*,recorder_active_terms=None):
    text=textwrap.dedent(source)
    tree=ast.parse(text)
    # Nested function/class calls are not evidence about the actual step body.
    if any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))
           for top in tree.body for n in ast.walk(top)
           if n is not top):
        raise RuntimeError('Nested definitions cannot verify native step order')
    calls={key:[] for key in MARKERS}
    excluded=[]
    inactive_nodes=set()
    for branch in ast.walk(tree):
        if isinstance(branch,ast.If) and inactive_recorder_guard(branch.test):
            if recorder_active_terms==0 and type(recorder_active_terms) is int:
                # Else branches still execute; never discard those.
                for statement in branch.body:
                    for n in ast.walk(statement):
                        if marker(n):
                            if marker(n)!='observation_manager.compute':
                                raise RuntimeError('Native control stage inside recorder branch')
                            inactive_nodes.add(id(n))
                            excluded.append({'marker':marker(n),'line':n.lineno,
                                'guard':ast.unparse(branch.test),'reason':'observed recorder_active_terms=0'})
    raw={key:[] for key in MARKERS}
    for node in ast.walk(tree):
        key=marker(node)
        if key:
            position=[node.lineno,node.col_offset]
            raw[key].append(position)
            if id(node) not in inactive_nodes:calls[key].append(position)
    return {'source_sha256':hashlib.sha256(text.encode()).hexdigest(),
        'recorder_active_terms':recorder_active_terms,'raw_calls':raw,
        'effective_calls':calls,'excluded_inactive_observations':excluded}

def verify_step_order(source,*,recorder_active_terms=None):
    report=analyze_step(source,recorder_active_terms=recorder_active_terms)
    counts={key:len(value) for key,value in report['effective_calls'].items()}
    if any(count!=1 for count in counts.values()):
        raise RuntimeError('Missing/duplicate native stage call: '+json.dumps(report,sort_keys=True))
    positions=[report['effective_calls'][key][0] for key in MARKERS]
    if positions!=sorted(positions) or len({tuple(p) for p in positions})!=4:
        raise RuntimeError('Unverified native pre-reset/command/observation order: '+json.dumps(report,sort_keys=True))
    return {**report,'markers':MARKERS,'source_order_verified':True}

def inspect_native_step(env):
    source=inspect.getsource(type(env).step)
    recorder=getattr(env,'recorder_manager',None)
    active=getattr(recorder,'active_terms',None)
    count=len(active) if isinstance(active,(list,tuple,dict,set)) else None
    report=analyze_step(source,recorder_active_terms=count)
    return source,count,{**report,'source':textwrap.dedent(source),
        'step_class':type(env).__module__+'.'+type(env).__qualname__}