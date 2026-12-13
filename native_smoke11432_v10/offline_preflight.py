"""Deterministic CPU source/config audit and real checkpoint forward check.

Explicit constructor arguments only: this is NOT a native config instantiation,
IsaacLab integration test, or a policy quality experiment. No remote APIs.
"""
import argparse,ast,contextlib,copy,hashlib,io,json,sys,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ARCHIVE_SHA='3c17260db38b9895f5fdc1fd2ecd17b8cb2937e120b1e3d2176a915b7221e72b'
CHECKPOINT_SHA='af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'

def literal(node):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='SceneEntityCfg':
        if len(node.args)!=1:raise ValueError('Unsupported SceneEntityCfg arguments')
        return {'name':ast.literal_eval(node.args[0]),**{k.arg:literal(k.value) for k in node.keywords}}
    if isinstance(node,ast.Dict):return {literal(k):literal(v) for k,v in zip(node.keys,node.values)}
    if isinstance(node,(ast.Tuple,ast.List)):return [literal(v) for v in node.elts]
    return ast.literal_eval(node)

def explicit_events(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='VelocityEventCfg')
    out={}
    for node in cls.body:
        if not isinstance(node,ast.Assign):continue
        if not isinstance(node.value,ast.Call) or not isinstance(node.value.func,ast.Name) or node.value.func.id!='EventTerm':
            raise ValueError('Unsupported event definition')
        name=node.targets[0].id;out[name]={}
        for kw in node.value.keywords:
            if kw.arg=='func':
                if not isinstance(kw.value,ast.Attribute):raise ValueError('Unsupported callable expression')
                out[name]['func_leaf_name']=kw.value.attr
            else:out[name][kw.arg]=literal(kw.value)
    return out

def compare_explicit(actual,expected,path=''):
    if isinstance(actual,dict):
        if not isinstance(expected,dict):raise ValueError('Wrong expected node at '+path)
        count=0
        for k,v in actual.items():
            if k not in expected:raise ValueError('Missing captured key '+path+'.'+k)
            count+=compare_explicit(v,expected[k],path+'.'+k)
        return count
    if actual!=expected:raise ValueError('Explicit source/captured mismatch at '+path)
    return 1

def audit_events(source,baseline):
    events=explicit_events(source)
    if set(events)!=set(baseline):raise ValueError('Event name inventory differs')
    leaves=0
    for name,values in events.items():
        values=copy.deepcopy(values);func=values.pop('func_leaf_name')
        if func!=baseline[name]['func'].split('.')[-1]:raise ValueError('Event callable name differs: '+name)
        leaves+=1+compare_explicit(values,baseline[name],name)
    return {'event_count':len(events),'explicit_matching_leaves':leaves,
        'native_defaults_checked':False,'full_callable_resolution_checked':False}

def isolated_actor_class(torch):
    # CPU-only isolation of the unchanged captured class/function, not a mock model.
    # The full package imports GitPython; that optional dependency is absent here.
    files=[(ROOT/'rsl_rl_lib/rsl_rl/utils/utils.py','resolve_nn_activation',ast.FunctionDef),
        (ROOT/'rsl_rl_lib/rsl_rl/modules/actor_critic.py','ActorCritic',ast.ClassDef)]
    namespace={'torch':torch,'nn':torch.nn,'Normal':torch.distributions.Normal}
    hashes={}
    for path,name,kind in files:
        source=path.read_text();tree=ast.parse(source)
        nodes=[n for n in tree.body if isinstance(n,kind) and n.name==name]
        if len(nodes)!=1:raise RuntimeError('Ambiguous captured definition '+name)
        definition=ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))
        exec(compile(definition,str(path),'exec'),namespace)
        hashes[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return namespace['ActorCritic'],hashes

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest()!=ARCHIVE_SHA:raise RuntimeError('Original archive hash mismatch')
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=CHECKPOINT_SHA:raise RuntimeError('11432 hash mismatch')
    with tarfile.open(args.archive,'r:gz') as t:baseline=json.load(t.extractfile('baseline-config.json'))
    source=(ROOT/'source/limx_rl_forge/limx_rl_forge/tasks/locomotion/robots/oli/31dof/velocity_env_cfg.py').read_text()
    event_report=audit_events(source,baseline['env_cfg']['events'])
    plan=json.loads((ROOT/'task-plan.json').read_text())
    if plan['captured_events']!=baseline['env_cfg']['events']:raise RuntimeError('Plan events do not match original capture')
    import torch
    ActorCritic,source_hashes=isolated_actor_class(torch)
    torch.set_num_threads(2)
    loaded=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if loaded['iter']!=11432:raise RuntimeError('Wrong iteration')
    state=loaded['model_state_dict']
    dims=(state['actor.0.weight'].shape[1],state['critic.0.weight'].shape[1],state['actor.6.weight'].shape[0])
    if dims!=(510,167,31):raise RuntimeError('Unexpected native checkpoint dimensions')
    with torch.random.fork_rng(devices=[]),contextlib.redirect_stdout(io.StringIO()):
        torch.manual_seed(10433)
        policy=ActorCritic(*dims,**baseline['policy_cfg']).cpu()
        policy.load_state_dict(state,strict=True);policy.requires_grad_(False);policy.eval()
        before={k:v.detach().clone() for k,v in policy.state_dict().items()}
        # Synthetic vectors are only an architecture/inference smoke check, NOT rollouts.
        actor=torch.zeros(64,510);actor[1:32,:102]=torch.randn(31,102)*.05
        actor[32:]=torch.randn(32,510)*.05
        critic=torch.zeros(64,167)
        with torch.inference_mode():
            action=policy.act_inference(actor);value=policy.evaluate(critic)
        if action.shape!=(64,31) or value.shape!=(64,1):raise RuntimeError('Output dimensions differ')
        if not bool(torch.isfinite(action).all() and torch.isfinite(value).all()):raise RuntimeError('Nonfinite synthetic forward')
        if not all(torch.equal(v,policy.state_dict()[k]) for k,v in before.items()):raise RuntimeError('Frozen weights changed')
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=CHECKPOINT_SHA:raise RuntimeError('Input checkpoint changed')
    report={'cpu_only':True,'checkpoint_sha256':CHECKPOINT_SHA,'iteration':11432,
        'actor_obs':510,'critic_obs':167,'actions':31,'synthetic_batch':64,
        'strict_state_load':True,'actor_and_critic_forward_finite':True,'policy_tensors_unchanged':True,
        'unchanged_class_and_activation_extracted_by_ast':True,'captured_model_source_sha256':source_hashes,
        'full_rsl_package_import_tested':False,'cpu_full_import_blocker':'GitPython absent; not evidence about GPU image',
        'original_checkpoint_file_unchanged':True,'events':event_report,
        'task_plan_matches_original_events':True,'training_updates':0,'gpu_execution_attempted':False,
        'isaaclab_native_tested':False,'task355_root_cause_confirmed':False,
        'sensor_probe_difference_confirmed':'v3/v4 omit prior evaluator set_joint_position_target and sensor force_recompute update',
        'quality_or_stability_claim':False}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()