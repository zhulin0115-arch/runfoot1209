"""Dedicated GPU evaluation worker. Imported safely; main() needs IsaacLab.

Never invoke locally for CPU validation. task_entry.py is the bounded parent.
"""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path


def evaluate(session):
    root=Path(__file__).resolve().parent
    sys.path[:0]=[str(root/'source/limx_rl_forge'),str(root/'rsl_rl_lib'),str(root/'scripts/rsl_rl')]
    session.set_phase('app_launcher_import')
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--deadline-unix',type=float,required=True)
    p.add_argument('--case-id',required=True,choices=('smoke_P','smoke_slew'))
    AppLauncher.add_app_launcher_args(p);args=p.parse_args()
    from graceful_shutdown_request import request_graceful_shutdown,verify_graceful_shutdown
    request_graceful_shutdown(args)
    session.set_phase('app_start')
    session.app=AppLauncher(args).app
    # Capture the actual native implementation before rollout or any close.
    # Missing source/unknown flags are explicit diagnostics, not guessed values.
    from shutdown_diagnostics import capture_shutdown
    from worker_runtime import atomic_json
    import carb.settings
    session.set_phase('shutdown_request_readback')
    shutdown_request=verify_graceful_shutdown(session.app,
        carb.settings.get_settings().get('/app/fastShutdown'))
    atomic_json(args.output_dir/'shutdown-request-readback.json',shutdown_request)
    session.emit('shutdown_request_readback',**shutdown_request)
    session.set_phase('startup_shutdown_diagnostics')
    shutdown_context=capture_shutdown(session.app)
    atomic_json(args.output_dir/'startup-shutdown-context.json',shutdown_context)
    session.emit('startup_shutdown_context',**shutdown_context)
    session.set_phase('native_imports')
    import torch,gymnasium as gym
    import omni.usd
    from pxr import UsdPhysics
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    import limx_rl_forge.tasks
    from wrappers import LimxDrlEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from config_compare import differences,canonical
    from foot_geometry import collision_envelope
    import feet_safety as safety
    from case_plan import CHECKPOINT_SHA
    from native_smoke_loop import SMOKE_CASES as CASES,run_smoke as evaluate_frozen_heading
    CASES=tuple(case for case in CASES if case['id']==args.case_id)
    if len(CASES)!=1:raise RuntimeError('Exactly one native case per process required')
    from pair_probe import run_pair_probe
    out=args.output_dir
    def event(name,**fields):
        row={'event':name,'time_unix':time.time(),**fields}
        print(json.dumps(row),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    def reserve(seconds=15):
        if time.time()>args.deadline_unix-seconds:raise RuntimeError('Absolute budget reserve reached')
    def forbidden(*a,**k):raise RuntimeError('Frozen evaluation: training forbidden')
    try:
        session.set_phase('checkpoint_and_input_checks')
        if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one CUDA GPU required')
        torch.set_num_threads(4)
        payload=args.checkpoint.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=CHECKPOINT_SHA:raise RuntimeError('Checkpoint SHA mismatch')
        loaded=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        if loaded['iter']!=11432:raise RuntimeError('Checkpoint iteration mismatch')
        original=json.loads((args.input_dir/'baseline-config.json').read_text())
        plan=json.loads((root/'task-plan.json').read_text())
        rows=[];case_files=[]
        for case in CASES:
            session.set_phase('case_config',case=case['id'])
            reserve(30);event('case_start',smoke_only=True,**case);torch.manual_seed(case['seed'])
            task='LimX-Oli-31dof-Velocity'
            cfg=load_cfg_from_registry(task,'env_cfg_entry_point')
            agent=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
            for section in ('actions','observations','events'):
                if differences(getattr(cfg,section).to_dict(),original['env_cfg'][section]):
                    raise RuntimeError('Captured config differs: '+section)
            if canonical(cfg.events.to_dict())!=plan['captured_events']:
                raise RuntimeError('Frozen event config mismatch')
            if not cfg.scene.robot.spawn.articulation_props.enabled_self_collisions:
                raise RuntimeError('Self collisions disabled')
            cfg.scene.robot.spawn.usd_path=str(args.input_dir/'humanoid-description/HU_D04_description/usd/HU_D04_01.usd')
            cfg.scene.num_envs=16;cfg.seed=case['seed'];cfg.sim.device='cuda:0'
            if case['condition']=='nominal':
                # Diagnostic-only nominal protocol, not training disturbance edits.
                for name,term in vars(cfg.events).items():
                    if getattr(term,'mode',None)=='interval':setattr(cfg.events,name,None)
            cfg.scene.feet_pair=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/left_ankle_roll_link',
                filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/right_ankle_roll_link'],
                update_period=cfg.sim.dt,history_length=0,track_air_time=False)
            raw=None
            try:
                session.set_phase('environment_create')
                raw=gym.make(task,cfg=cfg);env=raw.unwrapped;robot=env.scene['robot']
                session.set_phase('foot_geometry')
                stage=omni.usd.get_context().get_stage();ids=[];offsets=[];sizes=[]
                for name in ('left_ankle_roll_link','right_ankle_roll_link'):
                    found,_=robot.find_bodies(name)
                    if len(found)!=1:raise RuntimeError('Ambiguous foot ID')
                    ids.extend(found)
                    matches=[prim for prim in stage.Traverse() if prim.GetName()==name
                        and '/env_0/' in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
                    if len(matches)!=1:raise RuntimeError('Ambiguous foot USD')
                    geometry=collision_envelope(matches[0]);offsets.append(geometry['offset']);sizes.append(geometry['half_size'])
                env._feet_safety_ids=ids
                env._feet_safety_offsets=torch.tensor(offsets,device=env.device)
                env._feet_safety_half_sizes=torch.tensor(sizes,device=env.device)
                wrapped=LimxDrlEnvWrapper(raw)
                session.set_phase('pair_sensor_positive_control')
                # Captured positive-control method: geometric ankle overlap, not a policy result.
                probe_result=run_pair_probe(env,robot,safety,cfg.sim.dt,reserve)
                event('pair_sensor_positive_control',case=case['id'],**probe_result)
                wrapped.reset()
                session.set_phase('frozen_policy_load')
                train_cfg=agent.to_dict();train_cfg.update(logger='tensorboard',device='cuda:0',empirical_normalization=False)
                runner=OnPolicyRunner(wrapped,copy.deepcopy(train_cfg),log_dir=None,device='cuda:0')
                runner.alg.policy.load_state_dict(loaded['model_state_dict'],strict=True)
                runner.alg.policy.requires_grad_(False)
                runner.learn=forbidden;runner.alg.update=forbidden;runner.alg.optimizer.step=forbidden
                before={k:v.detach().cpu().clone() for k,v in runner.alg.policy.state_dict().items()}
                session.set_phase('frozen_rollout')
                result=evaluate_frozen_heading(runner=runner,wrapped=wrapped,env=env,robot=robot,safety=safety,
                    speed=case['speed'],slew_limited=case['slew_limited'],seed=case['seed'],
                    deadline=args.deadline_unix,pair_sensor_positive_control_verified=True)
                if any(not torch.equal(v,runner.alg.policy.state_dict()[k].detach().cpu()) for k,v in before.items()):
                    raise RuntimeError('Frozen policy changed')
                session.set_phase('case_save_and_verify')
                torch.save(result,out/(case['id']+'.pt'))
                verified=torch.load(out/(case['id']+'.pt'),map_location='cpu',weights_only=True)
                if verified['summary']!=result['summary']:raise RuntimeError('Result readback mismatch')
                saved=out/(case['id']+'.pt')
                case_files.append({'id':case['id'],'name':saved.name,'bytes':saved.stat().st_size,
                    'sha256':hashlib.sha256(saved.read_bytes()).hexdigest()})
                rows.append({'id':case['id'],**result['summary']})
                (out/'case-summaries.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
                event('case_complete',id=case['id'],valid=result['summary']['valid'])
                if not result['summary']['valid']:raise RuntimeError('Case invalid: no acceptance')
            finally:
                if raw is not None:
                    # Save the primary failure before a native close can mask it.
                    pending=sys.exc_info()[1]
                    if pending is not None:session.fail(pending,'case_before_environment_close')
                    session.set_phase('environment_close_enter')
                    raw.close()
                    session.set_phase('environment_close_returned')
        session.set_phase('completion_write')
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=CHECKPOINT_SHA:
            raise RuntimeError('Input checkpoint changed')
        from worker_runtime import atomic_json
        atomic_json(out/'completion.json',{'complete':True,'cases':len(CASES),'ppo_updates':0,'smoke_only':True,
            'checkpoint_unchanged':True,'candidate_promoted':False,'retained_iteration':11432,
            'case_files':case_files})
    finally:session.emit('worker_body_return_or_unwind')


def main():
    # Establish diagnostics before importing/starting any native component.
    from worker_runtime import WorkerSession
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output-dir',type=Path,required=True)
    early,_=parser.parse_known_args()
    session=WorkerSession(early.output_dir)
    return session.run(lambda:evaluate(session))


if __name__=='__main__':raise SystemExit(main())