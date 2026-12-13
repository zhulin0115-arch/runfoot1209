"""Dedicated GPU evaluation worker. Imported safely; main() needs IsaacLab.

Never invoke locally for CPU validation. task_entry.py is the bounded parent.
"""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    sys.path[:0]=[str(root/'source/limx_rl_forge'),str(root/'rsl_rl_lib'),str(root/'scripts/rsl_rl')]
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--deadline-unix',type=float,required=True)
    AppLauncher.add_app_launcher_args(p);args=p.parse_args()
    app=AppLauncher(args).app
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
    from case_plan import CASES,CHECKPOINT_SHA
    from frozen_heading_evaluation import evaluate_frozen_heading
    out=args.output_dir
    def event(name,**fields):
        row={'event':name,'time_unix':time.time(),**fields}
        print(json.dumps(row),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    def reserve(seconds=180):
        if time.time()>args.deadline_unix-seconds:raise RuntimeError('Absolute budget reserve reached')
    def forbidden(*a,**k):raise RuntimeError('Frozen evaluation: training forbidden')
    try:
        if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one CUDA GPU required')
        torch.set_num_threads(4)
        payload=args.checkpoint.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=CHECKPOINT_SHA:raise RuntimeError('Checkpoint SHA mismatch')
        loaded=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        if loaded['iter']!=11432:raise RuntimeError('Checkpoint iteration mismatch')
        original=json.loads((args.input_dir/'baseline-config.json').read_text())
        plan=json.loads((root/'task-plan.json').read_text())
        rows=[]
        for case in CASES:
            reserve(240);event('case_start',**case);torch.manual_seed(case['seed'])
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
            cfg.scene.num_envs=4096;cfg.seed=case['seed'];cfg.sim.device='cuda:0'
            cfg.episode_length_s=45.
            if case['condition']=='nominal':
                # Diagnostic-only nominal protocol, not training disturbance edits.
                for name,term in vars(cfg.events).items():
                    if getattr(term,'mode',None)=='interval':setattr(cfg.events,name,None)
            cfg.scene.feet_pair=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/left_ankle_roll_link',
                filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/right_ankle_roll_link'],
                update_period=cfg.sim.dt,history_length=0,track_air_time=False)
            raw=None
            try:
                raw=gym.make(task,cfg=cfg);env=raw.unwrapped;robot=env.scene['robot']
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
                # Captured positive-control method: geometric ankle overlap, not a policy result.
                probe=torch.tensor([0],device=env.device,dtype=torch.long)
                hips,_=robot.find_joints(['left_hip_roll_joint','right_hip_roll_joint'],preserve_order=True)
                if len(hips)!=2:raise RuntimeError('Probe hip IDs unavailable')
                peak=0.
                for j,angle in enumerate(torch.linspace(0.,.45,61).tolist()):
                    if j%10==0:reserve()
                    root_state=robot.data.default_root_state[probe].clone()
                    root_state[:,:3]+=env.scene.env_origins[probe];root_state[:,2]+=.3
                    joints=robot.data.default_joint_pos[probe].clone();joints[:,hips[0]]=-angle;joints[:,hips[1]]=angle
                    robot.write_root_state_to_sim(root_state,env_ids=probe)
                    robot.write_joint_state_to_sim(joints,torch.zeros_like(joints),env_ids=probe)
                    env.scene.write_data_to_sim();env.sim.step();env.scene.update(env.physics_dt)
                    peak=max(peak,float(safety.pair_force_cost(env.scene['feet_pair'].data.force_matrix_w)[1][0]))
                if peak<=1.:raise RuntimeError('Pair-sensor positive control failed')
                event('pair_sensor_positive_control',peak_N=peak,case=case['id'])
                wrapped.reset()
                train_cfg=agent.to_dict();train_cfg.update(logger='tensorboard',device='cuda:0',empirical_normalization=False)
                runner=OnPolicyRunner(wrapped,copy.deepcopy(train_cfg),log_dir=None,device='cuda:0')
                runner.alg.policy.load_state_dict(loaded['model_state_dict'],strict=True)
                runner.alg.policy.requires_grad_(False)
                runner.learn=forbidden;runner.alg.update=forbidden;runner.alg.optimizer.step=forbidden
                before={k:v.detach().cpu().clone() for k,v in runner.alg.policy.state_dict().items()}
                result=evaluate_frozen_heading(runner=runner,wrapped=wrapped,env=env,robot=robot,safety=safety,
                    speed=case['speed'],slew_limited=case['slew_limited'],seed=case['seed'],
                    deadline=args.deadline_unix,pair_sensor_positive_control_verified=True)
                if any(not torch.equal(v,runner.alg.policy.state_dict()[k].detach().cpu()) for k,v in before.items()):
                    raise RuntimeError('Frozen policy changed')
                torch.save(result,out/(case['id']+'.pt'))
                verified=torch.load(out/(case['id']+'.pt'),map_location='cpu',weights_only=True)
                if verified['summary']!=result['summary']:raise RuntimeError('Result readback mismatch')
                rows.append({'id':case['id'],**result['summary']})
                (out/'case-summaries.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
                event('case_complete',id=case['id'],valid=result['summary']['valid'])
                if not result['summary']['valid']:raise RuntimeError('Case invalid: no acceptance')
            finally:
                if raw is not None:raw.close()
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=CHECKPOINT_SHA:
            raise RuntimeError('Input checkpoint changed')
        (out/'completion.json').write_text(json.dumps({'complete':True,'cases':6,'ppo_updates':0,
            'checkpoint_unchanged':True,'candidate_promoted':False,'retained_iteration':11432}))
    finally:app.close()


if __name__=='__main__':main()