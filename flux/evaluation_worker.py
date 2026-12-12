"""Read-only paired Isaac evaluation; no PPO learning, optimizer load or saves."""
import argparse,hashlib,json,sys,time
from pathlib import Path
from runtime_diagnostics import RuntimeDiagnostics,enable_fault_diagnostics,capture_active_exception
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'flux'),str(ROOT/'scripts/rsl_rl'),str(ROOT/'source/limx_rl_forge'),str(ROOT/'rsl_rl_lib')]
from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument('--input-dir',required=True,type=Path)
parser.add_argument('--output-dir',required=True,type=Path)
parser.add_argument('--worker-deadline',required=True,type=float)
parser.add_argument('--num-envs',type=int,choices=[4096],default=4096)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args();OUT=args.output_dir
def event(name,**fields):
    row={'event':name,'time':time.time(),**fields}
    print(json.dumps(row),flush=True)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
diagnostics=RuntimeDiagnostics(event);enable_fault_diagnostics(event)
app=AppLauncher(args).app
import gymnasium as gym
import torch
diagnostics.torch=torch
from isaaclab.managers import RewardTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import limx_rl_forge.tasks
from wrappers import LimxDrlEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import feet_safety as safety
from config_compare import differences
from evaluation_contract import EVALUATION_EPISODE_SECONDS,validate_horizon,done_causes,trajectory_summary
from transition_evaluation import evaluate_transitions
from straight_line_evaluation import evaluate_straight,SPEEDS
ROBUSTNESS_SPEEDS=(2.5,)
ROBUSTNESS_SEED=4243
from foot_geometry import collision_envelope
from pxr import UsdPhysics
import omni.usd

torch.set_num_threads(4);torch.manual_seed(42)
if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required; no fallback')
event('cuda_verified',gpu=torch.cuda.get_device_name(0),device='cuda:0',training_updates=0)
task='LimX-Oli-31dof-Velocity'
cfg=load_cfg_from_registry(task,'env_cfg_entry_point')
agent=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
original=json.loads((args.input_dir/'baseline-config.json').read_text())
for section in ('actions','observations'):
    delta=differences(getattr(cfg,section).to_dict(),original['env_cfg'][section],section)
    if delta:raise RuntimeError('Policy interface differs from captured config: '+section)
event('policy_interface_verified')
if list(cfg.commands.base_velocity.ranges.lin_vel_x)!=[-0.5,2.5]:raise RuntimeError('Unexpected command range')
if not cfg.scene.robot.spawn.articulation_props.enabled_self_collisions:raise RuntimeError('Self collisions must remain enabled')
event('evaluation_only_horizon_override',original_seconds=cfg.episode_length_s,evaluation_seconds=EVALUATION_EPISODE_SECONDS)
cfg.episode_length_s=EVALUATION_EPISODE_SECONDS
cfg.scene.num_envs=args.num_envs;cfg.seed=42;cfg.sim.device='cuda:0'
cfg.scene.feet_pair=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/left_ankle_roll_link',
    filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/right_ankle_roll_link'],update_period=cfg.sim.dt,history_length=0,track_air_time=False)
cfg.rewards.feet_safety_clearance=RewardTermCfg(func=safety.feet_clearance_penalty,weight=-0.5)
cfg.rewards.feet_safety_crossover=RewardTermCfg(func=safety.feet_crossover_penalty,weight=-0.5)
cfg.rewards.feet_safety_pair_contact=RewardTermCfg(func=safety.feet_pair_contact_penalty,weight=-2.0)
raw=None
try:
    raw=gym.make(task,cfg=cfg);env=raw.unwrapped;robot=env.scene['robot']
    ids=[]
    for name in ('left_ankle_roll_link','right_ankle_roll_link'):
        found,_=robot.find_bodies(name)
        if len(found)!=1:raise RuntimeError('Ambiguous foot mapping')
        ids.extend(found)
    env._feet_safety_ids=ids;env._feet_safety_scale=1.0
    stage=omni.usd.get_context().get_stage();offsets=[];sizes=[]
    for name in ('left_ankle_roll_link','right_ankle_roll_link'):
        matches=[p for p in stage.Traverse() if p.GetName()==name and '/env_0/' in str(p.GetPath()) and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(matches)!=1:raise RuntimeError('USD foot mapping not unique')
        geometry=collision_envelope(matches[0]);offsets.append(geometry['offset']);sizes.append(geometry['half_size'])
    env._feet_safety_offsets=torch.tensor(offsets,device=env.device)
    env._feet_safety_half_sizes=torch.tensor(sizes,device=env.device)
    wrapped=LimxDrlEnvWrapper(raw);obs,_=wrapped.get_observations()
    if obs.shape[1]!=510 or wrapped.num_actions!=31:raise RuntimeError('Actor interface mismatch')
    event('evaluation_horizon_verified',**validate_horizon(env,36.0),actor_obs=510,actions=31)
    matrix=env.scene['feet_pair'].data.force_matrix_w
    if matrix is None or matrix.shape[1]!=1 or matrix.shape[2]<1:raise RuntimeError('Pair force matrix unavailable')
    probe=torch.tensor([0],device=env.device,dtype=torch.long)
    hip_ids,_=robot.find_joints(['left_hip_roll_joint','right_hip_roll_joint'],preserve_order=True)
    if len(hip_ids)!=2:raise RuntimeError('Probe joint mapping failed')
    peak=0.0
    for angle in torch.linspace(0.,0.45,61).tolist():
        root=robot.data.default_root_state[probe].clone();root[:,:3]+=env.scene.env_origins[probe];root[:,2]+=0.3
        q=robot.data.default_joint_pos[probe].clone();q[:,hip_ids[0]]=-angle;q[:,hip_ids[1]]=angle
        robot.write_root_state_to_sim(root,env_ids=probe);robot.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=probe)
        robot.set_joint_position_target(q,env_ids=probe);env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(cfg.sim.dt)
        env.scene['feet_pair'].update(cfg.sim.dt,force_recompute=True)
        peak=max(peak,float(safety.pair_force_cost(env.scene['feet_pair'].data.force_matrix_w)[1][0]))
        if peak>1.:break
    if peak<=1.:raise RuntimeError('Pair-force positive control failed')
    event('pair_contact_positive_control_passed',peak_filtered_pair_force_N=peak)
    train_cfg=agent.to_dict();train_cfg.update(logger='tensorboard',device='cuda:0',empirical_normalization=False)
    runner=OnPolicyRunner(wrapped,train_cfg,log_dir=None,device='cuda:0')

    def speed_test(label,speed):
        timing=validate_horizon(env,18.)
        if time.time()>args.worker_deadline-220:raise RuntimeError('Insufficient speed evaluation reserve')
        runner.eval_mode();saved=env.event_manager._mode_term_cfgs.get('interval',[])
        env.event_manager._mode_term_cfgs['interval']=[]
        command=env.command_manager.get_term('base_velocity')
        try:
            torch.manual_seed(4242);env.seed(4242);observation,_=wrapped.reset()
            active=torch.ones(args.num_envs,dtype=torch.bool,device=env.device);last=torch.zeros_like(active)
            terminated=0;truncated=0;n=0;vx_sum=0.;speed_error=0.;yaw_error=0.;contacts=0;contact_samples=0;min_gap=None
            for i in range(round(18./env.step_dt)):
                t=i*env.step_dt
                if i%100==0:
                    event('evaluation_progress',phase=label,command_mps=speed,simulation_seconds=t)
                    if time.time()>args.worker_deadline-145:raise RuntimeError('Speed evaluation exceeded reserve')
                command.vel_command_b[:]=0.;command.vel_command_b[:,0]=speed*min(1.,t/8.)
                command.time_left[:]=1000.
                if hasattr(command,'is_heading_env'):command.is_heading_env[:]=False
                if hasattr(command,'is_standing_env'):command.is_standing_env[:]=False
                with torch.no_grad():observation,_,dones,extras=wrapped.step(runner.alg.policy.act_inference(observation))
                ended,timed,active=done_causes(dones,extras,active);terminated+=int(ended.sum());truncated+=int(timed.sum())
                if t>=8.:
                    touching=(safety.pair_force_cost(env.scene['feet_pair'].data.force_matrix_w)[1]>1.)&active
                    contacts+=int((touching&~last).sum());contact_samples+=int(touching.sum());last=touching
                    count=int(active.sum())
                    if count:
                        actual=robot.data.root_lin_vel_b[active,0];n+=count;vx_sum+=float(actual.sum())
                        speed_error+=float((actual-speed).abs().sum());yaw_error+=float(robot.data.root_ang_vel_b[active,2].abs().sum())
                        gap=float(safety.geometry(env)[2][active].min());min_gap=gap if min_gap is None else min(min_gap,gap)
            result={'phase':label,'command_mps':speed,'seed':4242,'num_envs':args.num_envs,**timing,
                **trajectory_summary(active,terminated,truncated),'mean_vx_survivor_samples':vx_sum/n if n else None,
                'mean_abs_speed_error_survivor_samples':speed_error/n if n else None,
                'mean_abs_yaw_rate_error_survivor_samples':yaw_error/n if n else None,'valid_sample_count':n,
                'pair_contact_events_control_sampled':contacts,'pair_contact_duration_control_sampled_s':contact_samples*env.step_dt,
                'min_collision_envelope_sat_gap_m':min_gap,'contact_sampling_dt_s':env.step_dt,'force_threshold_N':1.0,
                'caveat':'Survivor-sample averages; control-rate contacts may miss brief impacts. Failure is not necessarily a fall.'}
            event('evaluation_completed',**result)
            if not result['acceptance_valid']:raise RuntimeError('Speed evaluation invalidated by truncation')
            return result
        finally:env.event_manager._mode_term_cfgs['interval']=saved

    input_hashes={'model_11000.pt':'eecb0ccaefeaf52c73f81f5f846c6db518cc6f3b5482fd15c7c4e2a597569526',
        'model_11432.pt':'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'}
    for name,sha in input_hashes.items():
        if hashlib.sha256((args.input_dir/name).read_bytes()).hexdigest()!=sha:raise RuntimeError('Evaluation bundle input hash mismatch')
    specs=[('candidate11432_kp1x','model_11432.pt',11432,'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937',1/3.141592653589793),
           ('candidate11432_kp2x','model_11432.pt',11432,'af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937',2/3.141592653589793)]
    speeds=[];transitions=[]
    for label,name,iteration,sha,gain in specs:
        path=args.input_dir/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise RuntimeError('Evaluation input hash mismatch')
        loaded=torch.load(path,map_location='cuda:0',weights_only=True)
        if loaded['iter']!=iteration:raise RuntimeError('Evaluation input iteration mismatch')
        runner.alg.policy.load_state_dict(loaded['model_state_dict'],strict=True)
        if not all(torch.isfinite(p).all().item() for p in runner.alg.policy.parameters()):raise RuntimeError('Nonfinite policy')
        event('checkpoint_loaded',phase=label,iteration=iteration,sha256=sha,training_updates=0)
        for speed in ROBUSTNESS_SPEEDS:
            speeds.append(evaluate_straight(runner=runner,wrapped=wrapped,env=env,robot=robot,event=event,
                out=OUT,worker_deadline=args.worker_deadline,label=label,speed=speed,heading_hold=True,heading_kp=gain,attribution=True,seed=ROBUSTNESS_SEED))
        transitions.append(evaluate_transitions(runner=runner,wrapped=wrapped,env=env,robot=robot,event=event,
            out=OUT,worker_deadline=args.worker_deadline,label=label,heading_kp=gain,seed=ROBUSTNESS_SEED))
        for k,v in runner.alg.policy.state_dict().items():
            if not torch.equal(v,loaded['model_state_dict'][k]):raise RuntimeError('Policy mutated during evaluation')
        del loaded
    for name,sha in input_hashes.items():
        if hashlib.sha256((args.input_dir/name).read_bytes()).hexdigest()!=sha:raise RuntimeError('Input checkpoint modified')
    result={'completed':True,'training_updates':0,'seed':ROBUSTNESS_SEED,'device':'cuda:0','num_envs':4096,
        'episode_seconds':EVALUATION_EPISODE_SECONDS,'speed_rows':speeds,'transition_results':transitions,
        'input_unchanged':True,'policy_weights_unchanged':True,'hardware_validated':False,
        'trajectory_bundles_gzip':{r['trajectory_file']:(OUT/r['trajectory_file']).read_bytes() for r in speeds}}
    result_path=OUT/'evaluation_result.pt';torch.save(result,result_path)
    (OUT/'evaluation-result.json').write_text(json.dumps({k:v for k,v in result.items() if k!='trajectory_bundles_gzip'},indent=2))
    receipt={'completed':True,'training_updates':0,'input_unchanged':True,'policy_weights_unchanged':True,
        'result_bytes':result_path.stat().st_size,'result_sha256':hashlib.sha256(result_path.read_bytes()).hexdigest(),
        'speed_evaluations':len(speeds),'transition_evaluations':len(transitions)}
    (OUT/'completion.json').write_text(json.dumps(receipt,indent=2))
    event('straight_paired_evaluation_completed',**receipt)
finally:
    capture_active_exception(event,OUT,scope='evaluation_before_simulator_close')
    if raw is not None:raw.close()
    app.close()