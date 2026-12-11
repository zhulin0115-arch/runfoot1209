"""Bounded simulator-only fine-tuning. Invoked by bootstrap.py, never on hardware."""
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
from runtime_diagnostics import RuntimeDiagnostics, enable_fault_diagnostics, capture_active_exception

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'flux'),str(ROOT/'scripts/rsl_rl'),str(ROOT/'source/limx_rl_forge'),str(ROOT/'rsl_rl_lib')]
OUT=ROOT/'logs'/'feet10500'/'manual'

def event(name,**kw):
    record={'event':name,'time':time.time(),**kw}
    print(json.dumps(record),flush=True)
    with (OUT/'events.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')

from isaaclab.app import AppLauncher
parser=argparse.ArgumentParser()
parser.add_argument('--input-dir',required=True)
parser.add_argument('--worker-deadline',required=True,type=float)
parser.add_argument('--num-envs',default=4096,type=int,choices=[4096])
parser.add_argument('--output-dir',type=Path,default=OUT)
parser.add_argument('--smoke-two-updates',action='store_true')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
OUT=args.output_dir.resolve()
OUT.mkdir(parents=True,exist_ok=True)
_diagnostics=RuntimeDiagnostics(event)
enable_fault_diagnostics(event)
_diagnostics.mark('simulator_starting')
app=AppLauncher(args).app
event('simulator_initialized')

import gymnasium as gym
import torch
_diagnostics.torch=torch
from pxr import Usd,UsdGeom,UsdPhysics
import omni.usd
from isaaclab.managers import RewardTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import limx_rl_forge.tasks
from wrappers import LimxDrlEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import feet_safety as safety
from speed_curriculum import START_ITERATION, MAX_UPDATES, RESUME_SHA256, apply_curriculum
from transition_evaluation import evaluate_transitions

torch.set_num_threads(4)
torch.manual_seed(42)
if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required, no CPU fallback')
event('cuda_verified',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,python=sys.version.split()[0])
task='LimX-Oli-31dof-Velocity'
cfg=load_cfg_from_registry(task,'env_cfg_entry_point')
agent=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
original=json.loads((Path(args.input_dir)/'baseline-config.json').read_text())

from config_compare import canonical, differences, count_native_slices

# Guard the original policy interface before constructing the simulator scene.
for section in ['actions','observations']:
    actual_section=getattr(cfg,section).to_dict()
    expected_section=original['env_cfg'][section]
    delta=differences(actual_section,expected_section,section)
    event('config_guard_checked',section=section,passed=not delta,difference_count=len(delta),
          normalized_slice_count=count_native_slices(actual_section))
    if delta:
        for difference in delta[:32]: event('config_guard_difference',section=section,**difference)
        raise RuntimeError('Original '+section+' differs from captured training config')
event('policy_interface_verified')
assert list(cfg.commands.base_velocity.ranges.lin_vel_x)==[-0.5,2.5]
assert cfg.scene.robot.spawn.articulation_props.enabled_self_collisions
cfg.scene.num_envs=args.num_envs
cfg.seed=42
cfg.sim.device='cuda:0'
cfg.scene.feet_pair=ContactSensorCfg(
    prim_path='{ENV_REGEX_NS}/Robot/left_ankle_roll_link',
    filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/right_ankle_roll_link'],
    update_period=cfg.sim.dt,history_length=0,track_air_time=False)
cfg.rewards.feet_safety_clearance=RewardTermCfg(func=safety.feet_clearance_penalty,weight=-0.5)
cfg.rewards.feet_safety_crossover=RewardTermCfg(func=safety.feet_crossover_penalty,weight=-0.5)
cfg.rewards.feet_safety_pair_contact=RewardTermCfg(func=safety.feet_pair_contact_penalty,weight=-2.0)
raw=gym.make(task,cfg=cfg)
env=raw.unwrapped
robot=env.scene['robot']
ids=[]
for name in ['left_ankle_roll_link','right_ankle_roll_link']:
    idx,names=robot.find_bodies(name)
    if len(idx)!=1: raise RuntimeError('Ambiguous foot mapping')
    ids.extend(idx)
env._feet_safety_ids=ids
env._feet_safety_scale=1.0

# Measure a conservative local collision envelope from the ACTUAL loaded USD.
from foot_geometry import collision_envelope
stage=omni.usd.get_context().get_stage()
offsets=[]; sizes=[]
for name in ['left_ankle_roll_link','right_ankle_roll_link']:
    matches=[p for p in stage.Traverse() if p.GetName()==name and '/env_0/' in str(p.GetPath()) and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(matches)!=1: raise RuntimeError('USD foot rigid body mapping not unique')
    envelope=collision_envelope(matches[0])
    event('foot_collision_geometry_read',foot=name,**envelope)
    offsets.append(envelope['offset']); sizes.append(envelope['half_size'])
env._feet_safety_offsets=torch.tensor(offsets,device=env.device)
env._feet_safety_half_sizes=torch.tensor(sizes,device=env.device)
event('collision_envelopes_verified',offsets=offsets,half_sizes=sizes,proxy='USD-local AABB envelope, not exact mesh distance')
wrapped=LimxDrlEnvWrapper(raw)
obs,extras=wrapped.get_observations()
assert obs.shape[1]==510 and wrapped.num_actions==31
matrix=env.scene['feet_pair'].data.force_matrix_w
if matrix is None or matrix.shape[1]!=1 or matrix.shape[2]<1:
    raise RuntimeError('Pair-specific force matrix unavailable')
event('env_constructed',num_envs=args.num_envs,actor_obs=510,actions=31,force_matrix_shape=list(matrix.shape))

# Simulator-only positive control: elevated feet must actually generate filtered
# left/right force while their hip-roll positions sweep toward each other.
# Never run on a physical robot. All states are reset before evaluation/training.
probe_id=torch.tensor([0],device=env.device,dtype=torch.long)
hip_ids,_=robot.find_joints(['left_hip_roll_joint','right_hip_roll_joint'],preserve_order=True)
if len(hip_ids)!=2: raise RuntimeError('Hip-roll probe mapping failed')
peak_pair=0.0
for angle in torch.linspace(0.,0.45,61).tolist():
    root=robot.data.default_root_state[probe_id].clone()
    root[:,:3]+=env.scene.env_origins[probe_id]
    root[:,2]+=0.3
    q=robot.data.default_joint_pos[probe_id].clone()
    q[:,hip_ids[0]]=-angle;q[:,hip_ids[1]]=angle
    robot.write_root_state_to_sim(root,env_ids=probe_id)
    robot.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=probe_id)
    robot.set_joint_position_target(q,env_ids=probe_id)
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(cfg.sim.dt)
    env.scene['feet_pair'].update(cfg.sim.dt,force_recompute=True)
    force=safety.pair_force_cost(env.scene['feet_pair'].data.force_matrix_w)[1]
    peak_pair=max(peak_pair,float(force[0]))
    if peak_pair>1.0: break
if peak_pair<=1.0: raise RuntimeError('Pair-force positive control failed; no training on unvalidated self-contact signal')
event('pair_contact_positive_control_passed',peak_filtered_pair_force_N=peak_pair,probe='elevated simulator-only hip-roll sweep')
wrapped.reset()
checkpoint=Path(args.input_dir)/'model_11000.pt'
before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
if before!=RESUME_SHA256:
    raise RuntimeError('Wrong baseline checkpoint')
train_cfg=agent.to_dict()
train_cfg.update(logger='tensorboard',save_interval=50,device='cuda:0',empirical_normalization=False)
train_cfg['algorithm']['learning_rate']=1e-5

class StopPilot(Exception): pass

class PilotRunner(OnPolicyRunner):
    def log(self,locs,**kwargs):
        self.completed=locs['it']-START_ITERATION+1
        _diagnostics.heartbeat('ppo_update',completed_updates=self.completed)
        self.current_learning_iteration=START_ITERATION+self.completed
        env._feet_safety_scale=1.0
        limit,changed=apply_curriculum(env.command_manager.get_term('base_velocity'),self.completed)
        if changed:
            event('speed_curriculum_stage_changed',completed_updates=self.completed,max_forward_command=limit)
        if not all(torch.isfinite(p).all().item() for p in self.alg.policy.parameters()):
            raise RuntimeError('Nonfinite policy after PPO update')
        # Preserve native per-term rewards, losses, episode length, FPS and TB.
        # The base logger owns timestep/time accounting: do not increment twice.
        super().log(locs,**kwargs)
        self.writer.add_scalar('Pilot/reward_scale',env._feet_safety_scale,locs['it'])
        self.writer.add_scalar('Pilot/max_forward_command_mps',limit,locs['it'])
        self.writer.flush()
        row={'update':self.completed,'samples':self.tot_timesteps,'reward_scale':env._feet_safety_scale,
             'learning_rate':self.alg.learning_rate,'collection_s':locs['collection_time'],'learn_s':locs['learn_time'],
             'max_forward_command_mps':limit}
        sampled=env.command_manager.get_term('base_velocity').vel_command_b[:,0]
        row['max_sampled_forward_command_mps']=float(sampled.max())
        row['fraction_commands_above_2p5']=float((sampled>2.5).float().mean())
        for k,v in locs['loss_dict'].items(): row['loss/'+k]=float(v)
        if locs['rewbuffer']: row['mean_episode_reward']=float(sum(locs['rewbuffer'])/len(locs['rewbuffer']))
        if locs['lenbuffer']: row['mean_episode_length']=float(sum(locs['lenbuffer'])/len(locs['lenbuffer']))
        with (OUT/'updates.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        event('training_update_completed',**row)
        if self.completed==1 or self.completed%25==0:
            self.save(str(OUT/'latest.pt'))
        if time.time()>=self.train_deadline:
            self.save(str(OUT/'latest.pt'))
            raise StopPilot()

runner=PilotRunner(wrapped,train_cfg,log_dir=str(OUT/'train'),device='cuda:0')
runner.completed=0
runner.logger_type='tensorboard'
# Avoid the original runner.load(weights_only=False) path.
loaded=torch.load(checkpoint,map_location='cuda:0',weights_only=True)
if loaded.get('iter')!=START_ITERATION:raise RuntimeError('Resume iteration mismatch')
runner.alg.policy.load_state_dict(loaded['model_state_dict'],strict=True)
runner.alg.optimizer.load_state_dict(loaded['optimizer_state_dict'])
for g in runner.alg.optimizer.param_groups: g['lr']=1e-5
runner.alg.learning_rate=1e-5
runner.current_learning_iteration=START_ITERATION
for k,v in runner.alg.policy.state_dict().items():
    if not torch.equal(v,loaded['model_state_dict'][k]): raise RuntimeError('Checkpoint not fully loaded')
del loaded
event('checkpoint_loaded',sha256=before,learning_rate=runner.alg.learning_rate)

def evaluate(label):
    """Paired, deterministic short simulation; control-rate contacts can miss short impacts."""
    runner.eval_mode()
    saved_events=env.event_manager._mode_term_cfgs.get('interval',[])
    env.event_manager._mode_term_cfgs['interval']=[]
    command=env.command_manager.get_term('base_velocity')
    results=[]
    try:
        for speed in [2.5,2.85,3.25]:
            if time.time()>args.worker_deadline-140: raise RuntimeError('Insufficient deadline reserve for evaluation')
            _diagnostics.mark('evaluation_speed_begin',phase=label,command_mps=speed)
            _diagnostics.mark('evaluation_torch_seed_begin',phase=label,command_mps=speed)
            torch.manual_seed(4242)
            _diagnostics.mark('evaluation_torch_seed_complete',phase=label,command_mps=speed)
            _diagnostics.mark('evaluation_env_seed_begin',phase=label,command_mps=speed)
            env.seed(4242)
            _diagnostics.mark('evaluation_env_seed_complete',phase=label,command_mps=speed)
            _diagnostics.mark('evaluation_reset_begin',phase=label,command_mps=speed)
            observation,_=wrapped.reset()
            _diagnostics.mark('evaluation_reset_complete',phase=label,command_mps=speed)
            _diagnostics.mark('evaluation_buffers_begin',phase=label,command_mps=speed)
            active=torch.ones(args.num_envs,dtype=torch.bool,device=env.device)
            last=torch.zeros_like(active)
            count=0; contact_samples=0; survived=0; vx=0.; speed_abs_error=0.; yaw_rate_abs_error=0.; tilt=0.; tilt_sq=0.; height=0.; height_sq=0.; min_gap=100.; n=0
            dt=env.step_dt
            _diagnostics.mark('evaluation_buffers_complete',phase=label,command_mps=speed)
            # Eight-second ramp plus ten-second measurement; flat-terrain scene is unchanged.
            for i in range(round(18/dt)):
                _diagnostics.heartbeat('evaluation_progress',phase=label,command_mps=speed,control_step=i,simulation_seconds=i*dt)
                target=speed*min(1.0,(i*dt)/8.0)
                command.vel_command_b[:]=0
                command.vel_command_b[:,0]=target
                command.time_left[:]=1000.
                if hasattr(command,'is_heading_env'): command.is_heading_env[:]=False
                if hasattr(command,'is_standing_env'): command.is_standing_env[:]=False
                # Isaac keeps mutable simulation caches across step/reset boundaries.
                # Disable autograd without turning those caches into inference tensors.
                with torch.no_grad():
                    actions=runner.alg.policy.act_inference(observation)
                    # Capture the PRE-reset state, because ManagerBasedRLEnv resets terminated envs in step().
                    observation,_,dones,_=wrapped.step(actions)
                active &= ~dones.bool()
                if i*dt>=8.0:
                    force=safety.pair_force_cost(env.scene['feet_pair'].data.force_matrix_w)[1]
                    touching=(force>1.0)&active
                    count+=int((touching & ~last).sum().item())
                    contact_samples+=int(touching.sum().item())
                    last=touching
                    gap=safety.geometry(env)[2]
                    if active.any():
                        min_gap=min(min_gap,float(gap[active].min()))
                        vx+=float(robot.data.root_lin_vel_b[active,0].sum())
                        speed_abs_error+=float((robot.data.root_lin_vel_b[active,0]-speed).abs().sum())
                        yaw_rate_abs_error+=float(robot.data.root_ang_vel_b[active,2].abs().sum())
                        grav=robot.data.projected_gravity_b[active]
                        tilts=torch.acos((-grav[:,2]).clamp(-1,1))
                        heights=robot.data.root_pos_w[active,2]-env.scene.env_origins[active,2]
                        tilt+=float(tilts.sum());tilt_sq+=float(tilts.square().sum())
                        height+=float(heights.sum());height_sq+=float(heights.square().sum())
                        n+=int(active.sum())
            survived=int(active.sum())
            row={'phase':label,'command_mps':speed,'num_envs':args.num_envs,'survived_18s':survived,
                 'terminated_or_truncated_18s':args.num_envs-survived,'mean_vx_survivor_samples':vx/max(1,n),
                 'mean_abs_speed_error_survivor_samples':speed_abs_error/max(1,n),
                 'mean_abs_yaw_rate_error_survivor_samples':yaw_rate_abs_error/max(1,n),
                 'mean_tilt_rad_survivor_samples':tilt/max(1,n),'min_collision_envelope_sat_gap_m':min_gap if n else None,
                 'tilt_std_rad_survivor_samples':max(0.,tilt_sq/max(1,n)-(tilt/max(1,n))**2)**0.5,
                 'height_std_m_survivor_samples':max(0.,height_sq/max(1,n)-(height/max(1,n))**2)**0.5,
                 'pair_contact_events_control_sampled':count,'pair_contact_duration_control_sampled_s':contact_samples*dt,
                 'contact_sampling_dt_s':dt,'force_threshold_N':1.0,'valid_sample_count':n,
                 'caveat':'Control-rate pair forces can miss short impacts; aggregates exclude terminated envs and show survivor bias.'}
            results.append(row)
            with (OUT/'evaluations.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            event('evaluation_completed',**row)
    finally:
        capture_active_exception(event,OUT,scope='evaluation_before_restore')
        env.event_manager._mode_term_cfgs['interval']=saved_events
        _diagnostics.mark('evaluation_scope_exit',phase=label)
    return results

if args.smoke_two_updates:
    try:
        from training_smoke import run_two_update_smoke
        run_two_update_smoke(runner=runner,wrapped=wrapped,env=env,out=OUT,
                             checkpoint=checkpoint,expected_input_sha=before,
                             worker_deadline=args.worker_deadline,event=event)
    finally:
        capture_active_exception(event,OUT,scope='smoke_before_simulator_close')
        _diagnostics.mark('simulator_closing')
        raw.close()
        app.close()
    raise SystemExit(0)

try:
    evaluate('baseline11000')
    evaluate_transitions(runner=runner,wrapped=wrapped,env=env,robot=robot,
                         event=event,out=OUT,worker_deadline=args.worker_deadline,label='baseline11000')
    _diagnostics.mark('baseline_all_speeds_completed')
    # Reset seed/RNG and command state after evaluation before the real PPO trial.
    torch.manual_seed(42); env.seed(42); wrapped.reset()
    command=env.command_manager.get_term('base_velocity')
    command.reset(torch.arange(args.num_envs,device=env.device))
    runner.train_deadline=min(time.time()+1500,args.worker_deadline-800)
    if runner.train_deadline-time.time()<90: raise RuntimeError('No meaningful training time left after preflight')
    event('training_started',num_envs=args.num_envs,max_updates=MAX_UPDATES,soft_deadline=runner.train_deadline,
          start_iteration=START_ITERATION,reward_scale=env._feet_safety_scale,
          curriculum=[{'updates':[1,100],'max_vx':2.5},{'updates':[101,250],'max_vx':2.85},{'updates':[251,500],'max_vx':3.25}])
    try: runner.learn(num_learning_iterations=MAX_UPDATES,init_at_random_ep_len=True)
    except StopPilot: event('training_soft_deadline_reached')
    runner.save(str(OUT/'final_checkpoint.pt'))
    event('checkpoint_saved',updates=runner.completed,bytes=(OUT/'final_checkpoint.pt').stat().st_size)
    # Match the example's native model_<iteration>.pt layout, including when
    # StopPilot bypasses OnPolicyRunner.learn's normal final-save statement.
    # This records a local candidate, never a claim that the SDK uploaded it.
    platform_checkpoint=Path(runner.log_dir)/f'model_{runner.current_learning_iteration}.pt'
    runner.save(str(platform_checkpoint))
    event('platform_checkpoint_local_saved',iteration=runner.current_learning_iteration,
          bytes=platform_checkpoint.stat().st_size,
          sha256=hashlib.sha256(platform_checkpoint.read_bytes()).hexdigest(),
          platform_download_verified=False)
    evaluate('finetuned')
    evaluate_transitions(runner=runner,wrapped=wrapped,env=env,robot=robot,
                         event=event,out=OUT,worker_deadline=args.worker_deadline,label='finetuned')
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==before
    final=torch.load(OUT/'final_checkpoint.pt',map_location='cpu',weights_only=True)
    assert all(torch.isfinite(v).all().item() for v in final['model_state_dict'].values())
    completion={'updates':runner.completed,'checkpoint_sha256':hashlib.sha256((OUT/'final_checkpoint.pt').read_bytes()).hexdigest(),
                'input_unchanged':True,'completed':True,'seed':42,'device':'cuda:0','initial_learning_rate':1e-5,
                'note':'Single pilot, simulation only; not hardware-safety validation.'}
    (OUT/'completion.json').write_text(json.dumps(completion,indent=2))
    event('pilot_completed',**completion)
finally:
    capture_active_exception(event,OUT,scope='pilot_before_simulator_close')
    _diagnostics.mark('simulator_closing')
    raw.close()
    app.close()