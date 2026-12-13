"""One bounded simulator job: smoke2,fresh11432+<=80 snapshot PPO,paired eval.

No hardware access, no automatic retries, no reward/action/observation edits.
"""
import argparse,gc,hashlib,io,json,sys,time
from pathlib import Path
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
from runtime_diagnostics import RuntimeDiagnostics,enable_fault_diagnostics,capture_active_exception
diagnostics=RuntimeDiagnostics(event);enable_fault_diagnostics(event)
app=AppLauncher(args).app
import gymnasium as gym
import torch
from isaaclab.managers import RewardTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import limx_rl_forge.tasks
from wrappers import LimxDrlEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from config_compare import differences
from foot_geometry import collision_envelope
from pxr import UsdPhysics
import omni.usd
import feet_safety as safety
from command_curriculum import CommandCurriculum,START_ITERATION,MAX_UPDATES,SMOKE_UPDATES,RESUME_SHA256,TRAIN_SEED,KP
from ppo_update_guard import install_update_guard,same_state
from rollout_integrity import install_rollout_integrity
from reward_diagnostics import install_reward_diagnostics
from straight_line_evaluation import evaluate_straight
from transition_evaluation import evaluate_transitions
diagnostics.torch=torch;torch.set_num_threads(4)
torch.manual_seed(TRAIN_SEED)
if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
event('cuda_verified',gpu=torch.cuda.get_device_name(0),training_update_cap=MAX_UPDATES,smoke_updates=SMOKE_UPDATES)
task='LimX-Oli-31dof-Velocity'
cfg=load_cfg_from_registry(task,'env_cfg_entry_point');agent=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
original=json.loads((args.input_dir/'baseline-config.json').read_text())
for section in ('actions','observations'):
    if differences(getattr(cfg,section).to_dict(),original['env_cfg'][section],section):raise RuntimeError('Original interface changed: '+section)
if cfg.episode_length_s!=20.:raise RuntimeError('Original20s training horizon changed')
if list(cfg.commands.base_velocity.ranges.lin_vel_x)!=[-.5,2.5]:raise RuntimeError('Unexpected speed range')
if not cfg.scene.robot.spawn.articulation_props.enabled_self_collisions:raise RuntimeError('Self collisions disabled')
cfg.scene.num_envs=args.num_envs;cfg.seed=TRAIN_SEED;cfg.sim.device='cuda:0'
cfg.scene.feet_pair=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/left_ankle_roll_link',
    filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/right_ankle_roll_link'],update_period=cfg.sim.dt,history_length=0,track_air_time=False)
cfg.rewards.feet_safety_clearance=RewardTermCfg(func=safety.feet_clearance_penalty,weight=-.5)
cfg.rewards.feet_safety_crossover=RewardTermCfg(func=safety.feet_crossover_penalty,weight=-.5)
cfg.rewards.feet_safety_pair_contact=RewardTermCfg(func=safety.feet_pair_contact_penalty,weight=-2.)
raw=None
try:
    raw=gym.make(task,cfg=cfg);env=raw.unwrapped;robot=env.scene['robot']
    ids=[]
    for name in ('left_ankle_roll_link','right_ankle_roll_link'):
        found,_=robot.find_bodies(name)
        if len(found)!=1:raise RuntimeError('Ambiguous foot mapping')
        ids.extend(found)
    env._feet_safety_ids=ids;env._feet_safety_scale=1.
    stage=omni.usd.get_context().get_stage();offsets=[];sizes=[]
    for name in ('left_ankle_roll_link','right_ankle_roll_link'):
        matches=[p for p in stage.Traverse() if p.GetName()==name and '/env_0/' in str(p.GetPath()) and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(matches)!=1:raise RuntimeError('USD foot mapping failed')
        geometry=collision_envelope(matches[0]);offsets.append(geometry['offset']);sizes.append(geometry['half_size'])
    env._feet_safety_offsets=torch.tensor(offsets,device=env.device)
    env._feet_safety_half_sizes=torch.tensor(sizes,device=env.device)
    wrapped=LimxDrlEnvWrapper(raw);obs,_=wrapped.get_observations()
    if obs.shape[1]!=510 or wrapped.num_actions!=31:raise RuntimeError('Actor interface mismatch')
    matrix=env.scene['feet_pair'].data.force_matrix_w
    if matrix is None or matrix.shape[1]!=1 or matrix.shape[2]<1:raise RuntimeError('Pair force unavailable')
    probe=torch.tensor([0],device=env.device,dtype=torch.long)
    hip_ids,_=robot.find_joints(['left_hip_roll_joint','right_hip_roll_joint'],preserve_order=True)
    if len(hip_ids)!=2:raise RuntimeError('Probe mapping failed')
    peak=0.
    for angle in torch.linspace(0.,.45,61).tolist():
        root=robot.data.default_root_state[probe].clone();root[:,:3]+=env.scene.env_origins[probe];root[:,2]+=.3
        q=robot.data.default_joint_pos[probe].clone();q[:,hip_ids[0]]=-angle;q[:,hip_ids[1]]=angle
        robot.write_root_state_to_sim(root,env_ids=probe);robot.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=probe)
        robot.set_joint_position_target(q,env_ids=probe);env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(cfg.sim.dt)
        env.scene['feet_pair'].update(cfg.sim.dt,force_recompute=True)
        peak=max(peak,float(safety.pair_force_cost(env.scene['feet_pair'].data.force_matrix_w)[1][0]))
        if peak>1.:break
    if peak<=1.:raise RuntimeError('Pair force positive control failed')
    event('pair_contact_positive_control_passed',peak_filtered_pair_force_N=peak)
    checkpoint=args.input_dir/'model_11432.pt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=RESUME_SHA256:raise RuntimeError('Resume hash mismatch')
    loaded=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if loaded['iter']!=START_ITERATION or not loaded.get('optimizer_state_dict'):raise RuntimeError('Resume state missing')
    curriculum=CommandCurriculum(env,robot,event)
    reward_probe=install_reward_diagnostics(wrapped,env,curriculum,event)
    class BudgetStop(Exception):pass
    class TrialRunner(OnPolicyRunner):
        def save(self,path,infos=None):
            # Native runner names automatic files using its zero-based loop index.
            # Our checkpoints carry the completed-update index, so keep them aligned.
            path=Path(path)
            if path.name.startswith('model_'):
                path=path.with_name(f'model_{self.current_learning_iteration}.pt')
            return super().save(str(path),infos=infos)
        def log(self,locs,**kwargs):
            self.completed=locs['it']-START_ITERATION+1
            self.current_learning_iteration=START_ITERATION+self.completed
            super().log(locs,**kwargs)
            row={'training_phase':self.phase,'completed_updates':self.completed,'iteration':self.current_learning_iteration,
                 'learning_rate':self.alg.learning_rate,'collection_s':locs['collection_time'],'learn_s':locs['learn_time'],
                 **{str(k):float(v) for k,v in locs['loss_dict'].items()},**curriculum.report()}
            if locs['rewbuffer']:row['mean_episode_reward']=float(sum(locs['rewbuffer'])/len(locs['rewbuffer']))
            if locs['lenbuffer']:row['mean_episode_length']=float(sum(locs['lenbuffer'])/len(locs['lenbuffer']))
            event('training_update_completed',**row)
            if self.completed%10==0 or (self.phase=='smoke' and self.completed==SMOKE_UPDATES):
                reward_probe.safe_flush(self.completed)
            if self.phase=='formal' and self.completed%10==0:
                verified_save(self,OUT/f'progress_{self.current_learning_iteration}.pt',{'provisional':True,'quality_evaluated':False})
            if time.time()>=self.train_deadline:
                if self.phase=='smoke':raise RuntimeError('Smoke exceeded time budget')
                raise BudgetStop()
    def make_runner(phase):
        reward_probe.active=False
        train_cfg=agent.to_dict();train_cfg.update(logger='tensorboard',save_interval=50,device='cuda:0',empirical_normalization=False)
        train_cfg['algorithm'].update(learning_rate=5e-6,schedule='fixed')
        r=TrialRunner(wrapped,train_cfg,log_dir=str(OUT/phase),device='cuda:0')
        r.completed=0;r.phase=phase
        r.alg.policy.load_state_dict(loaded['model_state_dict'],strict=True)
        # load_state_dict may retain tensor references: isolate the smoke from the formal optimizer.
        import copy
        r.alg.optimizer.load_state_dict(copy.deepcopy(loaded['optimizer_state_dict']))
        for g in r.alg.optimizer.param_groups:g['lr']=5e-6
        r.alg.learning_rate=5e-6;r.current_learning_iteration=START_ITERATION
        for k,v in r.alg.policy.state_dict().items():
            if not torch.equal(v.detach().cpu(),loaded['model_state_dict'][k]):raise RuntimeError('Resume policy mismatch')
        install_update_guard(r.alg,event,phase,expected_learning_rate=5e-6)
        def context():
            return {'episode_step_before_action':env.episode_length_buf,
                    'curriculum_cohort':curriculum.cohort,'ramp_stop':curriculum.ramp_stop,
                    'command_before_action':curriculum.command.vel_command_b,
                    'root_quat_before_action':robot.data.root_quat_w,
                    'root_lin_vel_b_before_action':robot.data.root_lin_vel_b,
                    'root_ang_vel_b_before_action':robot.data.root_ang_vel_b}
        install_rollout_integrity(r.alg,event,phase,OUT,snapshot=True,context=context)
        torch.manual_seed(TRAIN_SEED);env.seed(TRAIN_SEED);curriculum.reset_tracking();wrapped.reset();curriculum.update()
        reward_probe.begin(phase)
        event('checkpoint_loaded',training_phase=phase,iteration=START_ITERATION,sha256=RESUME_SHA256,learning_rate=5e-6,optimizer_loaded=True)
        return r
    def verified_save(r,path,infos):
        if path.exists():raise RuntimeError('Refuse to overwrite candidate checkpoint')
        r.current_learning_iteration=START_ITERATION+r.completed;r.save(str(path),infos=infos)
        payload=path.read_bytes();saved=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
        if saved['iter']!=START_ITERATION+r.completed or not saved.get('optimizer_state_dict'):raise RuntimeError('Checkpoint roundtrip failed')
        if not same_state(saved['optimizer_state_dict'],r.alg.optimizer.state_dict()):raise RuntimeError('Saved optimizer differs')
        if saved.get('infos')!=infos:raise RuntimeError('Saved checkpoint metadata differs')
        for k,v in r.alg.policy.state_dict().items():
            if not torch.equal(saved['model_state_dict'][k],v.detach().cpu()):raise RuntimeError('Saved policy differs')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=RESUME_SHA256:raise RuntimeError('Input changed')
        receipt={'file':str(path.relative_to(OUT)),'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest(),'local_load_verified':True,'platform_download_verified':False}
        event('checkpoint_local_verified',training_phase=r.phase,**receipt)
        return receipt
    control_step_seconds=float(env.step_dt);steps_per_update=int(agent.num_steps_per_env)
    projected_sim_seconds=MAX_UPDATES*steps_per_update*control_step_seconds
    if abs(control_step_seconds-.01)>1e-8 or steps_per_update!=32:raise RuntimeError('Captured control timing changed')
    if projected_sim_seconds<cfg.episode_length_s:raise RuntimeError('Update cap cannot cover original full episode')
    event('training_coverage_budget_verified',control_step_seconds=control_step_seconds,steps_per_update=steps_per_update,
          max_updates=MAX_UPDATES,projected_sim_seconds=projected_sim_seconds,original_episode_seconds=cfg.episode_length_s,
          release_stand_starts_seconds=14.,snapshot_enabled=True)
    smoke=make_runner('smoke');smoke.train_deadline=min(time.time()+180,args.worker_deadline-1800)
    if smoke.train_deadline-time.time()<90:raise RuntimeError('Insufficient smoke budget')
    event('training_smoke_started',max_updates=SMOKE_UPDATES,quality_evaluation_performed=False)
    smoke.learn(num_learning_iterations=SMOKE_UPDATES,init_at_random_ep_len=False)
    if smoke.completed!=2 or curriculum.calls<64:raise RuntimeError('Smoke did not complete')
    verified_save(smoke,OUT/'smoke_checkpoint.pt',{'smoke_only':True,'not_for_deployment':True})
    if smoke.writer is not None:smoke.writer.flush();smoke.writer.close()
    event('training_smoke_completed',updates=2,completed=True,quality_evaluation_performed=False)
    del smoke;gc.collect();torch.cuda.empty_cache()
    runner=make_runner('formal')
    runner.train_deadline=min(time.time()+400,args.worker_deadline-1600)
    if runner.train_deadline-time.time()<180:raise RuntimeError('Insufficient formal-training/evaluation budget')
    event('training_started',max_updates=MAX_UPDATES,start_iteration=START_ITERATION,num_envs=args.num_envs,
          episode_seconds=20.,seed=TRAIN_SEED,soft_deadline=runner.train_deadline,smoke_state_discarded=True,
          curriculum='60percent_straight_20percent_stop_20percent_turn',heading_kp=KP,max_wz=.5,snapshot_enabled=True)
    try:runner.learn(num_learning_iterations=MAX_UPDATES,init_at_random_ep_len=False)
    except BudgetStop:event('training_soft_deadline_reached',updates=runner.completed)
    if not 1<=runner.completed<=MAX_UPDATES:raise RuntimeError('No formal candidate')
    coverage=curriculum.report()
    final_receipt=verified_save(runner,OUT/f'model_{START_ITERATION+runner.completed}.pt',{'provisional':True,'not_for_deployment':True,'curriculum':coverage})
    event('training_command_coverage_checked',updates=runner.completed,**coverage)
    if runner.completed*steps_per_update*control_step_seconds<cfg.episode_length_s:raise RuntimeError('Training did not span one original full episode')
    if coverage['manual_turn_request_samples']==0 or coverage['release_stand_request_samples']==0:raise RuntimeError('Training never covered turns/release')
    if runner.writer is not None:runner.writer.flush();runner.writer.close()
    candidate={k:v.detach().cpu().clone() for k,v in runner.alg.policy.state_dict().items()}
    if not any(not torch.equal(candidate[k],v) for k,v in loaded['model_state_dict'].items()):raise RuntimeError('No learned parameter change')
    event('training_completed',updates=runner.completed,**final_receipt,**coverage)
    reward_probe.safe_flush(runner.completed,final=True)
    reward_probe.active=False
    curriculum.enabled=False
    # Evaluation horizon only; original training horizon remains20s above.
    env.cfg.episode_length_s=45.;wrapped.max_episode_length=env.max_episode_length
    event('evaluation_only_horizon_override',original_seconds=20.,evaluation_seconds=45.,max_episode_steps=env.max_episode_length)
    speeds=[];transitions=[]
    # Known validation seed only. New-seed confirmation remains a separate decision.
    for label,state in (('baseline11432',loaded['model_state_dict']),('candidate',candidate)):
        runner.alg.policy.load_state_dict(state,strict=True)
        for speed in (1.,2.5):
            speeds.append(evaluate_straight(runner=runner,wrapped=wrapped,env=env,robot=robot,event=event,out=OUT,
                worker_deadline=args.worker_deadline,label=label+'_kp2x',speed=speed,heading_hold=True,heading_kp=KP,attribution=True,seed=4243))
        for gain,tag in ((KP,'kp2x'),(KP/2,'kp1x')):
            transitions.append(evaluate_transitions(runner=runner,wrapped=wrapped,env=env,robot=robot,event=event,out=OUT,
                worker_deadline=args.worker_deadline,label=label+'_'+tag,heading_kp=gain,seed=4243))
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=RESUME_SHA256:raise RuntimeError('Input changed during evaluation')
    result={'completed':True,'training_updates':runner.completed,'smoke_updates':2,'seed':TRAIN_SEED,'evaluation_seed':4243,
            'speed_rows':speeds,'transition_results':transitions,'input_unchanged':True,'hardware_validated':False,
            'candidate_receipt':final_receipt,'snapshot_enabled':True,
            'training_diagnostics':{'enabled_at_end':reward_probe.enabled,'weighted_term_samples':reward_probe.term_valid_samples,
                'unavailable_term_samples':reward_probe.term_unavailable_samples,'ordered_command_chain_completed':reward_probe.chain_completed,
                'env_steps':reward_probe.window_steps*env.num_envs,'events':reward_probe.history,
                'phase_totals':reward_probe.stats.cpu().tolist(),'phase_names':__import__('reward_diagnostics').PHASES,
                'weighted_term_sums':reward_probe.components.cpu().tolist(),'weighted_term_names':reward_probe.names,
                'weighted_term_valid_env_steps':reward_probe.term_counts.cpu().tolist(),
                'termination_cause_counts':reward_probe.causes.cpu().tolist(),'termination_cause_names':reward_probe.cause_names,
                'timeout_terms':reward_probe.cause_timeouts,'term_buffer_units':reward_probe.term_unit,
                'phase_total_columns':['env_steps','raw_reward_sum','clipped_reward_sum','negative_total_count','upper_clipped_count',
                    'non_timeout_terminations','truncations','unknown_endings','initial_survivor_env_steps','episode_ends']},
            'diagnostic_files':{p.name:p.read_bytes() for p in OUT.glob('*_diagnostic.pt')},
            'trajectory_bundles_gzip':{r['trajectory_file']:(OUT/r['trajectory_file']).read_bytes() for r in speeds}}
    torch.save(result,OUT/'curriculum_result.pt')
    receipt={'completed':True,'training_updates':runner.completed,'smoke_updates':2,'input_unchanged':True,'speed_evaluations':4,
             'transition_evaluations':4,'hardware_validated':False,'candidate_receipt':final_receipt}
    (OUT/'completion.json').write_text(json.dumps(receipt,indent=2));event('curriculum_trial_completed',**receipt)
finally:
    capture_active_exception(event,OUT,scope='curriculum_before_simulator_close')
    if raw is not None:raw.close()
    app.close()