"""Independent CUDA compatibility entry: exactly two updates OFF and two ON."""
import argparse
import hashlib
import json
import sys
import time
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
from command_curriculum import CommandCurriculum,RESUME_SHA256,TRAIN_SEED
from diagnostic_protocol import run_diagnostic_cases
diagnostics.torch=torch;torch.set_num_threads(4);torch.manual_seed(TRAIN_SEED)
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one CUDA GPU required')
event('cuda_verified',gpu=torch.cuda.get_device_name(0),diagnostic_updates_per_case=2,formal_update_cap=0)
task='LimX-Oli-31dof-Velocity'
cfg=load_cfg_from_registry(task,'env_cfg_entry_point');agent=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
original=json.loads((args.input_dir/'baseline-config.json').read_text())
for section in ('actions','observations'):
    if differences(getattr(cfg,section).to_dict(),original['env_cfg'][section],section):raise RuntimeError('Original interface changed: '+section)
if cfg.episode_length_s!=20.:raise RuntimeError('Original20s horizon changed')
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
    checkpoint=args.input_dir/'model_11432.pt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=RESUME_SHA256:raise RuntimeError('Resume hash mismatch')
    loaded=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if loaded['iter']!=11432 or not loaded.get('optimizer_state_dict'):raise RuntimeError('Resume state missing')
    if abs(float(env.step_dt)-.01)>1e-8 or agent.num_steps_per_env!=32:raise RuntimeError('Control timing changed')
    curriculum=CommandCurriculum(env,robot,event)
    result=run_diagnostic_cases(wrapped=wrapped,env=env,curriculum=curriculum,loaded=loaded,
        agent=agent,Runner=OnPolicyRunner,event=event,out=OUT,worker_deadline=args.worker_deadline)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=RESUME_SHA256:raise RuntimeError('Input changed')
    result['input_unchanged']=True
    torch.save(result,OUT/'diagnostic_result.pt')
    verified=torch.load(OUT/'diagnostic_result.pt',map_location='cpu',weights_only=True)
    if verified['diagnostic_updates']!=4 or verified['formal_updates']!=0:raise RuntimeError('Result roundtrip mismatch')
    receipt={k:result[k] for k in ('completed','diagnostic_updates','formal_updates','collector_contract_passed',
        'cached_terms_reconciled_env_steps','phase_labels_observed','endings_observed','timing_ratio_on_to_off',
        'candidate_promoted','retained_iteration','hardware_validated','input_unchanged')}
    receipt['file']='diagnostic_result.pt';receipt['bytes']=(OUT/'diagnostic_result.pt').stat().st_size
    receipt['sha256']=hashlib.sha256((OUT/'diagnostic_result.pt').read_bytes()).hexdigest()
    (OUT/'completion.json').write_text(json.dumps(receipt,indent=2))
    event('diagnostic_validation_completed',**receipt)
finally:
    capture_active_exception(event,OUT,scope='diagnostic_before_simulator_close')
    if raw is not None:raw.close()
    app.close()