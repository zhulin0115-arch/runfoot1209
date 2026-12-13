"""Independent frozen-policy evaluation function; no launch/training on import.

Caller provides initialized verified IsaacLab env/wrapper/policy and feet_safety
module from captured source. This is NOT a Flux launcher or deployment entry.
Native version/order gates fail closed. CPU fake-loop tests are not GPU proof.
"""
import inspect
import ast
import textwrap
import math
import time
import torch
from heading_only_adapter import HeadingOnlyAdapter,NativeCommandHook,CommandFrame
from straight_control import ControlConfig
from pre_reset_telemetry import PreResetTelemetry


def verify_native_step_order(source):
    markers=('termination_manager.compute', '_reset_idx', 'command_manager.compute', 'observation_manager.compute')
    tree=ast.parse(textwrap.dedent(source))
    positions=[]
    for marker in markers:
        found=[(node.lineno,node.col_offset) for node in ast.walk(tree)
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
            and ast.unparse(node.func).endswith('.'+marker)]
        if len(found)!=1:raise RuntimeError('Missing/duplicate native stage call')
        positions.append(found[0])
    if positions!=sorted(positions) or len(set(positions))!=4:
        raise RuntimeError('Unverified native pre-reset/command/observation order')
    return {'markers':markers,'source_order_verified':True}


def yaw_wxyz(q):
    return torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))


def native_state(robot,env,safety):
    matrix=env.scene['feet_pair'].data.force_matrix_w
    # Exact single-source/single-target matrix; no net ground forces accepted.
    if matrix is None or tuple(matrix.shape)!=(env.num_envs,1,1,3):
        raise RuntimeError('Single left-foot / right-foot filtered matrix required')
    force=matrix.norm(dim=-1).sum(dim=(1,2))
    centers,_,gap=safety.geometry(env)
    root=safety.rotation_wxyz(robot.data.root_quat_w)
    left_minus_right=torch.einsum('nji,nj->ni',root,centers[:,0]-centers[:,1])
    return torch.stack((force,robot.data.root_lin_vel_b[:,0],robot.data.root_lin_vel_b[:,1],
        yaw_wxyz(robot.data.root_quat_w),robot.data.root_pos_w[:,0],robot.data.root_pos_w[:,1],
        gap,left_minus_right[:,1],robot.data.root_ang_vel_b[:,2],
        env.command_manager.get_term('base_velocity').vel_command_b[:,2]),dim=1)


class PreResetHook:
    def __init__(self,manager,collector,read_state,clock,target):
        self.manager=manager;self.collector=collector;self.read_state=read_state
        self.clock=clock;self.target=target;self.original=None;self.bound=self.compute

    def install(self):
        if self.original is not None:raise RuntimeError('Already installed')
        self.original=self.manager.compute;self.manager.compute=self.bound

    def compute(self,*args,**kwargs):
        result=self.original(*args,**kwargs)
        # Native manager has computed both flags; no robot reset has occurred yet.
        self.collector.capture(self.read_state(),self.manager.terminated,self.manager.time_outs,
            measure=self.clock(),target_speed=self.target)
        return result  # Preserve exact native return value and reward/termination behavior.

    def restore(self):
        if self.original is None or self.manager.compute!=self.bound:
            raise RuntimeError('Unowned termination hook')
        self.manager.compute=self.original;self.original=None


def initial_policy_history(wrapped):
    """Populate CURRENT 102-vector in original five-frame, zero-past layout.

    Do not call wrapped.get_observations(): this repository wrapper returns its
    cached history unchanged. One native compute, no duplicate observation sample.
    Requires hook primed first. Caller uses this returned history for first action.
    """
    obs=wrapped.unwrapped.observation_manager.compute()
    current=obs['policy']
    if current.shape!=(wrapped.num_envs,wrapped.num_obs) or wrapped.num_obs_hist!=5:
        raise RuntimeError('Unexpected per-frame actor observation/history layout')
    if wrapped.obs_hist.shape!=(wrapped.num_envs,510) or wrapped.num_obs!=102:
        raise RuntimeError('Original 510-dimensional actor layout required')
    wrapped.obs_hist.zero_();wrapped.obs_hist[:,:wrapped.num_obs].copy_(current)
    return wrapped.obs_hist.detach().clone()


def evaluate_frozen_heading(*,runner,wrapped,env,robot,safety,speed,slew_limited,
                            deadline,pair_sensor_positive_control_verified=False,seed=4243):
    """One paired-ready nominal case, 4096 envs, 8s ramp +20s measurement.

    Does not choose or modify interval perturbations: caller must freeze these
    per case. Reload the SAME verified11432 checkpoint before each case. Real
    physics/source compatibility, sensor positive control and package worker
    setup remain caller prerequisites; this function does not assert them.
    """
    if not pair_sensor_positive_control_verified:
        raise RuntimeError('Verified pair-sensor positive control required')
    if speed not in (1.,2.5) or env.num_envs!=4096 or wrapped.num_actions!=31:
        raise RuntimeError('Unexpected case dimensions')
    if not math.isfinite(deadline) or time.time()>deadline-180:
        raise RuntimeError('Insufficient bounded evaluation reserve')
    dt=float(env.step_dt);steps=2800
    if abs(dt-.01)>1e-8 or int(env.max_episode_length)*dt<28.02 or env.cfg.is_finite_horizon:
        raise RuntimeError('Evaluation needs original dt and >28s diagnostic horizon')
    verify_native_step_order(inspect.getsource(type(env).step))
    runner.eval_mode();torch.manual_seed(seed);env.seed(seed);wrapped.reset()
    tel=PreResetTelemetry(env.num_envs,dt,device=robot.data.root_quat_w.device,max_steps=steps,collision_windows=True)
    tel.initialize(robot.data.root_pos_w[:,:2],yaw_wxyz(robot.data.root_quat_w))
    adapter=HeadingOnlyAdapter(yaw_wxyz(robot.data.root_quat_w),
        config=ControlConfig(dt=dt,heading_kp=2/math.pi),slew_limited=slew_limited)
    command=env.command_manager.get_term('base_velocity');calls={'command':0,'obs':0,'step':0}
    def frame():
        calls['command']+=1
        yaw=yaw_wxyz(robot.data.root_quat_w);t=env.episode_length_buf*dt
        requested=torch.zeros((env.num_envs,3),dtype=yaw.dtype,device=yaw.device)
        requested[:,0]=speed*(t/8.).clamp(0.,1.)
        no=torch.zeros_like(tel.alive)
        return CommandFrame(yaw,robot.data.root_lin_vel_b[:,:2],requested,tel.alive,no,no,no,no)
    hook=NativeCommandHook(command,adapter,frame)
    pre=PreResetHook(env.termination_manager,tel,lambda:native_state(robot,env,safety),
        lambda:calls['step']>=800,speed)
    obs_manager=env.observation_manager;original_obs=obs_manager.compute
    def checked_observation(*a,**kw):
        if calls['command']!=calls['obs']+1:
            raise RuntimeError('Exactly one command update must precede each observation')
        calls['obs']+=1
        return original_obs(*a,**kw)
    hook.install();pre.install();obs_manager.compute=checked_observation
    try:
        hook.prime_before_initial_observation();observation=initial_policy_history(wrapped)
        for i in range(steps):
            calls['step']=i
            if i%100==0 and time.time()>deadline-120:raise RuntimeError('Preserve result/exit reserve')
            with torch.no_grad():
                observation,_,_,_=wrapped.step(runner.alg.policy.act_inference(observation))
            if tel.steps!=i+1 or calls['obs']!=i+2:
                raise RuntimeError('Missing/duplicate native telemetry or observation update')
        result=tel.result()
        result['case']={'speed_mps':speed,'slew_limited':slew_limited,'seed':seed,'updates':0,
            'ramp_seconds':8.,'measurement_seconds':20.,'initial_history':'current frame +4zero past frames',
            'diagnostic_only':True,'source_order_and_runtime_counts_checked':True,
            'baseline_protocol_changed':'Both variants use aligned commands, same activation/re-latch rules and same initial history; old published numbers are NOT paired baselines'}
        return result
    finally:
        if obs_manager.compute!=checked_observation:raise RuntimeError('Unowned observation hook')
        obs_manager.compute=original_obs
        pre.restore();hook.restore()