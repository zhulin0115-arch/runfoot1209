"""Short native interface test. No training, no quality metrics, no launching."""
import inspect,json,math,time
from contextlib import ExitStack
from method_patch import MethodPatch
import torch
from native_order_diagnostics import inspect_native_step
from frozen_heading_evaluation import verify_native_step_order,yaw_wxyz,native_state,PreResetHook,initial_policy_history
from heading_only_adapter import HeadingOnlyAdapter,NativeCommandHook,CommandFrame
from straight_control import ControlConfig
from pre_reset_telemetry import PreResetTelemetry

SMOKE_CASES=({'id':'smoke_P','speed':2.5,'slew_limited':False,'seed':4243,'condition':'configured_interval'},
    {'id':'smoke_slew','speed':2.5,'slew_limited':True,'seed':4243,'condition':'configured_interval'})
ENVS=16
STEPS=50

def run_smoke(*,runner,wrapped,env,robot,safety,speed,slew_limited,deadline,
              pair_sensor_positive_control_verified=False,seed=4243):
    if not pair_sensor_positive_control_verified:raise RuntimeError('Positive control required')
    if env.num_envs!=ENVS or wrapped.num_actions!=31 or speed!=2.5:raise RuntimeError('Smoke dimensions differ')
    if abs(float(env.step_dt)-.01)>1e-8:raise RuntimeError('Native control dt differs')
    source,recorder_count,diagnostic=inspect_native_step(env)
    print(json.dumps({'event':'native_step_source','slew_limited':slew_limited,**diagnostic}),flush=True)
    order=verify_native_step_order(source,recorder_active_terms=recorder_count)
    print(json.dumps({'event':'native_step_order_verified','slew_limited':slew_limited,**order}),flush=True)
    runner.eval_mode();torch.manual_seed(seed);env.seed(seed);wrapped.reset()
    tel=PreResetTelemetry(ENVS,.01,device=robot.data.root_quat_w.device,max_steps=STEPS)
    tel.initialize(robot.data.root_pos_w[:,:2],yaw_wxyz(robot.data.root_quat_w))
    adapter=HeadingOnlyAdapter(yaw_wxyz(robot.data.root_quat_w),config=ControlConfig(dt=.01,heading_kp=2/math.pi),slew_limited=slew_limited)
    calls={'command':0,'obs':0}
    def frame():
        calls['command']+=1
        yaw=yaw_wxyz(robot.data.root_quat_w)
        requested=torch.zeros((ENVS,3),device=yaw.device,dtype=yaw.dtype);requested[:,0]=speed
        no=torch.zeros_like(tel.alive)
        return CommandFrame(yaw,robot.data.root_lin_vel_b[:,:2],requested,tel.alive,no,no,no,no)
    hook=NativeCommandHook(env.command_manager.get_term('base_velocity'),adapter,frame)
    pre=PreResetHook(env.termination_manager,tel,lambda:native_state(robot,env,safety),lambda:False,speed)
    manager=env.observation_manager;original=manager.compute
    def observation(*args,**kw):
        if calls['command']!=calls['obs']+1:raise RuntimeError('Native command/observation order/count differs')
        calls['obs']+=1
        return original(*args,**kw)
    with ExitStack() as cleanup:
        hook.install();cleanup.callback(hook.restore)
        pre.install();cleanup.callback(pre.restore)
        observed=MethodPatch(manager,'compute',observation).install()
        cleanup.callback(observed.restore)
        hook.prime_before_initial_observation();obs=initial_policy_history(wrapped)
        for step in range(STEPS):
            if time.time()>deadline-15:raise TimeoutError('Preserve smoke shutdown reserve')
            with torch.inference_mode():
                action=runner.alg.policy.act_inference(obs)
                if action.shape!=(ENVS,31) or not bool(torch.isfinite(action).all()):raise RuntimeError('Invalid native policy actions')
                obs,_,_,_=wrapped.step(action)
            if obs.shape!=(ENVS,510) or not bool(torch.isfinite(obs).all()):raise RuntimeError('Invalid native actor history')
            if tel.steps!=step+1 or calls['obs']!=step+2:raise RuntimeError('Native hook count mismatch')
        if bool(tel.invalid.any()):raise RuntimeError('Nonfinite native sensor/state samples')
        return {'smoke_only':True,'native_order':order,'summary':{'valid':True,'smoke_only':True,'control_steps':STEPS,
            'num_envs':ENVS,'command_updates':calls['command'],'observation_updates':calls['obs'],
            'pre_reset_captures':tel.steps,'ppo_updates':0,'quality_evaluation':False}}