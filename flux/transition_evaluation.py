"""Paired start/stop/turn screening; isolated from PPO and hardware."""
import json
import time
import torch
from evaluation_contract import TRANSITION_SECONDS, validate_horizon, done_causes, trajectory_summary


def schedule(t):
    if t < 8:return 'accelerate',2.5*t/8,0.
    if t < 12:return 'hold_2p5',2.5,0.
    if t < 17:return 'brake',2.5*(17-t)/5,0.
    if t < 21:return 'stand_after_brake',0.,0.
    if t < 26:return 'left_turn',.2,.25
    if t < 31:return 'right_turn',.2,-.25
    return 'final_stand',0.,0.


def evaluate_transitions(*,runner,wrapped,env,robot,event,out,worker_deadline,label):
    if time.time()>worker_deadline-350:raise RuntimeError('Insufficient transition-evaluation reserve')
    timing=validate_horizon(env,TRANSITION_SECONDS)
    event('evaluation_horizon_verified',phase=label,**timing)
    runner.eval_mode()
    saved=env.event_manager._mode_term_cfgs.get('interval',[])
    env.event_manager._mode_term_cfgs['interval']=[]
    command=env.command_manager.get_term('base_velocity')
    stats={};n_env=env.num_envs;half=n_env//2
    active=torch.ones(n_env,dtype=torch.bool,device=env.device)
    terminated_count=0;truncated_count=0
    try:
        torch.manual_seed(4242);env.seed(4242);observation,_=wrapped.reset()
        for i in range(round(TRANSITION_SECONDS/env.step_dt)):
            t=i*env.step_dt;phase,vx,wz=schedule(t)
            command.vel_command_b[:]=0
            command.vel_command_b[:,0]=vx;command.vel_command_b[:,2]=wz
            # A separate half-cohort sees an abrupt command-to-zero stop.
            if 12<=t<17:command.vel_command_b[:half,0]=0.
            command.time_left[:]=1000.
            if hasattr(command,'is_heading_env'):command.is_heading_env[:]=False
            if hasattr(command,'is_standing_env'):command.is_standing_env[:]=False
            with torch.no_grad():
                actions=runner.alg.policy.act_inference(observation)
                observation,_,dones,extras=wrapped.step(actions)
            newly_terminated,newly_truncated,active=done_causes(dones,extras,active)
            terminated_count+=int(newly_terminated.sum())
            truncated_count+=int(newly_truncated.sum())
            if i%100==0:event('transition_progress',phase=label,simulation_seconds=t)
            if time.time()>worker_deadline-145:raise RuntimeError('Transition evaluation exceeded reserve')
            for cohort,start,end in (('step_stop',0,half),('ramped_stop',half,n_env)):
                mask=active[start:end];count=int(mask.sum())
                key=(cohort,phase)
                row=stats.setdefault(key,{'samples':0,'sum_abs_vx_error':0.,'sum_abs_yaw_rate_error':0.,
                    'max_abs_vx':0.,'min_survivors':end-start,'new_terminations':0,'new_truncations':0})
                row['min_survivors']=min(row['min_survivors'],count)
                row['new_terminations']+=int(newly_terminated[start:end].sum())
                row['new_truncations']+=int(newly_truncated[start:end].sum())
                if count:
                    actual=robot.data.root_lin_vel_b[start:end,0][mask]
                    yaw_rate=robot.data.root_ang_vel_b[start:end,2][mask]
                    target=0. if cohort=='step_stop' and 12<=t<17 else vx
                    row['samples']+=count
                    row['sum_abs_vx_error']+=float((actual-target).abs().sum())
                    row['sum_abs_yaw_rate_error']+=float((yaw_rate-wz).abs().sum())
                    row['max_abs_vx']=max(row['max_abs_vx'],float(actual.abs().max()))
        result=[]
        for (cohort,phase),s in stats.items():
            n=s.pop('samples');vx_sum=s.pop('sum_abs_vx_error');wz_sum=s.pop('sum_abs_yaw_rate_error')
            row={'policy':label,'cohort':cohort,'phase':phase,**s,'valid_samples':n,
                 'mean_abs_vx_error':vx_sum/n if n else None,'mean_abs_yaw_rate_error':wz_sum/n if n else None,
                 'phase_has_valid_samples':bool(n),'cohort_size':half,
                 'caveat':'Post-step telemetry excludes reset environments; survivor bias remains. Failures and truncations are separate; failure does not necessarily mean a fall.'}
            result.append(row);event('transition_phase_completed',**row)
        final={'phase':label,'seed':4242,'num_envs':n_env,'seconds':TRANSITION_SECONDS,
               **timing,**trajectory_summary(active,terminated_count,truncated_count),'rows':result}
        with (out/('transitions_'+label+'.json')).open('x') as f:json.dump(final,f,indent=2)
        event('transition_evaluation_completed',**{k:v for k,v in final.items() if k!='rows'})
        if not final['acceptance_valid']:
            raise RuntimeError('Transition evaluation invalidated by truncation')
        return final
    finally:
        env.event_manager._mode_term_cfgs['interval']=saved