"""Paired start/stop/turn screening; isolated from PPO and hardware."""
import json
import time
import torch
from manual_heading_evaluation import ManualYawHeadingHold
from evaluation_contract import TRANSITION_SECONDS, validate_horizon, done_causes, trajectory_summary


def schedule(t):
    if t < 8:return 'accelerate',2.5*t/8,0.
    if t < 12:return 'hold_2p5',2.5,0.
    if t < 17:return 'brake',2.5*(17-t)/5,0.
    if t < 21:return 'stand_after_brake',0.,0.
    if t < 26:return 'left_turn',.2,.25
    if t < 31:return 'right_turn',.2,-.25
    return 'final_stand',0.,0.


def evaluate_transitions(*,runner,wrapped,env,robot,event,out,worker_deadline,label,heading_kp=None,seed=4242):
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
        torch.manual_seed(seed);env.seed(seed);observation,_=wrapped.reset()
        if heading_kp is not None:
            from straight_line_evaluation import quaternion_heading,wrap_angle
            hold=ManualYawHeadingHold(quaternion_heading(robot.data.root_quat_w),heading_kp)
        else:hold=None
        for i in range(round(TRANSITION_SECONDS/env.step_dt)):
            t=i*env.step_dt;phase,vx,wz=schedule(t)
            command.vel_command_b[:]=0
            command.vel_command_b[:,0]=vx;command.vel_command_b[:,2]=wz
            if hold is not None:command.vel_command_b[:,2]=hold.request(quaternion_heading(robot.data.root_quat_w),active,wz)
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
            hold_error=wrap_angle(quaternion_heading(robot.data.root_quat_w)-hold.hold.reference).abs() if hold is not None and not hold.manual else None
            for cohort,start,end in (('step_stop',0,half),('ramped_stop',half,n_env)):
                mask=active[start:end];count=int(mask.sum())
                key=(cohort,phase)
                row=stats.setdefault(key,{'samples':0,'sum_abs_vx_error':0.,'sum_abs_yaw_rate_error':0.,
                    'max_abs_vx':0.,'min_survivors':end-start,'new_terminations':0,'new_truncations':0,
                    'sum_abs_hold_error_deg':0.,'hold_samples':0,'sum_abs_issued_wz_error':0.,'max_abs_issued_wz':0.})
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
                    issued=command.vel_command_b[start:end,2][mask]
                    row['sum_abs_issued_wz_error']+=float((yaw_rate-issued).abs().sum())
                    row['max_abs_issued_wz']=max(row['max_abs_issued_wz'],float(issued.abs().max()))
                    if hold_error is not None:
                        row['sum_abs_hold_error_deg']+=float(torch.rad2deg(hold_error[start:end][mask]).sum())
                        row['hold_samples']+=count
        result=[]
        for (cohort,phase),s in stats.items():
            n=s.pop('samples');vx_sum=s.pop('sum_abs_vx_error');wz_sum=s.pop('sum_abs_yaw_rate_error')
            hold_sum=s.pop('sum_abs_hold_error_deg');hold_n=s.pop('hold_samples');issued_error=s.pop('sum_abs_issued_wz_error')
            row={'policy':label,'cohort':cohort,'phase':phase,**s,'valid_samples':n,
                 'mean_abs_vx_error':vx_sum/n if n else None,'mean_abs_yaw_rate_error':wz_sum/n if n else None,
                 'mean_abs_issued_wz_error':issued_error/n if n else None,
                 'mean_abs_hold_heading_error_deg':hold_sum/hold_n if hold_n else None,'heading_hold_valid_samples':hold_n,
                 'phase_has_valid_samples':bool(n),'cohort_size':half,
                 'caveat':'Post-step telemetry excludes reset environments; survivor bias remains. Failures and truncations are separate; failure does not necessarily mean a fall.'}
            result.append(row);event('transition_phase_completed',**row)
        final={'phase':label,'seed':seed,'num_envs':n_env,'seconds':TRANSITION_SECONDS,'heading_kp':heading_kp,
               'heading_control':'manual yaw override with release relatch' if hold is not None else 'open-loop yaw rate',
               'timing_caveat':'Issued requests set pre-step; policy sees previous returned observation. Body angular z is not world yaw derivative under roll/pitch.',
               **timing,**trajectory_summary(active,terminated_count,truncated_count),'rows':result}
        with (out/('transitions_'+label+'.json')).open('x') as f:json.dump(final,f,indent=2)
        event('transition_evaluation_completed',**{k:v for k,v in final.items() if k!='rows'})
        if not final['acceptance_valid']:
            raise RuntimeError('Transition evaluation invalidated by truncation')
        return final
    finally:
        env.event_manager._mode_term_cfgs['interval']=saved