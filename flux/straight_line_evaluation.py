"""Read-only initial-heading-relative straight-path telemetry (z-up, left +y)."""
import gzip,json,math,time
import torch
from heading_hold_evaluation import InitialHeadingHold,HEADING_KP,MAX_YAW_RATE
from path_attribution import PathAttribution
from evaluation_contract import validate_horizon,done_causes,trajectory_summary
from staged_input_verification import sha256_file

RAMP_SECONDS=8.;MEASURE_SECONDS=20.;TOTAL_SECONDS=28.;SEED=4242
SPEEDS=(1.,2.5)
LATERAL_DEADBAND_M=.05
HEADING_DEADBAND_RAD=math.radians(2.)

def wrap_angle(angle):return torch.atan2(torch.sin(angle),torch.cos(angle))

def quaternion_heading(q):
    """Isaac root_quat_w uses scalar-first(w,x,y,z)."""
    w,x,y,z=q.unbind(-1)
    return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def relative_xy(position,origin,heading):
    delta=position[:,:2]-origin[:,:2];c=torch.cos(heading);s=torch.sin(heading)
    return torch.stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]),dim=-1)

def distribution(values):
    if not values.numel():return {'n':0,'mean':None,'p05':None,'p50':None,'p95':None,'max_abs':None}
    values=values.double()
    return {'n':values.numel(),'mean':float(values.mean()),'p05':float(torch.quantile(values,.05)),
        'p50':float(torch.quantile(values,.5)),'p95':float(torch.quantile(values,.95)),
        'max_abs':float(values.abs().max())}

class StraightTracker:
    def __init__(self,position,quaternion):
        if not torch.isfinite(position).all() or not torch.isfinite(quaternion).all():raise RuntimeError('Nonfinite initial pose')
        if not torch.allclose(quaternion.norm(dim=-1),torch.ones_like(quaternion[:,0]),atol=1e-3):raise RuntimeError('Invalid initial quaternion')
        self.origin=position.clone();self.heading0=quaternion_heading(quaternion).clone();self.previous=self.heading0.clone()
        self.unwrapped=torch.zeros_like(self.heading0);self.xy=torch.zeros_like(position[:,:2]);self.heading=torch.zeros_like(self.heading0)
        self.max_abs_lateral=torch.zeros_like(self.heading0);self.max_abs_heading=torch.zeros_like(self.heading0)
        self.samples=torch.zeros_like(self.heading0);self.vx_sum=torch.zeros_like(self.heading0);self.vy_sum=torch.zeros_like(self.heading0)
        self.wz_sum=torch.zeros_like(self.heading0);self.abs_wz_sum=torch.zeros_like(self.heading0);self.speed_abs_sum=torch.zeros_like(self.heading0)
        self.left_samples=torch.zeros_like(self.heading0);self.right_samples=torch.zeros_like(self.heading0)
        self.start_measure_xy=None;self.start_measure_heading=None
    def update(self,position,quaternion,velocity_body,omega_body,active,*,measure,target_speed):
        if not all(torch.isfinite(v[active]).all() for v in (position,quaternion,velocity_body,omega_body)):raise RuntimeError('Nonfinite live straight-line telemetry')
        if measure and self.start_measure_xy is None:
            self.start_measure_xy=self.xy.clone();self.start_measure_heading=self.heading.clone()
        heading=quaternion_heading(quaternion)
        delta=wrap_angle(heading-self.previous)
        self.unwrapped=torch.where(active,self.unwrapped+delta,self.unwrapped)
        self.previous=torch.where(active,heading,self.previous)
        xy=relative_xy(position,self.origin,self.heading0)
        self.xy=torch.where(active[:,None],xy,self.xy)
        self.heading=torch.where(active,self.unwrapped,self.heading)
        self.max_abs_lateral=torch.where(active,torch.maximum(self.max_abs_lateral,xy[:,1].abs()),self.max_abs_lateral)
        self.max_abs_heading=torch.where(active,torch.maximum(self.max_abs_heading,self.heading.abs()),self.max_abs_heading)
        if measure:
            self.samples+=active
            self.vx_sum+=torch.where(active,velocity_body[:,0],0.)
            self.vy_sum+=torch.where(active,velocity_body[:,1],0.)
            self.wz_sum+=torch.where(active,omega_body[:,2],0.)
            self.abs_wz_sum+=torch.where(active,omega_body[:,2].abs(),0.)
            self.speed_abs_sum+=torch.where(active,(velocity_body[:,0]-target_speed).abs(),0.)
            self.left_samples+=active&(self.xy[:,1]>LATERAL_DEADBAND_M)
            self.right_samples+=active&(self.xy[:,1]<-LATERAL_DEADBAND_M)
    def summarize(self,active):
        counts=self.samples[active];n=int(active.sum());denom=counts.clamp_min(1)
        dy=self.xy[active,1];heading=self.heading[active]
        out={}
        fields={'final_forward_m':self.xy[active,0],'final_lateral_m':dy,'final_heading_deg':torch.rad2deg(heading),
            'max_abs_lateral_m':self.max_abs_lateral[active],'max_abs_heading_deg':torch.rad2deg(self.max_abs_heading[active]),
            'mean_body_vx_mps':self.vx_sum[active]/denom,'mean_body_vy_mps':self.vy_sum[active]/denom,
            'mean_signed_body_wz_rad_s':self.wz_sum[active]/denom,'mean_abs_body_wz_rad_s':self.abs_wz_sum[active]/denom,
            'mean_abs_speed_error_mps':self.speed_abs_sum[active]/denom,
            'measurement_lateral_change_m':(self.xy-self.start_measure_xy)[active,1] if self.start_measure_xy is not None else dy,
            'measurement_heading_change_deg':torch.rad2deg((self.heading-self.start_measure_heading)[active]) if self.start_measure_heading is not None else torch.rad2deg(heading)}
        for name,values in fields.items():
            for stat,value in distribution(values).items():out[name+'_'+stat]=value
        out.update(survivor_metric_count=n,lateral_deadband_m=LATERAL_DEADBAND_M,heading_deadband_deg=2.,
            left_endpoint_count=int((dy>LATERAL_DEADBAND_M).sum()),right_endpoint_count=int((dy<-LATERAL_DEADBAND_M).sum()),
            lateral_neutral_count=int((dy.abs()<=LATERAL_DEADBAND_M).sum()),
            left_heading_count=int((heading>HEADING_DEADBAND_RAD).sum()),right_heading_count=int((heading<-HEADING_DEADBAND_RAD).sum()),
            heading_neutral_count=int((heading.abs()<=HEADING_DEADBAND_RAD).sum()))
        return out
    def arrays(self,active):
        den=self.samples.clamp_min(1)
        tensors={'survived':active,'forward_m':self.xy[:,0],'lateral_m':self.xy[:,1],'heading_change_rad':self.heading,
            'max_abs_lateral_m':self.max_abs_lateral,'max_abs_heading_rad':self.max_abs_heading,
            'measurement_samples':self.samples,'mean_body_vy_mps':self.vy_sum/den,'mean_signed_body_wz_rad_s':self.wz_sum/den,
            'left_measurement_fraction':self.left_samples/den,'right_measurement_fraction':self.right_samples/den}
        return {name:v.detach().cpu().tolist() for name,v in tensors.items()}

def evaluate_straight(*,runner,wrapped,env,robot,event,out,worker_deadline,label,speed,heading_hold=False,heading_kp=HEADING_KP,attribution=False,seed=SEED):
    timing=validate_horizon(env,TOTAL_SECONDS)
    if speed not in SPEEDS:raise RuntimeError('Unsupported straight-line test speed')
    if time.time()>worker_deadline-200:raise RuntimeError('Insufficient straight-line evaluation reserve')
    runner.eval_mode();saved=env.event_manager._mode_term_cfgs.get('interval',[])
    env.event_manager._mode_term_cfgs['interval']=[]
    command=env.command_manager.get_term('base_velocity')
    try:
        torch.manual_seed(seed);env.seed(seed);observation,_=wrapped.reset()
        tracker=StraightTracker(robot.data.root_pos_w,robot.data.root_quat_w)
        hold=InitialHeadingHold(tracker.heading0,kp=heading_kp) if heading_hold else None
        attr=PathAttribution(robot.data.root_pos_w,robot.data.root_quat_w,robot.data.root_lin_vel_b,env.step_dt) if attribution else None
        active=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
        terminated=0;truncated=0;trace=[]
        for i in range(round(TOTAL_SECONDS/env.step_dt)):
            t=i*env.step_dt
            if i%100==0:
                event('straight_evaluation_progress',policy=label,command_mps=speed,simulation_seconds=t)
                if time.time()>worker_deadline-140:raise RuntimeError('Straight-line evaluation exceeded reserve')
            command.vel_command_b[:]=0.;command.vel_command_b[:,0]=speed*min(1.,t/RAMP_SECONDS)
            if hold is not None:
                command.vel_command_b[:,2]=hold.request(quaternion_heading(robot.data.root_quat_w),active)
            command.time_left[:]=1000.
            if hasattr(command,'is_heading_env'):command.is_heading_env[:]=False
            if hasattr(command,'is_standing_env'):command.is_standing_env[:]=False
            with torch.no_grad():observation,_,dones,extras=wrapped.step(runner.alg.policy.act_inference(observation))
            ended,timed,active=done_causes(dones,extras,active);terminated+=int(ended.sum());truncated+=int(timed.sum())
            if hold is not None:hold.record(active,measure=t>=RAMP_SECONDS)
            tracker.update(robot.data.root_pos_w,robot.data.root_quat_w,robot.data.root_lin_vel_b,robot.data.root_ang_vel_b,
                active,measure=t>=RAMP_SECONDS,target_speed=speed)
            if attr is not None:attr.update(robot.data.root_pos_w,robot.data.root_quat_w,robot.data.root_lin_vel_b,active,t>=RAMP_SECONDS)
            if i%round(1./env.step_dt)==0 or i==round(TOTAL_SECONDS/env.step_dt)-1:
                trace.append({'simulation_seconds':(i+1)*env.step_dt,
                    'active':active.detach().cpu().tolist(),'forward_m':tracker.xy[:,0].detach().cpu().tolist(),
                    'lateral_m':tracker.xy[:,1].detach().cpu().tolist(),'heading_change_rad':tracker.heading.detach().cpu().tolist(),
                    **({'pre_step_requested_wz_rad_s':hold.requested.detach().cpu().tolist()} if hold is not None else {})})
        result={'policy':label,'command_mps':speed,'seed':seed,'num_envs':env.num_envs,**timing,
            'ramp_seconds':RAMP_SECONDS,'measurement_seconds':MEASURE_SECONDS,'heading_hold':heading_hold,
            **trajectory_summary(active,terminated,truncated),**tracker.summarize(active),
            'caveat':'Initial-heading-relative path; left positive. Summary excludes ended trajectories; per-env records retain survival mask and last valid state. Single seed, diagnostic deadbands not acceptance limits. Initial observation may contain reset-sampled command for first action.'}
        if hold is not None:
            result.update(heading_kp=hold.kp,heading_max_requested_wz_rad_s=MAX_YAW_RATE,
                controller='explicit fixed-initial-world-heading P loop, native heading updater disabled',
                controller_timing='Requests set before env.step; policy consumes previous returned observation as in open-loop task164. Trace commands are issued requests, not asserted consumed-action commands.')
            for name,values in hold.tensors().items():
                for stat,value in distribution(values[active]).items():result[name+'_'+stat]=value
        if attr is not None:
            for name,values in attr.tensors().items():
                for stat,value in distribution(values[active]).items():result[name+'_'+stat]=value
            result.update(attribution_dt_seconds=env.step_dt,
                attribution_semantics='Exact discrete midpoint horizontal displacement split; not contact slip. Full-quaternion body-axis velocities trapezoid-integrated separately, explicit integration residual. Post-step yaw and absolute lateral means.')
        prefix='straight_'+label+'_'+str(speed).replace('.','p')
        with gzip.open(out/(prefix+'_trajectories.json.gz'),'wt',encoding='utf-8') as f:
            json.dump({'initial_trajectory_count':env.num_envs,'trace_env_order':'0..num_envs-1','summary':result,
                'per_environment':{**tracker.arrays(active),**(hold.arrays() if hold is not None else {}),**(attr.arrays() if attr is not None else {})},'all_environment_traces_1hz':trace},f,allow_nan=False)
        digest,size=sha256_file(out/(prefix+'_trajectories.json.gz'))
        result.update(trajectory_file=prefix+'_trajectories.json.gz',trajectory_file_bytes=size,trajectory_file_sha256=digest)
        event('straight_trajectory_file_saved',policy=label,command_mps=speed,file=result['trajectory_file'],bytes=size,sha256=digest,independent_download_verified=False)
        (out/(prefix+'_summary.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
        scalar={k:v for k,v in result.items() if isinstance(v,(int,float)) or v is None}
        keys=sorted(scalar)
        for index in range(0,len(keys),20):
            event('straight_metric_group',policy=label,command_mps=speed,group_index=index//20,
                metrics={key:scalar[key] for key in keys[index:index+20]})
        headlines=('policy','command_mps','seed','num_envs','survived','terminated_without_timeout','truncated','unknown_endings','acceptance_valid',
            'final_lateral_m_mean','final_lateral_m_p05','final_lateral_m_p50','final_lateral_m_p95','final_heading_deg_mean','final_heading_deg_p05','final_heading_deg_p50','final_heading_deg_p95',
            'max_abs_lateral_m_p95','max_abs_heading_deg_p95','mean_signed_body_wz_rad_s_mean','mean_body_vy_mps_mean','left_endpoint_count','right_endpoint_count','lateral_neutral_count',
            'left_heading_count','right_heading_count','heading_neutral_count')
        event('straight_evaluation_completed',**{k:result[k] for k in headlines})
        if not result['acceptance_valid']:raise RuntimeError('Straight-line evaluation invalidated by truncation')
        return result
    finally:env.event_manager._mode_term_cfgs['interval']=saved