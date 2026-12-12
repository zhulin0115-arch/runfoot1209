"""Simulator-only 20s command curriculum; no reward, actuator or observation edits.

Installed at the native command-update hook, before next observations are built.
Fixed cohorts:60% straight (1/1.75/2.5mps),20% stop (half step/half ramp),
20% low-speed manual left/right/release. Reset latches actual heading.
"""
import math
import torch

START_ITERATION=11432
MAX_UPDATES=200
SMOKE_UPDATES=2
RESUME_SHA256='af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'
TRAIN_SEED=43
KP=2/math.pi
MAX_WZ=.5


def command_targets(t,cohort,ramp_stop,target_speed):
    """Vectorized (vx,manual_wz); phases remain within original20s episodes."""
    vx=target_speed*(t/6.).clamp(0.,1.)
    wz=torch.zeros_like(t)
    stop=cohort==1
    brake=(t>=10.)&stop
    stop_vx=torch.where(ramp_stop,2.5*((14.-t)/4.).clamp(0.,1.),torch.zeros_like(t))
    vx=torch.where(brake,stop_vx,vx)
    turn=cohort==2
    vx=torch.where(turn,.2*(t/2.).clamp(0.,1.),vx)
    wz=torch.where(turn&(t>=4.)&(t<9.),.25,wz)
    wz=torch.where(turn&(t>=9.)&(t<14.),-.25,wz)
    vx=torch.where(turn&(t>=14.),0.,vx)
    return vx,wz


class CommandCurriculum:
    def __init__(self,env,robot,event=lambda *a,**k:None):
        self.env=env;self.robot=robot;self.event=event
        ids=torch.arange(env.num_envs,device=env.device)
        # Interleave cohorts spatially rather than assigning contiguous terrain regions.
        slot=ids%10
        self.cohort=torch.where(slot<6,0,torch.where(slot<8,1,2))
        self.ramp_stop=slot==7
        speeds=torch.tensor([1.,1.75,2.5],device=env.device)
        self.speed=torch.where(self.cohort==0,speeds[(ids//10)%3],2.5)
        self.reference=torch.zeros(env.num_envs,device=env.device)
        self.last_t=torch.full_like(self.reference,-1.)
        self.was_manual=torch.zeros_like(self.reference,dtype=torch.bool)
        self.enabled=True;self.calls=0
        self.command=env.command_manager.get_term('base_velocity')
        self.original=self.command._update_command
        self.command._update_command=self.update
        self.request_counts=torch.zeros(5,device=env.device,dtype=torch.long)

    def reset_tracking(self):
        self.last_t.fill_(-1.);self.was_manual.zero_();self.calls=0;self.request_counts.zero_()

    def update(self):
        if not self.enabled:return self.original()
        q=self.robot.data.root_quat_w
        yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
        if not torch.isfinite(yaw).all():raise RuntimeError('Nonfinite training heading')
        t=self.env.episode_length_buf*self.env.step_dt
        fresh=(self.last_t<0)|(t<self.last_t)|(t==0)
        vx,manual=command_targets(t,self.cohort,self.ramp_stop,self.speed)
        turning=manual!=0
        relatch=fresh|turning|self.was_manual
        self.reference=torch.where(relatch,yaw,self.reference)
        delta=self.reference-yaw
        error=torch.atan2(torch.sin(delta),torch.cos(delta))
        wz=torch.where(turning,manual,(KP*error).clamp(-MAX_WZ,MAX_WZ))
        self.command.vel_command_b[:,0]=vx
        self.command.vel_command_b[:,1]=0.
        self.command.vel_command_b[:,2]=wz
        self.command.time_left[:]=1000.
        self.command.is_heading_env[:]=False
        self.command.is_standing_env[:]=False
        self.was_manual=turning.clone();self.last_t=t.clone();self.calls+=1
        masks=[self.cohort==0,(self.cohort==1)&~self.ramp_stop,(self.cohort==1)&self.ramp_stop,
               turning,(self.cohort==2)&(t>=14.)]
        for i,mask in enumerate(masks):self.request_counts[i]+=mask.sum()
        if self.calls==1:
            self.event('curriculum_command_hook_verified',phase_seconds=20.,kp=KP,max_wz=MAX_WZ,
                       episode_seconds=self.env.cfg.episode_length_s,num_envs=self.env.num_envs)

    def report(self):
        counts=self.request_counts.tolist()
        return dict(command_hook_calls=self.calls,straight_request_samples=counts[0],step_stop_cohort_samples=counts[1],
                    ramp_stop_cohort_samples=counts[2],manual_turn_request_samples=counts[3],release_stand_request_samples=counts[4])