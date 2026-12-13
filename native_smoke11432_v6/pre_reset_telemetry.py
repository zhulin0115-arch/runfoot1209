"""Device-resident, control-rate INITIAL-trajectory telemetry candidate.

No CPU scalar extraction in capture(). Invalid numerical samples latch a device
counter, invalidate the case on readback and are excluded from the denominator.
Not substep impact detection, mesh distance, or causal tripping attribution.
"""
import math
import torch
from collision_windows import CollisionWindows

FIELDS=('pair_force_N','body_vx','body_vy','yaw','world_x','world_y',
        'sat_gap_m','left_minus_right_body_y','body_wz','issued_command_wz')


class PreResetTelemetry:
    def __init__(self,n,dt,*,device='cpu',max_steps=2800,trace_envs=16,threshold=1.,collision_windows=False):
        if n<1 or max_steps<1 or not math.isfinite(dt) or dt<=0 or threshold<=0 or not math.isfinite(threshold):
            raise ValueError('Invalid telemetry dimensions/timing/threshold')
        self.n=n;self.dt=dt;self.threshold=threshold;self.max_steps=max_steps;self.steps=0
        self.device=torch.device(device);self.k=min(n,trace_envs)
        if self.k<0:raise ValueError('Invalid trace count')
        def z(*shape,dtype=torch.float64):return torch.zeros(*shape,device=self.device,dtype=dtype)
        self.alive=torch.ones(n,dtype=torch.bool,device=self.device)
        self.last_touch=z(n,dtype=torch.bool);self.continuous=z(n,dtype=torch.bool)
        self.samples=z(n,dtype=torch.long);self.events=z(n,dtype=torch.long)
        self.censored=z(n,dtype=torch.long);self.touch_samples=z(n,dtype=torch.long)
        self.terminated=z(n,dtype=torch.bool);self.timed_out=z(n,dtype=torch.bool)
        self.invalid=z(n,dtype=torch.long);self.end_touch=z(n,dtype=torch.bool)
        self.peak=z(n);self.sum_abs_vy=z(n);self.sum_sq_vy=z(n);self.sum_speed_error=z(n)
        self.last_state=z(n,len(FIELDS));self.origin=None;self.reference=None
        self.max_abs_lateral=z(n);self.sum_abs_heading=z(n)
        self.trace=z(max_steps,self.k,len(FIELDS));self.trace_observed=z(max_steps,self.k,dtype=torch.bool)
        self.trace_ended=z(max_steps,self.k,dtype=torch.bool)
        self.collision_windows=CollisionWindows(n,len(FIELDS),max_steps,device=self.device) if collision_windows else None

    def initialize(self,xy,yaw):
        if self.steps or xy.shape!=(self.n,2) or yaw.shape!=(self.n,):
            raise ValueError('Initialize origin before captures')
        if xy.device!=self.device or yaw.device!=self.device or not torch.isfinite(xy).all() or not torch.isfinite(yaw).all():
            raise ValueError('Invalid initial diagnostic reference')
        self.origin=xy.detach().clone();self.reference=yaw.detach().clone()

    @torch.no_grad()
    def capture(self,state,terminated,timeouts,*,measure,target_speed):
        if self.origin is None or self.steps>=self.max_steps:
            raise RuntimeError('Uninitialized telemetry or schedule overflow')
        if state.shape!=(self.n,len(FIELDS)) or state.device!=self.device or not state.is_floating_point():
            raise ValueError('Invalid telemetry state')
        for m in (terminated,timeouts):
            if m.shape!=(self.n,) or m.dtype!=torch.bool or m.device!=self.device:
                raise ValueError('Boolean ending masks required')
        # Timeout takes precedence if native flags overlap. No fall attribution.
        ended=self.alive & (terminated|timeouts)
        valid=torch.isfinite(state).all(dim=1) & (state[:,0]>=0)
        self.invalid+=self.alive & ~valid
        observed=self.alive & valid
        measured=observed & bool(measure)
        safe=torch.where(observed[:,None],state,torch.zeros_like(state)).double()
        touching=measured & (safe[:,0]>self.threshold)
        onset=touching & ~self.last_touch
        if self.collision_windows is not None:
            self.collision_windows.capture(safe,observed,onset)
        self.events+=onset;self.censored+=onset & ~self.continuous
        self.samples+=measured;self.touch_samples+=touching
        self.peak=torch.maximum(self.peak,torch.where(measured,safe[:,0],0.))
        self.sum_abs_vy+=torch.where(measured,safe[:,2].abs(),0.)
        self.sum_sq_vy+=torch.where(measured,safe[:,2].square(),0.)
        self.sum_speed_error+=torch.where(measured,(safe[:,1]-target_speed).abs(),0.)
        delta=safe[:,3]-self.reference
        error=torch.atan2(delta.sin(),delta.cos())
        self.sum_abs_heading+=torch.where(measured,error.abs(),0.)
        displacement=safe[:,4:6]-self.origin
        lateral=-self.reference.sin()*displacement[:,0]+self.reference.cos()*displacement[:,1]
        self.max_abs_lateral=torch.maximum(self.max_abs_lateral,torch.where(measured,lateral.abs(),0.))
        self.last_state=torch.where(observed[:,None],safe,self.last_state)
        self.trace[self.steps]=safe[:self.k]
        self.trace_observed[self.steps]=observed[:self.k]
        self.trace_ended[self.steps]=ended[:self.k]
        self.end_touch|=ended & valid & (safe[:,0]>self.threshold)
        self.terminated|=ended & ~timeouts;self.timed_out|=ended & timeouts
        self.alive &= ~ended
        self.continuous=measured & ~ended;self.last_touch=touching & self.continuous
        self.steps+=1

    def result(self):
        # Only read back once the bounded case is finished.
        cpu={name:getattr(self,name).detach().cpu().clone() for name in
            ('alive','samples','events','censored','touch_samples','terminated','timed_out',
             'invalid','end_touch','peak','last_state','max_abs_lateral','sum_abs_heading',
             'sum_abs_vy','sum_sq_vy','sum_speed_error')}
        samples=int(cpu['samples'].sum());exposure=samples*self.dt
        def average(key):return float(cpu[key].sum())/samples if samples else None
        have=cpu['samples']>0
        summary={'valid':not bool(cpu['invalid'].any()) and not bool(cpu['timed_out'].any()) and samples>0,
            'observed_env_seconds':exposure,'contact_events':int(cpu['events'].sum()),
            'left_censored_contact_events':int(cpu['censored'].sum()),
            'events_per_1000_env_seconds':1000*int(cpu['events'].sum())/exposure if exposure else None,
            'contact_time_fraction':int(cpu['touch_samples'].sum())/samples if samples else None,
            'contact_duration_env_seconds':int(cpu['touch_samples'].sum())*self.dt,
            'mean_abs_body_vy_mps':average('sum_abs_vy'),
            'rms_body_vy_mps':average('sum_sq_vy')**.5 if samples else None,
            'speed_mae_mps':average('sum_speed_error'),'mean_abs_heading_error_rad':average('sum_abs_heading'),
            'max_abs_lateral_p95_m':float(torch.quantile(cpu['max_abs_lateral'][have],.95)) if bool(have.any()) else None,
            'max_pair_force_N':float(cpu['peak'][have].max()) if bool(have.any()) else None,
            'survived':int(cpu['alive'].sum()),'terminated_without_timeout':int(cpu['terminated'].sum()),
            'timed_out':int(cpu['timed_out'].sum()),'invalid_samples':int(cpu['invalid'].sum()),
            'endings_on_contact_including_warmup':int(cpu['end_touch'].sum()),
            'last_sample_before_reset':True,'causal_tripping_confirmed':False,
            'trace_env_ids':list(range(self.k)),'trace_dt_seconds':self.dt,
            'lateral_metric_definition':'P95 over each initially observed environment maximum absolute lateral displacement during measurement; includes last pre-reset sample, not only survivors',
            'caveat':'Control-rate samples may miss substep impacts. Diagnostic world XY never feeds control. SAT gap is an envelope proxy. Warmup contacts excluded from rate; all endings retained. Trace only covers the first bounded subset of environments.'}
        return {'summary':summary,'per_environment':cpu,'trace':self.trace[:self.steps].detach().cpu().clone(),
            'trace_observed':self.trace_observed[:self.steps].detach().cpu().clone(),
            'trace_ended':self.trace_ended[:self.steps].detach().cpu().clone(),'fields':FIELDS,
            'collision_windows':self.collision_windows.result() if self.collision_windows is not None else None}