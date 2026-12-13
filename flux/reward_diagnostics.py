"""Observational hooks only: preserve native reward computation and clipping.

Reward hook runs after native RewardManager.compute, BEFORE environment reset.
Termination causes are captured after native TerminationManager.compute, also
before reset. No reward functions are re-evaluated and no RNG is consumed.
Private cached term buffers are accepted only after reconciliation to raw total.
"""
import torch

PHASES=('straight_ramp','straight_hold','step_approach','step_hold','step_brake','step_stand',
        'ramp_approach','ramp_hold','ramp_brake','ramp_stand','turn_approach',
        'left_turn','right_turn','turn_release_stand','unknown')

def phase_ids(t,cohort,ramp):
    p=torch.full_like(cohort,14,dtype=torch.long)
    p=torch.where(cohort==0,torch.where(t<6,0,1),p)
    p=torch.where((cohort==1)&~ramp,torch.where(t<6,2,torch.where(t<10,3,torch.where(t<14,4,5))),p)
    p=torch.where((cohort==1)&ramp,torch.where(t<6,6,torch.where(t<10,7,torch.where(t<14,8,9))),p)
    return torch.where(cohort==2,torch.where(t<4,10,torch.where(t<9,11,torch.where(t<14,12,13))),p)

class RewardDiagnostics:
    def __init__(self,env,curriculum,event,upper=100.):
        self.env=env;self.curriculum=curriculum;self.event=event;self.upper=upper
        self.active=False;self.enabled=True;self.stage='inactive';self.term_unit=None
        self.names=tuple(env.reward_manager.active_terms)
        self.cause_names=tuple(env.termination_manager.active_terms)
        self.cause_timeouts=tuple(bool(env.termination_manager.get_term_cfg(n).time_out) for n in self.cause_names)
        self.n=env.num_envs;self.device=env.device;self.total_steps=0
        self.history=[]
        self.clear()

    def emit(self,name,**fields):
        self.history.append({'event':name,**fields})
        self.event(name,**fields)

    def clear(self):
        self.stats=torch.zeros(len(PHASES),10,dtype=torch.float64,device=self.device)
        self.components=torch.zeros(len(PHASES),len(self.names),dtype=torch.float64,device=self.device)
        self.term_counts=torch.zeros(len(PHASES),dtype=torch.float64,device=self.device)
        self.causes=torch.zeros(len(PHASES),len(self.cause_names),dtype=torch.float64,device=self.device)
        self.initial_alive=torch.ones(self.n,dtype=torch.bool,device=self.device)
        self.chain=torch.zeros(self.n,dtype=torch.long,device=self.device)
        self.chain_completed=0;self.pending=None;self.window_steps=0
        self.term_valid_samples=0;self.term_unavailable_samples=0;self.max_reconciliation_error=0.

    def begin(self,stage):
        self.stage=stage;self.clear();self.active=True

    def before_step(self):
        t=self.env.episode_length_buf.detach().clone()*self.env.step_dt
        self.pending={'phase':phase_ids(t,self.curriculum.cohort,self.curriculum.ramp_stop),
                      'command':self.curriculum.command.vel_command_b.detach().clone()}

    @torch.no_grad()
    def capture_reward(self,raw):
        if self.pending is None:return
        self.pending['raw']=raw.detach().clone()
        cached=getattr(self.env.reward_manager,'_step_reward',None)
        if isinstance(cached,torch.Tensor) and cached.shape==(self.n,len(self.names)):
            self.pending['terms']=cached.detach().clone()

    @torch.no_grad()
    def capture_done(self):
        if self.pending is None:return
        tm=self.env.termination_manager
        self.pending['cause_masks']=torch.stack([tm.get_term(n).detach().clone().bool() for n in self.cause_names],1) if self.cause_names else torch.zeros(self.n,0,dtype=torch.bool,device=self.device)
        self.pending['terminated']=tm.terminated.detach().clone().bool()
        self.pending['truncated']=tm.time_outs.detach().clone().bool()

    @torch.no_grad()
    def after_step(self,reward,dones):
        q=self.pending;self.pending=None
        if q is None or any(k not in q for k in ('raw','terminated','truncated','cause_masks')):
            raise RuntimeError('Native pre-reset reward/termination capture missing')
        raw=q['raw'];p=q['phase'];done=dones.bool();term=q['terminated'];timeout=q['truncated']
        expected=raw.clamp(0.,self.upper)
        if not torch.equal(expected,reward):raise RuntimeError('Observed reward differs from existing clipping contract')
        if not torch.equal(done,term|timeout):raise RuntimeError('Native ending masks differ from wrapper')
        classified=q['cause_masks'].any(1)
        exclusive=term&~timeout;truncated=timeout
        after=self.initial_alive&~done
        vals=torch.stack((torch.ones_like(raw),raw,reward,raw<0,raw>self.upper,
                          exclusive,truncated,done&~classified,after,done),1).double()
        self.stats.index_add_(0,p,vals)
        self.causes.index_add_(0,p,q['cause_masks'].double())
        cached=q.get('terms')
        valid=False
        if cached is not None and torch.isfinite(cached).all() and torch.isfinite(raw).all():
            rate=cached*self.env.step_dt
            if self.term_unit is None and bool((raw!=0).any()):
                if torch.allclose(rate.sum(1),raw,atol=1e-6,rtol=1e-4):self.term_unit='weighted_rate_times_dt'
                elif torch.allclose(cached.sum(1),raw,atol=1e-6,rtol=1e-4):self.term_unit='weighted_step'
            terms=rate if self.term_unit=='weighted_rate_times_dt' else cached
            valid=self.term_unit is not None and torch.allclose(terms.sum(1),raw,atol=1e-6,rtol=1e-4)
            if valid:
                self.components.index_add_(0,p,terms.double())
                self.term_counts.index_add_(0,p,torch.ones_like(p,dtype=torch.float64))
                self.max_reconciliation_error=max(self.max_reconciliation_error,float((terms.sum(1)-raw).abs().max()))
        if valid:self.term_valid_samples+=self.n
        else:self.term_unavailable_samples+=self.n
        # Ordered issued-command chain is diagnostic ONLY, not a physical success test.
        old=self.chain.clone();vx=q['command'][:,0];wz=q['command'][:,2]
        requests=(((p==1)|(p==3)|(p==7))&(vx>=2.4), (p==4)|(p==8),
                  ((p==5)|(p==9))&(vx==0), (p==11)&(wz>0),
                  (p==12)&(wz<0),(p==13)&(vx==0)&(wz.abs()<.15))
        for i,mask in enumerate(requests):self.chain=torch.where((old==i)&mask&~done,i+1,self.chain)
        self.chain_completed+=int(((old==5)&(self.chain==6)&~done).sum())
        self.chain=torch.where(done,0,self.chain);self.initial_alive=after
        self.window_steps+=1;self.total_steps+=1

    def flush(self,completed_updates,final=False):
        # Cumulative per-stage totals: no reset between updates; smoke/formal separate.
        rows=self.stats.cpu().tolist();components=self.components.cpu().tolist();causes=self.causes.cpu().tolist();term_counts=self.term_counts.cpu().tolist()
        for i,row in enumerate(rows):
            n=int(row[0])
            if not n:continue
            self.emit('reward_phase_diagnostic',training_phase=self.stage,completed_updates=completed_updates,
                       cumulative=True,phase=PHASES[i],env_steps=n,raw_reward_sum=row[1],clipped_reward_sum=row[2],
                       raw_reward_mean=row[1]/n,clipped_reward_mean=row[2]/n,negative_total_fraction=row[3]/n,
                       upper_clipped_fraction=row[4]/n,non_timeout_terminations=int(row[5]),truncations=int(row[6]),
                       unknown_endings=int(row[7]),initial_survivor_env_steps=int(row[8]),episode_ends=int(row[9]))
            if term_counts[i]:
                self.emit('reward_term_diagnostic',training_phase=self.stage,completed_updates=completed_updates,
                           phase=PHASES[i],cumulative=True,contribution_units='weighted_reward_per_control_step',
                           weighted_term_sums=dict(zip(self.names,components[i])),
                           reconciled_env_steps=int(term_counts[i]),unavailable_env_steps=n-int(term_counts[i]))
            if any(causes[i]):
                self.emit('termination_cause_diagnostic',training_phase=self.stage,completed_updates=completed_updates,
                           phase=PHASES[i],cumulative=True,cause_counts=dict(zip(self.cause_names,map(int,causes[i]))),
                           timeout_terms=dict(zip(self.cause_names,self.cause_timeouts)),overlap_allowed=True)
        self.emit('training_diagnostic_status',training_phase=self.stage,completed_updates=completed_updates,
                   cumulative=True,final=final,diagnostics_enabled=self.enabled,env_steps=self.window_steps*self.n,
                   initial_survivors=int(self.initial_alive.sum()),weighted_term_samples=self.term_valid_samples,
                   unavailable_term_samples=self.term_unavailable_samples,term_buffer_units=self.term_unit,
                   term_max_reconciliation_error=self.max_reconciliation_error,
                   ordered_command_chain_completed=self.chain_completed,
                   coverage_caveat='Phase exposure/ordered requests are not physical task success; cause counts may overlap.')

    def safe_flush(self,completed_updates,final=False):
        try:self.flush(completed_updates,final)
        except Exception as exc:
            self.enabled=False
            self.emit('training_diagnostics_disabled',training_phase=self.stage,error_type=type(exc).__name__,
                       message=str(exc)[:240],training_behavior_changed=False)

def install_reward_diagnostics(wrapped,env,curriculum,event):
    probe=RewardDiagnostics(env,curriculum,event,upper=wrapped.clip_reward)
    reward_compute=env.reward_manager.compute;done_compute=env.termination_manager.compute;step=wrapped.step
    def disable(exc):
        probe.enabled=False;probe.pending=None
        probe.emit('training_diagnostics_disabled',training_phase=probe.stage,error_type=type(exc).__name__,
              message=str(exc)[:240],training_behavior_changed=False)
    def observe(fn,*a):
        try:fn(*a)
        except Exception as exc:disable(exc)
    def rewards(*a,**kw):
        result=reward_compute(*a,**kw)
        if probe.active and probe.enabled:observe(probe.capture_reward,result)
        return result
    def endings(*a,**kw):
        result=done_compute(*a,**kw)
        if probe.active and probe.enabled:observe(probe.capture_done)
        return result
    def diagnostic_step(*a,**kw):
        if probe.active and probe.enabled:observe(probe.before_step)
        result=step(*a,**kw)
        if probe.active and probe.enabled:observe(probe.after_step,result[1],result[2])
        return result
    env.reward_manager.compute=rewards;env.termination_manager.compute=endings;wrapped.step=diagnostic_step
    return probe
