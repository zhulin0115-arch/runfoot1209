"""Fixed-LR post-update diagnostics/guard, independent of adaptive scheduler.

Diagnostics use a deterministic <=4096-state subset of the completed rollout.
Threshold stops further updates, NOT a trust-region guarantee within an update.
"""
import math
import torch

KL_LIMIT=.02


def same_state(actual,expected):
    """Compare weights-only checkpoint state across CPU/GPU without pickle."""
    if isinstance(expected,torch.Tensor):
        return isinstance(actual,torch.Tensor) and actual.dtype==expected.dtype and actual.shape==expected.shape and bool(torch.isfinite(actual).all()) and torch.equal(actual.detach().cpu(),expected.detach().cpu())
    if isinstance(expected,dict):
        return isinstance(actual,dict) and actual.keys()==expected.keys() and all(same_state(actual[k],v) for k,v in expected.items())
    if isinstance(expected,(list,tuple)):
        return type(actual) is type(expected) and len(actual)==len(expected) and all(same_state(a,b) for a,b in zip(actual,expected))
    return type(actual) is type(expected) and actual==expected


def gaussian_diagnostics(old_mu,old_std,new_mu,new_std,actions,old_log_prob,clip=.2):
    for x in (old_mu,old_std,new_mu,new_std,actions,old_log_prob):
        if not torch.isfinite(x).all():raise RuntimeError('Nonfinite PPO diagnostic input')
    if not (old_std>0).all() or not (new_std>0).all():raise RuntimeError('Nonpositive policy std')
    kl=(torch.log(new_std/old_std)+(old_std.square()+(old_mu-new_mu).square())/(2*new_std.square())-.5).sum(-1)
    logp=(-.5*((actions-new_mu)/new_std).square()-new_std.log()-.5*math.log(2*math.pi)).sum(-1)
    ratio=torch.exp(logp-old_log_prob.reshape(-1))
    if not torch.isfinite(ratio).all():raise RuntimeError('Nonfinite PPO likelihood ratio')
    entropy=(new_std.log()+.5*math.log(2*math.pi*math.e)).sum(-1)
    return {'post_update_kl_sample_mean':float(kl.mean().clamp_min(0)),
            'post_update_kl_sample_max':float(kl.max().clamp_min(0)),
            'post_update_clip_fraction_sample':float(((ratio-1).abs()>clip).float().mean()),
            'post_update_entropy_sample':float(entropy.mean()),'diagnostic_states':old_mu.shape[0]}


def install_update_guard(algorithm,event,phase,*,expected_learning_rate=1e-5):
    if not math.isfinite(expected_learning_rate) or expected_learning_rate<=0:
        raise ValueError('Expected fixed learning rate must be positive and finite')
    def check_learning_rate():
        if algorithm.learning_rate!=expected_learning_rate or any(g['lr']!=expected_learning_rate for g in algorithm.optimizer.param_groups):
            raise RuntimeError('Fixed learning rate changed')
    check_learning_rate()
    original=algorithm.update
    def guarded_update():
        check_learning_rate()
        storage=algorithm.storage
        if storage.step!=storage.num_transitions_per_env:raise RuntimeError('Incomplete PPO rollout')
        n=storage.observations.shape[0]*storage.observations.shape[1]
        indices=torch.linspace(0,n-1,min(4096,n),device=storage.observations.device).long()
        def subset(t):return t.flatten(0,1)[indices].detach().clone()
        obs,old_mu,old_std,actions,logp=[subset(t) for t in (storage.observations,storage.mu,storage.sigma,storage.actions,storage.actions_log_prob)]
        losses=original()
        with torch.no_grad():
            for p in algorithm.policy.parameters():
                if not torch.isfinite(p).all():raise RuntimeError('Nonfinite PPO policy')
                if p.grad is not None and not torch.isfinite(p.grad).all():raise RuntimeError('Nonfinite PPO gradient')
            new_mu=algorithm.policy.act_inference(obs)
            policy=algorithm.policy
            std=policy.std if policy.noise_std_type=='scalar' else policy.log_std.exp()
            values=gaussian_diagnostics(old_mu,old_std,new_mu,std.expand_as(new_mu),actions,logp,algorithm.clip_param)
        event('ppo_update_guard_checked',training_phase=phase,kl_limit=KL_LIMIT,**values)
        if values['post_update_kl_sample_mean']>KL_LIMIT:raise RuntimeError('PPO post-update KL guard stopped continuation')
        if not all(math.isfinite(float(v)) for v in losses.values()):raise RuntimeError('Nonfinite PPO loss')
        check_learning_rate()
        losses.update(values)
        return losses
    algorithm.update=guarded_update