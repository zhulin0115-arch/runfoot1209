"""Snapshot mutable observations at collection boundary; diagnose exact replay.

Does not alter observation values, rewards, sampling, PPO hyperparameters or
the existing post-update guard. CPU tests are not simulator performance tests.
"""
import hashlib
import torch
from ppo_update_guard import gaussian_diagnostics

REPLAY_KL_MAX_LIMIT=1e-4

class RolloutIntegrityError(RuntimeError):
    pass

def policy_std(policy):
    return policy.std if policy.noise_std_type=='scalar' else policy.log_std.exp()

def install_rollout_integrity(algorithm,event,phase,out,*,snapshot,context=None):
    original_act=algorithm.act;original_update=algorithm.update
    frames=[];attempts=0
    def act(*args,**kwargs):
        actions=original_act(*args,**kwargs)
        # Must happen BEFORE env.step, not when storage is filled after reset.
        if snapshot:
            t=algorithm.transition
            t.observations=t.observations.detach().clone()
            if t.privileged_observations is not None:
                t.privileged_observations=t.privileged_observations.detach().clone()
        if context is not None:
            frames.append({k:v.detach().clone() for k,v in context().items()})
        return actions
    def update():
        nonlocal attempts
        attempts+=1;storage=algorithm.storage
        if storage.step!=storage.num_transitions_per_env:raise RolloutIntegrityError('Incomplete integrity rollout')
        shape=storage.observations.shape[:2];total=shape[0]*shape[1]
        index=torch.linspace(0,total-1,min(4096,total),device=storage.observations.device).long()
        def subset(t):return t.flatten(0,1)[index].detach().clone()
        obs,mu,std,actions,logp,done=[subset(t) for t in (storage.observations,storage.mu,storage.sigma,storage.actions,storage.actions_log_prob,storage.dones)]
        ctx={}
        if frames:
            if len(frames)!=shape[0]:raise RolloutIntegrityError('Missing collection context')
            ctx={k:subset(torch.stack([f[k] for f in frames])) for k in frames[0]}
        def details(stage):
            with torch.no_grad():
                replay=algorithm.policy.act_inference(obs)
                sigma=policy_std(algorithm.policy).expand_as(replay)
                metrics=gaussian_diagnostics(mu,std,replay,sigma,actions,logp,algorithm.clip_param)
                kl=(torch.log(sigma/std)+(std.square()+(mu-replay).square())/(2*sigma.square())-.5).sum(-1)
                top=torch.topk(kl,min(8,len(kl))).indices
                points=[]
                for i in top.tolist():
                    point={'sample_index':i,'rollout_step':int(index[i]//shape[1]),'env_id':int(index[i]%shape[1]),
                        'kl':float(kl[i]),'done_after_action':bool(done[i]),'obs_abs_max':float(obs[i].abs().max()),
                        'old_mu_abs_max':float(mu[i].abs().max()),'replay_mu_abs_max':float(replay[i].abs().max()),
                        'old_std_min':float(std[i].min()),'replay_std_min':float(sigma[i].min()),
                        'mean_shift_abs_max':float((mu[i]-replay[i]).abs().max())}
                    for key,value in ctx.items():
                        v=value[i];point[key]=v.tolist() if v.numel()>1 else v.item()
                    points.append(point)
                largest=float(kl.max().clamp_min(0));summed=float(kl.clamp_min(0).sum())
                summary={'training_phase':phase,'attempted_update':attempts,'snapshot_enabled':snapshot,'stage':stage,
                    'kl_mean':metrics['post_update_kl_sample_mean'],'kl_max':largest,
                    'largest_state_fraction_of_total_kl':largest/summed if summed else 0.,
                    'sampled_terminal_transitions':int(done.sum()),'diagnostic_states':len(index),
                    'kl_gt_002_states':int((kl>.02).sum()),'kl_p99':float(torch.quantile(kl.float(),.99)),
                    'kl_p50':float(torch.quantile(kl.float(),.5)),
                    'obs_abs_max':float(obs.abs().max()),'mean_shift_abs_max':float((mu-replay).abs().max())}
            return summary,points,replay.detach(),sigma.detach(),kl.detach()
        def archive(stage,values):
            summary,points,replay,sigma,kl=values
            path=out/f'{phase}_update_{attempts:03d}_{stage}_diagnostic.pt'
            if path.exists():raise RuntimeError('Refuse to overwrite diagnostic')
            payload={'simulation_diagnostic_only':True,'summary':summary,'top_states':points,
                'flat_indices':index.cpu(),'rollout_shape':tuple(shape),'observations':obs.cpu(),
                'old_mu':mu.cpu(),'old_std':std.cpu(),'actions':actions.cpu(),'old_log_prob':logp.cpu(),
                'dones':done.cpu(),'replay_mu':replay.cpu(),'replay_std':sigma.cpu(),'kl':kl.cpu(),
                'context':{k:v.cpu() for k,v in ctx.items()},
                'policy_at_diagnostic':{k:v.detach().cpu().clone() for k,v in algorithm.policy.state_dict().items()}}
            torch.save(payload,path)
            loaded=torch.load(path,map_location='cpu',weights_only=True)
            assert torch.equal(loaded['old_mu'],mu.cpu()) and torch.equal(loaded['observations'],obs.cpu())
            event('rollout_diagnostic_saved',training_phase=phase,attempted_update=attempts,stage=stage,
                  file=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  local_load_verified=True,platform_download_verified=False)
            # Keep each console event below the existing mirror's 4500-byte cap.
            for rank,point in enumerate(points[:3]):
                event('rollout_diagnostic_top_state',training_phase=phase,attempted_update=attempts,stage=stage,rank=rank,**point)
        try:
            before=details('pre_update')
            event('rollout_integrity_checked',replay_kl_max_limit=REPLAY_KL_MAX_LIMIT,**before[0])
            if before[0]['kl_max']>REPLAY_KL_MAX_LIMIT:
                archive('pre_update',before)
                raise RolloutIntegrityError('Stored observations do not replay behavior policy BEFORE optimizer update')
            try:losses=original_update()
            except Exception:
                archive('post_update',details('post_update'));raise
            after=details('post_update')
            event('rollout_integrity_checked',replay_kl_max_limit=REPLAY_KL_MAX_LIMIT,**after[0])
            return losses
        finally:frames.clear()
    algorithm.act=act;algorithm.update=update
    event('rollout_integrity_installed',training_phase=phase,snapshot_enabled=snapshot,replay_kl_max_limit=REPLAY_KL_MAX_LIMIT)