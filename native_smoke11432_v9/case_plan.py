"""Frozen six-case proposal; no execution/authorization on import."""
CHECKPOINT_SHA='af900714d39dc8eb7d11d482b509e664779e598478b40251970b58994e875937'
CASES=tuple({'id':f'{condition}_{str(speed).replace(".","p")}_{variant}',
 'condition':condition,'speed':speed,'slew_limited':variant=='slew','seed':4243}
 for condition,speeds in (('nominal',(1.,2.5)),('configured_interval',(2.5,)))
 for speed in speeds for variant in ('p_only','slew'))
BUDGET={'gpus':1,'absolute_seconds_from_submission':1800,'ppo_updates':0,
 'automatic_retries':0,'num_envs':4096,'episode_seconds':45.,'ramp_seconds':8.,
 'measurement_seconds':20.,'incomplete_cases':'mark incomplete; never extend budget',
 'approval_state':'proposal_only_not_authorized'}


def validate_plan(cases):
    if cases!=list(CASES):raise ValueError('Case manifest differs from frozen plan')
    return True