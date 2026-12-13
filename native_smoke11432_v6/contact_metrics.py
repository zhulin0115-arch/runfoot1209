"""Unwired pre-reset pair-force telemetry, not a reward or causal fall label."""
import math
import torch


class ContactMetrics:
    """Caller supplies pair-specific force magnitude in N BEFORE native reset.

    observed includes the final pre-reset sample of an ending trajectory. ended
    marks that sample; post-reset state must never substitute for it. Event counts
    include first observed touching (left-censored), reported separately. Sampling
    misses substep impacts; exposure-normalized rates are descriptive, not safety.
    """
    def __init__(self, num_envs, dt=.01, threshold=1.):
        if not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError('Positive environment count required')
        if not all(math.isfinite(x) and x > 0 for x in (dt, threshold)):
            raise ValueError('Positive finite timestep/threshold required')
        self.n = num_envs
        self.dt = dt
        self.threshold = threshold
        self.last = torch.zeros(num_envs, dtype=torch.bool)
        self.continuous = torch.zeros(num_envs, dtype=torch.bool)
        self.observed_steps = 0
        self.touch_steps = 0
        self.events = 0
        self.left_censored = 0
        self.endings = 0
        self.endings_while_touching = 0
        self.peak = None

    @torch.no_grad()
    def step(self, pair_force, observed, ended):
        for x in (pair_force, observed, ended):
            if x.shape != (self.n,) or x.device.type != 'cpu':
                raise ValueError('CPU per-environment vectors required for offline prototype')
        if observed.dtype != torch.bool or ended.dtype != torch.bool:
            raise ValueError('Boolean masks required')
        if (ended & ~observed).any():
            raise ValueError('Ending requires the final observed pre-reset sample')
        if not torch.isfinite(pair_force[observed]).all() or (pair_force[observed] < 0).any():
            raise ValueError('Invalid observed pair force')
        touching = observed & (pair_force > self.threshold)
        onset = touching & ~self.last
        self.events += int(onset.sum())
        self.left_censored += int((onset & ~self.continuous).sum())
        self.observed_steps += int(observed.sum())
        self.touch_steps += int(touching.sum())
        self.endings += int(ended.sum())
        self.endings_while_touching += int((ended & touching).sum())
        if observed.any():
            peak = float(pair_force[observed].max())
            self.peak = peak if self.peak is None else max(self.peak, peak)
        self.continuous = observed & ~ended
        self.last = touching & self.continuous

    def summary(self):
        exposure = self.observed_steps * self.dt
        duration = self.touch_steps * self.dt
        return dict(observed_env_seconds=exposure, contact_events=self.events,
            left_censored_contact_events=self.left_censored,
            contact_duration_env_seconds=duration,
            events_per_1000_env_seconds=1000*self.events/exposure if exposure else None,
            contact_time_fraction=duration/exposure if exposure else None,
            max_pair_force_N=self.peak, endings=self.endings,
            endings_on_touching_sample=self.endings_while_touching,
            causal_tripping_confirmed=False,
            caveat='Control-rate/pre-reset samples required; simultaneous ending is not causation. No physics validation.')