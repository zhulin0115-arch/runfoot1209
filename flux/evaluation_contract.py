"""Fail-closed horizon and done-cause handling for simulator-only evaluations."""
import math
import torch

EVALUATION_EPISODE_SECONDS = 45.0
TRANSITION_SECONDS = 36.0


def validate_horizon(env, seconds):
    """Check the instantiated horizon, not merely a config that may be stale."""
    dt = float(env.step_dt)
    horizon = int(env.max_episode_length) * dt
    if not math.isfinite(dt) or dt <= 0 or seconds <= 0:
        raise RuntimeError('Invalid evaluation timing')
    if horizon < float(seconds) + 2 * dt:
        raise RuntimeError('Episode horizon must exceed the complete evaluation schedule')
    if bool(env.cfg.is_finite_horizon):
        raise RuntimeError('Wrapper must expose time_outs for evaluation cause accounting')
    return {'schedule_seconds': float(seconds), 'episode_seconds': horizon, 'step_dt': dt}


def done_causes(dones, extras, active):
    """Use the wrapper's explicit truncations; never infer that every done fell.

    A simultaneous termination and truncation is conservatively counted as a
    truncation, so any timed-out initial trajectory invalidates acceptance.
    """
    if not isinstance(extras, dict) or 'time_outs' not in extras:
        raise RuntimeError('Missing explicit time_outs: cannot classify evaluation endings')
    timeouts = extras['time_outs']
    if not isinstance(timeouts, torch.Tensor) or timeouts.shape != dones.shape or dones.shape != active.shape:
        raise RuntimeError('Done/truncation mask shape mismatch')
    if timeouts.device != dones.device or active.device != dones.device:
        raise RuntimeError('Done/truncation mask device mismatch')
    ended = dones.bool()
    truncated = timeouts.bool()
    if bool((truncated & ~ended).any()):
        raise RuntimeError('Truncation mask is inconsistent with done mask')
    newly_ended = active & ended
    return newly_ended & ~truncated, newly_ended & truncated, active & ~ended


def trajectory_summary(active, terminated, truncated, unknown=0):
    survived = int(active.sum().item())
    n = int(active.numel())
    if survived + int(terminated) + int(truncated) != n:
        raise RuntimeError('Initial-trajectory ending counts do not reconcile')
    return {'survived': survived, 'terminated_without_timeout': int(terminated),
            'truncated': int(truncated), 'terminated_or_truncated': n - survived,
            'unknown_endings': int(unknown), 'acceptance_valid': not truncated and not unknown}