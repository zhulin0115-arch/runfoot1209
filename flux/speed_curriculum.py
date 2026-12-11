"""Bounded forward-command curriculum; no controller or reward modifications."""
import math

START_ITERATION = 11000
MAX_UPDATES = 500
RESUME_SHA256 = 'eecb0ccaefeaf52c73f81f5f846c6db518cc6f3b5482fd15c7c4e2a597569526'
RESUME_BYTES = 8183594


def speed_limit(completed_updates):
    if not isinstance(completed_updates, int) or not 0 <= completed_updates <= MAX_UPDATES:
        raise ValueError('Completed update outside authorized bounds')
    if completed_updates < 100:
        return 2.5
    if completed_updates < 250:
        return 2.85
    return 3.25


def apply_curriculum(command_term, completed_updates):
    target = speed_limit(completed_updates)
    previous = float(command_term.cfg.ranges.lin_vel_x[1])
    if not math.isfinite(previous):
        raise ValueError('Nonfinite command bound')
    command_term.cfg.ranges.lin_vel_x = (-0.5, target)
    return target, previous != target