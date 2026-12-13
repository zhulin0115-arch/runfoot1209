"""Unwired simulation candidate: existing yaw-rate command interface only.

Path mode requires explicit position availability; never silently substitutes
simulator ground truth for deployment odometry. No PPO/robot/network imports.
"""
import math
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ControlConfig:
    dt: float = .01
    heading_kp: float = 2 / math.pi
    max_yaw_rate: float = .5
    max_yaw_accel: float = 1.
    path_gain: float = .3
    max_heading_offset: float = .15
    min_forward_speed: float = .3

    def validate(self):
        if any(not math.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError('Controller parameters must be finite and positive')
        if self.max_heading_offset >= math.pi / 2:
            raise ValueError('Path correction angle must be smaller than pi/2')


class StraightControl:
    """Origin is latched at reset, not repeatedly at each control step.

    Inputs: world XY metres, yaw radians, forward command m/s. Positive lateral
    is LEFT of the initial line; a left displacement requests a right turn.
    `straight` must be false for manual turning/braking/standing. Output zero
    means relinquish this controller, NOT permission to overwrite manual yaw.
    Caller must select manual commands separately and reset on phase reentry.
    """
    def __init__(self, origin_xy, reference_yaw, *, mode='heading', config=None):
        self.cfg = config or ControlConfig()
        self.cfg.validate()
        if mode not in ('heading', 'path'):
            raise ValueError('Explicit heading/path mode required')
        if reference_yaw.ndim != 1 or origin_xy.shape != (reference_yaw.numel(), 2):
            raise ValueError('Invalid reference shapes')
        if not reference_yaw.is_floating_point() or not origin_xy.is_floating_point():
            raise ValueError('Floating point references required')
        if origin_xy.device != reference_yaw.device or origin_xy.dtype != reference_yaw.dtype:
            raise ValueError('Reference dtype/device mismatch')
        if not torch.isfinite(origin_xy).all() or not torch.isfinite(reference_yaw).all():
            raise ValueError('Nonfinite reference')
        self.mode = mode
        self.origin = origin_xy.detach().clone()
        self.reference = reference_yaw.detach().clone()
        self.last = torch.zeros_like(reference_yaw)

    def _vector(self, x, mask, name):
        if x.shape != self.reference.shape or x.device != self.reference.device or x.dtype != self.reference.dtype:
            raise ValueError(name + ' shape/dtype/device mismatch')
        if not torch.isfinite(x[mask]).all():
            raise ValueError('Nonfinite active ' + name)

    def _mask(self, mask):
        if mask.shape != self.reference.shape or mask.dtype != torch.bool or mask.device != self.reference.device:
            raise ValueError('Boolean per-environment mask required')

    @torch.no_grad()
    def reset(self, xy, yaw, mask):
        self._mask(mask)
        self._vector(yaw, mask, 'reset yaw')
        if xy.shape != self.origin.shape or xy.device != self.origin.device or xy.dtype != self.origin.dtype:
            raise ValueError('Invalid reset position')
        if not torch.isfinite(xy[mask]).all():
            raise ValueError('Nonfinite reset position')
        self.origin[mask] = xy[mask]
        self.reference[mask] = yaw[mask]
        self.last[mask] = 0.

    @torch.no_grad()
    def request(self, yaw, forward_speed, straight, *, position_xy=None):
        self._mask(straight)
        self._vector(yaw, straight, 'yaw')
        self._vector(forward_speed, straight, 'speed')
        active = straight & (forward_speed > self.cfg.min_forward_speed)
        current = torch.where(active, yaw, self.reference)
        target = self.reference.clone()
        if self.mode == 'path':
            if position_xy is None:
                raise ValueError('Path mode requires explicitly provided odometry XY')
            if position_xy.shape != self.origin.shape or position_xy.device != self.origin.device or position_xy.dtype != self.origin.dtype:
                raise ValueError('Position shape/dtype/device mismatch')
            if not torch.isfinite(position_xy[active]).all():
                raise ValueError('Nonfinite active position')
            safe = torch.where(active[:, None], position_xy, self.origin)
            delta = safe - self.origin
            lateral = -self.reference.sin() * delta[:, 0] + self.reference.cos() * delta[:, 1]
            speed = torch.where(active, forward_speed, torch.ones_like(forward_speed))
            correction = -torch.atan2(self.cfg.path_gain * lateral, speed)
            target += correction.clamp(-self.cfg.max_heading_offset, self.cfg.max_heading_offset)
        error = torch.atan2(torch.sin(target-current), torch.cos(target-current))
        raw = (self.cfg.heading_kp * error).clamp(-self.cfg.max_yaw_rate, self.cfg.max_yaw_rate)
        limit = self.cfg.max_yaw_accel * self.cfg.dt
        limited = self.last + (raw-self.last).clamp(-limit, limit)
        # Disable immediately; slew bound applies only inside a continuous active segment.
        self.last = torch.where(active, limited, 0.)
        return self.last.clone()