"""CPU-tested command-hook candidate, NOT installed into an IsaacLab worker.

No position or integrated-velocity input. Body velocity is diagnostic only;
no lateral command feedback, gait change or reward change is implied.
"""
from dataclasses import dataclass, replace
import torch
from straight_control import StraightControl, ControlConfig


@dataclass
class CommandFrame:
    yaw: torch.Tensor                 # radians; consistent heading source
    velocity_body: torch.Tensor       # [N,2], forward/left, m/s
    commands: torch.Tensor            # [N,3], vx/vy/wz upstream requests
    straight: torch.Tensor            # explicit straight-mode selection
    reset: torch.Tensor               # explicit reset notification
    manual: torch.Tensor              # explicit manual priority, even when wz=0
    braking: torch.Tensor             # suppress hold without overwriting upstream
    measure: torch.Tensor             # exclude warmup and invalid samples


class HeadingOnlyAdapter:
    def __init__(self, yaw, *, config=None, slew_limited=True):
        if not isinstance(slew_limited,bool):
            raise ValueError('Explicit boolean controller variant required')
        self.slew_limited=slew_limited
        # Legacy helper needs an origin argument even in heading mode. This fixed
        # internal zero is unused by that mode, NOT a sensor or integrated pose.
        self.control = StraightControl(torch.zeros((yaw.numel(),2),device=yaw.device,
            dtype=yaw.dtype), yaw, mode='heading', config=config or ControlConfig())
        self.active = torch.zeros_like(yaw,dtype=torch.bool)
        self.count = torch.zeros_like(yaw,dtype=torch.long)
        self.sum_abs_body_vy = torch.zeros_like(yaw,dtype=torch.float64)
        self.sum_sq_body_vy = torch.zeros_like(self.sum_abs_body_vy)
        self.sum_abs_ref_vy = torch.zeros_like(self.sum_abs_body_vy)
        self.sum_abs_heading = torch.zeros_like(self.sum_abs_body_vy)

    def _validate(self, f):
        ref=self.control.reference
        for name in ('straight','reset','manual','braking','measure'):
            self.control._mask(getattr(f,name))
        for name,width in (('commands',3),('velocity_body',2)):
            x=getattr(f,name)
            if x.shape!=(ref.numel(),width) or x.device!=ref.device or x.dtype!=ref.dtype:
                raise ValueError(name+' shape/dtype/device mismatch')
        if not torch.isfinite(f.commands).all():
            raise ValueError('Upstream commands must be finite, including manual commands')
        selected=f.straight & ~f.manual & ~f.braking
        active=selected & (f.commands[:,0]>self.control.cfg.min_forward_speed)
        self.control._vector(f.yaw,active | f.reset,'heading')
        if not torch.isfinite(f.velocity_body[active & f.measure]).all():
            raise ValueError('Measured body velocity must be finite')
        return active

    @torch.no_grad()
    def apply(self, f):
        """Pure tensor integration boundary; preserves upstream input tensors.

        Latch actual heading on first active sample, reset and every mode entry.
        Never restore an obsolete pre-turn/pre-stop reference on re-entry.
        Limits apply within a continuous active segment; handoff is immediate.
        Diagnostics accumulate across episodes until a new adapter is created.
        """
        active=self._validate(f)
        latch=(active & ~self.active) | f.reset
        self.control.reset(self.control.origin,f.yaw,latch)
        wz=self.control.request(f.yaw,f.commands[:,0],active)
        if not self.slew_limited:
            delta=self.control.reference-torch.where(active,f.yaw,self.control.reference)
            error=torch.atan2(delta.sin(),delta.cos())
            wz=torch.where(active,(self.control.cfg.heading_kp*error).clamp(
                -self.control.cfg.max_yaw_rate,self.control.cfg.max_yaw_rate),0.)
            self.control.last=wz.clone()
        output=f.commands.detach().clone()
        output[:,2]=torch.where(active,wz,output[:,2])
        self.active=active.clone()
        m=active & f.measure
        safe_v=torch.where(m[:,None],f.velocity_body,torch.zeros_like(f.velocity_body))
        delta=torch.where(m,f.yaw-self.control.reference,torch.zeros_like(f.yaw))
        heading_error=torch.atan2(torch.sin(delta),torch.cos(delta))
        # Instantaneous velocity in the latched-heading frame; never integrated.
        reference_vy=delta.sin()*safe_v[:,0] + delta.cos()*safe_v[:,1]
        self.count+=m
        self.sum_abs_body_vy+=safe_v[:,1].abs().double()
        self.sum_sq_body_vy+=safe_v[:,1].double().square()
        self.sum_abs_ref_vy+=reference_vy.abs().double()
        self.sum_abs_heading+=heading_error.abs().double()
        return output

    def summary(self):
        """Host readback only at case end. Not an every-step GPU logging API."""
        count=int(self.count.sum().item())
        def avg(x):return float(x.sum().item()/count) if count else None
        mean_sq=avg(self.sum_sq_body_vy)
        return {'measured_active_samples':count,
            'mean_abs_body_vy_mps':avg(self.sum_abs_body_vy),
            'rms_body_vy_mps':mean_sq**.5 if mean_sq is not None else None,
            'mean_abs_reference_lateral_velocity_mps':avg(self.sum_abs_ref_vy),
            'mean_abs_heading_error_rad':avg(self.sum_abs_heading),
            'uses_position_feedback':False,'uses_integrated_velocity_position':False,
            'lateral_feedback_enabled':False,
            'slew_limited':self.slew_limited,
            'side_slip_reduction_validated':False}


class NativeCommandHook:
    """Explicit, reversible candidate for a native command-update hook.

    `read_frame` supplies the validated upstream schedule AND explicit reset mask.
    Must prime before FIRST observation construction, then native _update_command
    must run before every next observation. Fake-loop tests verify this contract;
    real simulator call order, sensor/reset sampling and hook compatibility remain
    unvalidated. No simulator is imported or patched merely by importing this file.
    """
    def __init__(self, command_term, adapter, read_frame):
        self.term=command_term;self.adapter=adapter;self.read_frame=read_frame
        self.original=None;self.bound=None;self.patch=None

    def install(self):
        if self.original is not None:
            raise RuntimeError('Hook already installed')
        from method_patch import MethodPatch
        self.bound=self.update
        self.patch=MethodPatch(self.term,'_update_command',self.bound).install()
        self.original=self.patch.original

    def restore(self):
        if self.original is None or self.term._update_command!=self.bound:
            raise RuntimeError('Refusing to overwrite an unowned command hook')
        self.patch.restore()
        self.original=None;self.bound=None;self.patch=None

    @torch.no_grad()
    def update(self, *, record=True):
        frame=self.read_frame()
        if not record:
            frame=replace(frame,measure=torch.zeros_like(frame.measure))
        # Validate integration buffers before mutating controller/metrics state.
        dst=self.term.vel_command_b
        if dst.shape!=frame.commands.shape or dst.device!=frame.commands.device or dst.dtype!=frame.commands.dtype:
            raise ValueError('Native command buffer mismatch')
        n=dst.shape[0]
        for key in ('time_left','is_heading_env','is_standing_env'):
            x=getattr(self.term,key)
            if x.shape!=(n,) or x.device!=dst.device:
                raise ValueError('Native command flag mismatch: '+key)
        if not self.term.time_left.is_floating_point() or self.term.is_heading_env.dtype!=torch.bool or self.term.is_standing_env.dtype!=torch.bool:
            raise ValueError('Native command flag dtype mismatch')
        output=self.adapter.apply(frame)
        dst.copy_(output)
        self.term.time_left.fill_(1000.)
        self.term.is_heading_env.fill_(False)
        self.term.is_standing_env.copy_((output==0).all(dim=1))

    def prime_before_initial_observation(self):
        if self.original is None or self.term._update_command!=self.bound:
            raise RuntimeError('Install the owned hook before priming')
        self.update(record=False)