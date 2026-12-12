"""Simulation-only fixed-initial-heading controller; no robot SDK or learning."""
import math
import torch

HEADING_KP=1/math.pi
MAX_YAW_RATE=.5

class InitialHeadingHold:
    def __init__(self,reference,kp=HEADING_KP):
        if not math.isfinite(kp) or kp<=0:raise RuntimeError('Invalid heading gain')
        self.kp=float(kp)
        if not torch.isfinite(reference).all():raise RuntimeError('Nonfinite heading reference')
        self.reference=reference.clone()
        self.samples=torch.zeros_like(reference)
        self.command_sum=torch.zeros_like(reference);self.abs_command_sum=torch.zeros_like(reference)
        self.saturated=torch.zeros_like(reference);self.max_abs_command=torch.zeros_like(reference)
        self.abs_error_sum=torch.zeros_like(reference)
        self.requested=torch.zeros_like(reference);self.error=torch.zeros_like(reference)
    def request(self,current,active):
        if current.shape!=self.reference.shape or active.shape!=current.shape:raise RuntimeError('Heading shape mismatch')
        if not torch.isfinite(current[active]).all():raise RuntimeError('Nonfinite live heading')
        safe=torch.where(active,current,self.reference)
        delta=self.reference-safe
        self.error=torch.atan2(torch.sin(delta),torch.cos(delta))
        raw=self.kp*self.error
        self.requested=torch.where(active,raw.clamp(-MAX_YAW_RATE,MAX_YAW_RATE),0.)
        return self.requested
    def record(self,active,measure):
        self.max_abs_command=torch.where(active,torch.maximum(self.max_abs_command,self.requested.abs()),self.max_abs_command)
        if measure:
            self.samples+=active
            self.command_sum+=torch.where(active,self.requested,0.)
            self.abs_command_sum+=torch.where(active,self.requested.abs(),0.)
            self.abs_error_sum+=torch.where(active,self.error.abs(),0.)
            self.saturated+=active&(self.error.abs()*self.kp>=MAX_YAW_RATE)
    def tensors(self):
        den=self.samples.clamp_min(1)
        return {'measurement_mean_requested_wz_rad_s':self.command_sum/den,
            'measurement_mean_abs_requested_wz_rad_s':self.abs_command_sum/den,
            'measurement_requested_wz_saturation_fraction':self.saturated/den,
            'measurement_mean_abs_pre_step_heading_error_deg':torch.rad2deg(self.abs_error_sum/den),
            'max_abs_requested_wz_rad_s':self.max_abs_command}
    def arrays(self):return {k:v.detach().cpu().tolist() for k,v in self.tensors().items()}