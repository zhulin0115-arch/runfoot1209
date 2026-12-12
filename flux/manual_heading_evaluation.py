"""Simulation-only manual-yaw override; no moving-target heading tracking.

Hold initial heading on straight/braking phases. During explicit manual turns,
pass through requested yaw rate and follow actual heading. On manual release,
latch the CURRENT heading so feedback does not undo the commanded turn.
"""
import math
import torch
from heading_hold_evaluation import InitialHeadingHold,MAX_YAW_RATE

class ManualYawHeadingHold:
    def __init__(self,reference,kp):
        self.hold=InitialHeadingHold(reference,kp);self.was_manual=False
        self.manual=False;self.requested=torch.zeros_like(reference)
    def request(self,current,active,manual_wz):
        if not math.isfinite(manual_wz) or abs(manual_wz)>MAX_YAW_RATE:raise RuntimeError('Invalid manual yaw request')
        self.manual=abs(manual_wz)>.05
        if self.manual or self.was_manual:
            self.hold.reference=torch.where(active,current,self.hold.reference).clone()
        correction=self.hold.request(current,active)
        self.requested=torch.where(active,torch.full_like(current,manual_wz),0.) if self.manual else correction
        self.was_manual=self.manual
        return self.requested