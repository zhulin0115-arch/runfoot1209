"""Control-rate kinematics; never modifies observations, actions or robot state.

Planar midpoint displacement split closes algebraically. It describes horizontal
path motion relative to the midpoint yaw, not physical tyre/contact slip.
Full-quaternion body-axis velocity contributions use trapezoidal integration;
their explicit position-minus-integral residual is numerical, not causal proof.
"""
import math
import torch

def heading(q):
    w,x,y,z=q.unbind(-1)
    return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def wrap(x):return torch.atan2(torch.sin(x),torch.cos(x))

def body_axis_lateral_velocity(q,v,reference):
    w,x,y,z=q.unbind(-1);s=torch.sin(reference);c=torch.cos(reference)
    coeff=torch.stack((-s*(1-2*(y*y+z*z))+c*2*(x*y+w*z),
        -s*2*(x*y-w*z)+c*(1-2*(x*x+z*z)),
        -s*2*(x*z+w*y)+c*2*(y*z-w*x)),dim=-1)
    return coeff*v

class PathAttribution:
    def __init__(self,position,quaternion,velocity_body,dt):
        if not math.isfinite(dt) or dt<=0:raise RuntimeError('Invalid attribution step')
        self.dt=dt;self.reference=heading(quaternion.double())
        self.position=position.double().clone();self.yaw=self.reference.clone()
        self.previous_velocity=body_axis_lateral_velocity(quaternion.double(),velocity_body.double(),self.reference)
        self.sums={k:torch.zeros_like(self.reference) for k in (
            'measurement_position_lateral_change_m','measurement_midpoint_forward_projection_m',
            'measurement_midpoint_cross_heading_projection_m','measurement_body_forward_integral_m',
            'measurement_body_side_integral_m','measurement_body_vertical_integral_m',
            'measurement_mean_abs_heading_deg','measurement_mean_abs_lateral_m')}
        self.samples=torch.zeros_like(self.reference)
        self.origin=self.position.clone()

    def update(self,position,quaternion,velocity_body,active,measure):
        p=position.double();q=quaternion.double();v=velocity_body.double()
        yaw=heading(q);mid=self.yaw+.5*wrap(yaw-self.yaw)
        dp=p-self.position
        forward=dp[:,0]*torch.cos(mid)+dp[:,1]*torch.sin(mid)
        cross=-dp[:,0]*torch.sin(mid)+dp[:,1]*torch.cos(mid)
        psi=wrap(mid-self.reference)
        now=body_axis_lateral_velocity(q,v,self.reference)
        integrated=(self.previous_velocity+now)*(.5*self.dt)
        dy=-torch.sin(self.reference)*dp[:,0]+torch.cos(self.reference)*dp[:,1]
        total_delta=p-self.origin
        lateral=-torch.sin(self.reference)*total_delta[:,0]+torch.cos(self.reference)*total_delta[:,1]
        if measure:
            vals=(dy,forward*torch.sin(psi),cross*torch.cos(psi),integrated[:,0],integrated[:,1],integrated[:,2],
                torch.rad2deg(wrap(yaw-self.reference)).abs(),lateral.abs())
            for key,value in zip(self.sums,vals):self.sums[key]+=torch.where(active,value,0.)
            self.samples+=active
        self.position=torch.where(active[:,None],p,self.position)
        self.yaw=torch.where(active,yaw,self.yaw)
        self.previous_velocity=torch.where(active[:,None],now,self.previous_velocity)

    def tensors(self):
        d={k:(v/self.samples.clamp_min(1) if '_mean_' in k else v) for k,v in self.sums.items()}
        d['measurement_midpoint_closure_residual_m']=d['measurement_position_lateral_change_m']-d['measurement_midpoint_forward_projection_m']-d['measurement_midpoint_cross_heading_projection_m']
        d['measurement_body_integration_residual_m']=d['measurement_position_lateral_change_m']-d['measurement_body_forward_integral_m']-d['measurement_body_side_integral_m']-d['measurement_body_vertical_integral_m']
        return d

    def arrays(self):return {k:v.detach().cpu().tolist() for k,v in self.tensors().items()}