"""Bounded all-environment collision-onset selection, with explicit overflow.

CPU-tested tensor implementation, not GPU performance-validated. Every env is
screened; at most `per_step` onsets are retained per step (low env ID priority).
No subsequent reset episode may fill a selected initial-trajectory window.
"""
import torch


class CollisionWindows:
    def __init__(self,n,fields,max_steps,*,device='cpu',pre=20,post=20,per_step=2):
        if min(n,fields,max_steps,per_step)<1 or min(pre,post)<0:
            raise ValueError('Invalid collision window dimensions')
        self.n=n;self.d=fields;self.limit=max_steps;self.pre=pre;self.post=post
        self.k=min(per_step,n);self.i=0;self.device=torch.device(device)
        def z(*s,dtype=torch.float32):return torch.zeros(*s,device=self.device,dtype=dtype)
        self.history=z(pre+1,n,fields);self.history_valid=z(pre+1,n,dtype=torch.bool)
        self.windows=z(max_steps,self.k,pre+post+1,fields)
        self.valid=z(max_steps,self.k,pre+post+1,dtype=torch.bool)
        self.ids=z(max_steps,self.k,dtype=torch.long)
        self.selected=z(max_steps,self.k,dtype=torch.bool)
        self.dropped=z((),dtype=torch.long);self.total=z((),dtype=torch.long)

    @torch.no_grad()
    def capture(self,state,observed,onsets):
        if self.i>=self.limit or state.shape!=(self.n,self.d):raise ValueError('Window bounds/state mismatch')
        for m in (observed,onsets):
            if m.shape!=(self.n,) or m.dtype!=torch.bool or m.device!=self.device:
                raise ValueError('Invalid window masks')
        if state.device!=self.device:raise ValueError('Device mismatch')
        i=self.i
        # Append post-event data to all still-open windows in one indexed update.
        rows=torch.arange(max(0,i-self.post),i,device=self.device)
        ids=self.ids[rows]
        good=self.selected[rows] & observed[ids]
        offsets=self.pre+i-rows
        self.windows[rows[:,None],torch.arange(self.k,device=self.device),offsets[:,None]]=state[ids].float()
        self.valid[rows[:,None],torch.arange(self.k,device=self.device),offsets[:,None]]=good
        slot=i%(self.pre+1)
        self.history[slot]=state.float();self.history_valid[slot]=observed
        candidates=onsets & observed
        priority=torch.where(candidates,self.n-torch.arange(self.n,device=self.device),0)
        _,chosen=torch.topk(priority,self.k,sorted=True)
        selected=candidates[chosen]
        self.ids[i]=chosen;self.selected[i]=selected
        history_rows=(torch.arange(i-self.pre,i+1,device=self.device)%(self.pre+1))
        past=self.history[history_rows][:,chosen].transpose(0,1)
        valid=self.history_valid[history_rows][:,chosen].transpose(0,1) & selected[:,None]
        # Unfilled ring slots are already invalid, even when wrapping indices.
        self.windows[i,:,:self.pre+1]=past;self.valid[i,:,:self.pre+1]=valid
        count=candidates.long().sum();self.total+=count
        self.dropped+=(count-selected.long().sum()).clamp_min(0)
        self.i+=1

    def result(self):
        selected=self.selected[:self.i].cpu()
        rows,slots=selected.nonzero(as_tuple=True)
        return {'event_steps':rows,'env_ids':self.ids[:self.i].cpu()[rows,slots],
            'states':self.windows[:self.i].cpu()[rows,slots],
            'observed':self.valid[:self.i].cpu()[rows,slots],
            'onsets_screened':int(self.total.cpu()),'onsets_dropped_capacity':int(self.dropped.cpu()),
            'pre_steps':self.pre,'post_steps':self.post,'per_step_capacity':self.k,
            'selection':'all initial envs screened; lower env IDs prioritized on overflow',
            'causal_tripping_confirmed':False}