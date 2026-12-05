from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def align_weight(l0,gamma,step,T): return l0*math.exp(-gamma*step/max(1,T))

def cosine_loss(a,b): return 1-(F.normalize(a.float(),dim=-1)*F.normalize(b.float(),dim=-1)).sum(-1).mean()

def spatial_norm(q,gamma,eps=1e-6):
    """iREPA target normalisation over the token axis: (q - gamma*mean_tokens) / (std_tokens + eps) (Singh et al. 2025)."""
    q=q-gamma*q.mean(1,keepdim=True); return q/(q.std(1,keepdim=True)+eps)

class CATS:
    """Conflict-Aware Tier Scheduling (this work).

    For each aligned tier k, the cosine c_k between dL_align,k/dh_k and dL_diff/dh_k is measured at the tier's own
    representation h_k (the output of its last block), smoothed with an EMA, and used to gate the tier's weight:
        gate_k = clip(1 + EMA(c_k)/margin, 0, 1)
    so a tier keeps its full scheduled weight while its alignment gradient does not oppose denoising, fades out as the
    conflict grows, and is switched off permanently after `patience` consecutive updates below -margin. Measuring at
    h_k (not on all weights) needs only one partial backward of L_diff, so the check is cheap enough to run often.
    """
    def __init__(self,names,beta=0.9,margin=0.1,patience=50):
        self.beta,self.margin,self.patience=beta,margin,patience
        self.ema={n:0.0 for n in names}; self.bad={n:0 for n in names}; self.active={n:True for n in names}; self.off_step={n:None for n in names}
    def gate(self,n): return 0.0 if not self.active[n] else min(1.0,max(0.0,1.0+self.ema[n]/self.margin))
    def update(self,step,diff_loss,align_losses,hidden):
        """align_losses/hidden: {tier: unweighted loss tensor / representation tensor} for the active tiers of this step."""
        names=[n for n in align_losses if self.active[n]]
        if not names: return {}
        g_diff=torch.autograd.grad(diff_loss,[hidden[n] for n in names],retain_graph=True,allow_unused=True)
        logs={}
        for n,gd in zip(names,g_diff):
            ga,=torch.autograd.grad(align_losses[n],hidden[n],retain_graph=True)
            c=0.0 if gd is None else float(F.cosine_similarity(gd.flatten().float(),ga.flatten().float(),dim=0))
            self.ema[n]=self.beta*self.ema[n]+(1-self.beta)*c
            self.bad[n]=self.bad[n]+1 if self.ema[n]<-self.margin else 0
            if self.bad[n]>=self.patience: self.active[n]=False; self.off_step[n]=step
            logs.update({f'cats/cos_{n}':c,f'cats/ema_{n}':self.ema[n],f'cats/gate_{n}':self.gate(n),f'cats/active_{n}':float(self.active[n])})
        return logs
    def state_dict(self): return {k:dict(getattr(self,k)) for k in ('ema','bad','active','off_step')}
    def load_state_dict(self,s):
        for k,v in s.items(): getattr(self,k).update(v)

class _AlignBranch(torch.autograd.Function):
    """Identity on the alignment branch of h_k. While its ConflictProjector is armed, backward stashes the alignment
    gradient and passes zero, so the hook on h_k sees the denoising gradient alone and can add the stash back."""
    @staticmethod
    def forward(ctx,h,proj,name): ctx.proj=proj; ctx.name=name; return h.clone()
    @staticmethod
    def backward(ctx,g):
        if not ctx.proj.armed: return g,None,None
        ctx.proj.stash[ctx.name]=g; return torch.zeros_like(g),None,None

class ConflictProjector:
    """Conflict projection at the tier representation (this work, CATS-P).

    In the main backward pass, h_k receives g_d = dL_diff/dh_k from the blocks above it and g_a = w * dL_align,k/dh_k
    from its projection head. For each sample whose g_a opposes g_d (<g_a, g_d> < 0) we remove the opposing component,
        g_a <- g_a - <g_a, g_d> / ||g_d||^2 * g_d,
    as PCGrad does between tasks, but only for the auxiliary objective and only at the representation it acts on, so
    the denoising gradient is never altered. Implemented as a gradient hook: no extra forward or backward pass.
    Armed only around the optimiser's backward, so CATS measurements and diagnostics see the raw gradients."""
    def __init__(self): self.armed=False; self.stash={}; self.frac={}
    def attach(self,name,hk):
        if hk.requires_grad: hk.register_hook(lambda g,n=name: self._hook(n,g))
        return _AlignBranch.apply(hk,self,name)
    def _hook(self,n,g):
        ga=self.stash.pop(n,None)
        if ga is None: return None
        gd=g.float(); ga=ga.float(); dims=tuple(range(1,gd.dim()))
        dot=(ga*gd).sum(dims); bad=dot<0
        coef=torch.where(bad,dot/(gd.pow(2).sum(dims)+1e-30),torch.zeros_like(dot)).view(-1,*[1]*len(dims))
        self.frac[n]=float(bad.float().mean())
        return (gd+ga-coef*gd).to(g.dtype)

class LossComputer(nn.Module):
    def __init__(self,tiers,total_steps,cats=None,project=None): super().__init__(); self.tiers=list(tiers); self.T=total_steps; self.cats=cats; self.project=project
    def forward(self,out,noise,step,hidden=None,heads=None,targets=None):
        total=F.mse_loss(out.float(),noise.float()); logs={'loss/diffusion':float(total.detach())}
        self.terms={'diffusion':total}   # weighted per-term tensors, read by the trainer's gradient diagnostics
        self.raw={}; self.hid={}         # unweighted alignment losses and the representations they act on, read by CATS
        if self.tiers:
            if hidden is None or heads is None or targets is None: raise RuntimeError('alignment inputs missing')
            for tier in self.tiers:
                stopped=bool(tier.stop_step and step>=tier.stop_step) or bool(self.cats and not self.cats.active[tier.name])
                w=0.0 if stopped else align_weight(tier.lambda_0,tier.gamma,step,self.T)*(self.cats.gate(tier.name) if self.cats else 1.0)
                logs[f'weight/lambda_{tier.name}']=w
                if stopped: continue   # permanently off: skip the head. A CATS gate of 0 still computes the loss so the conflict can recover.
                hk=hidden[tier.terminal_block]; h=(self.project.attach(tier.name,hk) if self.project else hk).float(); h=h if tier.patch else h.mean(1)   # patch: (B,64,768) per token; global: token mean
                p=heads(tier.name,h); q=targets[tier.name].to(p.device)
                if tier.target_gamma: q=spatial_norm(q.float(),tier.target_gamma)
                if p.shape!=q.shape: raise RuntimeError(f'{tier.name}: {p.shape} vs {q.shape}')
                l=cosine_loss(p,q); total=total+w*l; self.terms[tier.name]=w*l; self.raw[tier.name]=l; self.hid[tier.name]=hk
                logs[f'loss/align_{tier.name}']=float(l.detach()); logs[f'contrib/{tier.name}']=float(l.detach())*w
        logs['loss/total']=float(total.detach()); return total,logs
