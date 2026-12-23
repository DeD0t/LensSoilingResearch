"""Exploratory Stage 5.1: same ORB/RANSAC, causal multi-window and B4.
No references, variant labels, future frames or dataset paths are accepted.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from .temporal import MotionConfig, ORBMotion, Maps, probability, contribution, refine

HISTORIES=(1,3,5,8,12)
ABLATIONS=("no_q","no_m","no_qm")


def aggregate_cached(current,past,motions,terms,eps=1e-6):
    """Same chronological fp64 addition and support as stage5.accumulate."""
    cur=probability(current)
    if not(len(past)==len(motions)==len(terms)):
        raise ValueError("Mismatched history/projections")
    p=np.clip(cur.astype(np.float64),eps,1-eps)
    C,S=p.copy(),p.copy()
    Z,NC,NS=(np.zeros(cur.shape,np.float64) for _ in range(3))
    total=cur.astype(np.float64)
    for prev,(a,ac,ass) in zip(past,terms):
        if prev.shape!=cur.shape or any(x.shape!=cur.shape for x in (a,ac,ass)):
            raise ValueError("Changing geometry; reset sequence")
        total+=prev;Z+=a;NC+=ac;NS+=ass
    h=len(past)
    np.divide(NC,Z,out=C,where=Z>0)
    np.divide(NS,Z,out=S,where=Z>0)
    g=Z/h if h else Z
    return Maps(p,cur,total/(h+1),np.clip(C,0,1),np.clip(S,0,1),np.clip(g,0,1),h,list(motions))


def build_maps(current,past,motions,c=MotionConfig(),eps=1e-6):
    """Direct transforms computed only once. Reuse identical valid support per pair.
    Full weighted contributions exactly follow Stage 5.
    The ablations are calculated exclusively for K=5, never admit rejected transforms.
    """
    cur=probability(current)
    if len(past)!=len(motions) or len(past)>max(HISTORIES):
        raise ValueError("History/transform count mismatch")
    past=[probability(p) for p in past]
    if any(p.shape!=cur.shape for p in past):
        raise ValueError("Changing geometry; reset sequence")
    y,x=np.indices(cur.shape,dtype=np.float64)
    full=[];by={a:[] for a in ABLATIONS}
    h5=min(5,len(past))
    for j,(prev,m) in enumerate(zip(past,motions)):
        terms=contribution(prev,m,x,y,c)
        full.append(terms)
        if j>=len(past)-h5:
            # Remove q only: a=V*m. Rejected transforms remain zero, not rescued.
            # Remove m only: a=q*V. Remove both: a=V.
            v=contribution(prev,m,x,y,c,unweighted=True)
            valid=m.matrix is not None and 0<m.q<=1
            by["no_q"].append(tuple(z/m.q for z in terms) if valid else terms)
            by["no_m"].append(tuple(z*m.q for z in v) if valid else v)
            by["no_qm"].append(v)
    # Negative zero index would select all; h=0 has only empty lists anyway.
    windows={k:aggregate_cached(cur,past[-k:],motions[-k:],full[-k:],eps) for k in HISTORIES}
    ablations={mode:aggregate_cached(cur,past[-5:],motions[-5:],a,eps) for mode,a in by.items()}
    return windows,ablations


def refine_b4(maps,lam,eps=1e-6):
    """U=B1, Q=σ(logit(clip(U))+λg(C−S)).
    Return exactly clip(U) for λ=0, g=0 or C=S.
    """
    if not (np.isfinite(lam) and lam>=0 and 0<eps<.5):
        raise ValueError("Invalid B4 parameters")
    u=np.clip(maps.b1,eps,1-eps)
    delta=lam*maps.g*(maps.C-maps.S)
    z=np.log(u)-np.log1p(-u)+delta
    q=np.empty_like(z)
    pos=z>=0
    q[pos]=1/(1+np.exp(-z[pos]))
    ez=np.exp(z[~pos]);q[~pos]=ez/(1+ez)
    return np.where(delta==0,u,q)


class SensitivityRefiner:
    """Streaming state for all requested causal windows; reset at every sequence."""
    def __init__(self,c=MotionConfig(),eps=1e-6,estimator=None):
        self.c,self.eps=c,eps
        self.estimator=estimator if estimator is not None else ORBMotion(c)
        self.history=deque(maxlen=max(HISTORIES))
    def reset(self):
        self.history.clear()
    def step(self,rgb,p,*,reset=False):
        if reset:self.reset()
        p=probability(p)
        if self.history and p.shape!=self.history[-1][0].shape:
            raise ValueError("Reset when scene or geometry changes")
        f=self.estimator.features(rgb,p)
        past=[prev for prev,_ in self.history]
        motions=[self.estimator.estimate(old,f,p.shape) for _,old in self.history]
        result=build_maps(p,past,motions,self.c,self.eps)
        self.history.append((p.copy(),f))
        return result
