"""Causal two-coordinate temporal refinement. No labels, variants or dataset access."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class MotionConfig:
    nfeatures: int = 1500
    ratio: float = .75
    dirty_threshold: float = .7
    min_inliers: int = 20
    ransac_threshold: float = 3.
    ransac_iterations: int = 2000
    ransac_confidence: float = .99
    refine_iterations: int = 10
    singular_min: float = .5
    singular_max: float = 2.
    grid: int = 4
    error_scale: float = 3.
    displacement_scale: float = 16.
    rng_seed: int = 2026


@dataclass
class Features:
    xy: np.ndarray
    des: np.ndarray | None


@dataclass
class Motion:
    matrix: np.ndarray | None
    q: float = 0.
    reason: str = "ok"
    matches: int = 0
    inliers: int = 0
    coverage: float = 0.
    median_error: float | None = None


@dataclass
class Maps:
    p: np.ndarray
    b0: np.ndarray
    b1: np.ndarray
    C: np.ndarray
    S: np.ndarray
    g: np.ndarray
    h: int
    motion: list[Motion]


def probability(p):
    p = np.asarray(p, dtype=np.float32)
    if p.ndim != 2 or not p.size or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Expected finite HxW probabilities in [0,1]")
    return p


def affine_valid(T, c=MotionConfig()):
    if T is None:
        return False
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (2,3) or not np.isfinite(T).all():
        return False
    L = T[:,:2]
    sv = np.linalg.svd(L, compute_uv=False)
    return bool(np.linalg.det(L) > 0 and np.all(sv >= c.singular_min) and np.all(sv <= c.singular_max))


class ORBMotion:
    """Full affine i→t, mutual ratio-test Hamming correspondences, RANSAC."""
    def __init__(self, c=MotionConfig()):
        self.c = c
        self.orb = cv2.ORB_create(nfeatures=c.nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def features(self, rgb, p):
        p = probability(p)
        if rgb.dtype != np.uint8 or rgb.shape != (*p.shape,3):
            raise ValueError("Expected observed uint8 RGB aligned to probabilities")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask = np.where(p <= self.c.dirty_threshold, 255, 0).astype(np.uint8)
        kp, des = self.orb.detectAndCompute(gray, mask)
        if des is None or not kp:
            return Features(np.empty((0,2),np.float32),None)
        xy = np.array([k.pt for k in kp],dtype=np.float32)
        # Explicit post-check at rounded keypoint centres (also guards pyramid rounding).
        x = np.clip(np.rint(xy[:,0]).astype(int),0,p.shape[1]-1)
        y = np.clip(np.rint(xy[:,1]).astype(int),0,p.shape[0]-1)
        keep = p[y,x] <= self.c.dirty_threshold
        return Features(xy[keep],des[keep])

    def _ratio(self,a,b):
        return {m.queryIdx:m.trainIdx for pair in self.matcher.knnMatch(a,b,k=2)
                if len(pair)==2 for m,n in [pair] if m.distance < self.c.ratio*n.distance}

    def estimate(self, source: Features, current: Features, shape):
        c = self.c
        if source.des is None or current.des is None or min(len(source.des),len(current.des)) < 2:
            return Motion(None,reason="no_descriptors")
        ab = self._ratio(source.des,current.des)
        ba = self._ratio(current.des,source.des)
        pairs = sorted((i,j) for i,j in ab.items() if ba.get(j)==i)
        n = len(pairs)
        if n < c.min_inliers:
            return Motion(None,reason="few_matches",matches=n)
        ix,jx = np.asarray(pairs).T
        a,b = source.xy[ix],current.xy[jx]
        # Direct pair, no transform chaining. Single threaded CLI, fixed RNG.
        cv2.setRNGSeed(c.rng_seed)
        try:
            T, inlier_mask = cv2.estimateAffine2D(a,b,method=cv2.RANSAC,
                ransacReprojThreshold=c.ransac_threshold,maxIters=c.ransac_iterations,
                confidence=c.ransac_confidence,refineIters=c.refine_iterations)
        except cv2.error:
            return Motion(None,reason="ransac_error",matches=n)
        if T is None or inlier_mask is None:
            return Motion(None,reason="ransac_failed",matches=n)
        inside = inlier_mask.ravel().astype(bool)
        k = int(inside.sum())
        if k < c.min_inliers:
            return Motion(None,reason="few_inliers",matches=n,inliers=k)
        if not affine_valid(T,c):
            return Motion(None,reason="invalid_affine",matches=n,inliers=k)
        T = np.asarray(T,dtype=np.float64)
        dst = b[inside].astype(np.float64)
        err = np.linalg.norm(a[inside].astype(np.float64) @ T[:,:2].T + T[:,2] - dst,axis=1)
        e = float(np.median(err))
        H,W = shape
        gx = np.clip((dst[:,0]*c.grid/W).astype(int),0,c.grid-1)
        gy = np.clip((dst[:,1]*c.grid/H).astype(int),0,c.grid-1)
        coverage = len(np.unique(gy*c.grid+gx))/(c.grid*c.grid)
        q = (k/n)*coverage*math.exp(-e*e/(2*c.error_scale**2))
        return Motion(T,q,"ok",n,k,coverage,e)


def contribution(previous, motion, x, y, c=MotionConfig(), unweighted=False):
    """Return a, a P_i(u), a P_i(T^{-1}u). Only valid coordinates sampled.
    unweighted is the planned auxiliary ablation (same accepted transforms, V only).
    """
    shape = previous.shape
    zero = np.zeros(shape,np.float64)
    if motion.matrix is None or not affine_valid(motion.matrix,c) or not (0 < motion.q <= 1):
        return zero,zero.copy(),zero.copy()
    T = motion.matrix
    L = np.linalg.inv(T[:,:2])
    dx,dy = x-T[0,2],y-T[1,2]
    vx,vy = L[0,0]*dx+L[0,1]*dy,L[1,0]*dx+L[1,1]*dy
    H,W = shape
    valid = (vx>=0)&(vx<=W-1)&(vy>=0)&(vy<=H-1)
    if not valid.any():
        return zero,zero.copy(),zero.copy()
    # Exact floating bilinear interpolation; boundary centre W-1/H-1 is valid.
    xx,yy = vx[valid],vy[valid]
    x0,y0 = np.floor(xx).astype(np.intp),np.floor(yy).astype(np.intp)
    x1,y1 = np.minimum(x0+1,W-1),np.minimum(y0+1,H-1)
    fx,fy = xx-x0,yy-y0
    sampled = ((1-fx)*(1-fy)*previous[y0,x0] + fx*(1-fy)*previous[y0,x1] +
               (1-fx)*fy*previous[y1,x0] + fx*fy*previous[y1,x1])
    weight = np.ones_like(xx) if unweighted else motion.q*np.minimum(
        1.,np.hypot(xx-x[valid],yy-y[valid])/c.displacement_scale)
    aw,ac,ass = zero,zero.copy(),zero.copy()
    aw[valid] = weight
    ac[valid] = weight*previous[valid]
    ass[valid] = weight*sampled
    return aw,ac,ass


def accumulate(current, past, motions, c=MotionConfig(), eps=1e-6, unweighted=False):
    """past and motions aligned, oldest first; h counts even rejected registrations."""
    cur = probability(current)
    if len(past)!=len(motions):
        raise ValueError("Each previous frame must have one motion status")
    p = np.clip(cur.astype(np.float64),eps,1-eps)
    C,S = p.copy(),p.copy()
    Z,NC,NS = (np.zeros(cur.shape,np.float64) for _ in range(3))
    total = cur.astype(np.float64)
    y,x = np.indices(cur.shape,dtype=np.float64)
    for prev,m in zip(past,motions):
        prev = probability(prev)
        if prev.shape!=cur.shape:
            raise ValueError("Changing frame dimensions: reset sequence")
        total += prev
        a,ac,ass = contribution(prev,m,x,y,c,unweighted)
        Z+=a; NC+=ac; NS+=ass
    h = len(past)
    np.divide(NC,Z,out=C,where=Z>0)
    np.divide(NS,Z,out=S,where=Z>0)
    g = Z/h if h else Z
    return Maps(p,cur,total/(h+1),np.clip(C,0,1),np.clip(S,0,1),np.clip(g,0,1),h,list(motions))


def refine(maps,beta=.5,lam=1.,eps=1e-6):
    """B2 and B3 with exactly the same g, C, beta, admissible support."""
    if not (0 <= beta <= 1 and np.isfinite(lam) and lam >= 0 and 0 < eps < .5):
        raise ValueError("Invalid refinement parameters")
    R = np.clip((1-beta*maps.g)*maps.p+beta*maps.g*maps.C,eps,1-eps)
    R = np.where(maps.g==0,maps.p,R)
    delta = lam*maps.g*(maps.C-maps.S)
    # Stable sigmoid. Preserve exact equality when there is no correction.
    z = np.log(R)-np.log1p(-R)+delta
    Q = np.empty_like(z)
    pos = z >= 0
    Q[pos] = 1/(1+np.exp(-z[pos]))
    ez = np.exp(z[~pos]); Q[~pos] = ez/(1+ez)
    Q = np.where(delta==0,R,Q)
    return R,Q


class TemporalRefiner:
    """Streaming state. Feed only the current frame and its own prediction."""
    def __init__(self,K=5,c=MotionConfig(),eps=1e-6,estimator=None,unweighted=False):
        if type(K) is not int or K < 1:
            raise ValueError("K must be a positive integer")
        self.K,self.c,self.eps,self.unweighted = K,c,eps,unweighted
        self.estimator=estimator if estimator is not None else ORBMotion(c)
        self.history=deque(maxlen=K)

    def reset(self):
        self.history.clear()

    def step(self,rgb,p,*,reset=False):
        if reset:
            self.reset()
        p=probability(p)
        if self.history and p.shape!=self.history[-1][0].shape:
            raise ValueError("Reset on changing geometry or scene cut")
        f=self.estimator.features(rgb,p)
        past=[prev for prev,_ in self.history]
        motions=[self.estimator.estimate(old,f,p.shape) for _,old in self.history]
        maps=accumulate(p,past,motions,self.c,self.eps,self.unweighted)
        self.history.append((p.copy(),f))
        return maps
