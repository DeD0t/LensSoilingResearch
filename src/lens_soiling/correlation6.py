"""Observed-only causal local zero-mean normalized cross-correlation.
An independent conventional baseline, inspired by Einecke et al. (2014),
not a reproduction of their published implementation.
"""
from collections import deque
import cv2
import numpy as np

WINDOWS=(9,17,33)
THRESHOLDS=(.5,.7,.8,.9,.95)
HISTORY=5
MIN_VARIANCE=(2/255)**2


def local_moments(gray,window):
    def avg(a):
        return cv2.boxFilter(a,cv2.CV_64F,(window,window),
                             normalize=True,borderType=cv2.BORDER_REFLECT_101)
    mu=avg(gray)
    return mu,np.maximum(avg(gray*gray)-mu*mu,0)


def ncc(a,b,window,ma=None,mb=None):
    """Positive NCC, zero contribution from uninformative patches.
    Inputs are grayscale float intensities in [0,1].
    """
    if a.shape!=b.shape or a.ndim!=2:
        raise ValueError("Incompatible grayscale frames")
    if ma is None:ma=local_moments(a,window)
    if mb is None:mb=local_moments(b,window)
    cov=cv2.boxFilter(a*b,cv2.CV_64F,(window,window),normalize=True,
                      borderType=cv2.BORDER_REFLECT_101)-ma[0]*mb[0]
    valid=(ma[1]>=MIN_VARIANCE)&(mb[1]>=MIN_VARIANCE)
    out=np.zeros_like(cov)
    np.divide(cov,np.sqrt(ma[1]*mb[1]),out=out,where=valid)
    return np.clip(out,0,1)


class CorrelationRefiner:
    def __init__(self,windows=WINDOWS,history=HISTORY):
        if not windows or any(w not in WINDOWS for w in windows) or history!=HISTORY:
            raise ValueError("Unexpected correlation protocol")
        self.windows=tuple(windows)
        self.history=deque(maxlen=history)

    def reset(self):
        self.history.clear()

    def step(self,rgb):
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
            raise ValueError("Expected uint8 RGB")
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float64)/255
        cur={w:local_moments(gray,w) for w in self.windows}
        out={w:np.zeros_like(gray) for w in self.windows}
        for old,mom in self.history:
            for w in self.windows:out[w]+=ncc(gray,old,w,cur[w],mom[w])
        if self.history:
            for w in self.windows:out[w]/=len(self.history)
        self.history.append((gray,cur))
        return out
