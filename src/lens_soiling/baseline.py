"""Frame-wise binary segmentation and metrics. No temporal information or labels in forward()."""
from __future__ import annotations

from collections import defaultdict
import math
import statistics
import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2, bias=False)
        self.conv = DoubleConv(2 * cout, cout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError("Invalid spatial shape; both dimensions must be multiples of 8")
        return self.conv(torch.cat((skip, x), dim=1))


class LightUNet(nn.Module):
    """Three downsampling steps, skip connections, one output logit per pixel.

    Input: observed sRGB RGB float tensor [B,3,H,W], scaled to [0,1].
    Output: raw binary logits [B,1,H,W]. No sigmoid inside the network.
    """
    def __init__(self, base_channels: int = 16):
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of 8")
        b = base_channels
        self.e1 = DoubleConv(3, b)
        self.e2 = DoubleConv(b, 2*b)
        self.e3 = DoubleConv(2*b, 4*b)
        self.center = DoubleConv(4*b, 8*b)
        self.pool = nn.MaxPool2d(2)
        self.d3 = Up(8*b, 4*b)
        self.d2 = Up(4*b, 2*b)
        self.d1 = Up(2*b, b)
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 8 or any(n % 8 for n in x.shape[-2:]):
            raise ValueError("Expected Bx3xHxW, H/W divisible by 8")
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        z = self.center(self.pool(e3))
        return self.head(self.d1(self.d2(self.d3(z, e3), e2), e1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def segmentation_loss(logits, targets, eps: float = 1e-6, bce_weight: float = 0.5):
    """BCE with logits + soft Dice; Dice sums over all pixels of the mini-batch.
    Reductions are FP32 even with mixed precision. Targets are binary 0/1.
    """
    if logits.shape != targets.shape:
        raise ValueError(f"Different logit and mask dimensions: {logits.shape}, {targets.shape}")
    z, m = logits.float(), targets.float()
    bce = F.binary_cross_entropy_with_logits(z, m, reduction="mean")
    p = z.sigmoid()
    dice = 1.0 - (2.0 * (p*m).sum() + eps) / (p.sum() + m.sum() + eps)
    return bce_weight*bce + (1.0-bce_weight)*dice


def confusion_counts(probabilities, masks, threshold: float):
    """Int64 [B,4] = TP,FP,FN,TN. No averaging of frame-level IoU."""
    if probabilities.shape != masks.shape or probabilities.ndim != 4:
        raise ValueError("Expected equal Bx1xHxW tensors")
    p = probabilities >= threshold
    m = masks >= 0.5
    dims = (1, 2, 3)
    tp = (p & m).sum(dims, dtype=torch.int64)
    fp = (p & ~m).sum(dims, dtype=torch.int64)
    fn = (~p & m).sum(dims, dtype=torch.int64)
    tn = (~p & ~m).sum(dims, dtype=torch.int64)
    return torch.stack((tp, fp, fn, tn), 1)


def ratio(num: int, den: int):
    return num / den if den else None


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int, variant: str) -> dict:
    if min(tp,fp,fn,tn) < 0:
        raise ValueError("Negative confusion count")
    if variant not in ("clean","opaque","semi"):
        raise ValueError("Unexpected variant")
    if variant == "clean":
        if tp + fn:
            raise ValueError("Clean sequence has positive reference pixels")
        return dict(iou=None, dice=None, precision=None, recall=None, fpa=ratio(fp, fp+tn))
    if tp + fn <= 0:
        raise ValueError("Dirty sequence has no positive reference pixels")
    return dict(iou=ratio(tp,tp+fp+fn), dice=ratio(2*tp,2*tp+fp+fn),
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), fpa=None)


def mean_defined(values):
    values = list(values)
    good = [float(v) for v in values if v is not None]
    if not all(math.isfinite(x) for x in good):
        raise ValueError("Non-finite metric")
    return dict(mean=statistics.mean(good) if good else None,
                sample_sd=statistics.stdev(good) if len(good)>1 else None,
                defined=len(good), undefined=len(values)-len(good))


class SequenceMetrics:
    """Confusion counts pooled per source and variant on all frames and t=13..24.

    id/time/type metadata is used only after forward() for evaluation, never as input.
    """
    def __init__(self, thresholds, first_frame=13):
        self.thresholds = tuple(float(t) for t in thresholds)
        self.first_frame = int(first_frame)
        self.counts = defaultdict(lambda: [0,0,0,0,0])
        self.seen = set()

    def update(self, probabilities, masks, rows):
        if len(rows) != len(probabilities):
            raise ValueError("Metadata/batch size mismatch")
        for r in rows:
            key = (r["source_id"], r["variant"], int(r["frame_index"]))
            if key in self.seen:
                raise ValueError(f"Repeated evaluation frame {key}")
            self.seen.add(key)
        for t in self.thresholds:
            cs = confusion_counts(probabilities, masks, t).detach().cpu().tolist()
            for r, c in zip(rows,cs):
                windows = ("all","primary") if int(r["frame_index"]) >= self.first_frame else ("all",)
                for w in windows:
                    k = (t,w,r["source_id"],r["variant"])
                    acc = self.counts[k]
                    for j in range(4):
                        acc[j] += int(c[j])
                    acc[4] += 1

    def tables(self, expected_sources=None, frames_per_sequence=24):
        seqs = []
        by_source = defaultdict(dict)
        for (t,w,sid,v), (tp,fp,fn,tn,n) in sorted(self.counts.items()):
            want = frames_per_sequence if w=="all" else frames_per_sequence-self.first_frame+1
            if n != want:
                raise ValueError(f"Missing evaluation frames for {sid}/{v}/{w}: {n} != {want}")
            r=dict(threshold=t,window=w,source_id=sid,variant=v,frames=n,
                   tp=tp,fp=fp,fn=fn,tn=tn,**metrics_from_counts(tp,fp,fn,tn,v))
            seqs.append(r)
            by_source[(t,w,sid)][v]=r
        sources=[]
        for (t,w,sid), variants in sorted(by_source.items()):
            if set(variants) != {"clean","opaque","semi"}:
                raise ValueError(f"Missing variant for {sid}")
            r=dict(threshold=t,window=w,source_id=sid)
            for k in ("iou","dice","precision","recall"):
                a,b=(variants[v][k] for v in ("opaque","semi"))
                r[k]=None if a is None or b is None else (a+b)/2
                r[f"opaque_{k}"],r[f"semi_{k}"]=a,b
            r["fpa"]=variants["clean"]["fpa"]
            sources.append(r)
        summaries=[]
        for t in self.thresholds:
            for w in ("all","primary"):
                sub=[r for r in sources if r["threshold"]==t and r["window"]==w]
                ss=[r for r in seqs if r["threshold"]==t and r["window"]==w]
                if not sub or (expected_sources is not None and len(sub)!=expected_sources):
                    raise ValueError(f"Incomplete evaluation at {t}/{w}")
                a=dict(threshold=t,window=w,sources=len(sub))
                for k in ("iou","dice","precision","recall","fpa"):
                    q=mean_defined(r[k] for r in sub)
                    a[k]=q["mean"]; a[k+"_sample_sd"]=q["sample_sd"]
                    a[k+"_defined_sources"]=q["defined"];a[k+"_undefined_sources"]=q["undefined"]
                for v in ("opaque","semi"):
                    for k in ("iou","dice","precision","recall"):
                        q=mean_defined(r[k] for r in ss if r["variant"]==v)
                        a[f"{v}_{k}"]=q["mean"]
                        a[f"{v}_{k}_undefined_sequences"]=q["undefined"]
                summaries.append(a)
        return seqs,sources,summaries


def select_threshold(summaries, reference=0.5):
    """Validation-only selection: macro source IoU, lower clean FPA, closeness to 0.5, lower t."""
    primary=[r for r in summaries if r["window"]=="primary"]
    if not primary or any(r["iou"] is None or r["fpa"] is None for r in primary):
        raise ValueError("Missing validation primary metrics")
    return min(primary,key=lambda r:(-r["iou"],r["fpa"],abs(r["threshold"]-reference),r["threshold"]))
