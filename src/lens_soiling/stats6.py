"""Independent-source statistics; rows must already have validated provenance."""
from collections import defaultdict
import statistics
import numpy as np

METRICS=("iou","dice","precision","recall","fpa","opaque_iou","semi_iou",
         "opaque_dice","semi_dice","opaque_precision","semi_precision",
         "opaque_recall","semi_recall")
SEEDS=(42,43,44)


def defined(values):
    values=[v for v in values if v is not None]
    return statistics.mean(values) if values else None


def source_mean_rows(rows):
    by=defaultdict(list)
    for r in rows:by[(r["method"],r["window"],r["source_id"],r["scene"])].append(r)
    out=[]
    for (m,w,s,scene),rr in sorted(by.items()):
        expected={0} if m.startswith("NCC") else set(SEEDS)
        if len(rr)!=len(expected) or {r["seed"] for r in rr}!=expected:
            raise ValueError("Incomplete or repeated seed rows")
        out.append(dict(method=m,window=w,source_id=s,scene=scene,seeds=len(expected),
                        **{k:defined(r[k] for r in rr) if all(r[k] is not None for r in rr)
                           else None for k in METRICS}))
    return out


def describe(rows):
    """Macro over sources per seed then macro over seed summaries, as stage 5."""
    by=defaultdict(list)
    for r in rows:by[(r["method"],r["window"],r["seed"])].append(r)
    per=[]
    for (m,w,s),rr in sorted(by.items()):
        item=dict(method=m,window=w,seed=s,sources=len(rr))
        for k in METRICS:
            vals=[r[k] for r in rr if r[k] is not None]
            item[k]=defined(vals)
            item[k+"_undefined_sources"]=len(rr)-len(vals)
        per.append(item)
    groups=defaultdict(list)
    for r in per:groups[(r["method"],r["window"])].append(r)
    out=[]
    for (m,w),rr in sorted(groups.items()):
        item=dict(method=m,window=w,sources=rr[0]["sources"],seeds=0 if m.startswith("NCC") else len(rr))
        for k in METRICS:
            vals=[r[k] for r in rr if r[k] is not None]
            item[k]=defined(vals)
            item[k+"_seed_sd"]=statistics.stdev(vals) if len(vals)>1 else None
            item[k+"_undefined_sources_total"]=sum(r[k+"_undefined_sources"] for r in rr)
        out.append(item)
    return out,per


def bootstrap(delta,n=10000,seed=2026):
    d=np.asarray(delta,dtype=np.float64)
    if d.ndim!=1 or len(d)<2 or not np.isfinite(d).all():
        raise ValueError("Need finite independent paired differences")
    rng=np.random.default_rng(seed)
    means=d[rng.integers(0,len(d),size=(n,len(d)))].mean(axis=1)
    lo,hi=np.percentile(means,[2.5,97.5])
    return dict(mean_delta=float(d.mean()),ci95_low=float(lo),ci95_high=float(hi),
                source_sd=float(d.std(ddof=1)),median_delta=float(np.median(d)),
                positive=int((d>0).sum()),negative=int((d<0).sum()),zero=int((d==0).sum()))


COMPARISONS=(
    ("primary_B3_minus_B2","B3","B2","primary"),
    ("secondary_B4_minus_B1_aux","B4_AUX","B1_AUX","descriptive_secondary"),
    ("B4_minus_B1_common","B4","B1","descriptive"),
    ("B3_minus_B0","B3","B0","descriptive"),
    ("B3_minus_B1","B3","B1","descriptive"),
    ("B4_minus_B3","B4","B3","descriptive"),
    ("B3_minus_NCC","B3","NCC","descriptive"),
    ("B4_minus_NCC","B4","NCC","descriptive"),
    ("B3_full_minus_no_q","B3","B3_no_q","descriptive"),
    ("B3_full_minus_no_m","B3","B3_no_m","descriptive"),
    ("B3_full_minus_no_qm","B3","B3_no_qm","descriptive"),
)


def paired(source_rows,comparisons=COMPARISONS):
    by=defaultdict(dict)
    for r in source_rows:
        if r["window"]=="primary":
            by[r["method"]][r["source_id"]]=r
    result=[];detail=[]
    for name,a,b,role in comparisons:
        if set(by[a])!=set(by[b]) or len(by[a])!=18:
            raise ValueError("Expected 18 matching independent sources")
        d=[]
        for sid in sorted(by[a]):
            x,y=by[a][sid],by[b][sid]
            if x["scene"]!=y["scene"]:raise ValueError("Source scene mismatch")
            diff=x["iou"]-y["iou"];d.append(diff)
            detail.append(dict(comparison=name,source_id=sid,scene=x["scene"],
                               method_iou=x["iou"],control_iou=y["iou"],delta=diff))
        stats=bootstrap(d)
        base=statistics.mean(r["iou"] for r in by[b].values())
        result.append(dict(comparison=name,method=a,control=b,role=role,sources=len(d),
                           **stats,relative_change_pct=100*stats["mean_delta"]/base if base>0 else None,
                           supports_original_h1=stats["ci95_low"]>0 if role=="primary" else None))
    return result,detail
