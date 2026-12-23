"""Stage 5: validation-only grid, independent of teacher labels during prediction."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import groupby
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import yaml
from .baseline import metrics_from_counts, mean_defined
from .baseline_data import ResearchIndex, require
from .common import read_csv,write_csv,write_json,sha256
from .generate import portable_path
from .stage4 import (configure_runtime, device_from, environment, load_trained_baseline,
                     code_identity as baseline_code_identity)
from .temporal import MotionConfig, TemporalRefiner, Maps, refine

SEEDS=(42,43,44)
VARIANTS=("clean","opaque","semi")
THRESHOLDS=(.3,.4,.5,.6,.7)
BETAS=(.25,.5,.75)
LAMBDAS=(0.,.5,1.,2.)
METRICS=("iou","dice","precision","recall","fpa")
# Fixed parameters in the specification; ORB implementation details chosen before validation.
FIXED=dict(epsilon=1e-6,history=5,history_sensitivity=[1,3,5,8,12],
           primary_first_frame=13,beta_grid=list(BETAS),lambda_grid=list(LAMBDAS),
           threshold_grid=list(THRESHOLDS),motion=vars(MotionConfig()))

def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def config_at(p):
    c=yaml.safe_load(Path(p).read_text(encoding="utf-8-sig"))
    require(c==FIXED,"Stage-5 config differs from the frozen protocol; do not tune manually")
    return c

def code_identity():
    return {f:sha256(Path(__file__).with_name(f)) for f in ("stage5.py","temporal.py")}

@contextmanager
def fresh_output(out):
    out=Path(out)
    require(not out.exists(),f"Output already exists: {out}. Keep it; choose a fresh path.")
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=out.name+".tmp-",dir=out.parent))
    try:
        yield temp
        require(not out.exists(),"Output appeared during calculation")
        temp.rename(out)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True)
        raise

def table(path,rows):
    require(bool(rows),f"Empty result {path}")
    write_csv(path,rows[0].keys(),rows)

def verify_seed(path,seed,index):
    path=Path(path)
    run=load_json(path/"run.json")
    done=load_json(path/"completed.json")
    rp=path/"validation"/"baseline_metrics.json"
    rep=load_json(rp)
    digest=sha256(path/"best.pt")
    require(done["status"]=="completed" and done["checkpoint_sha256"]==rep["checkpoint_sha256"]==digest
            and done["validation_sha256"]==sha256(rp),"Changed/incomplete Stage-4 checkpoint or report")
    require(run["seed"]==rep["seed"]==seed and run["dataset"]==index.identity() and
            all(rep[k]==v for k,v in index.identity().items()) and rep["test_evaluated"] is False and
            rep["mode"]=="research_validation_only" and rep["method"]=="B0" and rep["rows"]==1296,
            "Stage-4 report or dataset mismatch")
    require(run["code_sha256"]==baseline_code_identity(),"Stage-4 source code changed since training")
    names={"sequence_metrics.csv","source_metrics.csv","threshold_metrics.csv"}
    require(set(rep["table_sha256"])==names,"Missing Stage-4 results")
    for f,d in rep["table_sha256"].items():
        require(sha256(path/"validation"/f)==d,f"Changed Stage-4 table: {f}")
    return run,rep

def inspect(index,stage4_dir):
    records=[]
    for seed in SEEDS:
        path=stage4_dir/f"seed{seed}"
        run,rep=verify_seed(path,seed,index)
        model,ck=load_trained_baseline(path/"best.pt",torch.device("cpu"))
        require(ck["dataset"]==index.identity() and ck["seed"]==seed and ck["epoch"]==rep["best_epoch"]
                and ck["config"]==run["config"] and ck["base_channels"]==16,"Checkpoint metadata mismatch")
        records.append(dict(seed=seed,epoch=ck["epoch"],checkpoint_sha256=rep["checkpoint_sha256"],
                            stage4_val_iou=rep["fixed_05_primary"]["iou"]))
        del model,ck
    return dict(status="passed",validation_pairs=len(index.rows["val"]),
                test_pixels_opened=False,dataset=index.identity(),checkpoints=records)

def observed(index,r):
    p=portable_path(index.root,r["image_path"])
    require(sha256(p)==r["image_sha256"],f"Changed observed frame: {r['image_path']}")
    with Image.open(p) as im:
        require(im.mode=="RGB" and im.size==(index.width,index.height),"Bad observation geometry")
        return np.array(im,dtype=np.uint8,copy=True)

def reference(index,r):
    p=portable_path(index.root,r["mask_path"])
    require(sha256(p)==r["mask_sha256"],f"Changed reference: {r['mask_path']}")
    with Image.open(p) as im:
        require(im.mode=="L" and im.size==(index.width,index.height),"Bad reference geometry")
        m=np.array(im,dtype=np.uint8)
    require(((m==0)|(m==255)).all() and bool(m.any())==(r["variant"]!="clean"),"Bad reference mask")
    return m==255

@torch.inference_mode()
def predict(model,images,device):
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().float().div_(255).to(device)
    z=model(x)
    require(bool(torch.isfinite(z).all().item()),"Non-finite network output")
    return z.float().sigmoid().cpu().numpy()[:,0]

def candidates():
    yield ("B0",0.,0.)
    yield ("B1",0.,0.)
    for b in BETAS:
        yield ("B2",b,0.)
        for l in LAMBDAS[1:]:
            yield ("B3",b,l)

def maps_for_grid(m):
    yield ("B0",0.,0.),m.b0
    yield ("B1",0.,0.),m.b1
    for b in BETAS:
        for l in LAMBDAS:
            r,q=refine(m,b,l)
            yield ("B2",b,0.) if l==0 else ("B3",b,l), r if l==0 else q

def count_grid(p,m):
    """Integer pixel counts at each threshold; avoids frame-average bias."""
    n=m.size; positives=int(m.sum())
    counts=[]
    # Float32 B0 comparison matches PyTorch scalar casting from Stage 4.
    for t in THRESHOLDS:
        pred=p>=t
        tp=int(np.count_nonzero(pred & m)); fp=int(np.count_nonzero(pred))-tp
        counts.append([tp,fp,positives-tp,n-positives-fp])
    return np.asarray(counts,dtype=np.int64)

def summarize_counts(seq):
    """Per-source equal opaque/semi weighting, then macro over independent sources."""
    by=defaultdict(dict)
    for r in seq:
        key=(r["seed"],r["method"],r["beta"],r["lambda"],r["threshold"],r["window"],r["source_id"],r["scene"])
        require(r["variant"] not in by[key],"Duplicate sequence record")
        by[key][r["variant"]]=r
    out=[]
    for key,v in sorted(by.items()):
        require(set(v)==set(VARIANTS),"Missing variant")
        r=dict(zip(("seed","method","beta","lambda","threshold","window","source_id","scene"),key))
        for k in METRICS[:-1]:
            a,b=v["opaque"][k],v["semi"][k]
            r[k]=None if a is None or b is None else (a+b)/2
            r["opaque_"+k],r["semi_"+k]=a,b
        r["fpa"]=v["clean"]["fpa"]
        out.append(r)
    return out

def parity(seq,path):
    old=read_csv(path/"validation"/"sequence_metrics.csv")
    old={(r["window"],r["source_id"],r["variant"]):r for r in old if float(r["threshold"])==.5}
    new=[r for r in seq if r["method"]=="B0" and r["threshold"]==.5]
    require(len(old)==len(new)==108,"Stage-4 parity table coverage mismatch")
    worst=0.; diff=0; mismatches=0
    for r in new:
        o=old[(r["window"],r["source_id"],r["variant"])]
        d=sum(abs(r[k]-int(o[k])) for k in ("tp","fp","fn","tn"))
        diff+=d; mismatches+=bool(d)
        for k in ("iou","fpa"):
            if r[k] is not None:
                worst=max(worst,abs(r[k]-float(o[k])))
    require(worst<=.001,f"B0 differs from Stage 4 (max IoU/FPA diff {worst:.6g}); stop and check device/runtime")
    return dict(max_sequence_metric_difference=worst,nonidentical_count_rows=mismatches,
                absolute_confusion_count_difference=diff,tolerance=.001)

def evaluate_seed(index,run_dir,seed,out,device,c):
    run,rep=verify_seed(run_dir,seed,index)
    configure_runtime(run["config"],seed,device)
    cv2.setNumThreads(1)
    model,ck=load_trained_baseline(run_dir/"best.pt",device)
    require(ck["seed"]==seed and ck["dataset"]==index.identity() and ck["config"]==run["config"]
            and ck["epoch"]==rep["best_epoch"] and ck["base_channels"]==16,"Checkpoint identity mismatch")
    seq=[]; motion_rows=[]; frame_rows=[]; preview=[]; manifest=[]
    rows=index.rows["val"]
    wanted=set(sorted({r["source_id"] for r in rows})[:2])
    start=time.perf_counter()
    for no,(sid,group) in enumerate(groupby(rows,key=lambda r:r["sequence_id"]),1):
        rr=list(group)
        require(len(rr)==24 and [int(r["frame_index"]) for r in rr]==list(range(1,25)),"Wrong sequence order")
        refiner=TemporalRefiner(c["history"],MotionConfig(**c["motion"]),c["epsilon"])
        accum={k:np.zeros((2,len(THRESHOLDS),4),np.int64) for k in candidates()}
        for i in range(0,24,run["config"]["batch_size"]):
            batch=rr[i:i+run["config"]["batch_size"]]
            images=[observed(index,r) for r in batch]
            # Batch members are independent in eval mode (GroupNorm, no temporal layers).
            # Only the current prediction and past history enter the temporal refiner.
            probs=predict(model,images,device)
            for image,p,r in zip(images,probs,batch):
                f=int(r["frame_index"])
                m=refiner.step(image,p)
                # Read only the evaluation truth, after causal inference.
                gt=reference(index,r)
                for key,score in maps_for_grid(m):
                    counts=count_grid(score,gt)
                    accum[key][0]+=counts
                    if f>=13: accum[key][1]+=counts
                base=dict(seed=seed,source_id=r["source_id"],scene=r["scene"],variant=r["variant"],frame=f)
                frame_rows.append(dict(**base,h=m.h,accepted=sum(a.reason=="ok" for a in m.motion),
                    mean_g=float(m.g.mean()),active_fraction=float(np.mean(m.g>0)),
                    mean_abs_contrast=float(np.mean(np.abs(m.C-m.S)))))
                for j,a in enumerate(m.motion):
                    motion_rows.append(dict(**base,previous_frame=f-m.h+j,reason=a.reason,q=a.q,
                        matches=a.matches,inliers=a.inliers,coverage=a.coverage,median_error=a.median_error,
                        **{f"affine_{i}{j}": (float(a.matrix[i,j]) if a.matrix is not None else None)
                           for i in range(2) for j in range(3)}))
                if r["source_id"] in wanted and f==13:
                    manifest.append(dict(source_id=r["source_id"],variant=r["variant"],scene=r["scene"],frame=f))
                    preview.append(dict(rgb=image,mask=gt,p=m.p,b0=m.b0,b1=m.b1,C=m.C,S=m.S,g=m.g))
        r=rr[0]
        for (method,beta,lam),ac in accum.items():
            for wi,(window,n) in enumerate((("all",24),("primary",12))):
                for ti,t in enumerate(THRESHOLDS):
                    tp,fp,fn,tn=map(int,ac[wi,ti])
                    require(tp+fp+fn+tn==n*index.width*index.height,"Wrong pixel total")
                    seq.append(dict(seed=seed,method=method,beta=beta,**{"lambda":lam},
                        threshold=t,window=window,source_id=r["source_id"],scene=r["scene"],
                        variant=r["variant"],frames=n,tp=tp,fp=fp,fn=fn,tn=tn,
                        **metrics_from_counts(tp,fp,fn,tn,r["variant"])))
        print(f"Seed {seed}: {no}/54 {sid}",flush=True)
    require(len(frame_rows)==1296 and len(seq)==54*2*len(THRESHOLDS)*len(list(candidates())),
            "Incomplete validation pass")
    consistency=parity(seq,run_dir)
    source=summarize_counts(seq)
    with fresh_output(out) as tmp:
        table(tmp/"sequence_metrics.csv",seq)
        table(tmp/"source_metrics.csv",source)
        table(tmp/"registration_pairs.csv",motion_rows)
        table(tmp/"frame_diagnostics.csv",frame_rows)
        write_json(tmp/"preview_index.json",manifest)
        np.savez_compressed(tmp/"preview_arrays.npz",**{k:np.stack([p[k] for p in preview]) for k in preview[0]})
        files={p.name:sha256(p) for p in tmp.iterdir() if p.is_file()}
        info=dict(status="completed",mode="validation_only",test_evaluated=False,seed=seed,
             dataset=index.identity(),checkpoint_sha256=rep["checkpoint_sha256"],
             stage4_report_sha256=sha256(run_dir/"validation"/"baseline_metrics.json"),
             best_epoch=rep["best_epoch"],config=c,code=code_identity(),baseline_code=baseline_code_identity(),
             environment={**environment(device,False),"opencv":cv2.__version__,"opencv_threads":cv2.getNumThreads()},
             rows=1296,sequence_metric_rows=len(seq),source_metric_rows=len(source),
             registration_reason_counts=dict(Counter(r["reason"] for r in motion_rows)),
             baseline_parity=consistency,wall_seconds=time.perf_counter()-start,files_sha256=files)
        write_json(tmp/"completed.json",info)
    print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)

def read_seed(path,seed):
    info=load_json(path/"completed.json")
    require(info["status"]=="completed" and info["mode"]=="validation_only" and
            info["test_evaluated"] is False and info["seed"]==seed and info["config"]==FIXED and
            info["code"]==code_identity() and info["baseline_code"]==baseline_code_identity(),
            "Stage-5 run mismatch")
    names={"sequence_metrics.csv","source_metrics.csv","registration_pairs.csv","frame_diagnostics.csv",
           "preview_index.json","preview_arrays.npz"}
    require(set(info["files_sha256"])==names,"Incomplete run")
    for f,d in info["files_sha256"].items():
        require(sha256(path/f)==d,f"Changed Stage-5 results: {f}")
    seq=read_csv(path/"sequence_metrics.csv")
    allowed={(m,b,l,t,w) for m,b,l in candidates() for t in THRESHOLDS for w in ("all","primary")}
    seen=set()
    for r in seq:
        for k in ("seed","frames","tp","fp","fn","tn"): r[k]=int(r[k])
        for k in ("beta","lambda","threshold"): r[k]=float(r[k])
        idkey=(r["method"],r["beta"],r["lambda"],r["threshold"],r["window"])
        require(r["seed"]==seed and idkey in allowed and r["frames"]==(24 if r["window"]=="all" else 12)
                and sum(r[k] for k in ("tp","fp","fn","tn"))==r["frames"]*384*256,"Invalid result record")
        key=(*idkey,r["source_id"],r["variant"])
        require(key not in seen,"Duplicate result")
        seen.add(key)
        r.update(metrics_from_counts(*(r[k] for k in ("tp","fp","fn","tn")),r["variant"]))
    require(len(seq)==54*len(allowed),"Incomplete sequence table")
    identities=defaultdict(set)
    for r in seq:
        key=(r["method"],r["beta"],r["lambda"],r["threshold"],r["window"])
        identities[key].add((r["source_id"],r["scene"],r["variant"]))
    first=next(iter(identities.values()))
    require(set(identities)==allowed and len(first)==54 and all(s==first for s in identities.values()),
            "Inconsistent source identities across candidates")
    src=summarize_counts(seq)
    require(len(src)==18*len(allowed),"Incomplete source table")
    return info,src

def grid_tables(sources):
    groups=defaultdict(list)
    for r in sources:
        groups[(r["method"],r["beta"],r["lambda"],r["threshold"],r["window"])].append(r)
    all_grid=[]; per_seed=[]
    metrics=METRICS+tuple(f"{v}_{k}" for v in ("opaque","semi") for k in METRICS[:-1])
    for key,rr in sorted(groups.items()):
        meta=dict(zip(("method","beta","lambda","threshold","window"),key))
        byseed={seed:[r for r in rr if r["seed"]==seed] for seed in SEEDS}
        sets=[{r["source_id"] for r in a} for a in byseed.values()]
        require(all(len(a)==18 for a in byseed.values()) and all(s==sets[0] and len(s)==18 for s in sets),
                "Missing/different source sets across seeds")
        summaries=[]
        for seed,sub in byseed.items():
            a=dict(**meta,seed=seed,sources=len(sub))
            for k in metrics:
                z=mean_defined(r[k] for r in sub)
                a[k]=z["mean"]; a[k+"_undefined_sources"]=z["undefined"]
            per_seed.append(a); summaries.append(a)
        a=dict(**meta,seeds=3,sources=18)
        for k in metrics:
            z=mean_defined(r[k] for r in summaries)
            a[k]=z["mean"]; a[k+"_seed_sd"]=z["sample_sd"]
            a[k+"_undefined_sources_total"]=sum(r[k+"_undefined_sources"] for r in summaries)
        all_grid.append(a)
    return all_grid,per_seed

def choose(grid):
    primary=[r for r in grid if r["window"]=="primary"]
    def rank(r):
        return (-r["iou"],r["fpa"],abs(r["threshold"]-.5),r["threshold"],abs(r["beta"]-.5),r["beta"])
    b2=min((r for r in primary if r["method"]=="B2"),key=rank)
    # lambda=0 is the B2 row, not a separately rounded or reoptimized model.
    pool=[b2]+[r for r in primary if r["method"]=="B3" and
              r["beta"]==b2["beta"] and r["threshold"]==b2["threshold"]]
    b3=min(pool,key=lambda r:(-r["iou"],r["fpa"],r["lambda"]))
    result={}
    for method in ("B0","B1"):
        same=next(r for r in primary if r["method"]==method and r["threshold"]==b2["threshold"])
        result[method]=dict(beta=0.,lam=0.,threshold=same["threshold"])
    result["B2"]=dict(beta=b2["beta"],lam=0.,threshold=b2["threshold"])
    result["B3"]=dict(beta=b2["beta"],lam=b3["lambda"],threshold=b2["threshold"])
    auxiliary={m:min((r for r in primary if r["method"]==m),key=rank)["threshold"] for m in ("B0","B1")}
    return result,auxiliary

def get_row(r,method,p):
    real_method="B2" if method=="B3" and p["lam"]==0 else method
    return (r["method"],r["beta"],r["lambda"],r["threshold"])==(real_method,p["beta"],p["lam"],p["threshold"])

def render_preview(path,out,params):
    records=load_json(path/"preview_index.json")
    with np.load(path/"preview_arrays.npz",allow_pickle=False) as d:
        cols=["Observed","Reference","B0","B1","B2","B3","g","C - S"]
        w,h=192,128; gap=6; row_h=h+23
        canvas=Image.new("RGB",(len(cols)*(w+gap)+gap,30+row_h*len(records)),(245,245,245))
        draw=ImageDraw.Draw(canvas)
        for j,k in enumerate(cols): draw.text((gap+j*(w+gap),6),k,fill="black")
        for i,r in enumerate(records):
            m=Maps(d["p"][i],d["b0"][i],d["b1"][i],d["C"][i],d["S"][i],d["g"][i],5,[])
            R,Q=refine(m,params["B2"]["beta"],params["B3"]["lam"])
            threshold=params["B2"]["threshold"]
            mask=lambda a:Image.fromarray(np.uint8(a)*255).convert("RGB")
            heat=lambda a:Image.fromarray(np.uint8(np.clip(a,0,1)*255)).convert("RGB")
            delta=np.clip(m.C-m.S,-1,1)
            # Fixed linear diverging scale: blue negative, white zero, red positive.
            contrast=np.stack([1-np.maximum(-delta,0),1-np.abs(delta),1-np.maximum(delta,0)],axis=-1)
            ims=[Image.fromarray(d["rgb"][i]),mask(d["mask"][i]),mask(m.b0>=threshold),
                 mask(m.b1>=threshold),mask(R>=threshold),mask(Q>=threshold),heat(m.g),
                 Image.fromarray(np.uint8(np.clip(contrast,0,1)*255))]
            y=30+i*row_h
            draw.text((gap,y),f'{r["source_id"]} / {r["variant"]} / frame {r["frame"]}',fill="black")
            for j,im in enumerate(ims): canvas.paste(im.resize((w,h),Image.Resampling.NEAREST if j in (1,2,3,4,5) else Image.Resampling.BILINEAR),(gap+j*(w+gap),y+18))
        canvas.save(out)

def paired_val(src,params):
    # Descriptive, not a hypothesis test (data used for selection).
    vals=defaultdict(dict)
    for r in src:
        if r["window"]!="primary":continue
        for method in ("B2","B3"):
            if get_row(r,method,params[method]):
                vals[(r["source_id"],r["scene"],r["seed"])][method]=r["iou"]
    by=defaultdict(list)
    for (sid,scene,seed),v in vals.items():
        require(set(v)=={"B2","B3"},"Paired data missing")
        by[(sid,scene)].append((v["B2"],v["B3"]))
    out=[]
    for (sid,scene),values in sorted(by.items()):
        require(len(values)==3,"Missing seed")
        a,b=map(statistics.mean,zip(*values))
        out.append(dict(source_id=sid,scene=scene,B2_iou=a,B3_iou=b,delta=b-a))
    require(len(out)==18,"Missing paired validation sources")
    return out

def diagnostics(runs):
    # First average frames within source/variant/seed, then average equal sources/seeds.
    groups=defaultdict(list)
    for path,seed in zip(runs,SEEDS):
        for r in read_csv(path/"frame_diagnostics.csv"):
            if int(r["frame"])>=13:
                require(int(r["seed"])==seed,"Wrong diagnostics seed")
                groups[(seed,r["source_id"],r["scene"],r["variant"])].append(r)
    by=defaultdict(list)
    for (seed,sid,scene,v),rr in groups.items():
        require(len(rr)==12,"Incomplete frame diagnostics")
        mean={k:statistics.mean(float(r[k]) for r in rr) for k in
              ("mean_g","active_fraction","mean_abs_contrast")}
        mean["accepted_fraction"]=sum(int(r["accepted"]) for r in rr)/sum(int(r["h"]) for r in rr)
        by[(scene,v)].append(mean)
        by[("all",v)].append(mean)
    return [dict(scene=scene,variant=v,source_seed_units=len(rr),
        **{k:statistics.mean(r[k] for r in rr) for k in rr[0]}) for (scene,v),rr in sorted(by.items())]


def summarize(runs,out):
    info=[]; src=[]
    for path,seed in zip(runs,SEEDS):
        a,b=read_seed(path,seed); info.append(a);src.extend(b)
    require(all(i["dataset"]==info[0]["dataset"] and i["environment"]==info[0]["environment"] for i in info),
            "Mixed datasets or runtimes")
    grid,per_seed=grid_tables(src)
    params,aux=choose(grid)
    selected=[];selected_seed=[];selected_src=[]
    for method,p in params.items():
        for pool,target in ((grid,selected),(per_seed,selected_seed),(src,selected_src)):
            target.extend({**r,"method":method} for r in pool if get_row(r,method,p))
    pairs=paired_val(src,params)
    with fresh_output(out) as tmp:
        table(tmp/"validation_grid.csv",grid)
        table(tmp/"validation_grid_per_seed.csv",per_seed)
        table(tmp/"selected_metrics.csv",selected)
        table(tmp/"selected_per_seed.csv",selected_seed)
        table(tmp/"selected_source_metrics.csv",selected_src)
        table(tmp/"paired_validation.csv",pairs)
        table(tmp/"motion_summary.csv",diagnostics(runs))
        for path,seed in zip(runs,SEEDS):
            render_preview(path,tmp/f"preview_seed{seed}.png",params)
        frozen=dict(mode="validation_selected_frozen_for_future_test",test_evaluated=False,
                    dataset=info[0]["dataset"],seeds=list(SEEDS),
                    checkpoints={str(i["seed"]):i["checkpoint_sha256"] for i in info},
                    stage5_runs={str(seed):sha256(p/"completed.json") for seed,p in zip(SEEDS,runs)},
                    config=FIXED,code=code_identity(),baseline_code=baseline_code_identity(),
                    parameters=params,auxiliary_thresholds=aux,
                    selection_rule="Mean of validation source-macro IoU across 3 seeds. B2 first: maximize IoU, lower FPA, threshold nearest .5 then lower, beta nearest .5 then lower. B3: same beta/threshold; maximize IoU, lower FPA, lower lambda. Primary B0/B1 same threshold as B2/B3.",
                    primary_first_frame=13)
        write_json(tmp/"frozen_parameters.json",frozen)
        report=dict(status="completed",mode="validation_only",test_evaluated=False,
                    frozen_parameters_sha256=sha256(tmp/"frozen_parameters.json"),parameters=params,
                    mean_paired_validation_delta=statistics.mean(r["delta"] for r in pairs),
                    positive_validation_sources=sum(r["delta"]>0 for r in pairs),
                    note="Descriptive validation results only. No confidence interval or hypothesis confirmation.",
                    selected_primary=[r for r in selected if r["window"]=="primary"],
                    files_sha256={p.name:sha256(p) for p in tmp.iterdir() if p.is_file()})
        write_json(tmp/"summary.json",report)
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("inspect","validate"):
        p=sub.add_parser(name)
        p.add_argument("--dataset",type=Path,default=Path("data/dataset_stage3"))
        p.add_argument("--validation-report",type=Path,default=Path("data/validation_stage3.json"))
        p.add_argument("--statistics-report",type=Path,default=Path("data/stage3_statistics/summary.json"))
        p.add_argument("--stage4-dir",type=Path,default=Path("data/stage4"))
        p.add_argument("--config",type=Path,default=Path("configs/temporal.yaml"))
        if name=="validate":
            p.add_argument("--seed",type=int,required=True,choices=SEEDS)
            p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
            p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("summarize")
    p.add_argument("--runs",type=Path,nargs=3,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if a.cmd=="summarize": summarize(a.runs,a.out);return
    c=config_at(a.config)
    index=ResearchIndex(a.dataset,a.validation_report,a.statistics_report)
    if a.cmd=="inspect":
        # Verify val images/masks only (test untouched, metadata read by ResearchIndex).
        for r in index.rows["val"]:
            for key,d in (("image_path","image_sha256"),("mask_path","mask_sha256")):
                require(sha256(portable_path(index.root,r[key]))==r[d],f"Changed validation file: {r[key]}")
        print(json.dumps(inspect(index,a.stage4_dir),indent=2));return
    require(not a.out.exists(),f"Output already exists: {a.out}")
    evaluate_seed(index,a.stage4_dir/f"seed{a.seed}",a.seed,a.out,device_from(a.device),c)

if __name__=="__main__":
    try: main()
    except KeyboardInterrupt:
        print("Interrupted. Completed seed directories are unchanged; restart only the interrupted seed.",file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(1)
