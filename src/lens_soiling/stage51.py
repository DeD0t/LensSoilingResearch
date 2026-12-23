"""Stage 5.1: exploratory VALIDATION ONLY. Original Stage-5 results are immutable."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import statistics
import sys
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw
import torch
import yaml
from .baseline import metrics_from_counts
from .baseline_data import ResearchIndex,require
from .common import read_csv,write_json,sha256
from .generate import portable_path
from .stage4 import configure_runtime,device_from,environment,load_trained_baseline,code_identity as baseline_code
from .stage5 import (SEEDS,VARIANTS,FIXED,load_json,table,fresh_output,
                     code_identity as stage5_code,read_seed as read_stage5_seed,
                     verify_seed,inspect as inspect_stage5,observed,reference,predict,
                     summarize_counts,grid_tables)
from .temporal import MotionConfig,Maps,refine
from .temporal51 import HISTORIES,ABLATIONS,SensitivityRefiner,refine_b4

PLAN=dict(stage5_frozen_sha256="e2112b1a761a1007a6950f180f4711130e583c554c0c5aa58d279a474f9cb9c5",
          histories=list(HISTORIES),main_history=5,primary_first_frame=13,beta=.75,
          stage5_lambda=2.,common_threshold=.6,b1_auxiliary_threshold=.5,
          b4_lambda_grid=[0.,.5,1.,2.,4.],ablation_modes=list(ABLATIONS))
META=("method","beta","lambda","threshold")
METRIC_KEYS=("iou","dice","precision","recall","fpa","opaque_iou","semi_iou")

def code_identity():
    return {f:sha256(Path(__file__).with_name(f)) for f in ("stage51.py","temporal51.py")}

def config_at(path):
    c=yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    require(c==PLAN,"Stage-5.1 plan changed; no manual tuning")
    return c

def check_prior(stage5_dir,c=PLAN):
    """Verify exact original Stage 5 freeze and all summary file hashes."""
    d=Path(stage5_dir)/"summary"
    path=d/"frozen_parameters.json"; frozen=load_json(path);report=load_json(d/"summary.json")
    require(sha256(path)==c["stage5_frozen_sha256"]==report["frozen_parameters_sha256"],
            "Stage-5 parameter freeze is not the previously verified file")
    require(report["status"]=="completed" and report["mode"]=="validation_only" and
            report["test_evaluated"] is False and frozen["test_evaluated"] is False and
            frozen["mode"]=="validation_selected_frozen_for_future_test" and
            frozen["config"]==FIXED and frozen["seeds"]==list(SEEDS) and
            frozen["code"]==stage5_code() and frozen["baseline_code"]==baseline_code(),
            "Stage-5 protocol/source changed")
    for name,digest in report["files_sha256"].items():
        require(Path(name).name==name and sha256(d/name)==digest,f"Changed Stage-5 summary output: {name}")
    expected={m:dict(beta=b,lam=l,threshold=c["common_threshold"])
              for m,b,l in (("B0",0.,0.),("B1",0.,0.),("B2",c["beta"],0.),("B3",c["beta"],c["stage5_lambda"]))}
    require(frozen["parameters"]==report["parameters"]==expected and
            frozen["auxiliary_thresholds"]["B1"]==c["b1_auxiliary_threshold"],
            "Original selected parameters mismatch")
    return frozen

def check_prior_seed(stage5_dir,seed,frozen):
    d=Path(stage5_dir)/f"seed{seed}"
    require(sha256(d/"completed.json")==frozen["stage5_runs"][str(seed)],"Stage-5 completion marker changed")
    info,_=read_stage5_seed(d,seed)
    require(info["dataset"]==frozen["dataset"] and
            info["checkpoint_sha256"]==frozen["checkpoints"][str(seed)] and
            info["baseline_parity"]["nonidentical_count_rows"]==0 and
            info["baseline_parity"]["absolute_confusion_count_difference"]==0,
            "Stage-5 seed provenance or baseline parity mismatch")
    return info

def key(r):
    return r["method"],float(r["beta"]),float(r["lambda"]),float(r["threshold"])

def candidate_keys(c=PLAN):
    t=c["common_threshold"];b=c["beta"];l=c["stage5_lambda"]
    yield ("B0",0.,0.,t)
    for k in HISTORIES:
        yield (f"B1_K{k:02}",0.,0.,t)
        yield (f"B2_K{k:02}",b,0.,t)
        yield (f"B3_K{k:02}",b,l,t)
    for a in ABLATIONS:
        yield (f"B2_{a}",b,0.,t)
        yield (f"B3_{a}",b,l,t)
    yield ("B1_AUX",0.,0.,c["b1_auxiliary_threshold"])
    # Primary exploratory comparison uses .5 (B1's locked auxiliary threshold).
    # Common .6 is additionally reported at SAME selected lambda, never selected on.
    for lam in c["b4_lambda_grid"]:
        for threshold in (c["b1_auxiliary_threshold"],t):
            yield ("B4",0.,lam,threshold)

def label(method):
    if method=="B0":return dict(family="B0",history=0,weighting="none",experiment="window_control")
    if method=="B1_AUX":return dict(family="B1",history=5,weighting="none",experiment="b4_control")
    if method=="B4":return dict(family="B4",history=5,weighting="full",experiment="b4_grid")
    family,tag=method.split("_",1)
    if tag.startswith("K"):
        return dict(family=family,history=int(tag[1:]),weighting="none" if family=="B1" else "full",experiment="window_sensitivity")
    return dict(family=family,history=5,weighting=tag,experiment="weight_ablation")

def candidate_scores(windows,ablations,c=PLAN):
    t=c["common_threshold"];b=c["beta"];l=c["stage5_lambda"]
    yield ("B0",0.,0.,t),windows[5].b0
    for k,m in windows.items():
        R,Q=refine(m,b,l)
        yield (f"B1_K{k:02}",0.,0.,t),m.b1
        yield (f"B2_K{k:02}",b,0.,t),R
        yield (f"B3_K{k:02}",b,l,t),Q
    for tag,m in ablations.items():
        R,Q=refine(m,b,l)
        yield (f"B2_{tag}",b,0.,t),R
        yield (f"B3_{tag}",b,l,t),Q
    m=windows[5]
    yield ("B1_AUX",0.,0.,c["b1_auxiliary_threshold"]),m.b1
    for lam in c["b4_lambda_grid"]:
        Q=refine_b4(m,lam)
        for threshold in (c["b1_auxiliary_threshold"],t):
            yield ("B4",0.,lam,threshold),Q

def counts(p,m,threshold):
    pred=p>=threshold
    tp=int(np.count_nonzero(pred&m));fp=int(np.count_nonzero(pred))-tp
    pos=int(np.count_nonzero(m));n=m.size
    return np.array([tp,fp,pos-tp,n-pos-fp],dtype=np.int64)

def compare_stage5_counts(seq,prior_path,c=PLAN):
    """Exact reproduction of 5 Stage-5 settings × 54 sequences × 2 windows."""
    original=read_csv(Path(prior_path)/"sequence_metrics.csv")
    old={(r["method"],float(r["beta"]),float(r["lambda"]),float(r["threshold"]),
          r["window"],r["source_id"],r["variant"]):tuple(int(r[k]) for k in ("tp","fp","fn","tn"))
         for r in original}
    require(len(old)==len(original),"Duplicated Stage-5 sequence rows")
    translate={"B0":"B0","B1_K05":"B1","B2_K05":"B2","B3_K05":"B3","B1_AUX":"B1"}
    verified=0
    by={}
    for r in seq:
        m,b,l,t=key(r)
        k=(m,b,l,t,r["window"],r["source_id"],r["variant"])
        value=tuple(int(r[j]) for j in ("tp","fp","fn","tn"))
        require(k not in by,"Duplicate Stage-5.1 row")
        by[k]=value
        if m in translate:
            oldkey=(translate[m],b,l,t,r["window"],r["source_id"],r["variant"])
            require(old.get(oldkey)==value,f"Stage-5 parity difference: {oldkey}. Do not ignore.")
            verified+=1
    require(verified==5*54*2,"Missing original-settings parity rows")
    checks=0
    for k,v in by.items():
        m,b,l,t,w,sid,variant=k
        if m=="B4" and l==0:
            control="B1_AUX" if t==c["b1_auxiliary_threshold"] else "B1_K05"
            require(by[(control,0.,0.,t,w,sid,variant)]==v,"B4(lambda=0) differs from its B1 control")
            checks+=1
    require(checks==2*54*2,"Missing B4 identity rows")
    return dict(stage5_exact_sequence_rows=verified,b4_zero_exact_sequence_rows=checks)

def verify_seed_inputs(index,stage4_dir,stage5_dir,seed,c,frozen,device):
    old=check_prior_seed(stage5_dir,seed,frozen)
    run,rep=verify_seed(stage4_dir/f"seed{seed}",seed,index)
    require(index.identity()==frozen["dataset"] and rep["checkpoint_sha256"]==old["checkpoint_sha256"] and
            sha256(stage4_dir/f"seed{seed}"/"validation"/"baseline_metrics.json")==old["stage4_report_sha256"],
            "Stage-4/5 identity mismatch")
    configure_runtime(run["config"],seed,device)
    cv2.setNumThreads(1)
    env={**environment(device,False),"opencv":cv2.__version__,"opencv_threads":cv2.getNumThreads()}
    require(env==old["environment"],"Use identical software/hardware/runtime as Stage 5; no silent mixing")
    model,ck=load_trained_baseline(stage4_dir/f"seed{seed}"/"best.pt",device)
    require(ck["seed"]==seed and ck["dataset"]==index.identity() and ck["epoch"]==rep["best_epoch"] and
            ck["config"]==run["config"] and ck["base_channels"]==16,"Checkpoint metadata mismatch")
    return old,run,model,env

def evaluate_seed(index,stage4_dir,stage5_dir,seed,out,device,c,frozen):
    require(not Path(out).exists(),"Output exists, preserve prior results")
    old,run,model,env=verify_seed_inputs(index,stage4_dir,stage5_dir,seed,c,frozen,device)
    seq=[];diagnostics=[];preview=[];manifest=[]
    rows=index.rows["val"]
    wanted=set(sorted({r["source_id"] for r in rows})[:2])
    start=time.perf_counter();seen=0
    for no,(sid,group) in enumerate(groupby(rows,key=lambda r:r["sequence_id"]),1):
        rr=list(group)
        require(len(rr)==24 and [int(r["frame_index"]) for r in rr]==list(range(1,25)),"Incomplete/out-of-order sequence")
        refiner=SensitivityRefiner(MotionConfig(**frozen["config"]["motion"]),frozen["config"]["epsilon"])
        accum={k:np.zeros((2,4),np.int64) for k in candidate_keys(c)}
        for i in range(0,24,run["config"]["batch_size"]):
            batch=rr[i:i+run["config"]["batch_size"]]
            images=[observed(index,r) for r in batch]
            probs=predict(model,images,device)
            for image,p,r in zip(images,probs,batch):
                f=int(r["frame_index"])
                wins,abl=refiner.step(image,p)
                # Network prediction and causal state are finished; candidate_scores is label-free.
                gt=reference(index,r);seen+=1
                for k,score in candidate_scores(wins,abl,c):
                    a=counts(score,gt,k[-1])
                    accum[k][0]+=a
                    if f>=13:accum[k][1]+=a
                base=dict(seed=seed,source_id=r["source_id"],scene=r["scene"],variant=r["variant"],frame=f)
                for k,m in wins.items():
                    diagnostics.append(dict(**base,history=k,weighting="full",h=m.h,
                         accepted=sum(a.reason=="ok" for a in m.motion),mean_g=float(m.g.mean()),
                         active_fraction=float(np.mean(m.g>0)),mean_abs_contrast=float(np.mean(np.abs(m.C-m.S)))))
                for a,m in abl.items():
                    diagnostics.append(dict(**base,history=5,weighting=a,h=m.h,
                         accepted=sum(x.reason=="ok" for x in m.motion),mean_g=float(m.g.mean()),
                         active_fraction=float(np.mean(m.g>0)),mean_abs_contrast=float(np.mean(np.abs(m.C-m.S)))))
                if r["source_id"] in wanted and f==13:
                    m=wins[5]
                    manifest.append(dict(source_id=r["source_id"],scene=r["scene"],variant=r["variant"],frame=f))
                    preview.append(dict(rgb=image,mask=gt,p=m.p,b0=m.b0,b1=m.b1,C=m.C,S=m.S,g=m.g))
        r=rr[0]
        for (method,beta,lam,threshold),arr in accum.items():
            for j,(window,n) in enumerate((("all",24),("primary",12))):
                tp,fp,fn,tn=map(int,arr[j])
                require(tp+fp+fn+tn==n*index.width*index.height,"Wrong pixel total")
                seq.append(dict(seed=seed,method=method,beta=beta,**{"lambda":lam},threshold=threshold,
                     window=window,source_id=r["source_id"],scene=r["scene"],variant=r["variant"],
                     frames=n,tp=tp,fp=fp,fn=fn,tn=tn,**metrics_from_counts(tp,fp,fn,tn,r["variant"])))
        print(f"Seed {seed}: {no}/54 {sid}",flush=True)
    require(seen==1296 and len(seq)==54*2*len(list(candidate_keys(c))) and
            len(diagnostics)==1296*(len(HISTORIES)+len(ABLATIONS)) and len(preview)==6,
            "Incomplete validation")
    parity=compare_stage5_counts(seq,Path(stage5_dir)/f"seed{seed}",c)
    source=summarize_counts(seq)
    with fresh_output(out) as tmp:
        table(tmp/"sequence_metrics.csv",seq)
        table(tmp/"source_metrics.csv",source)
        table(tmp/"frame_diagnostics.csv",diagnostics)
        write_json(tmp/"preview_index.json",manifest)
        np.savez_compressed(tmp/"preview_arrays.npz",**{k:np.stack([p[k] for p in preview]) for k in preview[0]})
        info=dict(status="completed",mode="stage51_validation_only",test_evaluated=False,
             seed=seed,plan=c,dataset=index.identity(),checkpoint_sha256=old["checkpoint_sha256"],
             stage5_completed_sha256=frozen["stage5_runs"][str(seed)],code=code_identity(),
             stage5_code=stage5_code(),baseline_code=baseline_code(),environment=env,
             rows=seen,parity=parity,sequence_metric_rows=len(seq),source_metric_rows=len(source),
             wall_seconds=time.perf_counter()-start,
             files_sha256={p.name:sha256(p) for p in tmp.iterdir() if p.is_file()})
        write_json(tmp/"completed.json",info)
    print(json.dumps(info,indent=2,ensure_ascii=False),flush=True)

def read_run(path,seed,frozen,c,stage5_dir):
    path=Path(path);r=load_json(path/"completed.json")
    old=check_prior_seed(stage5_dir,seed,frozen)
    require(r["status"]=="completed" and r["mode"]=="stage51_validation_only" and
            r["test_evaluated"] is False and r["seed"]==seed and r["plan"]==c and
            r["dataset"]==frozen["dataset"] and r["checkpoint_sha256"]==frozen["checkpoints"][str(seed)] and
            r["stage5_completed_sha256"]==frozen["stage5_runs"][str(seed)] and
            r["code"]==code_identity() and r["stage5_code"]==stage5_code() and
            r["baseline_code"]==baseline_code() and r["environment"]==old["environment"] and r["rows"]==1296,
            "Mixed/changed Stage-5.1 run")
    names={"sequence_metrics.csv","source_metrics.csv","frame_diagnostics.csv","preview_index.json","preview_arrays.npz"}
    require(set(r["files_sha256"])==names,"Missing output files")
    for n,d in r["files_sha256"].items():require(sha256(path/n)==d,f"Changed file: {n}")
    seq=read_csv(path/"sequence_metrics.csv");allowed=set(candidate_keys(c));seen=set();identities=defaultdict(set)
    for v in seq:
        for j in ("seed","frames","tp","fp","fn","tn"):v[j]=int(v[j])
        for j in ("beta","lambda","threshold"):v[j]=float(v[j])
        m=key(v);w=v["window"]
        require(m in allowed and w in ("all","primary") and v["seed"]==seed and
                v["frames"]==(24 if w=="all" else 12) and sum(v[j] for j in ("tp","fp","fn","tn"))==v["frames"]*384*256,
                "Invalid result record")
        k=(*m,w,v["source_id"],v["variant"])
        require(k not in seen,"Duplicate result")
        seen.add(k);identities[(*m,w)].add((v["source_id"],v["scene"],v["variant"]))
        v.update(metrics_from_counts(*(v[j] for j in ("tp","fp","fn","tn")),v["variant"]))
    require(len(seq)==54*2*len(allowed)==r["sequence_metric_rows"],"Wrong sequence count")
    first=next(iter(identities.values()))
    require(len(first)==54 and len(identities)==2*len(allowed) and all(x==first for x in identities.values()),
            "Inconsistent source identities")
    parity=compare_stage5_counts(seq,Path(stage5_dir)/f"seed{seed}",c)
    require(parity==r["parity"],"Parity report mismatch")
    src=summarize_counts(seq)
    require(len(src)==18*2*len(allowed)==r["source_metric_rows"],"Wrong source count")
    return r,src

def select_b4(grid,c=PLAN):
    pool=[r for r in grid if r["method"]=="B4" and r["window"]=="primary" and
          r["threshold"]==c["b1_auxiliary_threshold"]]
    require(len(pool)==len(c["b4_lambda_grid"]) and {r["lambda"] for r in pool}==set(c["b4_lambda_grid"]),
            "Incomplete B4 selection")
    require(all(r["iou"] is not None for r in pool),"Missing IoU")
    # Max IoU; exact ties favor simpler/lower lambda. No selection using .6.
    return min(pool,key=lambda r:(-r["iou"],r["lambda"]))["lambda"]

def with_labels(rows):
    return [{**r,**label(r["method"])} for r in rows]

def row_for(rows,method,threshold,lam=None,window="primary"):
    rr=[r for r in rows if r["window"]==window and r["method"]==method and
        r["threshold"]==threshold and (lam is None or r["lambda"]==lam)]
    require(len(rr)==1,f"Missing/ambiguous row {method}/{threshold}/{lam}/{window}")
    return rr[0]

def selected_keys(c,lam):
    t=c["common_threshold"];u=c["b1_auxiliary_threshold"];b=c["beta"];l=c["stage5_lambda"]
    return {("B0",0.,0.,t),("B1_K05",0.,0.,t),("B2_K05",b,0.,t),("B3_K05",b,l,t),
            ("B1_AUX",0.,0.,u),("B4",0.,lam,u),("B4",0.,lam,t)}

def paired(src,c,lam):
    """Descriptive source-level differences, mean over the same three seeds."""
    t=c["common_threshold"];u=c["b1_auxiliary_threshold"];b=c["beta"];l=c["stage5_lambda"]
    specs=[("original_B3_minus_B2",("B3_K05",b,l,t),("B2_K05",b,0.,t)),
           ("B4_minus_B1_aux",("B4",0.,lam,u),("B1_AUX",0.,0.,u)),
           ("B4_minus_B1_common",("B4",0.,lam,t),("B1_K05",0.,0.,t)),
           ("B3_minus_B1_common",("B3_K05",b,l,t),("B1_K05",0.,0.,t))]
    by=defaultdict(dict)
    for r in src:
        if r["window"]=="primary":
            k=(r["source_id"],r["scene"],r["seed"]);v=key(r)
            require(v not in by[k],"Duplicate paired source")
            by[k][v]=r["iou"]
    sources=defaultdict(dict)
    for (sid,scene,seed),vals in by.items():sources[(sid,scene)][seed]=vals
    require(len(sources)==18,"Missing paired sources")
    result=[]
    for (sid,scene),values in sorted(sources.items()):
        require(set(values)==set(SEEDS),"Missing paired seed")
        for comparison,a,b in specs:
            x=statistics.mean(values[s][a] for s in SEEDS);y=statistics.mean(values[s][b] for s in SEEDS)
            result.append(dict(comparison=comparison,source_id=sid,scene=scene,method_iou=x,control_iou=y,delta=x-y))
    return result

def diagnostic_summary(runs):
    group=defaultdict(list)
    for path,seed in zip(runs,SEEDS):
        for r in read_csv(path/"frame_diagnostics.csv"):
            if int(r["frame"])>=13:
                require(int(r["seed"])==seed,"Changed diagnostics seed")
                group[(seed,r["source_id"],r["scene"],r["variant"],int(r["history"]),r["weighting"])].append(r)
    by=defaultdict(list)
    for (seed,sid,scene,v,h,a),rr in group.items():
        require(len(rr)==12,"Missing frame diagnostics")
        mean={k:statistics.mean(float(r[k]) for r in rr) for k in ("mean_g","active_fraction","mean_abs_contrast")}
        mean["accepted_fraction"]=sum(int(r["accepted"]) for r in rr)/sum(int(r["h"]) for r in rr)
        by[(scene,v,h,a)].append(mean)
        by[("all",v,h,a)].append(mean)
    return [dict(scene=scene,variant=v,history=h,weighting=a,source_seed_units=len(rr),
        **{k:statistics.mean(r[k] for r in rr) for k in rr[0]}) for (scene,v,h,a),rr in sorted(by.items())]

def render_preview(path,out,c,lam):
    manifest=load_json(path/"preview_index.json")
    with np.load(path/"preview_arrays.npz",allow_pickle=False) as d:
        cols=["Observed","Reference","B0 (0.6)","B1 (0.5)","B3 (0.6)","B4 (0.5)","g","C - S"]
        w,h=192,128;gap=6;row_h=h+23
        canvas=Image.new("RGB",(len(cols)*(w+gap)+gap,30+row_h*len(manifest)),(245,245,245))
        draw=ImageDraw.Draw(canvas)
        for j,name in enumerate(cols):draw.text((gap+j*(w+gap),6),name,fill="black")
        for i,r in enumerate(manifest):
            m=Maps(d["p"][i],d["b0"][i],d["b1"][i],d["C"][i],d["S"][i],d["g"][i],5,[])
            _,Q3=refine(m,c["beta"],c["stage5_lambda"]);Q4=refine_b4(m,lam)
            t=c["common_threshold"];u=c["b1_auxiliary_threshold"]
            mask=lambda a:Image.fromarray(np.uint8(a)*255).convert("RGB")
            delta=np.clip(m.C-m.S,-1,1)
            heat=np.stack([1-np.maximum(-delta,0),1-np.abs(delta),1-np.maximum(delta,0)],axis=-1)
            ims=[Image.fromarray(d["rgb"][i]),mask(d["mask"][i]),mask(m.b0>=t),mask(m.b1>=u),
                 mask(Q3>=t),mask(Q4>=u),Image.fromarray(np.uint8(m.g*255)).convert("RGB"),
                 Image.fromarray(np.uint8(np.clip(heat,0,1)*255))]
            y=30+i*row_h
            draw.text((gap,y),f'{r["source_id"]} / {r["variant"]} / frame {r["frame"]}',fill="black")
            for j,im in enumerate(ims):canvas.paste(im.resize((w,h),Image.Resampling.NEAREST if 1<=j<=5 else Image.Resampling.BILINEAR),(gap+j*(w+gap),y+18))
        canvas.save(out)

def summarize(runs,out,stage5_dir,c,frozen):
    info=[];src=[]
    for path,seed in zip(runs,SEEDS):
        a,b=read_run(path,seed,frozen,c,stage5_dir);info.append(a);src.extend(b)
    require(all(i["dataset"]==info[0]["dataset"] and i["environment"]==info[0]["environment"] for i in info),"Mixed data/runtime")
    grid,per=grid_tables(src)
    lam=select_b4(grid,c);selected=selected_keys(c,lam)
    selected_metrics=[r for r in grid if key(r) in selected]
    primary=[r for r in grid if r["window"]=="primary"]
    u=c["b1_auxiliary_threshold"];t=c["common_threshold"]
    base=row_for(grid,"B1_AUX",u);b4=row_for(grid,"B4",u,lam)
    base_common=row_for(grid,"B1_K05",t);b4_common=row_for(grid,"B4",t,lam)
    pairs=paired(src,c,lam)
    diff={}
    for name in sorted({r["comparison"] for r in pairs}):
        rr=[r["delta"] for r in pairs if r["comparison"]==name]
        require(len(rr)==18,"Missing paired observations")
        diff[name]=dict(mean=statistics.mean(rr),positive=sum(x>0 for x in rr),
                        negative=sum(x<0 for x in rr),zero=sum(x==0 for x in rr))
    require(abs(diff["B4_minus_B1_aux"]["mean"]-(b4["iou"]-base["iou"]))<1e-12,"Paired mean mismatch")
    sensitivity=[r for r in grid if label(r["method"])["experiment"] in ("window_control","window_sensitivity")]
    ablation=[r for r in grid if label(r["method"])["experiment"]=="weight_ablation" or r["method"] in ("B2_K05","B3_K05")]
    with fresh_output(out) as tmp:
        table(tmp/"all_metrics.csv",with_labels(grid))
        table(tmp/"all_per_seed.csv",with_labels(per))
        table(tmp/"window_sensitivity.csv",with_labels(sensitivity))
        table(tmp/"weight_ablation.csv",with_labels(ablation))
        table(tmp/"b4_grid.csv",with_labels([r for r in grid if r["method"] in ("B4","B1_AUX","B1_K05")]))
        table(tmp/"selected_metrics.csv",with_labels(selected_metrics))
        table(tmp/"selected_per_seed.csv",with_labels([r for r in per if key(r) in selected]))
        table(tmp/"selected_source_metrics.csv",with_labels([r for r in src if key(r) in selected]))
        table(tmp/"paired_validation.csv",pairs)
        table(tmp/"motion_summary.csv",diagnostic_summary(runs))
        for path,seed in zip(runs,SEEDS):render_preview(path,tmp/f"preview_seed{seed}.png",c,lam)
        frozen_new=dict(mode="stage51_validation_selected_for_secondary_test",test_evaluated=False,
              original_stage5_frozen_sha256=c["stage5_frozen_sha256"],dataset=frozen["dataset"],
              seeds=list(SEEDS),checkpoints=frozen["checkpoints"],
              stage51_runs={str(s):sha256(p/"completed.json") for s,p in zip(SEEDS,runs)},
              plan=c,stage51_code=code_identity(),stage5_code=stage5_code(),baseline_code=baseline_code(),
              original_primary_parameters=frozen["parameters"],
              original_primary_hypothesis="B3 minus B2, unchanged K=5, same beta and threshold",
              secondary_b4_parameters=dict(history=5,lam=lam,threshold=u,weighting="full"),
              secondary_b4_common_threshold=t,
              selection_rule="B4: max mean validation source-macro IoU across seeds at K=5, threshold=.5, tie lower lambda. lambda=0 equals auxiliary B1. No selection on common .6, other K, or test data.",
              secondary_hypothesis="B4 minus B1_AUX; exploratory development after Stage 5; independent test later, not substitution for original hypothesis")
        write_json(tmp/"frozen_stage51_parameters.json",frozen_new)
        rep=dict(status="completed",mode="stage51_validation_only",test_evaluated=False,
                 selected_b4_lambda=lam,b4_validation_gain_at_aux=b4["iou"]-base["iou"],
                 b4_validation_gain_at_common=b4_common["iou"]-base_common["iou"],
                 b4_selected_zero_lambda=lam==0,
                 mean_paired_differences=diff,
                 selected_primary=with_labels([r for r in selected_metrics if r["window"]=="primary"]),
                 note="Validation used for development/selection; descriptive differences only. Original B3 vs B2 remains primary. No outcome claim for independent test.",
                 frozen_stage51_sha256=sha256(tmp/"frozen_stage51_parameters.json"),
                 files_sha256={p.name:sha256(p) for p in tmp.iterdir() if p.is_file()})
        write_json(tmp/"summary.json",rep)
    print(json.dumps({k:v for k,v in rep.items() if k not in ("selected_primary","files_sha256")},indent=2,ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("inspect","validate","summarize"):
        p=sub.add_parser(name)
        p.add_argument("--stage5-dir",type=Path,default=Path("data/stage5"))
        p.add_argument("--config",type=Path,default=Path("configs/stage51.yaml"))
        if name!="summarize":
            p.add_argument("--dataset",type=Path,default=Path("data/dataset_stage3"))
            p.add_argument("--validation-report",type=Path,default=Path("data/validation_stage3.json"))
            p.add_argument("--statistics-report",type=Path,default=Path("data/stage3_statistics/summary.json"))
            p.add_argument("--stage4-dir",type=Path,default=Path("data/stage4"))
        if name=="validate":
            p.add_argument("--seed",type=int,required=True,choices=SEEDS)
            p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
            p.add_argument("--out",type=Path,required=True)
        if name=="summarize":
            p.add_argument("--runs",type=Path,nargs=3,required=True)
            p.add_argument("--out",type=Path,required=True)
    a=parser.parse_args();c=config_at(a.config);frozen=check_prior(a.stage5_dir,c)
    if a.cmd=="summarize":
        summarize(a.runs,a.out,a.stage5_dir,c,frozen);return
    index=ResearchIndex(a.dataset,a.validation_report,a.statistics_report)
    require(index.identity()==frozen["dataset"],"Dataset differs from original Stage 5")
    if a.cmd=="inspect":
        for r in index.rows["val"]:
            for k,d in (("image_path","image_sha256"),("mask_path","mask_sha256")):
                require(sha256(portable_path(index.root,r[k]))==r[d],f"Changed validation file: {r[k]}")
        result=inspect_stage5(index,a.stage4_dir)
        for seed in SEEDS:check_prior_seed(a.stage5_dir,seed,frozen)
        result.update(stage5_frozen_sha256=c["stage5_frozen_sha256"],candidate_count=len(list(candidate_keys(c))),
                      stage51_code=code_identity(),stage5_results_verified=True)
        print(json.dumps(result,indent=2));return
    evaluate_seed(index,a.stage4_dir,a.stage5_dir,a.seed,a.out,device_from(a.device),c,frozen)

if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:
        print("Interrupted. Completed seed directories are unchanged; restart only incomplete seed.",file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(1)
