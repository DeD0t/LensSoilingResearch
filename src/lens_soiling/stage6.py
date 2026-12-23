"""Final locked holdout experiment. No retraining and no test-based parameter selection."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from collections import Counter, defaultdict, deque
from itertools import groupby
import json
from pathlib import Path
import platform
import statistics
import sys
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw
import torch

from .common import read_csv,sha256,write_json
from .baseline import metrics_from_counts,count_parameters
from .baseline_data import ResearchIndex,require,SCENES
from .stage4 import device_from,environment
from .stage5 import (SEEDS,VARIANTS,load_json,table,fresh_output,inspect as inspect_stage5,
                     observed,reference,predict,summarize_counts,grid_tables)
from . import stage51
from .temporal import MotionConfig,TemporalRefiner,refine
from .temporal51 import SensitivityRefiner,refine_b4,HISTORIES,ABLATIONS
from .correlation6 import CorrelationRefiner,WINDOWS,THRESHOLDS,HISTORY,MIN_VARIANCE
from . import stats6

STAGE51_SHA="8d02fe642135eff24d423258d492463f4a905749529c27908d0937c7a65dbc1b"
PLAN=dict(stage51_frozen_sha256=STAGE51_SHA,main_history=5,beta=.75,lam3=2.,lam4=1.,
          common_threshold=.6,aux_threshold=.5,history_sensitivity=list(HISTORIES),
          weighting_ablations=list(ABLATIONS),windows={"all":24,"primary":12},
          primary_first_frame=13,bootstrap_samples=10000,bootstrap_seed=2026,
          correlation_windows=list(WINDOWS),correlation_thresholds=list(THRESHOLDS),
          correlation_history=HISTORY,correlation_min_variance=MIN_VARIANCE,
          benchmark_seed=42,benchmark_repeats=2,benchmark_warmup=12,
          benchmark_sources_per_scene=1,motion_descriptive_g_boundary=.10)
MAIN=("B0","B1","B2","B3","B4","B1_AUX","B4_AUX","NCC")
COUNT_KEYS=("tp","fp","fn","tn")


def code_identity():
    return {f:sha256(Path(__file__).with_name(f)) for f in
            ("stage6.py","stats6.py","correlation6.py")}


def audit(a,verbose=False):
    """No test pixels. Recheck all three Stage-4/5/5.1 runs and frozen selections."""
    old=stage51.check_prior(a.stage5_dir)
    d=a.stage51_dir/"summary";p=d/"frozen_stage51_parameters.json"
    frozen=load_json(p);rep=load_json(d/"summary.json")
    require(sha256(p)==STAGE51_SHA==rep["frozen_stage51_sha256"],"Wrong Stage-5.1 freeze")
    require(rep["status"]=="completed" and rep["mode"]=="stage51_validation_only" and
            rep["test_evaluated"] is False and frozen["test_evaluated"] is False and
            frozen["mode"]=="stage51_validation_selected_for_secondary_test" and
            frozen["dataset"]==old["dataset"] and frozen["checkpoints"]==old["checkpoints"] and
            frozen["seeds"]==list(SEEDS) and frozen["plan"]==stage51.PLAN and
            frozen["original_stage5_frozen_sha256"]==stage51.PLAN["stage5_frozen_sha256"] and
            frozen["original_primary_parameters"]==old["parameters"] and
            frozen["secondary_b4_parameters"]==dict(history=5,lam=1.,threshold=.5,weighting="full") and
            frozen["secondary_b4_common_threshold"]==.6 and
            frozen["stage51_code"]==stage51.code_identity(),"Stage-5.1 protocol mismatch")
    for n,h in rep["files_sha256"].items():
        require(Path(n).name==n and sha256(d/n)==h,f"Changed Stage-5.1 summary file {n}")
    index=ResearchIndex(a.dataset,a.validation_report,a.statistics_report)
    require(index.identity()==frozen["dataset"],"Dataset changed")
    base=inspect_stage5(index,a.stage4_dir)
    require({str(r["seed"]):r["checkpoint_sha256"] for r in base["checkpoints"]}==frozen["checkpoints"],
            "Stage-4 checkpoint identity differs from freeze")
    all_src=[];envs=[]
    for seed in SEEDS:
        path=a.stage51_dir/f"seed{seed}"
        require(sha256(path/"completed.json")==frozen["stage51_runs"][str(seed)],"Stage-5.1 completion changed")
        run,src=stage51.read_run(path,seed,old,stage51.PLAN,a.stage5_dir)
        all_src.extend(src);envs.append(run["environment"])
    require(all(e==envs[0] for e in envs),"Inconsistent prior runtime")
    grid,_=grid_tables(all_src)
    require(stage51.select_b4(grid)==1.,"Stage-5.1 B4 selection not reproducible")
    if verbose:
        print(json.dumps({**base,"stage51_runs_verified":True,
                          "stage51_frozen_sha256":STAGE51_SHA,
                          "stage6_code":code_identity(),"environment":envs[0]},indent=2))
    return index,old,frozen,envs[0]


def rows_for(index,split):
    """Test rows exposed ONLY after explicit protocol check and holdout confirmation."""
    if split=="val":return index.rows["val"]
    require(split=="test","Unexpected split")
    require(sha256(index.root/"metadata.csv")==load_json(index.root/"dataset_info.json")["metadata_sha256"],
            "Metadata changed after audit")
    rows=[r for r in read_csv(index.root/"metadata.csv") if r["split"]=="test"]
    rows.sort(key=lambda r:(r["source_id"],VARIANTS.index(r["variant"]),int(r["frame_index"])))
    require(len(rows)==1296,"Wrong held-out row count")
    return rows


def sequences(rows):
    for name,gg in groupby(rows,key=lambda r:r["sequence_id"]):
        rr=list(gg)
        require(len(rr)==24 and [int(r["frame_index"]) for r in rr]==list(range(1,25)),
                "Incomplete or out-of-order sequence")
        yield name,rr


def expected_identities(rows):
    return {(r["source_id"],r["scene"],r["variant"]) for r in rows}


def settings():
    """Only frozen settings. No grid search on test."""
    out={"B0":(0.,0.,.6)}
    for k in HISTORIES:
        tag="" if k==5 else f"_K{k:02}"
        for m,b,l in (("B1",0.,0.),("B2",.75,0.),("B3",.75,2.)):
            out[m+tag]=(b,l,.6)
    for a in ABLATIONS:
        out["B2_"+a]=(.75,0.,.6);out["B3_"+a]=(.75,2.,.6)
    out.update(B1_AUX=(0.,0.,.5),B4=(0.,1.,.6),B4_AUX=(0.,1.,.5))
    return out


def score_maps(wins,abl):
    out={"B0":wins[5].b0}
    for k,m in wins.items():
        tag="" if k==5 else f"_K{k:02}"
        R,Q=refine(m,.75,2.)
        out["B1"+tag]=m.b1;out["B2"+tag]=R;out["B3"+tag]=Q
    for a,m in abl.items():
        R,Q=refine(m,.75,2.);out["B2_"+a]=R;out["B3_"+a]=Q
    out["B1_AUX"]=wins[5].b1
    out["B4"]=out["B4_AUX"]=refine_b4(wins[5],1.)
    require(set(out)==set(settings()),"Missing frozen method")
    return out


def accumulate_counts(acc,scores,gt,frame,config):
    for m,p in scores.items():
        a=stage51.counts(p,gt,config[m][-1])
        acc[m][0]+=a
        if frame>=13:acc[m][1]+=a


def count_records(acc,config,r,seed,pixels):
    out=[]
    for m,arr in acc.items():
        b,l,t=config[m]
        for j,(window,n) in enumerate(PLAN["windows"].items()):
            tp,fp,fn,tn=map(int,arr[j])
            require(tp+fp+fn+tn==n*pixels,"Invalid pixel count")
            out.append(dict(seed=seed,method=m,beta=b,**{"lambda":l},threshold=t,window=window,
                source_id=r["source_id"],scene=r["scene"],variant=r["variant"],frames=n,
                tp=tp,fp=fp,fn=fn,tn=tn,**metrics_from_counts(tp,fp,fn,tn,r["variant"])))
    return out


def validate_counts(seq,config,identities,seed,pixels=384*256):
    """Recompute all metrics from integer counts, verify exact Cartesian support."""
    expected={(m,w,s,scene,v) for m in config for w in PLAN["windows"] for s,scene,v in identities}
    found=set();reference_area={}
    for r in seq:
        for k in ("seed","frames",*COUNT_KEYS):r[k]=int(r[k])
        for k in ("beta","lambda","threshold"):r[k]=float(r[k])
        m,w=r["method"],r["window"]
        key=(m,w,r["source_id"],r["scene"],r["variant"])
        require(key in expected and key not in found,"Unexpected/repeated result row")
        found.add(key)
        require(r["seed"]==seed and (r["beta"],r["lambda"],r["threshold"])==config[m] and
                r["frames"]==PLAN["windows"][w] and sum(r[k] for k in COUNT_KEYS)==r["frames"]*pixels,
                "Invalid result settings/pixel total")
        a=r["tp"]+r["fn"];ak=key[1:]
        require(reference_area.setdefault(ak,a)==a,"Reference area differs across methods")
        r.update(metrics_from_counts(*(r[k] for k in COUNT_KEYS),r["variant"]))
    require(found==expected,"Incomplete result table")
    return summarize_counts(seq)


def corr_config(selected=None):
    if selected is not None:return {"NCC":(0.,0.,selected["threshold"])}
    return {f"NCC_W{w:02}_T{t:.2f}":(0.,0.,t) for w in WINDOWS for t in THRESHOLDS}


def corr_pass(index,rows,selected=None):
    config=corr_config(selected);seq=[]
    for no,(sid,rr) in enumerate(sequences(rows),1):
        ref=CorrelationRefiner((selected["window"],) if selected else WINDOWS)
        acc={m:np.zeros((2,4),np.int64) for m in config}
        for r in rr:
            scores=ref.step(observed(index,r))
            gt=reference(index,r)
            maps={"NCC":scores[selected["window"]]} if selected else {
                f"NCC_W{w:02}_T{t:.2f}":scores[w] for w in WINDOWS for t in THRESHOLDS}
            accumulate_counts(acc,maps,gt,int(r["frame_index"]),config)
        seq.extend(count_records(acc,config,rr[0],0,index.width*index.height))
        print(f"NCC {'test' if selected else 'val'} {no}/54 {sid}",flush=True)
    src=validate_counts(seq,config,expected_identities(rows),0)
    return seq,src


def select_corr(src):
    grid,_=stats6.describe(src)
    primary=[r for r in grid if r["window"]=="primary"]
    require(len(primary)==len(WINDOWS)*len(THRESHOLDS),"Incomplete correlation grid")
    # Max val source-macro IoU; ties lower clean FPA, smaller window, higher threshold.
    def decode(r):
        _,w,t=r["method"].split("_")
        return int(w[1:]),float(t[1:])
    best=min(primary,key=lambda r:(-r["iou"],r["fpa"],decode(r)[0],-decode(r)[1]))
    w,t=decode(best)
    return dict(window=w,threshold=t,validation_iou=best["iou"],validation_fpa=best["fpa"]),grid


def freeze(a,index,frozen,env):
    require(not a.protocol_dir.exists(),"Protocol exists. Never regenerate after accessing holdout.")
    cv2.setNumThreads(1)
    require(cv2.__version__==env["opencv"],"OpenCV version differs from Stage 5")
    seq,src=corr_pass(index,index.rows["val"])
    selected,grid=select_corr(src)
    with fresh_output(a.protocol_dir) as tmp:
        table(tmp/"correlation_val_counts.csv",seq)
        table(tmp/"correlation_val_grid.csv",grid)
        protocol=dict(status="frozen_before_test",test_evaluated=False,plan=PLAN,
                      dataset=index.identity(),checkpoints=frozen["checkpoints"],environment=env,
                      stage51_runs=frozen["stage51_runs"],code=code_identity(),
                      settings={k:list(v) for k,v in settings().items()},
                      correlation=selected,
                      files_sha256={p.name:sha256(p) for p in tmp.iterdir()})
        write_json(tmp/"protocol.json",protocol)
    print(json.dumps(protocol,indent=2))


def read_protocol(a,index,frozen,env):
    d=a.protocol_dir;p=load_json(d/"protocol.json")
    require(p["status"]=="frozen_before_test" and p["test_evaluated"] is False and
            p["plan"]==PLAN and p["dataset"]==index.identity() and p["checkpoints"]==frozen["checkpoints"] and
            p["stage51_runs"]==frozen["stage51_runs"] and p["environment"]==env and
            p["code"]==code_identity() and p["settings"]=={k:list(v) for k,v in settings().items()},
            "Invalid frozen Stage-6 protocol/code")
    require(set(p["files_sha256"])=={"correlation_val_counts.csv","correlation_val_grid.csv"},
            "Missing correlation validation files")
    for n,h in p["files_sha256"].items():require(sha256(d/n)==h,"Changed correlation validation output")
    seq=read_csv(d/"correlation_val_counts.csv")
    src=validate_counts(seq,corr_config(),expected_identities(index.rows["val"]),0)
    selected,_=select_corr(src)
    require(selected==p["correlation"],"Correlation validation selection changed")
    return p,sha256(d/"protocol.json")


def first_sources(rows):
    return {scene:min(r["source_id"] for r in rows if r["scene"]==scene) for scene in SCENES}


def render_preview(samples,path):
    names=["Observed","Reference","B0","B1","B2","B3","B4","NCC"]
    w,h=192,128; gap=6
    canvas=Image.new("RGB",(len(names)*(w+gap)+gap,30+len(samples)*(h+24)),(245,245,245))
    d=ImageDraw.Draw(canvas)
    for j,name in enumerate(names):d.text((gap+j*(w+gap),6),name,fill="black")
    for i,(r,rgb,gt,masks) in enumerate(samples):
        y=30+i*(h+24)
        d.text((gap,y),f'{r["source_id"]} / {r["variant"]} / frame {r["frame_index"]}',fill="black")
        ims=[Image.fromarray(rgb),Image.fromarray(gt.astype(np.uint8)*255)]
        ims.extend(Image.fromarray(masks[n].astype(np.uint8)*255) for n in names[2:])
        for j,im in enumerate(ims):
            canvas.paste(im.convert("RGB").resize((w,h),Image.Resampling.NEAREST if j else Image.Resampling.BILINEAR),
                         (gap+j*(w+gap),y+18))
    canvas.save(path)


def load_model(a,index,old,seed,device):
    _,run,model,env=stage51.verify_seed_inputs(index,a.stage4_dir,a.stage5_dir,seed,stage51.PLAN,old,device)
    return run,model,env


def test_seed(a,index,old,protocol,digest):
    require(a.confirm_holdout,"Explicit --confirm-holdout required")
    require(not a.out.exists(),"Output exists, preserve completed test run")
    device=device_from(a.device)
    run,model,env=load_model(a,index,old,a.seed,device)
    rows=rows_for(index,"test")
    config=settings();corr=protocol["correlation"]
    seq=[];ncc_seq=[];diag=[];samples=defaultdict(list);wanted=first_sources(rows);start=time.perf_counter()
    for no,(sid,rr) in enumerate(sequences(rows),1):
        ref=SensitivityRefiner(MotionConfig(**old["config"]["motion"]))
        # NCC is independent of seed. Compute/count only once, for seed 42.
        ncc=CorrelationRefiner((corr["window"],)) if a.seed==42 else None
        acc={m:np.zeros((2,4),np.int64) for m in config}
        nc={"NCC":np.zeros((2,4),np.int64)}
        for i in range(0,24,run["config"]["batch_size"]):
            batch=rr[i:i+run["config"]["batch_size"]]
            images=[observed(index,r) for r in batch]
            for image,p,r in zip(images,predict(model,images,device),batch):
                f=int(r["frame_index"])
                wins,abl=ref.step(image,p);scores=score_maps(wins,abl)
                cs=ncc.step(image)[corr["window"]] if ncc is not None else None
                gt=reference(index,r)
                accumulate_counts(acc,scores,gt,f,config)
                if cs is not None:accumulate_counts(nc,{"NCC":cs},gt,f,corr_config(corr))
                for k,m in wins.items():
                    diag.append(dict(seed=a.seed,source_id=r["source_id"],scene=r["scene"],variant=r["variant"],frame=f,
                      history=k,h=m.h,accepted=sum(x.reason=="ok" for x in m.motion),
                      mean_g=float(m.g.mean()),active_fraction=float((m.g>0).mean()),
                      mean_abs_contrast=float(np.abs(m.C-m.S).mean())))
                # Fixed source per scene and fixed seed, not selected by quality.
                if a.seed==42 and f==13 and r["source_id"]==wanted[r["scene"]]:
                    masks={m:scores[m]>=config[m][-1] for m in ("B0","B1","B2","B3","B4")}
                    masks["NCC"]=cs>=corr["threshold"]
                    samples[r["scene"]].append((r,image,gt,masks))
        seq.extend(count_records(acc,config,rr[0],a.seed,index.width*index.height))
        if ncc is not None:ncc_seq.extend(count_records(nc,corr_config(corr),rr[0],0,index.width*index.height))
        print(f"TEST seed {a.seed}: {no}/54 {sid}",flush=True)
    ids=expected_identities(rows)
    src=validate_counts(seq,config,ids,a.seed)
    require(len(diag)==1296*len(HISTORIES),"Incomplete diagnostics")
    with fresh_output(a.out) as tmp:
        table(tmp/"sequence_metrics.csv",seq);table(tmp/"source_metrics.csv",src)
        table(tmp/"frame_diagnostics.csv",diag)
        if a.seed==42:
            nsrc=validate_counts(ncc_seq,corr_config(corr),ids,0)
            table(tmp/"correlation_sequence_metrics.csv",ncc_seq)
            table(tmp/"correlation_source_metrics.csv",nsrc)
            for scene in SCENES:
                require(len(samples[scene])==3,"Missing fixed preview")
                render_preview(samples[scene],tmp/f"preview_{scene}.png")
        done=dict(status="completed",mode="stage6_final_test",test_evaluated=True,seed=a.seed,
                  protocol_sha256=digest,stage51_frozen_sha256=STAGE51_SHA,dataset=index.identity(),
                  checkpoint_sha256=protocol["checkpoints"][str(a.seed)],code=code_identity(),
                  environment=env,rows=len(rows),sequence_metric_rows=len(seq),
                  source_metric_rows=len(src),wall_seconds=time.perf_counter()-start,
                  files_sha256={p.name:sha256(p) for p in tmp.iterdir()})
        write_json(tmp/"completed.json",done)
    print(json.dumps(done,indent=2))


def verify_files(d,info,expected):
    require(set(info["files_sha256"])==set(expected),"Incomplete output files")
    for n,h in info["files_sha256"].items():
        require(Path(n).name==n and sha256(d/n)==h,f"Changed result: {n}")


def read_test_run(d,seed,protocol,digest,ids):
    info=load_json(d/"completed.json")
    require(info["status"]=="completed" and info["mode"]=="stage6_final_test" and
            info["test_evaluated"] is True and info["seed"]==seed and info["protocol_sha256"]==digest and
            info["stage51_frozen_sha256"]==STAGE51_SHA and info["dataset"]==protocol["dataset"] and
            info["checkpoint_sha256"]==protocol["checkpoints"][str(seed)] and info["code"]==code_identity() and
            info["environment"]==protocol["environment"] and info["rows"]==1296,
            "Mixed or changed test run")
    names={"sequence_metrics.csv","source_metrics.csv","frame_diagnostics.csv"}
    if seed==42:names|={"correlation_sequence_metrics.csv","correlation_source_metrics.csv",
                       *(f"preview_{s}.png" for s in SCENES)}
    verify_files(d,info,names)
    seq=read_csv(d/"sequence_metrics.csv")
    src=validate_counts(seq,settings(),ids,seed)
    require(len(seq)==info["sequence_metric_rows"] and len(src)==info["source_metric_rows"],"Wrong result table size")
    if seed==42:
        cc=read_csv(d/"correlation_sequence_metrics.csv")
        src+=validate_counts(cc,corr_config(protocol["correlation"]),ids,0)
        seq+=cc
    return info,src,seq


def subgroups(source_rows,seq):
    scene_rows=[]
    for m in MAIN:
        for scene in SCENES:
            rr=[r for r in source_rows if r["window"]=="primary" and r["method"]==m and r["scene"]==scene]
            require(len(rr)==3,"Wrong scene support")
            scene_rows.append(dict(method=m,scene=scene,sources=len(rr),**{
                k:stats6.defined(r[k] for r in rr) for k in ("iou","opaque_iou","semi_iou","fpa")}))
    # Positive sequence area is a property of the reference (not output/model confidence).
    # Equal weight per independent source within each variant and coverage bin.
    by=defaultdict(list)
    for r in seq:
        if r["window"]!="primary" or r["method"] not in MAIN or r["variant"]=="clean":continue
        fraction=(r["tp"]+r["fn"])/(r["frames"]*384*256)
        size="2-5%" if fraction<.05 else "5-12%" if fraction<.12 else "12-25%"
        by[(r["method"],r["variant"],size,r["source_id"])].append(r["iou"])
    groups=defaultdict(list)
    for (m,v,size,s),vals in by.items():
        require(len(vals)==(1 if m=="NCC" else 3),"Missing coverage seed")
        groups[(m,v,size)].append(statistics.mean(vals))
    coverage=[dict(method=m,variant=v,coverage_bin=b,sources=len(vv),iou=statistics.mean(vv))
              for (m,v,b),vv in sorted(groups.items())]
    return scene_rows,coverage


def motion_summary(runs,ids):
    all_rows=[]
    for seed,d in zip(SEEDS,runs):
        seen=set()
        for r in read_csv(d/"frame_diagnostics.csv"):
            ident=(r["source_id"],r["scene"],r["variant"])
            f,k,h,n=[int(r[j]) for j in ("frame","history","h","accepted")]
            key=(ident,f,k)
            require(int(r["seed"])==seed and ident in ids and 1<=f<=24 and k in HISTORIES and
                    h==min(k,f-1) and 0<=n<=h and key not in seen,"Invalid frame diagnostics")
            seen.add(key)
            for name in ("mean_g","active_fraction","mean_abs_contrast"):
                r[name]=float(r[name]);require(0<=r[name]<=1,"Invalid diagnostic value")
            if f>=13:all_rows.append(dict(r,h=h,accepted=n,history=k))
        require(len(seen)==1296*len(HISTORIES),"Missing diagnostic rows")
    groups=defaultdict(list)
    for r in all_rows:
        for scene in (r["scene"],"all"):groups[(scene,r["variant"],r["history"])].append(r)
    return [dict(scene=s,variant=v,history=k,frame_seed_units=len(rr),
        accepted_fraction=sum(r["accepted"] for r in rr)/sum(r["h"] for r in rr),
        **{x:statistics.mean(r[x] for r in rr) for x in ("mean_g","active_fraction","mean_abs_contrast")})
        for (s,v,k),rr in sorted(groups.items())]


def motion_effects(runs,detail):
    """Descriptive source-level link between reliability and primary correction.
    g is model-dependent; no causal subgroup claim or selection is made.
    """
    g=defaultdict(list)
    for d in runs:
        for r in read_csv(d/"frame_diagnostics.csv"):
            if int(r["history"])==5 and int(r["frame"])>=13 and r["variant"]!="clean":
                g[r["source_id"]].append(float(r["mean_g"]))
    out=[]
    for r in detail:
        if r["comparison"]!="primary_B3_minus_B2":continue
        v=g[r["source_id"]]
        require(len(v)==3*2*12,"Wrong motion source support")
        mean=statistics.mean(v)
        out.append(dict(source_id=r["source_id"],scene=r["scene"],mean_g=mean,
             g_group="zero" if mean==0 else "low_0_to_0.10" if mean<=PLAN["motion_descriptive_g_boundary"] else "above_0.10",
             b3_iou=r["method_iou"],b2_iou=r["control_iou"],delta=r["delta"]))
    require(len(out)==18,"Missing motion effects")
    return out


def summarize(a,index,protocol,digest):
    require(not a.out.exists(),"Summary output exists")
    # Metadata only; recompute metrics from existing count files, no fresh inference.
    ids=expected_identities(rows_for(index,"test"))
    runs=[a.runs_dir/f"seed{s}" for s in SEEDS]
    src=[];seq=[]
    for s,d in zip(SEEDS,runs):
        _,x,y=read_test_run(d,s,protocol,digest,ids);src.extend(x);seq.extend(y)
    # Check that all seeds and NCC evaluated the same reference area.
    areas={}
    for r in seq:
        key=(r["source_id"],r["variant"],r["window"])
        area=r["tp"]+r["fn"]
        require(areas.setdefault(key,area)==area,"Reference area differs across seeds")
    avg=stats6.source_mean_rows(src)
    metrics,per=stats6.describe(src)
    comparisons,detail=stats6.paired(avg)
    primary=next(r for r in comparisons if r["role"]=="primary")
    secondary=next(r for r in comparisons if r["role"]=="descriptive_secondary")
    scenes,coverage=subgroups(avg,seq)
    with fresh_output(a.out) as tmp:
        table(tmp/"all_test_metrics.csv",metrics);table(tmp/"per_seed.csv",per)
        table(tmp/"main_metrics.csv",[r for r in metrics if r["method"] in MAIN])
        table(tmp/"source_seed_mean.csv",avg)
        table(tmp/"paired_effects.csv",comparisons);table(tmp/"paired_source_deltas.csv",detail)
        table(tmp/"scene_metrics.csv",scenes);table(tmp/"coverage_metrics.csv",coverage)
        table(tmp/"window_sensitivity.csv",[r for r in metrics if r["method"] in ("B0","B1","B2","B3") or "_K" in r["method"]])
        table(tmp/"weight_ablation.csv",[r for r in metrics if r["method"] in ("B2","B3") or "_no_" in r["method"]])
        table(tmp/"motion_summary.csv",motion_summary(runs,ids))
        table(tmp/"motion_effects.csv",motion_effects(runs,detail))
        report=dict(status="completed",mode="stage6_final_test_summary",test_evaluated=True,
                    independent_test_sources=18,test_pairs=1296,neural_seeds=list(SEEDS),
                    correlation_runs=1,protocol_sha256=digest,dataset=index.identity(),code=code_identity(),
                    frozen_settings=protocol["settings"],correlation=protocol["correlation"],
                    primary_hypothesis=primary,secondary_effect=secondary,
                    primary_conclusion="supported" if primary["supports_original_h1"] else "not_supported",
                    inference_rule="Only original B3-B2 uses CI lower bound > 0. Other intervals descriptive, unadjusted; no multiplicity-based superiority claims.",
                    bootstrap="10000 paired resamples of 18 source deltas, seed 2026, percentile 2.5/97.5; average over training seeds before resampling",
                    metric_aggregation="Pixel counts pooled per source/variant/window; equal dirty-variant mean; macro over sources then mean over training seeds; NCC evaluated once.",
                    undefined_precision="Undefined if no predicted positives; source precision undefined if either variant undefined. Means ignore undefined values and count them.",
                    scope="Real source footage with simulated contamination and automatic masks. No physical-contamination claim.",
                    primary_metrics=[r for r in metrics if r["window"]=="primary" and r["method"] in MAIN],
                    run_sha256={str(s):sha256(d/"completed.json") for s,d in zip(SEEDS,runs)},
                    files_sha256={p.name:sha256(p) for p in tmp.iterdir()})
        write_json(tmp/"summary.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("primary_metrics","files_sha256")},indent=2))


class InferenceMethod:
    """Standalone deployed pipeline for honest, isolated latency measurements."""
    def __init__(self,name,model,device,motion,correlation):
        self.name,self.model,self.device=name,model,device
        self.history=deque(maxlen=5)
        self.ref=TemporalRefiner(5,motion) if name in ("B2","B3","B4","B4_AUX") else None
        self.ncc=CorrelationRefiner((correlation["window"],)) if name=="NCC" else None
        self.corr=correlation

    def step(self,rgb):
        if self.ncc is not None:
            return self.ncc.step(rgb)[self.corr["window"]]>=self.corr["threshold"]
        p=predict(self.model,[rgb],self.device)[0]
        if self.name=="B0":score=p
        elif self.name in ("B1","B1_AUX"):
            score=p.astype(np.float64)
            # Same chronological addition as temporal.accumulate (current first).
            for old in self.history:score+=old
            score/=len(self.history)+1
            self.history.append(p.copy())
        else:
            m=self.ref.step(rgb,p)
            if self.name in ("B4","B4_AUX"):score=refine_b4(m,1.)
            elif self.name=="B2":score=refine(m,.75,0.)[0]
            else:score=refine(m,.75,2.)[1]
        return score>=settings()[self.name][-1]


def synchronize(device):
    if device.type=="cuda":torch.cuda.synchronize(device)


def benchmark(a,index,old,protocol,digest):
    require(a.confirm_holdout,"Explicit --confirm-holdout required")
    require(not a.out.exists(),"Benchmark output exists")
    # Require all completed test runs. No latency-based selection.
    all_test=rows_for(index,"test");ids=expected_identities(all_test)
    for s in SEEDS:read_test_run(a.runs_dir/f"seed{s}",s,protocol,digest,ids)
    device=device_from(a.device)
    _,model,env=load_model(a,index,old,42,device)
    selected=first_sources(all_test)
    chosen=[rr for _,rr in sequences(all_test) if rr[0]["source_id"]==selected[rr[0]["scene"]]]
    require(len(chosen)==18,"Benchmark selection")
    motion=MotionConfig(**old["config"]["motion"])
    methods=("B0","B1","B2","B3","B4","NCC")
    times=[]
    # Load observations OUTSIDE timers. No disk, labels, display, or grid-search time.
    for no,rr in enumerate(chosen,1):
        imgs=[observed(index,r) for r in rr]
        for repeat in range(PLAN["benchmark_repeats"]):
            # Rotate execution order to mitigate systematic warm/thermal ordering.
            shift=(no+repeat)%len(methods)
            for name in methods[shift:]+methods[:shift]:
                pipe=InferenceMethod(name,model,device,motion,protocol["correlation"])
                for rgb in imgs[:12]:pipe.step(rgb)
                synchronize(device)
                for f,rgb in enumerate(imgs[12:],13):
                    synchronize(device);t=time.perf_counter_ns()
                    mask=pipe.step(rgb);synchronize(device)
                    elapsed=(time.perf_counter_ns()-t)/1e6
                    require(mask.shape==(256,384) and mask.dtype==np.bool_,"Invalid benchmark output")
                    times.append(dict(method=name,seed=0 if name=="NCC" else 42,source_id=rr[0]["source_id"],
                        scene=rr[0]["scene"],variant=rr[0]["variant"],repeat=repeat+1,frame=f,ms=elapsed))
        print(f"Benchmark {no}/18 {rr[0]['sequence_id']}",flush=True)
    summary=[]
    for m in methods:
        v=np.array([r["ms"] for r in times if r["method"]==m])
        require(len(v)==18*2*12 and np.isfinite(v).all() and (v>0).all(),"Incomplete timing")
        summary.append(dict(method=m,frames=len(v),mean_ms=float(v.mean()),sample_sd_ms=float(v.std(ddof=1)),
                            median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95)),fps_from_mean=float(1000/v.mean()),
                            trainable_parameters=0 if m=="NCC" else count_parameters(model)))
    with fresh_output(a.out) as tmp:
        table(tmp/"latency_frames.csv",times);table(tmp/"latency_summary.csv",summary)
        write_json(tmp/"summary.json",dict(status="completed",mode="stage6_isolated_latency",
            protocol_sha256=digest,code=code_identity(),environment=env,cpu=platform.processor(),
            torch_threads=torch.get_num_threads(),os_logical_cpus=os.cpu_count(),selected_sources=selected,
            batch_size=1,warmup_frames_per_sequence=12,measured_frames_per_method=432,repeats=2,
            scope="Decoded RGB through preprocessing, full FP32 network (if applicable), CPU/GPU transfer, temporal algorithm and binary threshold. No file IO, decoding, reference metrics or visualization. CUDA synchronized.",
            parameters=count_parameters(model),results=summary,
            files_sha256={p.name:sha256(p) for p in tmp.iterdir()}))
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("inspect","freeze","test","summarize","benchmark"):
        p=sub.add_parser(name)
        for arg,default in (("dataset","data/dataset_stage3"),("validation-report","data/validation_stage3.json"),
                            ("statistics-report","data/stage3_statistics/summary.json"),
                            ("stage4-dir","data/stage4"),("stage5-dir","data/stage5"),
                            ("stage51-dir","data/stage51"),("protocol-dir","data/stage6/protocol")):
            p.add_argument("--"+arg,type=Path,default=Path(default))
        if name in ("test","benchmark"):
            p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
            p.add_argument("--confirm-holdout",action="store_true")
        if name=="test":p.add_argument("--seed",type=int,required=True,choices=SEEDS)
        if name in ("summarize","benchmark"):
            p.add_argument("--runs-dir",type=Path,default=Path("data/stage6"))
        if name in ("test","summarize","benchmark"):p.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    index,old,frozen,env=audit(a,verbose=a.cmd=="inspect")
    if a.cmd=="inspect":return
    if a.cmd=="freeze":freeze(a,index,frozen,env);return
    protocol,digest=read_protocol(a,index,frozen,env)
    if a.cmd=="test":test_seed(a,index,old,protocol,digest)
    elif a.cmd=="summarize":summarize(a,index,protocol,digest)
    else:benchmark(a,index,old,protocol,digest)


if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:
        print("Interrupted. Completed output directories remain untouched.",file=sys.stderr);sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(1)
