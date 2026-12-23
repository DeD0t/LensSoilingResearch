"""Stage 4 CLI: inspect, smoke, train (with final validation), summarize. No test evaluation."""
from __future__ import annotations

import os
# Must be set before CUDA initialization for deterministic matrix products.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import json
import math
import platform
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import PIL
from PIL import Image, ImageDraw
import yaml
import torch
from torch.utils.data import DataLoader
from .common import read_csv,write_csv,write_json,sha256,stable_seed
from .baseline import LightUNet,count_parameters,segmentation_loss,SequenceMetrics,select_threshold,mean_defined
from .baseline_data import ResearchIndex,FrameDataset,require


def load_baseline_config(path):
    c=yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    required={"architecture","base_channels","seeds","epochs","patience","batch_size",
              "learning_rate","weight_decay","dice_epsilon","bce_weight","checkpoint_threshold",
              "threshold_grid","primary_first_frame","workers","cpu_threads","amp","deterministic"}
    require(isinstance(c,dict) and set(c)==required,"Invalid baseline configuration keys")
    require(c["architecture"]=="light_unet_v1" and c["base_channels"]==16,"Fixed architecture is light_unet_v1/16")
    require(c["seeds"]==[42,43,44] and c["primary_first_frame"]==13 and
            c["threshold_grid"]==[0.3,0.4,0.5,0.6,0.7] and c["checkpoint_threshold"]==0.5 and
            c["bce_weight"]==0.5 and c["dice_epsilon"]==1e-6 and c["deterministic"] is True,
            "Do not change the fixed Stage 1 protocol")
    for k in ("epochs","patience","batch_size","cpu_threads"):
        require(type(c[k]) is int and c[k]>0,f"Invalid {k}")
    require(type(c["workers"]) is int and c["workers"]>=0 and type(c["amp"]) is bool,"Invalid workers/AMP")
    for k in ("learning_rate","weight_decay"):
        require(isinstance(c[k],(int,float)) and math.isfinite(c[k]) and
                (c[k]>0 if k=="learning_rate" else c[k]>=0),f"Invalid {k}")
    return c


def device_from(name):
    if name=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your NVIDIA driver and CUDA-enabled PyTorch; no silent CPU fallback.")
    return torch.device(name)


def configure_runtime(c,seed,device):
    torch.set_num_threads(c["cpu_threads"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(c["deterministic"])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=c["deterministic"]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def environment(device,amp):
    return {"python":platform.python_version(),"platform":platform.platform(),"torch":str(torch.__version__),
            "numpy":np.__version__,"pillow":PIL.__version__,"cuda_runtime":torch.version.cuda,
            "cudnn":torch.backends.cudnn.version(),"device":device.type,
            "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
            "gpu_memory_bytes":torch.cuda.get_device_properties(device).total_memory if device.type=="cuda" else None,
            "amp_training":amp,"deterministic_algorithms":torch.are_deterministic_algorithms_enabled()}


def code_identity():
    return {f:sha256(Path(__file__).with_name(f)) for f in
            ("stage4.py","baseline.py","baseline_data.py")}


def make_loader(dataset,c,device,seed,shuffle):
    g=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=c["batch_size"],shuffle=shuffle,
                      num_workers=c["workers"],pin_memory=device.type=="cuda",
                      generator=g,drop_last=False)


def checked_finite(t,name):
    if not torch.isfinite(t).all().item():
        raise FloatingPointError(f"Non-finite {name}")


def train_epoch(model,loader,optimizer,scaler,c,device,amp,log=False):
    model.train()
    total=0.; count=0; skipped=0
    for step,(x,m,_) in enumerate(loader,1):
        x=x.to(device,non_blocking=True); m=m.to(device,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type,enabled=amp):
            z=model(x)
            loss=segmentation_loss(z,m,c["dice_epsilon"],c["bce_weight"])
        checked_finite(loss,"training loss")
        scaler.scale(loss).backward()
        # With AMP, GradScaler skips non-finite updates and reduces its scale.
        scale_before=scaler.get_scale()
        scaler.step(optimizer);scaler.update()
        if amp and scaler.get_scale()<scale_before:
            skipped+=1
        n=x.shape[0];total+=float(loss.detach().item())*n;count+=n
        if log and (step%200==0 or step==len(loader)):
            print(f"  batch {step}/{len(loader)} loss={total/count:.6f}",flush=True)
    require(count==len(loader.dataset),"Incomplete training epoch")
    require(skipped<len(loader),"Every AMP batch was skipped; training did not update weights")
    return total/count,skipped


@torch.inference_mode()
def evaluate(model,loader,c,device,thresholds,collect_preview=False):
    # Always FP32 inference, same network weights and evaluation mode for all future methods.
    model.eval()
    acc=SequenceMetrics(thresholds,c["primary_first_frame"])
    total=0.;count=0;preview={}
    ds=loader.dataset
    wanted=set(sorted({r["source_id"] for r in ds.rows})[:2]) if collect_preview else set()
    for x,m,ids in loader:
        x=x.to(device,non_blocking=True);m=m.to(device,non_blocking=True)
        z=model(x)
        checked_finite(z,"validation logits")
        p=z.float().sigmoid()
        loss=segmentation_loss(z,m,c["dice_epsilon"],c["bce_weight"])
        checked_finite(loss,"validation loss")
        rr=[ds.rows[int(i)] for i in ids.tolist()]
        acc.update(p,m,rr)
        n=x.shape[0];count+=n;total+=float(loss.item())*n
        if wanted:
            for j,r in enumerate(rr):
                if r["source_id"] in wanted and int(r["frame_index"])==c["primary_first_frame"]:
                    preview[(r["source_id"],r["variant"])]=(x[j].detach().cpu().numpy(),
                            m[j,0].detach().cpu().numpy(),p[j,0].detach().cpu().numpy())
    require(count==len(ds),"Incomplete validation pass")
    sequences,sources,summaries=acc.tables(expected_sources=len({r["source_id"] for r in ds.rows}))
    return total/count,sequences,sources,summaries,preview


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def atomic_checkpoint(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(value,temp)
    os.replace(temp,path)


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    write_json(temp,value)
    os.replace(temp,path)


def save_preview(path,examples,threshold):
    keys=sorted(examples,key=lambda k:(k[0],("clean","opaque","semi").index(k[1])))
    require(len(keys)>0,"No preview examples")
    w,h=256,170
    margin=10; step=h+32
    canvas=Image.new("RGB",(4*(w+margin)+margin,48+step*len(keys)),(245,245,245))
    d=ImageDraw.Draw(canvas)
    d.text((margin,5),f"Validation / frame 13 / threshold={threshold:.2f}",fill=(10,10,10))
    for j,label in enumerate(("Observed RGB","Reference mask","Predicted mask","Prediction overlay")):
        d.text((margin+j*(w+margin),26),label,fill=(10,10,10))
    for i,k in enumerate(keys):
        x,m,p=examples[k]
        rgb=np.rint(x.transpose(1,2,0)*255).astype(np.uint8)
        pred=(p>=threshold)
        overlay=rgb.copy()
        overlay[pred]=np.rint(.55*rgb[pred].astype(float)+.45*np.array([255,50,40])).astype(np.uint8)
        ims=[Image.fromarray(rgb),Image.fromarray((m*255).astype(np.uint8)),
             Image.fromarray(pred.astype(np.uint8)*255),Image.fromarray(overlay)]
        y=48+i*step
        d.text((margin,y),f"{k[0]} / {k[1]}",fill=(10,10,10))
        for j,im in enumerate(ims):
            # Masks use nearest; RGB preview is only a displayed copy, never training data.
            out=im.resize((w,h),Image.Resampling.NEAREST if j in (1,2) else Image.Resampling.BILINEAR)
            canvas.paste(out,(margin+j*(w+margin),y+18))
    canvas.save(path)


def finish_validation(model,loader,c,device,out,seed,best_epoch,dataset_identity,checkpoint_digest):
    if out.exists():
        raise FileExistsError(out)
    temp=Path(tempfile.mkdtemp(prefix=out.name+".tmp-",dir=out.parent))
    try:
        loss,seqs,sources,summaries,examples=evaluate(model,loader,c,device,c["threshold_grid"],True)
        best=select_threshold(summaries,c["checkpoint_threshold"])
        t=best["threshold"]
        chosen_all=next(r for r in summaries if r["threshold"]==t and r["window"]=="all")
        fixed=next(r for r in summaries if r["threshold"]==0.5 and r["window"]=="primary")
        fixed_all=next(r for r in summaries if r["threshold"]==0.5 and r["window"]=="all")
        write_csv(temp/"sequence_metrics.csv",seqs[0].keys(),seqs)
        write_csv(temp/"source_metrics.csv",sources[0].keys(),sources)
        write_csv(temp/"threshold_metrics.csv",summaries[0].keys(),summaries)
        report={"mode":"research_validation_only","method":"B0","seed":seed,"best_epoch":best_epoch,
                "checkpoint_sha256":checkpoint_digest,**dataset_identity,"validation_loss":loss,
                "selection_rule":"max mean source IoU on t=13..24; ties lower clean FPA, closest 0.5, lower threshold",
                "selected_threshold":t,"selected_primary":best,"selected_all_frames":chosen_all,
                "fixed_05_primary":fixed,"fixed_05_all_frames":fixed_all,
                "metric_definition":"Pool integer pixel confusion counts within each source/variant/window; mean of opaque and semi per source; macro over sources. Precision undefined if no predicted positives; source precision undefined if either variant undefined. FPA pooled on clean per source only.",
                "loss_definition":"Frame-count-weighted mean of mini-batch BCE+soft Dice loss; Dice computed within each batch.",
                "test_evaluated":False,"rows":len(loader.dataset),
                "table_sha256":{f:sha256(temp/f) for f in ("sequence_metrics.csv","source_metrics.csv","threshold_metrics.csv")}}
        write_json(temp/"baseline_metrics.json",report)
        save_preview(temp/"predictions_val.png",examples,t)
        temp.rename(out)
    except Exception:
        shutil.rmtree(temp,ignore_errors=True)
        raise
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    return report


def train(index,c,config_path,seed,out,device,resume=False):
    require(seed in c["seeds"],"Seed must be one of 42,43,44")
    configure_runtime(c,seed,device)
    amp=bool(c["amp"] and device.type=="cuda")
    env=environment(device,amp)
    model=LightUNet(c["base_channels"]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    identity={"format_version":1,"seed":seed,"dataset":index.identity(),"config":c,
              "config_sha256":sha256(Path(config_path)),"code_sha256":code_identity(),"environment":env,
              "parameters":count_parameters(model),"model":"LightUNet",
              "checkpoint_selection":"maximum validation source-macro IoU at threshold 0.5, t=13..24; earliest tie",
              "no_test_evaluation":True}
    out=Path(out)
    if resume:
        old=json.loads((out/"run.json").read_text(encoding="utf-8"))
        require(old==identity,"Resume refused: configuration, code, dataset, seed, or environment changed")
        if (out/"completed.json").exists():
            raise FileExistsError("Run already completed; use summarize, or choose a new output")
        if (out/"validation").exists():
            # Final validation is committed atomically. Recover a completion marker only after identity checks.
            rep=json.loads((out/"validation"/"baseline_metrics.json").read_text(encoding="utf-8"))
            require(rep["checkpoint_sha256"]==sha256(out/"best.pt") and
                    all(rep[k]==v for k,v in index.identity().items()),"Existing validation/checkpoint mismatch")
            atomic_json(out/"completed.json",{"status":"completed","checkpoint_sha256":rep["checkpoint_sha256"],
                                             "validation_sha256":sha256(out/"validation"/"baseline_metrics.json")})
            print("Completed validation recovered; no re-training.")
            return
        if (out/"last.pt").exists():
            st=torch.load(out/"last.pt",map_location="cpu",weights_only=True)
            require(st["identity"]==identity,"Checkpoint identity does not match run")
            model.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            scaler.load_state_dict(st["scaler"])
            history=st["history"]; best_epoch=st["best_epoch"]; best_score=st["best_score"]
            best_weights=st["best_model"]; start=st["epoch"]+1
            print(f"Resuming at epoch {start} from completed epoch {st['epoch']}",flush=True)
        else:
            history=[];best_epoch=0;best_score=-1.;best_weights=None;start=1
    else:
        if out.exists():raise FileExistsError(f"Output exists: {out}; choose a fresh path or use --resume")
        out.mkdir(parents=True)
        write_json(out/"run.json",identity)
        shutil.copyfile(config_path,out/"baseline.yaml")
        history=[];best_epoch=0;best_score=-1.;best_weights=None;start=1

    train_set=FrameDataset(index,"train")
    val_set=FrameDataset(index,"val")
    val_loader=make_loader(val_set,c,device,seed,False)
    print(f"Model: {identity['parameters']} trainable parameters; {device.type}; AMP training={amp}",flush=True)
    for epoch in range(start,c["epochs"]+1):
        if best_epoch and epoch-1-best_epoch>=c["patience"]:
            break
        # The sampler and stochastic numerical state depend on epoch, enabling epoch-boundary resume.
        configure_runtime(c,seed+epoch,device)
        loader=make_loader(train_set,c,device,stable_seed("stage4-shuffle",seed,epoch) % (2**63),True)
        print(f"Seed {seed} epoch {epoch}/{c['epochs']}",flush=True)
        tic=time.perf_counter()
        train_loss,amp_skipped=train_epoch(model,loader,optimizer,scaler,c,device,amp,True)
        val_loss,_,_,sums,_=evaluate(model,val_loader,c,device,[c["checkpoint_threshold"]])
        primary=next(a for a in sums if a["window"]=="primary")
        score=primary["iou"]
        if score>best_score:  # exactly equal scores retain earliest checkpoint
            best_score,best_epoch,best_weights=score,epoch,cpu_state(model)
        record={"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,
                "val_iou_primary":score,"val_dice_primary":primary["dice"],
                "val_precision_primary":primary["precision"],"val_recall_primary":primary["recall"],
                "val_clean_fpa_primary":primary["fpa"],"best_epoch":best_epoch,
                "epoch_seconds":time.perf_counter()-tic,"amp_skipped_batches":amp_skipped}
        history.append(record)
        state={"identity":identity,"epoch":epoch,"model":cpu_state(model),
               "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
               "best_model":best_weights,"best_epoch":best_epoch,"best_score":best_score,"history":history}
        atomic_checkpoint(out/"last.pt",state)
        write_csv(out/"history.csv",history[0].keys(),history)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
              f"val_IoU={score:.6f} clean_FPA={primary['fpa']:.6f} best_epoch={best_epoch}",flush=True)
        if epoch-best_epoch>=c["patience"]:
            print("Early stopping by validation IoU.",flush=True)
            break
    require(best_weights is not None and history,"No completed training epoch")
    write_csv(out/"history.csv",history[0].keys(),history)
    model.load_state_dict(best_weights)
    # best.pt is a weights-only-compatible portable dict for the future temporal experiment.
    atomic_checkpoint(out/"best.pt",{"format_version":1,"architecture":"light_unet_v1",
                       "base_channels":c["base_channels"],"seed":seed,"epoch":best_epoch,
                       "dataset":index.identity(),"state_dict":best_weights,"config":c})
    digest=sha256(out/"best.pt")
    finish_validation(model,val_loader,c,device,out/"validation",seed,best_epoch,index.identity(),digest)
    atomic_json(out/"completed.json",{"status":"completed","checkpoint_sha256":digest,
                 "validation_sha256":sha256(out/"validation"/"baseline_metrics.json")})


def load_trained_baseline(checkpoint_path,device):
    """Reusable inference loader for Stage 5+, only load trusted own checkpoints."""
    ck=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    require(ck["format_version"]==1 and ck["architecture"]=="light_unet_v1","Unsupported checkpoint")
    model=LightUNet(ck["base_channels"])
    model.load_state_dict(ck["state_dict"],strict=True)
    model.to(device).eval()
    return model,ck


def summarize(run_paths,out):
    out=Path(out)
    require(len(run_paths)==3,"Exactly three completed seeds 42,43,44 are required")
    reports=[]; identities=[]; source_tables=[]
    for p in map(Path,run_paths):
        run=json.loads((p/"run.json").read_text(encoding="utf-8"))
        completed=json.loads((p/"completed.json").read_text(encoding="utf-8"))
        report_file=p/"validation"/"baseline_metrics.json"
        rep=json.loads(report_file.read_text(encoding="utf-8"))
        require(completed["status"]=="completed" and sha256(p/"best.pt")==completed["checkpoint_sha256"]==rep["checkpoint_sha256"] and
                sha256(report_file)==completed["validation_sha256"],"Incomplete or changed run")
        require(rep["mode"]=="research_validation_only" and rep["test_evaluated"] is False and rep["seed"]==run["seed"] and
                all(rep[k]==v for k,v in run["dataset"].items()),"Invalid baseline report")
        for table,digest in rep["table_sha256"].items():
            require(table in ("sequence_metrics.csv","source_metrics.csv","threshold_metrics.csv") and sha256(p/"validation"/table)==digest,"Changed validation table")
        reports.append(rep); identities.append(run)
        source_tables.append(read_csv(p/"validation"/"source_metrics.csv"))
    require({r["seed"] for r in reports}=={42,43,44},"Missing/duplicate seed")
    for k in ("dataset","config_sha256","code_sha256","environment"):
        require(all(r[k]==identities[0][k] for r in identities),f"Runs use different {k}")
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for rep in sorted(reports,key=lambda r:r["seed"]):
        for key in ("fixed_05_primary","fixed_05_all_frames","selected_primary","selected_all_frames"):
            a=rep[key]
            rows.append(dict(seed=rep["seed"],best_epoch=rep["best_epoch"],evaluation=key,
                             threshold=a["threshold"],**{k:a[k] for k in ("iou","dice","precision","recall","fpa")}))
    write_csv(out/"per_seed.csv",rows[0].keys(),rows)
    agg=[]
    for kind in ("fixed_05_primary","fixed_05_all_frames","selected_primary","selected_all_frames"):
        sub=[r for r in rows if r["evaluation"]==kind]
        for k in ("iou","dice","precision","recall","fpa"):
            agg.append({"evaluation":kind,"metric":k,**mean_defined(r[k] for r in sub)})
    write_csv(out/"seed_statistics.csv",agg[0].keys(),agg)
    # Average fixed-0.5 primary per-source IoU across seeds, preserving the independent source as unit.
    by={}
    for table in source_tables:
        seen=set()
        for r in table:
            if r["window"]=="primary" and float(r["threshold"])==0.5:
                sid=r["source_id"];require(sid not in seen,"Duplicate source metric");seen.add(sid)
                by.setdefault(sid,[]).append(float(r["iou"]))
        require(len(seen)==18,"Unexpected validation sources")
    require(len(by)==18 and all(len(v)==3 for v in by.values()),"Source correspondence across seeds failed")
    write_csv(out/"source_iou_seed_mean.csv",("source_id","iou_mean_across_seeds"),
              [{"source_id":k,"iou_mean_across_seeds":statistics.mean(v)} for k,v in sorted(by.items())])
    report={"mode":"research_validation_only","method":"B0","test_evaluated":False,
            "seeds":[42,43,44],"dataset":identities[0]["dataset"],
            "statistics":agg,"note":"Sample SD across three training seeds, not confidence interval across independent scenes. Preliminary validation only; test stays untouched."}
    write_json(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)


def smoke(device,c):
    # Explicitly technical, never use as a reported research result.
    configure_runtime(c,42,device)
    model=LightUNet(c["base_channels"]).to(device)
    amp=bool(c["amp"] and device.type=="cuda")
    batch=c["batch_size"] if device.type=="cuda" else 1
    x=torch.rand(batch,3,256,384,device=device)
    m=torch.zeros(batch,1,256,384,device=device)
    m[:,:,40:100,100:170]=1
    opt=torch.optim.AdamW(model.parameters(),lr=c["learning_rate"],weight_decay=c["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    # The first AMP scaler step may legitimately overflow; require a successful update.
    for attempt in range(1,9):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type,enabled=amp):
            z=model(x)
            require(z.shape==m.shape,"Incorrect output dimensions")
            loss=segmentation_loss(z,m,c["dice_epsilon"],c["bce_weight"])
        checked_finite(loss,"smoke loss")
        scaler.scale(loss).backward()
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        if not amp or scaler.get_scale()>=before:
            break
    else:
        raise RuntimeError("AMP smoke failed to perform an optimizer update")
    print(json.dumps({"mode":"technical_smoke_only","device":str(device),"parameters":count_parameters(model),
                      "output_shape":list(z.shape),"amp":amp,"attempts":attempt,
                      "forward_backward_optimizer":"passed",
                      "note":"Random fixture tensors, not validation or test performance."},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("inspect","train"):
        p=sub.add_parser(name)
        p.add_argument("--dataset",type=Path,default=Path("data/dataset_stage3"))
        p.add_argument("--validation-report",type=Path,default=Path("data/validation_stage3.json"))
        p.add_argument("--statistics-report",type=Path,default=Path("data/stage3_statistics/summary.json"))
        p.add_argument("--config",type=Path,default=Path("configs/baseline.yaml"))
        if name=="train":
            p.add_argument("--seed",type=int,required=True,choices=(42,43,44))
            p.add_argument("--out",type=Path,required=True)
            p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
            p.add_argument("--resume",action="store_true")
    p=sub.add_parser("smoke");p.add_argument("--device",choices=("cuda","cpu"),default="cpu");p.add_argument("--config",type=Path,default=Path("configs/baseline.yaml"))
    p=sub.add_parser("summarize");p.add_argument("--runs",nargs=3,type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if a.cmd=="smoke":
        smoke(device_from(a.device),load_baseline_config(a.config));return
    if a.cmd=="summarize":
        summarize(a.runs,a.out);return
    cfg=load_baseline_config(a.config)
    index=ResearchIndex(a.dataset,a.validation_report,a.statistics_report)
    index.verify_train_val_files()
    if a.cmd=="inspect":
        print(json.dumps({"status":"passed","train_pairs":len(index.rows["train"]),"val_pairs":len(index.rows["val"]),
                          "test_pixels_opened":False,"config":cfg,**index.identity()},indent=2))
    else:
        train(index,cfg,a.config,a.seed,a.out,device_from(a.device),a.resume)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Resume from last completed epoch using the same command with --resume.",file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr)
        sys.exit(1)
