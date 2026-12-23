"""Separate physical-contamination transfer check (no training/parameter selection).

Calibration defines a mask of repeatable observed change, not physical alpha.
Input PNG frames must come from the same camera mode and Stage-3 geometry.
Never put real sessions in the synthetic train/val/test data.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import math
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .common import read_csv,sha256,write_json,checked_id
from .baseline_data import require,SCENES,VARIANTS
from .stage5 import fresh_output,table,predict,summarize_counts
from .stage4 import device_from
from .temporal import TemporalRefiner,MotionConfig,refine
from .temporal51 import refine_b4
from .correlation6 import CorrelationRefiner
from . import stage6 as s
from . import stats6

CALIBRATION_RULE=dict(box_window=5,noise_quantile=.995,intensity_floor=3/255,
                      min_targets=3,target_agreement=2/3)
METHODS=("B0","B1","B2","B3","B4","B1_AUX","B4_AUX")


def rgb(path):
    with Image.open(path) as im:
        require(im.mode=="RGB" and im.size==(384,256),f"Expected 384x256 RGB PNG: {path}")
        return np.array(im,dtype=np.uint8,copy=True)


def difference(a,b):
    # RMS channel difference in decoded RGB, locally averaged over a 5x5 window.
    d=(a.astype(np.float64)-b.astype(np.float64))/255
    return np.sqrt(np.maximum(cv2.boxFilter(np.mean(d*d,axis=2),cv2.CV_64F,(5,5),normalize=True,
                         borderType=cv2.BORDER_REFLECT_101),0))


def calibration_mask(targets):
    votes=[];diagnostics=[]
    for a,b,c in targets:
        noise=difference(a,b)
        threshold=max(CALIBRATION_RULE["intensity_floor"],float(np.quantile(noise,.995)))
        # Require dirty vs BOTH repeat clean captures to exceed noise threshold.
        change=np.minimum(difference(a,c),difference(b,c))
        votes.append(change>threshold)
        diagnostics.append(dict(noise_threshold=threshold,clean_repeat_fpa=float((noise>threshold).mean()),
                                target_change_fraction=float(votes[-1].mean())))
    require(len(votes)>=3,"Need >=3 different textured calibration targets")
    support=np.sum(votes,axis=0)
    mask=support>=math.ceil(2*len(votes)/3)
    return mask,diagnostics,support/len(votes)


def path_from(manifest,value):
    p=Path(value)
    return p if p.is_absolute() else manifest.parent/p


def calibrate(a):
    rows=read_csv(a.manifest);groups=defaultdict(list)
    require(rows,"Empty calibration manifest")
    used=set()
    for r in rows:
        key=checked_id(r["calibration_id"]);checked_id(r["target_id"])
        paths=[path_from(a.manifest,r[k]) for k in ("clean_a","clean_b","dirty")]
        hashes=[sha256(p) for p in paths]
        require(len(set(hashes))==3 and not used.intersection(hashes),
                "Calibration photos must be separately captured; no repeated file bytes")
        used.update(hashes);groups[key].append((r,paths,hashes))
    with fresh_output(a.out) as tmp:
        report=[]
        for key,rr in sorted(groups.items()):
            require(len({r["target_id"] for r,_,_ in rr})==len(rr),"Repeated target ID")
            targets=[tuple(rgb(p) for p in paths) for _,paths,_ in rr]
            mask,diag,support=calibration_mask(targets)
            require(mask.any() and not mask.all(),f"Empty/full calibration mask {key}; redo acquisition")
            Image.fromarray(mask.astype(np.uint8)*255).save(tmp/f"{key}_mask.png")
            Image.fromarray(np.uint8(support*255)).save(tmp/f"{key}_agreement.png")
            canvas=Image.new("RGB",(4*192,len(rr)*150),(245,245,245));draw=ImageDraw.Draw(canvas)
            for i,(r,_,_) in enumerate(rr):
                draw.text((4,i*150+2),r["target_id"]+" / clean A / clean B / dirty / mask",fill="black")
                for j,img in enumerate([*targets[i],np.uint8(mask)*255]):
                    canvas.paste(Image.fromarray(img).convert("RGB").resize((192,128)),(j*192,i*150+18))
                report.append(dict(calibration_id=key,target_id=r["target_id"],
                                   clean_a_sha256=rr[i][2][0],clean_b_sha256=rr[i][2][1],dirty_sha256=rr[i][2][2],
                                   mask_fraction=float(mask.mean()),**diag[i]))
            canvas.save(tmp/f"{key}_preview.png")
        table(tmp/"calibration_diagnostics.csv",report)
        write_json(tmp/"calibration.json",dict(status="requires_visual_review",rule=CALIBRATION_RULE,
                 manifest_sha256=sha256(a.manifest),code_sha256=sha256(Path(__file__)),
                 files_sha256={p.name:sha256(p) for p in tmp.iterdir()}))
    print("Inspect every calibration preview and acquisition geometry BEFORE inference.")


def real_index(a):
    cal= s.load_json(a.calibration_dir/"calibration.json")
    require(cal["rule"]==CALIBRATION_RULE and cal["code_sha256"]==sha256(Path(__file__)) and
            cal["status"]=="requires_visual_review","Calibration protocol mismatch")
    for n,h in cal["files_sha256"].items():
        require(Path(n).name==n and sha256(a.calibration_dir/n)==h,"Changed calibration output")
    rows=read_csv(a.manifest);seen=set();by=defaultdict(set);hashes=set();cal_ids=set()
    records=[]
    for r in rows:
        sid=checked_id(r["session_id"]);v=r["variant"];scene=r["scene"]
        require(scene in SCENES and v in VARIANTS and r["reviewed"]=="yes" and
                r["fixed_geometry"]=="yes" and (sid,v) not in seen,
                "Invalid, unreviewed or duplicate real sequence")
        seen.add((sid,v));by[sid].add((v,scene))
        folder=path_from(a.manifest,r["frames_dir"])
        files=[folder/f"{f:04d}.png" for f in range(1,25)]
        require(set(folder.glob("*.png"))==set(files),"Exactly 24 numbered PNG frames required")
        frame_hashes=[sha256(p) for p in files]
        require(len(set(frame_hashes))==24 and not hashes.intersection(frame_hashes),"Repeated real frame")
        hashes.update(frame_hashes)
        if v=="clean":
            require(not r["calibration_id"],"Clean recording must not use a dirty mask")
            mp=None;mask=np.zeros((256,384),bool)
        else:
            c=checked_id(r["calibration_id"])
            require(c not in cal_ids and f"{c}_mask.png" in cal["files_sha256"],"Use independent calibrated field per dirty real clip")
            cal_ids.add(c);mp=a.calibration_dir/f"{c}_mask.png"
            with Image.open(mp) as im:
                require(im.mode=="L" and im.size==(384,256),"Invalid calibration mask geometry")
                x=np.array(im)
            require(((x==0)|(x==255)).all() and x.any() and not (x==255).all(),"Invalid calibration mask")
            mask=x==255
        records.append(dict(row=r,files=files,hashes=frame_hashes,mask=mask,mask_sha256=sha256(mp) if mp else None))
    require(len(by)>=3 and all({v for v,_ in vvs}==set(VARIANTS) and len({s for _,s in vvs})==1
                              for vvs in by.values()),"Need >=3 independent complete sessions, each clean/opaque/semi and same scene label")
    return records


def evaluate(a):
    require(a.confirm_real,"Confirm separately acquired real sessions and approved mask quality with --confirm-real")
    require(not a.out.exists(),"Real results output exists")
    ix,old,frozen,env=s.audit(a)
    protocol,digest=s.read_protocol(a,ix,frozen,env)
    records=real_index(a)
    device=device_from(a.device)
    config={k:s.settings()[k] for k in METHODS}
    seq=[];preview=[]
    first_session=min(x["row"]["session_id"] for x in records)
    # Lock manifest and every input hash before any model predicts.
    manifest_sha=sha256(a.manifest)
    input_identity=[dict(session_id=x["row"]["session_id"],variant=x["row"]["variant"],
                         frame_sha256=x["hashes"],mask_sha256=x["mask_sha256"]) for x in records]
    for seed in s.SEEDS:
        run,model,_=s.load_model(a,ix,old,seed,device)
        for rec in records:
            r=rec["row"];gt=rec["mask"]
            ref=TemporalRefiner(5,MotionConfig(**old["config"]["motion"]))
            nc=CorrelationRefiner((protocol["correlation"]["window"],)) if seed==42 else None
            acc={m:np.zeros((2,4),np.int64) for m in config}
            ca={"NCC":np.zeros((2,4),np.int64)}
            for i in range(0,24,run["config"]["batch_size"]):
                images=[]
                for p,h in zip(rec["files"][i:i+run["config"]["batch_size"]],rec["hashes"][i:i+run["config"]["batch_size"]]):
                    require(sha256(p)==h,"Real frame changed");images.append(rgb(p))
                for f,(image,p) in enumerate(zip(images,predict(model,images,device)),i+1):
                    m=ref.step(image,p);R,Q=refine(m,.75,2.);q4=refine_b4(m,1.)
                    maps=dict(B0=m.b0,B1=m.b1,B2=R,B3=Q,B4=q4,B1_AUX=m.b1,B4_AUX=q4)
                    s.accumulate_counts(acc,maps,gt,f,config)
                    if nc:
                        ss=nc.step(image)[protocol["correlation"]["window"]]
                        s.accumulate_counts(ca,{"NCC":ss},gt,f,s.corr_config(protocol["correlation"]))
                        if f==13 and r["session_id"]==first_session:
                            masks={m:maps[m]>=config[m][-1] for m in ("B0","B1","B2","B3","B4")}
                            masks["NCC"]=ss>=protocol["correlation"]["threshold"]
                            preview.append((dict(source_id=r["session_id"],variant=r["variant"],frame_index=f),image,gt,masks))
            row=dict(source_id=r["session_id"],scene=r["scene"],variant=r["variant"])
            seq.extend(s.count_records(acc,config,row,seed,384*256))
            if nc:seq.extend(s.count_records(ca,s.corr_config(protocol["correlation"]),row,0,384*256))
            print(f"REAL seed {seed}: {r['session_id']} / {r['variant']}",flush=True)
    require(sha256(a.manifest)==manifest_sha,"Real manifest changed during inference")
    src=summarize_counts(seq);avg=stats6.source_mean_rows(src);metrics,per=stats6.describe(src)
    with fresh_output(a.out) as tmp:
        table(tmp/"sequence_metrics.csv",seq);table(tmp/"source_metrics.csv",src)
        table(tmp/"source_seed_mean.csv",avg);table(tmp/"metrics.csv",metrics);table(tmp/"per_seed.csv",per)
        require(len(preview)==3,"Missing fixed real preview")
        preview.sort(key=lambda p:VARIANTS.index(p[0]["variant"]))
        s.render_preview(preview,tmp/"preview_real.png")
        write_json(tmp/"input_identity.json",input_identity)
        write_json(tmp/"summary.json",dict(status="completed",mode="separate_real_transfer_descriptive",
            independent_sessions=len({r["row"]["session_id"] for r in records}),pairs=len(records)*24,
            protocol_sha256=digest,manifest_sha256=manifest_sha,
            calibration_sha256=sha256(a.calibration_dir/"calibration.json"),
            code_sha256=sha256(Path(__file__)),environment=env,
            reference_definition="Repeatable observed change under fixed calibrated geometry; not physical alpha.",
            scope="Separate descriptive generalization experiment. No retuning, no pooling with synthetic data or confirmatory inference.",
            metrics=[r for r in metrics if r["window"]=="primary"],
            files_sha256={p.name:sha256(p) for p in tmp.iterdir()}))
    print("Separate real-data report saved.")


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("calibrate");p.add_argument("--manifest",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("evaluate")
    for arg,default in (("dataset","data/dataset_stage3"),("validation-report","data/validation_stage3.json"),
                        ("statistics-report","data/stage3_statistics/summary.json"),
                        ("stage4-dir","data/stage4"),("stage5-dir","data/stage5"),
                        ("stage51-dir","data/stage51"),("protocol-dir","data/stage6/protocol")):
        p.add_argument("--"+arg,type=Path,default=Path(default))
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--calibration-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--confirm-real",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=parser.parse_args()
    if a.cmd=="calibrate":calibrate(a)
    else:evaluate(a)


if __name__=="__main__":
    try:main()
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(1)
