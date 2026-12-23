"""External photographs: independent still-image B0 transfer, or preparation of true bursts.
Never infer temporal performance from unrelated photographs. No retraining or tuning.
"""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from collections import defaultdict
import hashlib
import json
import io
from pathlib import Path
import statistics
import sys
import cv2
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageCms
from .common import read_csv,write_csv,sha256,write_json,checked_id
from .baseline_data import require
from .baseline import metrics_from_counts,mean_defined
from .stage4 import device_from
from .stage5 import SEEDS,fresh_output,predict,table,load_json
from . import stage6 as s

SIZE=(384,256)
EXTS={".jpg",".jpeg",".png"}
VARIANTS=("clean","opaque","semi")
KINDS=(*VARIANTS,"unknown")
PROTOCOL_SHA="b21e67baa3247b0b27381026fac85a94b66cf04e24d674401938544d4aa169eb"
TEST_SUMMARY_SHA="cd85d6edd99cc897efdf8be9c0c5d690af14943c65f0ce29109bccc18b8a08cb"
GEOMETRY="EXIF transpose, RGB8 SDR, embedded ICC to sRGB when present, aspect-preserving centered crop to 384x256 using Pillow LANCZOS"
METRICS=("iou","dice","precision","recall","fpa")
LABEL_FIELDS=("photo_id","group_id","variant","mask_path","reviewed","mask_origin")


def self_hash():return sha256(Path(__file__))


def image_files(root,recursive=True):
    require(root.is_dir(),f"Input directory missing: {root}")
    it=root.rglob("*") if recursive else root.iterdir()
    files=sorted((p for p in it if p.is_file() and p.suffix.lower() in EXTS),
                 key=lambda p:p.relative_to(root).as_posix().casefold())
    require(files,"No JPG/JPEG/PNG files")
    unsupported=[p for p in root.rglob("*") if p.is_file() and
                 p.suffix.lower() in {".heic",".heif",".avif",".tif",".tiff",".dng",".raw",".webp",".bmp",".gif"}]
    require(not unsupported,f"Convert unsupported input to SDR RGB JPEG/PNG first: {unsupported[0] if unsupported else ''}")
    return files


def normalize(path):
    """Geometry mirrors training crop policy, with Pillow implementation for stills."""
    with Image.open(path) as im:
        require(im.format in ("JPEG","PNG"),f"Not a JPEG or PNG: {path}")
        require(not getattr(im,"is_animated",False),f"Animated image is not a still: {path}")
        orient=int(im.getexif().get(274,1))
        require(im.mode in ("RGB","L","RGBA","LA"),f"Expected 8-bit RGB/grayscale SDR: {path}")
        if im.mode in ("RGBA","LA"):
            require(im.getchannel("A").getextrema()==(255,255),f"Transparent image not allowed: {path}")
        icc=im.info.get("icc_profile")
        im=ImageOps.exif_transpose(im)
        if icc:
            try:
                # Strip fully opaque alpha before converting the source profile.
                if im.mode=="RGBA":im=im.convert("RGB")
                elif im.mode=="LA":im=im.convert("L")
                im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                     ImageCms.createProfile("sRGB"),outputMode="RGB")
            except Exception as e:
                raise ValueError(f"Cannot convert embedded ICC to sRGB: {path}; export SDR sRGB first") from e
            color="icc_converted_to_srgb"
        else:
            im=im.convert("RGB");color="assumed_srgb_no_icc"
        w,h=im.size
        require(w>=SIZE[0] and h>=SIZE[1],f"Image too small after orientation: {path}")
        # Pillow fit uses centered crop preserving aspect ratio, with no geometric stretching.
        out=ImageOps.fit(im,SIZE,Image.Resampling.LANCZOS,centering=(.5,.5))
        rgb=np.array(out,dtype=np.uint8,copy=True)
        return rgb,dict(oriented_width=w,oriented_height=h,exif_orientation=orient,color_handling=color)


def normalized_digest(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def save_normalized(src,dst,seen):
    h=sha256(src)
    rgb,meta=normalize(src)
    require(sha256(src)==h,f"Original changed while reading: {src}")
    ph=normalized_digest(rgb)
    require(h not in seen[0] and ph not in seen[1],f"Duplicate original or normalized photograph: {src}")
    seen[0].add(h);seen[1].add(ph)
    dst.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(dst)
    return dict(original_sha256=h,normalized_pixel_sha256=ph,image_sha256=sha256(dst),**meta)


def prepare(a):
    files=image_files(a.input)
    require(not a.out.exists(),"Preparation output exists; use a new directory")
    rows=[];labels=[];seen=(set(),set())
    with fresh_output(a.out) as tmp:
        for i,p in enumerate(files,1):
            rel=p.relative_to(a.input)
            hint=rel.parts[0].lower() if len(rel.parts)>1 else "unknown"
            hint=hint if hint in KINDS else "unknown"
            pid=f"photo_{i:04d}";dst=tmp/"images"/f"{pid}.png"
            meta=save_normalized(p,dst,seen)
            rows.append(dict(photo_id=pid,original_relative_path=rel.as_posix(),variant_hint=hint,
                image_path=f"images/{pid}.png",**meta))
            labels.append(dict(photo_id=pid,group_id="",variant=hint,
                mask_path="" if hint in ("clean","unknown") else f"masks/{pid}.png",
                reviewed="no",mask_origin="" if hint in ("clean","unknown") else "manual"))
        table(tmp/"photos.csv",rows)
        write_csv(tmp/"labels_template.csv",LABEL_FIELDS,labels)
        write_json(tmp/"prepared.json",dict(status="prepared",mode="real_stills_or_calibration",
            photos=len(rows),geometry=GEOMETRY,code_sha256=self_hash(),
            manifest_sha256=sha256(tmp/"photos.csv"),
            note="Folder names are hints only. No ground truth from prediction."))
    print(f"Prepared {len(rows)} photographs: {a.out}")


def load_rgb(p,digest=None):
    if digest is not None:require(sha256(p)==digest,f"Changed normalized file: {p}")
    with Image.open(p) as im:
        require(im.format=="PNG" and im.mode=="RGB" and im.size==SIZE,f"Invalid normalized photo: {p}")
        return np.array(im,dtype=np.uint8,copy=True)


def read_prepared(root):
    rep=load_json(root/"prepared.json")
    require(rep["status"]=="prepared" and rep["mode"]=="real_stills_or_calibration" and
            rep["geometry"]==GEOMETRY and rep["code_sha256"]==self_hash() and
            sha256(root/"photos.csv")==rep["manifest_sha256"],"Preparation report changed or incompatible")
    rows=read_csv(root/"photos.csv")
    require(rows and len(rows)==rep["photos"],"Incomplete manifest")
    ids=set();hashes=set()
    for r in rows:
        pid=checked_id(r["photo_id"])
        require(pid not in ids and r["image_path"]==f"images/{pid}.png" and
                r["variant_hint"] in KINDS,"Invalid photo identity")
        ids.add(pid)
        arr=load_rgb(root/r["image_path"],r["image_sha256"])
        digest=normalized_digest(arr)
        require(digest==r["normalized_pixel_sha256"] and digest not in hashes,"Changed or duplicate pixels")
        hashes.add(digest)
    return rows,rep


def read_mask(path):
    with Image.open(path) as im:
        require(im.format=="PNG" and im.size==SIZE and im.mode in ("1","L","RGB"),
                f"Reference must be binary 384x256 PNG: {path}")
        x=np.array(im)
    if x.ndim==3:
        require(np.array_equal(x[:,:,0],x[:,:,1]) and np.array_equal(x[:,:,1],x[:,:,2]),"RGB mask channels must be equal")
        x=x[:,:,0]
    if x.dtype==np.bool_:return x
    require(((x==0)|(x==255)).all(),f"Mask pixels must be exactly 0 or 255: {path}")
    return x==255


def load_labels(path,rows):
    """The user approves external labels before prediction. Unknown rows stay unscored."""
    entries=read_csv(path)
    require(len(entries)==len(rows) and {r["photo_id"] for r in entries}=={r["photo_id"] for r in rows},
            "Labels must include every photo exactly once")
    result={};paths=set();fields={}
    for r in entries:
        pid=r["photo_id"];v=r["variant"]
        require(v in KINDS,"Invalid variant: clean/opaque/semi/unknown only")
        if v=="unknown":
            require(not r["mask_path"] and not r["mask_origin"],"Unknown photo cannot have scored mask")
            continue
        require(r["reviewed"]=="yes",f"Approve verified label/mask before inference: {pid}")
        group=checked_id(r["group_id"])
        if v=="clean":
            require(not r["mask_path"] and not r["mask_origin"],"Verified clean photos have implicit empty reference")
            mask=np.zeros((SIZE[1],SIZE[0]),bool);digest=None;origin="reviewed_clean"
        else:
            require(r["mask_origin"] in ("manual","calibration"),"Declare manual/calibration mask origin")
            require(r["mask_path"],f"Missing dirty reference mask: {pid}")
            mp=Path(r["mask_path"]);mp=mp if mp.is_absolute() else path.parent/mp
            # Reuse of a calibrated mask may be legitimate for same fixed field within a group.
            # Do not silently duplicate the same mask across independent groups.
            key=str(mp.resolve())
            for q in paths:
                if q[0]==key:require(q[1]==group and q[2]==v and r["mask_origin"]=="calibration",
                                    "Reused reference requires the same calibrated group/variant")
            paths.add((key,group,v))
            digest=sha256(mp);mask=read_mask(mp);origin=r["mask_origin"]
            require(mask.any() and not mask.all(),f"Dirty local mask must be nonempty and not full: {pid}")
            field=normalized_digest(mask.astype(np.uint8))
            if field in fields:
                require(fields[field]==(group,v,"calibration") and origin=="calibration",
                        "Identical reference pixels must not be used across independent groups or manual photos")
            fields[field]=(group,v,origin)
            require(sha256(mp)==digest,"Reference changed while reading")
        result[pid]=dict(group_id=group,variant=v,mask=mask,mask_sha256=digest,mask_origin=origin)
    require(result,"No approved references; omit --labels for qualitative mode")
    return result


def confusion(pred,gt):
    require(pred.shape==gt.shape and pred.dtype==np.bool_ and gt.dtype==np.bool_,"Invalid binary maps")
    return tuple(int(np.count_nonzero(m)) for m in (pred & gt,pred & ~gt,~pred & gt,~pred & ~gt))


def summaries(metrics):
    """Pooled pixels per group/variant, then group macro; seeds not independent samples."""
    pool=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    ns=defaultdict(int)
    for r in metrics:
        key=(r["seed"],r["group_id"],r["variant"])
        pool[key]+=np.array([r[k] for k in ("tp","fp","fn","tn")],np.int64);ns[key]+=1
    group=[]
    for (seed,g,v),c in sorted(pool.items()):
        tp,fp,fn,tn=map(int,c)
        group.append(dict(seed=seed,group_id=g,variant=v,photos=ns[(seed,g,v)],
            tp=tp,fp=fp,fn=fn,tn=tn,**metrics_from_counts(tp,fp,fn,tn,v)))
    per=[]
    for seed in SEEDS:
        rr=[r for r in group if r["seed"]==seed]
        # Report each variant separately, and dirty macro with equal available variant weights
        # inside each group, then equal group weights.
        for v in VARIANTS:
            rows=[r for r in rr if r["variant"]==v]
            if rows:
                per.append(describe_groups(seed,v,rows,sum(r["photos"] for r in rows)))
        dirty=defaultdict(list)
        for r in rr:
            if r["variant"]!="clean":dirty[r["group_id"]].append(r)
        if dirty:
            ds=[]
            for g,rs in sorted(dirty.items()):
                d={k:statistics.mean(r[k] for r in rs) if all(r[k] is not None for r in rs) else None for k in METRICS}
                ds.append(dict(group_id=g,**d))
            per.append(describe_groups(seed,"dirty_all",ds,sum(r["photos"] for r in rr if r["variant"]!="clean")))
    overall=[]
    for v in (*VARIANTS,"dirty_all"):
        rr=[r for r in per if r["variant"]==v]
        if not rr:continue
        require(len(rr)==3 and len({r["groups"] for r in rr})==1 and len({r["photos"] for r in rr})==1,"Inconsistent seeds")
        item=dict(method="B0",threshold=.6,variant=v,groups=rr[0]["groups"],photos=rr[0]["photos"],seeds=3)
        for k in METRICS:
            z=mean_defined(r[k] for r in rr)
            item[k]=z["mean"];item[k+"_seed_sd"]=z["sample_sd"]
            item[k+"_defined_seeds"]=z["defined"];item[k+"_undefined_group_seed_units"]=sum(r[k+"_undefined_groups"] for r in rr)
        overall.append(item)
    return group,per,overall


def describe_groups(seed,v,rows,photos):
    item=dict(seed=seed,method="B0",threshold=.6,variant=v,groups=len(rows),photos=photos)
    for k in METRICS:
        z=mean_defined(r[k] for r in rows)
        item[k]=z["mean"];item[k+"_group_sd"]=z["sample_sd"];item[k+"_undefined_groups"]=z["undefined"]
    return item


def overlay(rgb,mask,color=(255,48,48)):
    out=rgb.copy()
    out[mask]=np.round(.55*rgb[mask]+.45*np.asarray(color)).astype(np.uint8)
    return Image.fromarray(out)


def preview(rgb,masks,gt,out,pid):
    panels=[("Observed",Image.fromarray(rgb))]
    if gt is not None:panels.append(("Reference",overlay(rgb,gt,(40,220,90))))
    panels.extend((f"Seed {seed} (0.6)",overlay(rgb,m)) for seed,m in masks)
    w,h=256,171;canvas=Image.new("RGB",(len(panels)*w, h+48),(245,245,245))
    d=ImageDraw.Draw(canvas);d.text((5,5),pid,fill="black")
    for j,(label,im) in enumerate(panels):
        d.text((j*w+5,23),label,fill="black")
        canvas.paste(im.resize((w,h),Image.Resampling.BILINEAR),(j*w,44))
    canvas.save(out)


def prior(a):
    ix,old,frozen,env=s.audit(a)
    protocol,digest=s.read_protocol(a,ix,frozen,env)
    require(digest==PROTOCOL_SHA,"The previously checked Stage-6 protocol differs")
    sp=a.main_summary
    require(sha256(sp)==TEST_SUMMARY_SHA,"The previously checked Stage-6 result differs")
    sr=load_json(sp)
    require(sr["status"]=="completed" and sr["test_evaluated"] is True and
            sr["protocol_sha256"]==digest and sr["dataset"]==ix.identity(),"Stage-6 summary identity mismatch")
    require(protocol["settings"]["B0"]==[0.,0.,.6],"Wrong frozen B0 threshold")
    return ix,old,protocol,digest,env


def evaluate(a):
    require(a.confirm_independent,"Use --confirm-independent only after reviewing independence/rights; approve references before predictions")
    require(not a.out.exists(),"Output exists, preserve previous results")
    rows,prep=read_prepared(a.prepared)
    labels_digest=sha256(a.labels) if a.labels else None
    labels=load_labels(a.labels,rows) if a.labels else {}
    if labels_digest is not None:require(sha256(a.labels)==labels_digest,"Labels changed while reading")
    ix,old,protocol,digest,env=prior(a)
    device=device_from(a.device)
    predrows=[];metrics=[]
    with fresh_output(a.out) as tmp:
        for seed in SEEDS:
            _,model,_=s.load_model(a,ix,old,seed,device)
            mdir=tmp/"masks"/f"seed{seed}";mdir.mkdir(parents=True)
            for i,r in enumerate(rows,1):
                pid=r["photo_id"];rgb=load_rgb(a.prepared/r["image_path"],r["image_sha256"])
                prob=predict(model,[rgb],device)[0]
                require(prob.shape==(SIZE[1],SIZE[0]) and np.isfinite(prob).all(),"Invalid network probability")
                pred=prob>=.6
                Image.fromarray(pred.astype(np.uint8)*255).save(mdir/f"{pid}.png")
                predrows.append(dict(photo_id=pid,seed=seed,method="B0",threshold=.6,
                    variant_hint=r["variant_hint"],predicted_pixels=int(pred.sum()),pixels=pred.size,
                    predicted_fraction=float(pred.mean()),has_reference=pid in labels))
                if pid in labels:
                    z=labels[pid];tp,fp,fn,tn=confusion(pred,z["mask"])
                    metrics.append(dict(photo_id=pid,seed=seed,method="B0",threshold=.6,
                        group_id=z["group_id"],variant=z["variant"],mask_origin=z["mask_origin"],
                        tp=tp,fp=fp,fn=fn,tn=tn,**metrics_from_counts(tp,fp,fn,tn,z["variant"])))
                print(f"PHOTO seed {seed}: {i}/{len(rows)} {pid}",flush=True)
            del model
        if labels_digest is not None:require(sha256(a.labels)==labels_digest,"Labels changed during inference")
        table(tmp/"predictions.csv",predrows)
        table(tmp/"photo_index.csv",rows)
        (tmp/"previews").mkdir()
        for r in rows:
            pid=r["photo_id"];rgb=load_rgb(a.prepared/r["image_path"],r["image_sha256"])
            masks=[(seed,read_mask(tmp/"masks"/f"seed{seed}"/f"{pid}.png")) for seed in SEEDS]
            preview(rgb,masks,labels[pid]["mask"] if pid in labels else None,tmp/"previews"/f"{pid}.png",pid)
        report=[]
        if labels:
            gd,per,report=summaries(metrics)
            table(tmp/"per_image_metrics.csv",metrics);table(tmp/"group_variant_metrics.csv",gd)
            table(tmp/"per_seed_metrics.csv",per);table(tmp/"summary_metrics.csv",report)
            (tmp/"references").mkdir()
            for pid,z in labels.items():Image.fromarray(z["mask"].astype(np.uint8)*255).save(tmp/"references"/f"{pid}.png")
        identity=[dict(photo_id=r["photo_id"],original_sha256=r["original_sha256"],
            normalized_sha256=r["image_sha256"],reference_sha256=labels.get(r["photo_id"],{}).get("mask_sha256"),
            group_id=labels.get(r["photo_id"],{}).get("group_id"),
            variant=labels.get(r["photo_id"],{}).get("variant"),
            mask_origin=labels.get(r["photo_id"],{}).get("mask_origin")) for r in rows]
        write_json(tmp/"input_identity.json",identity)
        write_json(tmp/"summary.json",dict(status="completed",mode="real_still_B0_transfer",
            scope="Single-image B0 only; no temporal B1-B4 or NCC conclusions. Separate descriptive external check.",
            geometry=GEOMETRY,threshold=.6,seeds=list(SEEDS),photos=len(rows),
            scored_photos=len(labels),scored_groups=len({z["group_id"] for z in labels.values()}),
            prediction_rows=len(predrows),protocol_sha256=digest,main_summary_sha256=TEST_SUMMARY_SHA,
            prepared_sha256=sha256(a.prepared/"prepared.json"),labels_sha256=labels_digest,
            dataset=ix.identity(),checkpoints=protocol["checkpoints"],environment=env,code_sha256=self_hash(),
            metrics=report,note="Predicted fraction is area, not accuracy or physical severity. No masks = no quality metrics. No inference on primary hypothesis.",
            files_sha256={p.relative_to(tmp).as_posix():sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()}))
    print(f"Completed real still-image check: {a.out}")


def prepare_bursts(a):
    """Only real complete sets: 24 chronological frames per variant/session."""
    require(a.input.is_dir() and not a.out.exists(),"Missing burst input or output exists")
    sessions=sorted(p for p in a.input.iterdir() if p.is_dir())
    require(len(sessions)>=3,"Need >=3 independent sessions for existing real-sequence evaluator")
    records=[];rows=[];seen=(set(),set())
    with fresh_output(a.out) as tmp:
        for folder in sessions:
            sid=checked_id(folder.name)
            require({p.name for p in folder.iterdir() if p.is_dir()}==set(VARIANTS),"Every session requires clean/opaque/semi directories")
            geom=set()
            for v in VARIANTS:
                imgs=image_files(folder/v,recursive=False)
                require(len(imgs)==24 and {p.stem for p in imgs}=={f"{n:04d}" for n in range(1,25)},
                        f"Expected genuine chronological 0001..0024 JPEG/PNG: {folder/v}")
                target=f"frames/{sid}_{v}"
                for n,p in enumerate(sorted(imgs,key=lambda f:f.stem),1):
                    meta=save_normalized(p,tmp/target/f"{n:04d}.png",seen)
                    geom.add((meta["oriented_width"],meta["oriented_height"],meta["exif_orientation"]))
                    rows.append(dict(session_id=sid,variant=v,frame=n,original_relative_path=p.relative_to(a.input).as_posix(),
                        frame_path=f"{target}/{n:04d}.png",**meta))
                records.append(dict(session_id=sid,scene="",variant=v,frames_dir=target,
                    calibration_id="" if v=="clean" else f"{sid}_{v}",reviewed="no",fixed_geometry="no"))
            require(len(geom)==1,f"Geometry/orientation changes within session {sid}; not suitable for fixed lens masks")
        table(tmp/"frames_manifest.csv",rows);table(tmp/"recordings_template.csv",records)
        write_json(tmp/"prepared_bursts.json",dict(status="requires_acquisition_and_calibration_review",
            sessions=len(sessions),frames=len(rows),geometry=GEOMETRY,code_sha256=self_hash(),
            manifest_sha256=sha256(tmp/"frames_manifest.csv"),
            note="Names only encode order. User must verify chronological captures, cadence near 5 fps, independence, fixed contamination, and calibration. No copies/interpolation."))
    print(f"Prepared {len(sessions)} physical photo sessions; review, calibrate, then existing stage6_real evaluate")


def annotate(a):
    """Simple local polygon annotation, without any predictions. Manual reference only."""
    rows,_=read_prepared(a.prepared)
    r=next((x for x in rows if x["photo_id"]==a.id),None)
    require(r is not None,"Unknown photo_id")
    require(a.out.suffix.lower()==".png" and not a.out.exists(),"New PNG output required")
    rgb=load_rgb(a.prepared/r["image_path"],r["image_sha256"])
    polygons=[];points=[];scale=2;win="Manual reference: left click / Enter / u / r / s / q"
    def mouse(ev,x,y,flags,param):
        if ev==cv2.EVENT_LBUTTONDOWN:
            points.append((min(SIZE[0]-1,max(0,x//scale)),min(SIZE[1]-1,max(0,y//scale))))
        elif ev==cv2.EVENT_RBUTTONDOWN and points:points.pop()
    def mask_now():
        m=np.zeros((SIZE[1],SIZE[0]),np.uint8)
        for poly in polygons:cv2.fillPoly(m,[np.asarray(poly,np.int32)],255)
        return m
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(win,mouse)
    try:
        while True:
            m=mask_now();view=cv2.cvtColor(np.array(overlay(rgb,m>0,(40,220,90))),cv2.COLOR_RGB2BGR)
            if points:
                pts=np.asarray(points,np.int32)
                if len(points)>1:cv2.polylines(view,[pts],False,(0,255,255),1)
                for x,y in points:cv2.circle(view,(x,y),2,(0,255,255),-1)
            cv2.imshow(win,cv2.resize(view,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST))
            key=cv2.waitKey(30)&255
            if key in (10,13) and len(points)>=3:polygons.append(points.copy());points.clear()
            elif key==ord("u"):
                if points:points.pop()
                elif polygons:polygons.pop()
            elif key==ord("r"):points.clear();polygons.clear()
            elif key==ord("s"):
                if points or not m.any() or (m==255).all():
                    print("Close polygon(s) with Enter; need nonempty local mask.");continue
                a.out.parent.mkdir(parents=True,exist_ok=True);require(not a.out.exists(),"Mask output exists")
                Image.fromarray(m).save(a.out);print(f"Saved manual reference {a.out}");break
            elif key in (ord("q"),27):print("Cancelled, no mask saved");break
            if cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
    finally:cv2.destroyAllWindows()


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("prepare","prepare-bursts"):
        p=sub.add_parser(name);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("annotate");p.add_argument("--prepared",type=Path,required=True);p.add_argument("--id",required=True);p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("evaluate")
    p.add_argument("--prepared",type=Path,default=Path("data/real_photos/prepared"))
    p.add_argument("--labels",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--confirm-independent",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    for arg,default in (("dataset","data/dataset_stage3"),("validation-report","data/validation_stage3.json"),
                        ("statistics-report","data/stage3_statistics/summary.json"),
                        ("stage4-dir","data/stage4"),("stage5-dir","data/stage5"),
                        ("stage51-dir","data/stage51"),("protocol-dir","data/stage6/protocol"),
                        ("main-summary","data/stage6/summary/summary.json")):
        p.add_argument("--"+arg,type=Path,default=Path(default))
    a=parser.parse_args()
    {"prepare":prepare,"prepare-bursts":prepare_bursts,"annotate":annotate,"evaluate":evaluate}[a.cmd](a)


if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:
        print("Interrupted. Completed output folders were not modified.",file=sys.stderr);sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr);sys.exit(1)
