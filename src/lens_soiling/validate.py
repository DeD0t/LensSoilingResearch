"""Structural and numerical validation; optional full recomputation from clean RGB."""
from __future__ import annotations
from collections import defaultdict, Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .common import SPLITS,VARIANTS,load_config,read_csv,sha256,write_json
from .contamination import load_field,mask_from_alpha,render_rgb8
from .generate import portable_path

def check(condition, message):
    if not condition:
        raise ValueError(message)

def validate(root: Path, deep: bool=False, report: Path|None=None):
    cfg=load_config(root/"dataset.yaml")
    info=json.loads((root/"dataset_info.json").read_text(encoding="utf-8"))
    for fn,key in (("dataset.yaml","config_sha256"),("metadata.csv","metadata_sha256"),
                   ("sources.csv","sources_sha256"),("sequences.csv","sequences_sha256")):
        check(sha256(root/fn)==info[key],f"Altered dataset file: {fn}")
    rows=read_csv(root/"metadata.csv")
    sources=read_csv(root/"sources.csv")
    seqs=read_csv(root/"sequences.csv")
    n=sum(cfg["split_counts"].values()); t=cfg["frames_per_sequence"]
    check(len(sources)==n==info["source_count"],"Source count")
    check(len(seqs)==3*n==info["sequence_count"],"Sequence count")
    check(len(rows)==3*n*t==info["image_count"],"Image count")
    for field in ("source_id","assembly_group_id","media_sha256"):
        check(len({r[field] for r in sources})==n,f"Source duplication: {field}")
    source_lookup={r["source_id"]:r for r in sources}
    check(Counter(r["split"] for r in sources)==cfg["split_counts"],"Source split counts")
    check(all(r["kind"]=="fixture" for r in sources) if info["mode"]=="fixture_only" else
          all(r["kind"] in ("commons","own") for r in sources),"Fixture/research mixing")
    check(len({r["sequence_id"] for r in seqs})==len(seqs),"Duplicate sequence ID")
    seq_lookup={r["sequence_id"]:r for r in seqs}
    check(len({r["seed"] for r in seqs})==len(seqs),"Seed repetition")
    for field in ("image_id","image_path","mask_path"):
        check(len({r[field] for r in rows})==len(rows),f"Duplicate {field}")
    byseq=defaultdict(list)
    for r in rows:
        byseq[r["sequence_id"]].append(r)
    check(set(byseq)==set(seq_lookup),"Unmatched sequences")
    check(Counter(r["split"] for r in rows)=={s:cfg["split_counts"][s]*3*t for s in SPLITS},"Pair split counts")
    check(Counter(r["variant"] for r in rows)=={v:n*t for v in VARIANTS},"Variant counts")
    clean_count=dirty_count=deep_count=0; observed_alpha=set()
    for seq,group in sorted(byseq.items()):
        group.sort(key=lambda r:int(r["frame_index"]))
        first=group[0]; sid=first["source_id"]; variant=first["variant"]; split=first["split"]
        check(seq==f"{sid}__{variant}","Sequence identifier")
        check(variant in VARIANTS and split==source_lookup[sid]["split"],"Cross-split source")
        check(first["group_id"]==source_lookup[sid]["assembly_group_id"],"Group mismatch")
        check([int(r["frame_index"]) for r in group]==list(range(1,t+1)),"Frame sequence not consecutive")
        summary=seq_lookup[seq]
        for k in ("source_id","split","variant","field_path","seed","target_coverage_bin","field_sha256"):
            check(first[k]==summary[k],f"Sequence summary mismatch {seq}: {k}")
        fp=portable_path(root,first["field_path"])
        check(sha256(fp)==first["field_sha256"],"Field checksum")
        f=load_field(fp)
        shape=(cfg["height"],cfg["width"])
        check(f.alpha.shape==shape and f.texture.shape==(*shape,3),"Field dimensions")
        check(np.isfinite(f.alpha).all() and np.isfinite(f.texture).all(),"Non-finite field")
        check(np.min(f.alpha)>=0 and np.max(f.alpha)<=1 and np.min(f.texture)>=0 and np.max(f.texture)<=1,"Field range")
        check(0<=f.kappa<=1 and f.sigma>=0 and int(first["seed"])==f.seed,"Field parameter range/seed")
        check(abs(float(first["kappa"])-f.kappa)<1e-10 and abs(float(first["sigma"])-f.sigma)<1e-10,"Field parameters mismatch")
        check(int(first["contamination_count"])==f.count and int(first["target_coverage_bin"])==f.target_bin,"Field generation metadata")
        mask=mask_from_alpha(f.alpha,cfg["alpha_threshold"])
        coverage=float((mask==255).mean())
        if variant=="clean":
            check(np.max(f.alpha)==0 and f.kappa==0 and f.sigma==0 and coverage==0,"Nonzero clean field")
            clean_count+=len(group)
        else:
            check(coverage>0 and (f.kappa>0 or f.sigma>0),"Empty/unobservable dirty field")
            lo,hi=cfg["contamination"]["coverage_bins"][f.target_bin]
            check(lo<=coverage<=hi,"Outside target coverage bin")
            import hashlib
            a_hash=hashlib.sha256(f.alpha.tobytes()).hexdigest()
            check(a_hash not in observed_alpha,"Repeated dirty alpha field")
            observed_alpha.add(a_hash)
            dirty_count+=len(group)
        for r in group:
            for k in ("source_id","group_id","scene","split","variant","field_path","seed",
                      "mask_coverage","alpha_mean","alpha_peak","kappa","sigma","contamination_count",
                      "target_coverage_bin","field_sha256"):
                check(r[k]==first[k],f"Time-varying metadata {seq}: {k}")
            j=int(r["frame_index"]); name=f"{j:04d}.png"
            check(r["image_path"]==f"images/{split}/{seq}/{name}" and
                  r["mask_path"]==f"masks/{split}/{seq}/{name}" and
                  r["clean_image_path"]==f"images/{split}/{sid}__clean/{name}","Invalid pairing/path")
            check(abs(float(r["relative_time_s"])-(j-1)/cfg["fps"])<1e-6 and
                  abs(float(r["target_source_time_s"])-float(source_lookup[sid]["start_s"])-(j-1)/cfg["fps"])<1e-6,"Timestamp inconsistency")
            check(abs(float(r["mask_coverage"])-coverage)<1e-9 and
                  abs(float(r["alpha_mean"])-float(f.alpha.mean()))<1e-8 and
                  abs(float(r["alpha_peak"])-float(f.alpha.max()))<1e-8,"Alpha statistics")
            ip=portable_path(root,r["image_path"]); mp=portable_path(root,r["mask_path"])
            check(sha256(ip)==r["image_sha256"] and sha256(mp)==r["mask_sha256"],"Image/mask checksum")
            with Image.open(ip) as im:
                check(im.mode=="RGB" and im.size==(shape[1],shape[0]),"RGB geometry")
                image=np.asarray(im)
            with Image.open(mp) as im:
                check(im.mode=="L" and im.size==(shape[1],shape[0]),"Mask geometry/mode")
                check(np.array_equal(np.asarray(im),mask),"Mask != alpha threshold")
            if deep:
                with Image.open(portable_path(root,r["clean_image_path"])) as im:
                    x=np.asarray(im.convert("RGB"))
                expected=render_rgb8(x,f)
                check(np.array_equal(image,expected),f"Pixel model mismatch: {r['image_id']}")
                deep_count+=1
    result=dict(status="passed",mode=info["mode"],sources=n,sequences=len(seqs),
                image_mask_pairs=len(rows),clean_pairs=clean_count,dirty_pairs=dirty_count,
                split_counts=dict(Counter(r["split"] for r in rows)),
                distinct_dirty_fields=len(observed_alpha),recomputed_pairs=deep_count,
                checks=["manifest checksums","source/group/hash uniqueness","split integrity",
                        "sequence/frame order","fixed fields","range/coverage","RGB and mask geometry",
                        "exact mask from alpha","file hashes"]+(["pixel-by-pixel recomputation"] if deep else []))
    if report:
        if report.exists():
            raise FileExistsError(report)
        write_json(report,result)
    return result

def preview(root: Path, out: Path, split: str, max_sources: int=3, frame: int=1):
    if out.exists():
        raise FileExistsError(out)
    if max_sources<1:
        raise ValueError("max_sources must be positive")
    rows=read_csv(root/"metadata.csv")
    info=json.loads((root/"dataset_info.json").read_text(encoding="utf-8"))
    sources=sorted({r["source_id"] for r in rows if r["split"]==split})[:max_sources]
    if not sources:
        raise ValueError("No matching split")
    lookup={(r["source_id"],r["variant"],int(r["frame_index"])):r for r in rows}
    tilew,tileh=220,148
    # Clean, opaque, mask, semi, mask.
    canvas=Image.new("RGB",(5*tilew+20,50+len(sources)*(tileh+32)),(245,245,245))
    d=ImageDraw.Draw(canvas)
    mode="TEST FIXTURES ONLY" if info["mode"]=="fixture_only" else "SIMULATED CONTAMINATION"
    d.text((10,6),f"{mode} / {split} / frame {frame}",fill=(30,30,30))
    for k,title in enumerate(["Clean","Opaque","Opaque mask","Semi-transparent","Semi mask"]):
        d.text((10+k*tilew,29),title,fill=(30,30,30))
    for row,sid in enumerate(sources):
        y=49+row*(tileh+32)
        d.text((10,y),sid,fill=(30,30,30))
        for k,(v,p) in enumerate([("clean","image_path"),("opaque","image_path"),("opaque","mask_path"),
                                 ("semi","image_path"),("semi","mask_path")]):
            r=lookup[(sid,v,frame)]
            with Image.open(portable_path(root,r[p])) as im:
                if r[p]==r["mask_path"]:
                    im=im.convert("RGB").resize((tilew-8,tileh),Image.Resampling.NEAREST)
                else:
                    im=im.convert("RGB").resize((tilew-8,tileh),Image.Resampling.LANCZOS)
                canvas.paste(im,(10+k*tilew,y+17))
    out.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(out)
