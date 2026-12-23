"""Decode reviewed clips and freeze the source-level split before generation."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path
import numpy as np
from PIL import Image

from .common import (SPLITS, SOURCE_FIELDS, load_config, sha256, stable_seed,
                     write_csv, write_json, run_command, require_tools)
from .sources import approved_rows, commons_sha1, sha1_matches

PLAN_FIELDS = [f for f in SOURCE_FIELDS if f != "local_path"] + [
    "split","frame_count","fps","width","height","clean_dir","source_fps",
    "source_duration_s","source_width","source_height","codec","unique_frames",
    "mean_abs_motion","max_hist_distance",
]


def allocate(counts: dict[str, int], slots: int) -> dict[str, int]:
    """Deterministic proportional allocation with largest remainders."""
    total=sum(counts.values())
    if not 0 <= slots <= total:
        raise ValueError("Invalid allocation")
    exact={k:slots*v/total for k,v in counts.items()}
    result={k:math.floor(x) for k,x in exact.items()}
    for k in sorted(counts, key=lambda k:(-(exact[k]-result[k]),k))[:slots-sum(result.values())]:
        result[k]+=1
    return result


def split_sources(rows: list[dict], cfg: dict) -> dict[str,str]:
    if len(rows) != sum(cfg["split_counts"].values()):
        raise ValueError(f"Expected {sum(cfg['split_counts'].values())} reviewed sources, got {len(rows)}")
    if len({r["source_id"] for r in rows}) != len(rows) or len({r["assembly_group_id"] for r in rows}) != len(rows):
        raise ValueError("Sources/groups are not independent")
    scenes={}
    for r in rows:
        scenes.setdefault(r["scene"],[]).append(r)
    for name in scenes:
        scenes[name].sort(key=lambda r:r["source_id"])
        rng=np.random.default_rng(stable_seed(cfg["seed"],"split",name))
        rng.shuffle(scenes[name])
    remaining={name:len(rs) for name,rs in scenes.items()}
    offset={name:0 for name in scenes}
    result={}
    for split in SPLITS:
        allot=allocate(remaining,cfg["split_counts"][split])
        for name,n in allot.items():
            for r in scenes[name][offset[name]:offset[name]+n]:
                result[r["source_id"]]=split
            offset[name]+=n
            remaining[name]-=n
    return result


def probe(path: Path) -> dict:
    raw=run_command(["ffprobe","-v","error","-select_streams","v:0","-show_streams",
                     "-show_format","-of","json",str(path)]).stdout
    data=json.loads(raw)
    if not data.get("streams"):
        raise ValueError(f"No video stream: {path}")
    st=data["streams"][0]
    try:
        rate=float(Fraction(st.get("avg_frame_rate","0/1")))
    except (ValueError, ZeroDivisionError):
        rate=0.0
    dur=st.get("duration") or data.get("format",{}).get("duration")
    try:
        dur=float(dur)
    except (ValueError, TypeError):
        dur=None
    return dict(source_fps=rate,source_duration_s=dur,source_width=st.get("width"),
                source_height=st.get("height"),codec=st.get("codec_name"),
                color_transfer=st.get("color_transfer","unknown"))


def decode(path: Path, start: float, out: Path, cfg: dict) -> dict:
    info=probe(path)
    if info["source_fps"]+1e-6<cfg["fps"]:
        raise ValueError(f"{path}: source average fps below target")
    # HDR sources not used in this SDR procedural model.
    if info["color_transfer"] in ("smpte2084","arib-std-b67"):
        raise ValueError(f"{path}: HDR video; use an SDR recording")
    # Raw-file length includes any audio duration. Actual count checked below.
    if info["source_duration_s"] is not None and info["source_duration_s"]+0.02 < start+cfg["frames_per_sequence"]/cfg["fps"]:
        raise ValueError(f"{path}: clip too short for requested start/length")
    w,h=cfg["width"],cfg["height"]
    vf=f"fps={cfg['fps']}:start_time=0,scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},setsar=1"
    out.mkdir(parents=True)
    run_command(["ffmpeg","-v","error","-nostdin","-ss",f"{start:.6f}","-i",str(path),
                 "-map","0:v:0","-an","-sn","-dn","-vf",vf,
                 "-frames:v",str(cfg["frames_per_sequence"]),"-pix_fmt","rgb24",
                 "-threads","1","-start_number","1",str(out/"%04d.png")],timeout=300)
    paths=sorted(out.glob("*.png"))
    if len(paths)!=cfg["frames_per_sequence"]:
        raise RuntimeError(f"{path}: decoded {len(paths)}, expected {cfg['frames_per_sequence']}")
    return info


def frame_signature(img: Image.Image) -> int:
    v=np.asarray(img.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    bits=v[:,1:]>v[:,:-1]
    return int.from_bytes(np.packbits(bits.ravel()).tobytes(),"big")


def quality(paths: list[Path], cfg: dict):
    exact=[]
    dh=[]
    prev=None
    histprev=None
    changes=[]; histdist=[]
    for path in paths:
        with Image.open(path) as im:
            if im.mode!="RGB" or im.size!=(cfg["width"],cfg["height"]):
                raise ValueError(f"Frame geometry mismatch: {path}")
            a=np.asarray(im)
            exact.append(hashlib.sha256(a.tobytes()).hexdigest())
            dh.append(frame_signature(im))
            small=np.asarray(im.convert("L").resize((96,64)),dtype=np.float32)/255
            hist=np.histogram(small,bins=32,range=(0,1))[0].astype(float)
            hist/=hist.sum()
            if prev is not None:
                changes.append(float(np.abs(small-prev).mean()))
                histdist.append(float(np.sqrt(max(0,1-np.sqrt(hist*histprev).sum()))))
            prev=small; histprev=hist
    return dict(unique_frames=len(set(exact)),mean_abs_motion=float(np.mean(changes)) if changes else 0,
                max_hist_distance=max(histdist,default=0)), exact, dh


def prepare(manifest: Path, config_path: Path, out: Path, fixture: bool=False):
    require_tools()
    cfg=load_config(config_path)
    rows=approved_rows(manifest,allow_fixture=fixture)
    if fixture and any(r["kind"]!="fixture" for r in rows):
        raise ValueError("Technical fixture mode must not mix source types")
    splitmap=split_sources(rows,cfg)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix=out.name+".tmp-",dir=out.parent))
    plans=[]; signatures={}; frame_owner={}; hashes={}; warnings=[]
    try:
        for i,r in enumerate(sorted(rows,key=lambda x:x["source_id"]),1):
            sid=r["source_id"]
            p=Path(r["local_path"])
            if not p.is_absolute():
                p=(manifest.parent/p).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"{sid}: missing {p}")
            digest=sha256(p)
            if r.get("media_sha256") and r["media_sha256"]!=digest:
                raise ValueError(f"{sid}: SHA-256 mismatch")
            if r["kind"]=="commons" and not sha1_matches(r["commons_sha1"],commons_sha1(p)):
                raise ValueError(f"{sid}: Commons SHA-1 mismatch")
            if digest in hashes:
                raise ValueError(f"Identical source files: {sid}, {hashes[digest]}")
            hashes[digest]=sid
            folder=work/"clean"/sid
            info=decode(p,float(r["start_s"]),folder,cfg)
            q,exact,dh=quality(sorted(folder.glob("*.png")),cfg)
            for x in set(exact):
                if x in frame_owner:
                    raise ValueError(f"Identical cross-source decoded frame: {sid}, {frame_owner[x]}")
                frame_owner[x]=sid
            sample=[dh[j] for j in np.linspace(0,len(dh)-1,min(5,len(dh)),dtype=int)]
            for other,ds in signatures.items():
                close=sum(min((v^u).bit_count() for u in ds)<=4 for v in sample)
                if close>=min(3,len(sample)):
                    warnings.append(dict(type="near_duplicate",source_id=sid,other_source_id=other,
                                         detail=f"{close}/{len(sample)} similar sampled dHashes"))
            signatures[sid]=sample
            if q["max_hist_distance"]>0.65:
                warnings.append(dict(type="possible_cut_or_exposure_change",source_id=sid,
                                     other_source_id="",detail=f"hist distance {q['max_hist_distance']:.4f}"))
            if q["unique_frames"]<max(2,cfg["frames_per_sequence"]//2):
                warnings.append(dict(type="repeated_frames",source_id=sid,other_source_id="",
                                     detail=f"{q['unique_frames']} distinct decoded frames"))
            plans.append({**r,**info,**q,"split":splitmap[sid],"media_sha256":digest,
                          "frame_count":cfg["frames_per_sequence"],"fps":cfg["fps"],
                          "width":cfg["width"],"height":cfg["height"],"clean_dir":f"clean/{sid}"})
            print(f"[{i}/{len(rows)}] {sid}: {splitmap[sid]}, {q['unique_frames']} unique frames")
        write_csv(work/"plan.csv",PLAN_FIELDS,plans)
        clean_metadata={p["source_id"]:{f.name:sha256(f) for f in sorted((work/p["clean_dir"]).glob("*.png"))} for p in plans}
        write_json(work/"clean_hashes.json",clean_metadata)
        write_csv(work/"quality_warnings.csv",["type","source_id","other_source_id","detail"],warnings)
        shutil.copyfile(config_path,work/"dataset.yaml")
        write_json(work/"preparation.json",dict(mode="fixture_only" if fixture else ("research_pilot" if cfg["purpose"]=="pilot" else "research"),
                   source_count=len(plans),split_counts=cfg["split_counts"],warning_count=len(warnings),
                   config_sha256=sha256(work/"dataset.yaml"),plan_sha256=sha256(work/"plan.csv"),
                   clean_hashes_sha256=sha256(work/"clean_hashes.json"),
                   warnings_sha256=sha256(work/"quality_warnings.csv"),
                   frame_times="target 0,1/fps,...; original presentation timestamps may differ",
                   geometry="aspect-preserving scale to cover, center crop; SDR RGB24 via FFmpeg"))
        work.rename(out)
    except Exception:
        shutil.rmtree(work,ignore_errors=True)
        raise
    print(f"Prepared {len(plans)} sources; warnings: {len(warnings)}. Output: {out}")
    return plans
