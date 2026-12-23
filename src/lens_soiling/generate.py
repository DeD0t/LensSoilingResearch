"""Generate paired images, masks, parameter fields and portable metadata."""
from __future__ import annotations

import json
import platform
import shutil
import tempfile
from pathlib import Path
import numpy as np
import scipy
import PIL
from PIL import Image
from .common import (SPLITS,VARIANTS,load_config,read_csv,write_csv,write_json,
                     sha256,stable_seed,checked_id,run_command)
from .contamination import generate_field,mask_from_alpha,render_rgb8,save_field

META_FIELDS=[
 "image_id","source_id","group_id","scene","sequence_id","frame_index","relative_time_s",
 "target_source_time_s","split","variant","image_path","mask_path","clean_image_path",
 "field_path","seed","target_coverage_bin","mask_coverage","alpha_mean","alpha_peak",
 "kappa","sigma","contamination_count","image_sha256","mask_sha256","field_sha256",
]
PUBLIC_SOURCE_FIELDS=["source_id","assembly_group_id","scene","split","kind","source_url",
 "download_url","title","author","license","license_url","attribution","media_sha256",
 "commons_sha1","start_s","remarks"]

def portable_path(root: Path, name: str) -> Path:
    p=(root/name).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe manifest path: {name}")
    return p

def environment():
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                pillow=PIL.__version__,ffmpeg=run_command(["ffmpeg","-version"]).stdout.decode().splitlines()[0],
                platform=platform.platform())

def generate(prepared: Path, out: Path, acknowledge_warnings: bool=False,
             fixture: bool=False):
    if out.exists():
        raise FileExistsError(out)
    state=json.loads((prepared/"preparation.json").read_text(encoding="utf-8"))
    mode=state["mode"]
    if (mode=="fixture_only")!=fixture:
        raise ValueError("Technical fixture data requires --fixture and cannot be mixed with research")
    for filename,key in (("dataset.yaml","config_sha256"),("plan.csv","plan_sha256"),
                         ("clean_hashes.json","clean_hashes_sha256"),("quality_warnings.csv","warnings_sha256")):
        if sha256(prepared/filename)!=state[key]:
            raise ValueError(f"Prepared artifact changed: {filename}")
    if state["warning_count"] and not acknowledge_warnings:
        raise ValueError("Review quality_warnings.csv; rebuild if necessary, then explicitly acknowledge remaining warnings")
    cfg=load_config(prepared/"dataset.yaml")
    plans=read_csv(prepared/"plan.csv")
    clean_hashes=json.loads((prepared/"clean_hashes.json").read_text(encoding="utf-8"))
    if len(plans)!=sum(cfg["split_counts"].values()):
        raise ValueError("Prepared source count mismatch")
    for s in SPLITS:
        if sum(r["split"]==s for r in plans)!=cfg["split_counts"][s]:
            raise ValueError(f"Split count mismatch: {s}")
    if len({r["source_id"] for r in plans})!=len(plans) or len({r["assembly_group_id"] for r in plans})!=len(plans):
        raise ValueError("Prepared source/group duplication")
    # Distribute requested coverage bins within every split, separately for both dirty variants.
    assignments={}
    bins=len(cfg["contamination"]["coverage_bins"])
    for split in SPLITS:
        for variant in VARIANTS[1:]:
            ids=sorted(r["source_id"] for r in plans if r["split"]==split)
            rng=np.random.default_rng(stable_seed(cfg["seed"],"coverage",split,variant))
            rng.shuffle(ids)
            for i,sid in enumerate(ids):
                assignments[(sid,variant)]=i%bins
    out.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix=out.name+".tmp-",dir=out.parent))
    meta=[]; seq_summary=[]; used_seeds=set()
    try:
        for n,r in enumerate(sorted(plans,key=lambda x:x["source_id"]),1):
            sid=checked_id(r["source_id"]); split=r["split"]
            clean_dir=portable_path(prepared,r["clean_dir"])
            frames=sorted(clean_dir.glob("*.png"))
            if len(frames)!=cfg["frames_per_sequence"]:
                raise ValueError(f"Frame count mismatch {sid}")
            for f in frames:
                if sha256(f)!=clean_hashes[sid].get(f.name):
                    raise ValueError(f"Prepared frame altered: {f}")
            for variant in VARIANTS:
                seq=f"{sid}__{variant}"
                seed=stable_seed(cfg["seed"],cfg["generation_version"],r["media_sha256"],sid,variant)
                if seed in used_seeds:
                    raise ValueError("Seed collision")
                used_seeds.add(seed)
                target=assignments.get((sid,variant),-1)
                field=generate_field(cfg,variant,seed,target)
                mask=mask_from_alpha(field.alpha,cfg["alpha_threshold"])
                coverage=float((mask==255).mean())
                if variant!="clean" and not np.any(mask):
                    raise ValueError("Empty positive mask")
                if variant=="clean" and np.any(mask):
                    raise ValueError("Nonempty clean mask")
                idir=work/"images"/split/seq
                mdir=work/"masks"/split/seq
                fdir=work/"fields"/split
                idir.mkdir(parents=True); mdir.mkdir(parents=True); fdir.mkdir(parents=True,exist_ok=True)
                fp=fdir/f"{seq}.npz"; save_field(fp,field)
                field_digest=sha256(fp)
                seq_summary.append(dict(source_id=sid,sequence_id=seq,split=split,variant=variant,
                                        seed=str(seed),mask_coverage=coverage,target_coverage_bin=target,
                                        field_path=fp.relative_to(work).as_posix(),field_sha256=field_digest))
                for j,source in enumerate(frames,1):
                    name=f"{j:04d}.png"
                    ip=idir/name; mp=mdir/name
                    with Image.open(source) as im:
                        x=np.asarray(im.convert("RGB"))
                    y=render_rgb8(x,field)
                    if variant=="clean" and not np.array_equal(x,y):
                        raise AssertionError("Clean identity violated")
                    Image.fromarray(y).save(ip,compress_level=3)
                    Image.fromarray(mask).save(mp,compress_level=6)
                    reltime=(j-1)/cfg["fps"]
                    meta.append(dict(image_id=f"{seq}__{j:04d}",source_id=sid,group_id=r["assembly_group_id"],
                       scene=r["scene"],sequence_id=seq,frame_index=j,relative_time_s=f"{reltime:.6f}",
                       target_source_time_s=f"{float(r['start_s'])+reltime:.6f}",
                       split=split,variant=variant,image_path=ip.relative_to(work).as_posix(),
                       mask_path=mp.relative_to(work).as_posix(),
                       clean_image_path=f"images/{split}/{sid}__clean/{name}",
                       field_path=fp.relative_to(work).as_posix(),seed=str(seed),
                       target_coverage_bin=target,mask_coverage=f"{coverage:.12f}",
                       alpha_mean=f"{float(field.alpha.mean()):.10f}",alpha_peak=f"{float(field.alpha.max()):.10f}",
                       kappa=f"{field.kappa:.12f}",sigma=f"{field.sigma:.12f}",
                       contamination_count=field.count,image_sha256=sha256(ip),mask_sha256=sha256(mp),field_sha256=field_digest))
            print(f"[{n}/{len(plans)}] generated {sid}")
        write_csv(work/"metadata.csv",META_FIELDS,meta)
        write_csv(work/"sequences.csv",seq_summary[0].keys(),seq_summary)
        write_csv(work/"sources.csv",PUBLIC_SOURCE_FIELDS,plans)
        shutil.copyfile(prepared/"dataset.yaml",work/"dataset.yaml")
        shutil.copyfile(prepared/"quality_warnings.csv",work/"quality_warnings.csv")
        write_json(work/"environment.json",environment())
        write_json(work/"dataset_info.json",dict(mode=mode,generation_version=cfg["generation_version"],
                   source_count=len(plans),sequence_count=len(seq_summary),image_count=len(meta),
                   split_counts={s:sum(r["split"]==s for r in meta) for s in SPLITS},
                   variant_counts={v:sum(r["variant"]==v for r in meta) for v in VARIANTS},
                   source_plan_sha256=state["plan_sha256"],config_sha256=sha256(work/"dataset.yaml"),
                   metadata_sha256=sha256(work/"metadata.csv"),sources_sha256=sha256(work/"sources.csv"),
                   sequences_sha256=sha256(work/"sequences.csv"),
                   quality_warnings_acknowledged=bool(state["warning_count"] and acknowledge_warnings),
                   note="Modelled contamination, exact procedural masks; not real optical ground truth."))
        (work/"DATA_CARD.md").write_text(
            "# LensSoilingDataset\n\n"
            f"Mode: **{mode}**. Sources: {len(plans)}; sequences: {len(seq_summary)}; image-mask pairs: {len(meta)}.\n\n"
            "Each source supplies a clean clip plus two procedurally contaminated clips. Binary masks (0/255) are derived from alpha >= configured threshold. "
            "Contamination is fixed in camera coordinates. Decoded SDR RGB is treated as sRGB for numerical linearization. "
            "These masks label simulated influence, not independently measured real opacity.\n\n"
            "The source-level split was frozen before generation. Metadata and fields are available for evaluation; "
            "inference must use observed images only, with no clean references, masks, generation parameters or future frames. "
            "Neighboring frames are dependent observations.\n\n"
            "Original video attribution and terms remain in sources.csv. Cropping, temporal sampling and simulated contamination are modifications. "
            "Do not publish fixture data as research. Do not blanket-relicense third-party source imagery. "
            "Review all source rights and privacy before publishing; cite the actual dataset release URL in the paper.\n",
            encoding="utf-8")
        work.rename(out)
    except Exception:
        shutil.rmtree(work,ignore_errors=True)
        raise
    print(f"Generated {len(meta)} image-mask pairs, {len(seq_summary)} sequences. Output: {out}")
    return len(meta)
