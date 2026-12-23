"""Stage 4: read and verify the frozen stage-3 dataset; only train/val pixels are opened."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .common import read_csv, sha256, load_config
from .generate import portable_path

SCENES=("urban","indoor","nature","industrial","open","low_light")
VARIANTS=("clean","opaque","semi")
SPLITS={"train":84,"val":18,"test":18}
CHECKS={"manifest checksums","source/group/hash uniqueness","split integrity","sequence/frame order",
        "fixed fields","range/coverage","RGB and mask geometry","exact mask from alpha",
        "file hashes","pixel-by-pixel recomputation"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class ResearchIndex:
    def __init__(self, root: Path, validation: Path, summary: Path):
        self.root=Path(root).resolve()
        info_path=self.root/"dataset_info.json"
        info=json.loads(info_path.read_text(encoding="utf-8-sig"))
        report=json.loads(Path(validation).read_text(encoding="utf-8-sig"))
        stats=json.loads(Path(summary).read_text(encoding="utf-8-sig"))
        self.dataset_info_sha256=sha256(info_path)
        self.validation_sha256=sha256(Path(validation))
        self.statistics_sha256=sha256(Path(summary))
        require(stats["dataset_info_sha256"]==self.dataset_info_sha256,
                "Statistics report refers to a different dataset_info.json")
        require(report["status"]=="passed" and report["mode"]=="research" and
                report["sources"]==120 and report["sequences"]==360 and
                report["image_mask_pairs"]==8640 and report["recomputed_pairs"]==8640 and
                report["distinct_dirty_fields"]==240 and report["clean_pairs"]==2880 and
                report["dirty_pairs"]==5760 and CHECKS <= set(report["checks"]),
                "A successful full stage-3 deep validation report is required")
        require(info["mode"]=="research" and info["source_count"]==120 and
                info["image_count"]==8640 and info["sequence_count"]==360,
                "A frozen 120-source research dataset is required")
        expected={k:v*72 for k,v in SPLITS.items()}
        require(report["split_counts"]==info["split_counts"]==stats["pairs_by_split"]==expected,
                "Report/dataset split mismatch")
        require((stats["sources"],stats["sequences"],stats["pairs"])==(120,360,8640) and
                stats["pairs_by_variant"]==info["variant_counts"]=={v:2880 for v in VARIANTS},
                "Report/dataset count mismatch")
        for fn,key in (("dataset.yaml","config_sha256"),("metadata.csv","metadata_sha256"),
                       ("sources.csv","sources_sha256"),("sequences.csv","sequences_sha256")):
            require(sha256(self.root/fn)==info[key],f"Changed dataset file: {fn}")
        cfg=load_config(self.root/"dataset.yaml")
        require(cfg["purpose"]=="research" and cfg["split_counts"]==SPLITS and
                (cfg["width"],cfg["height"],cfg["fps"],cfg["frames_per_sequence"])==(384,256,5,24) and
                cfg["seed"]==2026 and cfg["alpha_threshold"]==0.10 and
                cfg["contamination"]["coverage_bins"]==[[0.02,0.05],[0.05,0.12],[0.12,0.25]],
                "Dataset config does not match the fixed Stage 1 plan")
        self.width,self.height=cfg["width"],cfg["height"]
        sources=read_csv(self.root/"sources.csv")
        rows=read_csv(self.root/"metadata.csv")
        sequences=read_csv(self.root/"sequences.csv")
        require((len(sources),len(rows),len(sequences))==(120,8640,360),"Dataset dimensions")
        for k in ("source_id","assembly_group_id","media_sha256"):
            require(len({r[k] for r in sources})==120 and all(r[k] for r in sources),f"Duplicate/empty {k}")
        require(all(r["kind"] in ("commons","own") for r in sources),"Fixture not allowed")
        counts=Counter((r["scene"],r["split"]) for r in sources)
        require(counts==Counter({(s,k):n for s in SCENES for k,n in (("train",14),("val",3),("test",3))}),
                "Scene/source stratification differs from protocol")
        source={r["source_id"]:r for r in sources}
        seq={r["sequence_id"]:r for r in sequences}
        require(len(seq)==360 and len({r["seed"] for r in sequences})==360,"Duplicated sequence/seed")
        ids=set(); frames=defaultdict(set); paths=set(); group_split={}
        self.rows={"train":[],"val":[]}
        for r in rows:
            sid,split,v,f=r["source_id"],r["split"],r["variant"],int(r["frame_index"])
            s=source[sid]
            require(split==s["split"] and r["group_id"]==s["assembly_group_id"] and
                    r["scene"]==s["scene"] and v in VARIANTS and 1<=f<=24,"Invalid row identity")
            require(group_split.setdefault(r["group_id"],split)==split,"Group leakage")
            q=f"{sid}__{v}"; name=f"{f:04d}.png"
            require(r["sequence_id"]==q and seq[q]["source_id"]==sid and seq[q]["split"]==split and
                    seq[q]["variant"]==v and seq[q]["seed"]==r["seed"],"Sequence mismatch")
            require(r["image_id"]==f"{q}__{f:04d}" and r["image_id"] not in ids,"Duplicate image_id")
            ids.add(r["image_id"])
            require(f not in frames[q],"Duplicate sequence frame")
            frames[q].add(f)
            for folder,key in (("images","image_path"),("masks","mask_path")):
                require(r[key]==f"{folder}/{split}/{q}/{name}" and r[key] not in paths,"Unexpected or repeated path")
                paths.add(r[key])
            # Do not open or inspect any test image or mask; preserve holdout.
            if split in self.rows:
                self.rows[split].append(r)
        require(set(frames)==set(seq) and all(f==set(range(1,25)) for f in frames.values()),"Incomplete sequence")
        require({k:len(v) for k,v in self.rows.items()}=={"train":6048,"val":1296},"Wrong train/val counts")
        for split in self.rows:
            self.rows[split].sort(key=lambda r:(r["source_id"],VARIANTS.index(r["variant"]),int(r["frame_index"])))

    def verify_train_val_files(self):
        for split,rows in self.rows.items():
            for i,r in enumerate(rows,1):
                for key,digest in (("image_path","image_sha256"),("mask_path","mask_sha256")):
                    p=portable_path(self.root,r[key])
                    require(sha256(p)==r[digest],f"Changed {split} file: {r[key]}")
                if i%1000==0 or i==len(rows):
                    print(f"Verified {split} file pairs: {i}/{len(rows)}",flush=True)

    def identity(self):
        return {"dataset_info_sha256":self.dataset_info_sha256,
                "validation_report_sha256":self.validation_sha256,"statistics_report_sha256":self.statistics_sha256}


class FrameDataset(Dataset):
    """Return observed RGB tensor, binary mask for loss/evaluation, row number for metrics."""
    def __init__(self, index: ResearchIndex, split: str):
        if split not in ("train","val"):
            raise ValueError("Stage 4 does not expose test data")
        self.root=index.root
        self.rows=index.rows[split]
        self.width,self.height=index.width,index.height

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r=self.rows[i]
        with Image.open(portable_path(self.root,r["image_path"])) as im:
            require(im.mode=="RGB" and im.size==(self.width,self.height),"Wrong image geometry")
            x=np.array(im,dtype=np.uint8,copy=True)
        with Image.open(portable_path(self.root,r["mask_path"])) as im:
            require(im.mode=="L" and im.size==(self.width,self.height),"Wrong mask geometry")
            m=np.array(im,dtype=np.uint8,copy=True)
        require(np.logical_or(m==0,m==255).all(),"Non-binary reference mask")
        require(bool(m.any()) == (r["variant"]!="clean"),"Wrong positive mask status")
        # No clean reference, field map, generator seed, or variant is provided to model.forward.
        return torch.from_numpy(x).permute(2,0,1).contiguous().float().div_(255), torch.from_numpy(m).unsqueeze(0).float().div_(255), i
