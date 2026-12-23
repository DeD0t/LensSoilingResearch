"""Stage 7 inference and export adapter. No training, no holdout inference or parameter search."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import shutil
import subprocess
import threading
import time
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from . import stage4, stage5, stage6, stage51
from .baseline import metrics_from_counts
from .baseline_data import ResearchIndex, require
from .common import read_csv, sha256, write_csv, write_json, require_tools
from .correlation6 import CorrelationRefiner
from .prepare import probe
from .stage6_photos import normalize, PROTOCOL_SHA, TEST_SUMMARY_SHA, GEOMETRY
from .temporal import MotionConfig, TemporalRefiner, refine
from .temporal51 import refine_b4

SIZE = (384, 256)
FPS = 5
METHODS = ("B0", "B1", "B2", "B3", "B4", "B1_AUX", "B4_AUX", "NCC")
PRIMARY = ("B0", "B1", "B2", "B3", "B4", "NCC")
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png"}
PHOTOS_CODE_SHA = "fa78353e9b7eb3396951537127d1004b2bbbbb45ccae5fb67a2da32693a791a4"
REAL_SUMMARY_SHA = "26423307abf97f89a65810788dc444071a98c8cb371661e68d89c8e82b3dac40"
LIMIT_FRAMES = 300
METRICS = ("iou", "dice", "precision", "recall", "fpa")
COUNTS = ("tp", "fp", "fn", "tn")
METHOD_NAMES = {
    "B0": "Покадровая U-Net", "B1": "Обычное усреднение",
    "B2": "Адаптивное накопление", "B3": "Двухкоординатное уточнение",
    "B4": "Уточнение усреднённой карты", "B1_AUX": "B1, порог 0,5",
    "B4_AUX": "B4, порог 0,5", "NCC": "Локальная корреляция",
}


class Cancelled(RuntimeError):
    pass


def check_cancel(event):
    if event is not None and event.is_set():
        raise Cancelled("Операция отменена; незавершённый результат не сохранён.")


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data(self):
        return self.root / "data"

    @property
    def stage4(self):
        return self.data / "stage4"

    @property
    def output(self):
        return self.data / "stage7" / "demo_runs"


@dataclass
class Context:
    paths: Paths
    index: object
    protocol: dict
    main: dict
    main_metrics: list[dict]
    real: dict | None
    real_note: str
    motion: MotionConfig
    eps: float
    code: dict

    @property
    def catalog(self):
        return sequence_catalog(self.index)

    @property
    def thresholds(self):
        return {**{m: float(self.protocol["settings"][m][-1]) for m in METHODS if m != "NCC"},
                "NCC": float(self.protocol["correlation"]["threshold"])}


def exact_json(path, expected):
    require(path.is_file(), f"Отсутствует обязательный файл: {path}")
    require(sha256(path) == expected, f"Контрольная сумма изменилась: {path}. Восстановите оригинал, не отключайте проверку.")
    return stage5.load_json(path)


def sequence_catalog(index):
    """Only labelled validation sequences. No holdout/test pixels opened."""
    groups = defaultdict(list)
    for r in index.rows["val"]:
        require(r["split"] == "val", "Only validation sequences allowed")
        groups[r["sequence_id"]].append(r)
    for k, rows in groups.items():
        rows.sort(key=lambda r: int(r["frame_index"]))
        require([int(r["frame_index"]) for r in rows] == list(range(1, 25)), f"Incomplete validation sequence {k}")
    return dict(sorted(groups.items()))


def open_context(paths: Paths):
    """Lightweight read-only audit: frozen identities, module hashes, metadata, saved tables.
    No full rerun, no research pixel evaluation. Selected checkpoint is checked at run time.
    """
    d = paths.data
    p = exact_json(d / "stage6/protocol/protocol.json", PROTOCOL_SHA)
    main = exact_json(d / "stage6/summary/summary.json", TEST_SUMMARY_SHA)
    frozen5 = exact_json(d / "stage5/summary/frozen_parameters.json",
                         stage51.PLAN["stage5_frozen_sha256"])
    frozen51 = exact_json(d / "stage51/summary/frozen_stage51_parameters.json", stage6.STAGE51_SHA)
    require(p["status"] == "frozen_before_test" and p["test_evaluated"] is False and
            p["settings"] == {k: list(v) for k, v in stage6.settings().items()} and p["plan"] == stage6.PLAN and
            p["code"] == stage6.code_identity(), "Stage-6 protocol or source differs")
    for section, actual in ((frozen5["code"], stage5.code_identity()),
                            (frozen5["baseline_code"], stage4.code_identity()),
                            (frozen51["stage51_code"], stage51.code_identity())):
        require(section == actual, "Original research code changed")
    require(main["status"] == "completed" and main["test_evaluated"] is True and
            main["protocol_sha256"] == PROTOCOL_SHA and main["dataset"] == p["dataset"] and
            frozen5["dataset"] == frozen51["dataset"] == p["dataset"] and
            frozen5["checkpoints"] == frozen51["checkpoints"] == p["checkpoints"] and
            frozen5["config"] == stage5.FIXED, "Research identities differ")
    index = ResearchIndex(d / "dataset_stage3", d / "validation_stage3.json",
                          d / "stage3_statistics/summary.json")
    require(index.identity() == p["dataset"], "Dataset identity differs")
    mt = d / "stage6/summary/main_metrics.csv"
    require(sha256(mt) == main["files_sha256"]["main_metrics.csv"], "Main metrics table changed")
    metrics = read_csv(mt)
    # Optional: previous descriptive still-photo experiment, not merged into main metrics.
    candidates = [d / "stage6/real_photos_quantitative_v2/summary.json",
                  d / "stage6/real_photos_quantitative/summary.json"]
    real, note = None, "Отдельный отчёт о настоящих фотографиях не найден."
    for f in candidates:
        if not f.is_file():
            continue
        if sha256(f) == REAL_SUMMARY_SHA:
            real = stage5.load_json(f)
            require(real["protocol_sha256"] == PROTOCOL_SHA and real["main_summary_sha256"] == TEST_SUMMARY_SHA,
                    "Real photo report identity mismatch")
            note = "Отдельная описательная проверка B0: 55 фото, 1 сессия; не объединена с основным тестом."
            break
        note = "Найден другой отчёт о фотографиях; в интерфейсе показаны только проверенные результаты."
    require(sha256(Path(__file__).with_name("stage6_photos.py")) == PHOTOS_CODE_SHA, "Stage-6 photo preparation source changed")
    code = {**p["code"], **frozen5["code"], **frozen5["baseline_code"], **frozen51["stage51_code"],
            "stage6_photos.py": sha256(Path(__file__).with_name("stage6_photos.py")),
            "demo7.py": sha256(Path(__file__)),
            "stage7.py": sha256(Path(__file__).with_name("stage7.py"))}
    return Context(paths,index,p,main,metrics,real,note,
                   MotionConfig(**frozen5["config"]["motion"]),float(frozen5["config"]["epsilon"]),code)


def load_verified_model(ctx, seed, device_name):
    require(seed in stage5.SEEDS, "Select an existing training seed: 42, 43, 44")
    path = ctx.paths.stage4 / f"seed{seed}"
    run, rep = stage5.verify_seed(path, seed, ctx.index)
    digest = ctx.protocol["checkpoints"][str(seed)]
    require(rep["checkpoint_sha256"] == digest, "Checkpoint differs from frozen protocol")
    device = stage4.device_from(device_name)
    stage4.configure_runtime(run["config"], seed, device)
    cv2.setNumThreads(1)
    model, ck = stage4.load_trained_baseline(path / "best.pt", device)
    require(ck["seed"] == seed and ck["base_channels"] == 16 and
            ck["dataset"] == ctx.protocol["dataset"] and ck["epoch"] == rep["best_epoch"] and
            ck["config"] == run["config"] and sha256(path / "best.pt") == digest, "Checkpoint metadata differs")
    env = {**stage4.environment(device, False), "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads()}
    # A CPU demonstration is allowed. It is not a reproduction of research latency.
    return model, device, digest, env


class FrameEngine:
    """One current RGB frame → one neural score; past frames only. Reset between sources."""
    def __init__(self, score, protocol, motion, eps, *, temporal, reset_on_cut=False):
        self.score = score
        self.protocol = protocol
        self.temporal = temporal
        self.reset_on_cut = reset_on_cut
        self.eps = eps
        self.refiner = TemporalRefiner(K=protocol["plan"]["main_history"], c=motion, eps=eps) if temporal else None
        self.corr = CorrelationRefiner((protocol["correlation"]["window"],)) if temporal else None
        self.previous_hist = None
        self.frame = 0

    def reset(self):
        if self.refiner:
            self.refiner.reset()
            self.corr.reset()
        self.previous_hist = None
        self.frame = 0

    @staticmethod
    def histogram(rgb):
        small = np.asarray(Image.fromarray(rgb).convert("L").resize((96,64)),dtype=np.float32)/255
        h = np.histogram(small,bins=32,range=(0,1))[0].astype(np.float64)
        return h/h.sum()

    def step(self, rgb):
        require(rgb.shape == (SIZE[1], SIZE[0], 3) and rgb.dtype == np.uint8, "Invalid RGB frame")
        p = np.asarray(self.score(rgb), dtype=np.float32)
        require(p.shape == rgb.shape[:2] and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)),
                "Invalid probability map")
        self.frame += 1
        maps = {"B0":p}
        diag = dict(history=0, accepted=0, mean_g=None, mean_abs_contrast=None,
                    mean_signed_contrast=None, cut_reset=False, hist_distance=None)
        debug = {}
        if self.temporal:
            if self.reset_on_cut:
                h = self.histogram(rgb)
                if self.previous_hist is not None:
                    d = float(np.sqrt(max(0,1-np.sqrt(h*self.previous_hist).sum())))
                    diag["hist_distance"] = d
                    if d > .65:
                        self.refiner.reset(); self.corr.reset(); diag["cut_reset"] = True
                self.previous_hist = h
            m = self.refiner.step(rgb,p)
            b,l,_ = self.protocol["settings"]["B3"]
            r,q = refine(m,b,l,self.eps)
            b4 = refine_b4(m,self.protocol["settings"]["B4"][1],self.eps)
            maps.update(B1=m.b1,B2=r,B3=q,B4=b4,B1_AUX=m.b1,B4_AUX=b4,
                        NCC=self.corr.step(rgb)[self.protocol["correlation"]["window"]])
            delta = m.C-m.S
            diag.update(history=m.h,accepted=sum(x.reason=="ok" for x in m.motion),
                        mean_g=float(m.g.mean()),mean_abs_contrast=float(np.abs(delta).mean()),
                        mean_signed_contrast=float(delta.mean()))
            debug = {"g":m.g,"C_minus_S":delta}
        masks = {}
        for name,val in maps.items():
            t = self.protocol["correlation"]["threshold"] if name=="NCC" else self.protocol["settings"][name][-1]
            require(np.isfinite(val).all(), "Nonfinite temporal score")
            masks[name] = val >= t
        return masks,diag,debug


@dataclass(frozen=True)
class Request:
    kind: str  # photo, video, validation
    source: str
    seed: int = 42
    device: str = "cuda"
    start: float = 0.
    max_frames: int = 120

    def validate(self):
        require(self.kind in ("photo","video","validation"), "Unknown input mode")
        require(self.seed in stage5.SEEDS and self.device in ("cpu","cuda"), "Invalid model/device")
        require(math.isfinite(self.start) and self.start >= 0 and
                type(self.max_frames) is int and 2 <= self.max_frames <= LIMIT_FRAMES, "Invalid clip bounds")
        require(bool(self.source), "Выберите источник.")


def run_folder(paths):
    return paths.output / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])


def decode_video(path, start, max_frames, folder, cancel=None):
    """Exactly the Stage-3 5fps/Lanczos crop; bounded, local ffmpeg process."""
    require_tools()
    require(path.is_file() and path.suffix.lower() in VIDEO_EXTS, "Choose a supported local video")
    info = probe(path)
    require(info["source_fps"]+1e-6 >= FPS, "Source average FPS below 5")
    require(info["color_transfer"] not in ("smpte2084","arib-std-b67"), "HDR video: export SDR first")
    require(info["source_duration_s"] is None or start < info["source_duration_s"], "Start beyond end of video")
    check_cancel(cancel)
    folder.mkdir()
    vf = "fps=5:start_time=0,scale=384:256:force_original_aspect_ratio=increase:flags=lanczos,crop=384:256,setsar=1"
    command = ["ffmpeg","-v","error","-nostdin","-n","-ss",f"{start:.6f}","-i",str(path.resolve()),
               "-map","0:v:0","-an","-sn","-dn","-vf",vf,"-frames:v",str(max_frames),
               "-pix_fmt","rgb24","-threads","1","-start_number","1",str(folder.resolve()/"%04d.png")]
    err = folder.parent / "_ffmpeg_error.log"
    started = time.monotonic()
    with err.open("wb") as stream:
        proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stream,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            while proc.poll() is None:
                check_cancel(cancel)
                if time.monotonic()-started > 300:
                    raise RuntimeError("FFmpeg timeout (300 s)")
                time.sleep(.05)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    require(proc.returncode==0, "FFmpeg: "+err.read_text(encoding="utf-8",errors="replace")[-2000:])
    err.unlink()
    files=sorted(folder.glob("*.png"))
    require(2<=len(files)<=max_frames and [x.name for x in files]==[f"{i:04d}.png" for i in range(1,len(files)+1)],
            "Video contains fewer than two decoded frames or incorrect numbering")
    return files, info


def read_rgb(path):
    with Image.open(path) as im:
        require(im.mode=="RGB" and im.size==SIZE, f"Incorrect image geometry: {path}")
        return np.array(im,dtype=np.uint8,copy=True)


def save_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8)*255).save(path)


def pixel_counts(m,g):
    return tuple(int(np.count_nonzero(a)) for a in (m&g,m&~g,~m&g,~m&~g))


def mask_overlay(rgb, mask, color=(241,77,64)):
    a = np.array(rgb, dtype=np.uint8, copy=True)
    a[mask] = np.round(.55*a[mask]+.45*np.asarray(color)).astype(np.uint8)
    return Image.fromarray(a)


def diagnostic_image(name, data):
    if name == "g":
        return Image.fromarray(np.round(np.clip(data,0,1)*255).astype(np.uint8))
    # Fixed diverging scale -1 blue / 0 white / +1 red. Never normalize per frame.
    a = np.clip(data,-1,1)
    x = np.empty((*a.shape,3),np.uint8)
    x[:,:,0] = np.round(255*(1-np.maximum(-a,0))).astype(np.uint8)
    x[:,:,1] = np.round(255*(1-np.abs(a))).astype(np.uint8)
    x[:,:,2] = np.round(255*(1-np.maximum(a,0))).astype(np.uint8)
    return Image.fromarray(x)


def process(ctx, request, out=None, *, cancel=None, progress=lambda m,n,t:None, model_loader=load_verified_model):
    """Produce a separate atomic demonstration run. No research files modified."""
    request.validate()
    out = Path(out) if out is not None else run_folder(ctx.paths)
    require(out.resolve().is_relative_to(ctx.paths.output.resolve()), "Outputs must be in data/stage7/demo_runs")
    require(not out.exists(), "Output exists; choose a fresh demo run")
    if request.kind != "validation":
        external = Path(request.source).resolve()
        dataset_root = getattr(ctx.index,"root",None)
        require(dataset_root is None or not external.is_relative_to(Path(dataset_root).resolve()),
                "Файлы из основного датасета выбирайте только через каталог валидации.")
    check_cancel(cancel)
    progress("Проверка модели и загрузка весов",0,0)
    model, device, digest, env = model_loader(ctx,request.seed,request.device)
    check_cancel(cancel)
    require(digest == ctx.protocol["checkpoints"][str(request.seed)], "Unverified model")
    engine = FrameEngine(lambda rgb:stage5.predict(model,[rgb],device)[0],
                         ctx.protocol,ctx.motion,ctx.eps,temporal=request.kind!="photo",
                         reset_on_cut=request.kind=="video")
    methods = METHODS if engine.temporal else ("B0",)
    orig = None
    with stage5.fresh_output(out) as tmp:
        observed_dir = tmp/"observed"
        refdir = tmp/"reference"
        rows = None
        geom = None
        source_info = {}
        if request.kind=="validation":
            rows = ctx.catalog.get(request.source)
            require(rows is not None, "Only existing validation sequence may be selected")
            observed_dir.mkdir(); refdir.mkdir()
            source_info = dict(sequence_id=request.source, split="val", scene=rows[0]["scene"],
                               variant=rows[0]["variant"])
            geom = "Prepared Stage-3 validation RGB, no additional resampling"
            total=len(rows)
        elif request.kind=="photo":
            source=Path(request.source).resolve()
            require(source.is_file() and source.suffix.lower() in PHOTO_EXTS, "Choose JPG/JPEG/PNG")
            orig=sha256(source)
            rgb,meta=normalize(source)
            require(sha256(source)==orig,"Photo changed while reading")
            observed_dir.mkdir(); Image.fromarray(rgb).save(observed_dir/"0001.png")
            source_info=dict(filename=source.name,sha256=orig,**meta)
            geom=GEOMETRY;total=1
        else:
            source=Path(request.source).resolve()
            require(source.is_file() and source.suffix.lower() in VIDEO_EXTS,"Choose a supported local video")
            progress("Подготовка видео (5 кадров/с)",0,0)
            orig=sha256(source)
            files,info=decode_video(source,request.start,request.max_frames,observed_dir,cancel)
            require(sha256(source)==orig,"Video changed while decoding")
            source_info=dict(filename=source.name,sha256=orig,requested_start_s=request.start,
                             max_frames=request.max_frames,**info)
            geom="FFmpeg Stage-3 5fps, Lanczos aspect-preserving scale and centered crop to 384x256 RGB"
            total=len(files)
        for m in methods:
            (tmp/"masks"/m).mkdir(parents=True)
        if engine.temporal:
            (tmp/"diagnostics"/"g").mkdir(parents=True)
            (tmp/"diagnostics"/"C_minus_S").mkdir()
        detail=[]; records=[]
        acc=defaultdict(lambda:np.zeros(4,dtype=np.int64))
        fractions=defaultdict(list)
        for i in range(1,total+1):
            check_cancel(cancel)
            name=f"{i:04d}.png"
            if rows is not None:
                rgb=stage5.observed(ctx.index,rows[i-1])
                Image.fromarray(rgb).save(observed_dir/name)
            else:
                rgb=read_rgb(observed_dir/name)
            # Ground truth is deliberately read only AFTER inference.
            tick=time.perf_counter()
            masks,diag,debug=engine.step(rgb)
            elapsed=(time.perf_counter()-tick)*1000
            gt=stage5.reference(ctx.index,rows[i-1]) if rows is not None else None
            if gt is not None:
                save_mask(refdir/name,gt)
            for name_m, mask in masks.items():
                save_mask(tmp/"masks"/name_m/name,mask)
                count=int(mask.sum()); frac=count/mask.size
                fractions[name_m].append(frac)
                rec=dict(frame=i,time_s=round((i-1)/FPS,6) if engine.temporal else None,
                         method=name_m,threshold=ctx.thresholds[name_m],predicted_pixels=count,
                         pixels=mask.size,predicted_fraction=frac,has_reference=gt is not None,
                         **{k:None for k in (*COUNTS,*METRICS)})
                if gt is not None:
                    c=pixel_counts(mask,gt)
                    acc[name_m]+=np.array(c,np.int64)
                    rec.update(dict(zip(COUNTS,c)),**metrics_from_counts(*c,rows[i-1]["variant"]))
                records.append(rec)
            for k,val in debug.items():
                diagnostic_image(k,val).save(tmp/"diagnostics"/k/name)
            detail.append(dict(frame=i,**diag,shared_processing_ms=elapsed))
            progress(f"Обработано {i} из {total}",i,total)
        check_cancel(cancel)
        if orig is not None:
            require(sha256(Path(request.source).resolve())==orig,"Source changed during processing")
        stage5.table(tmp/"per_frame.csv",records)
        stage5.table(tmp/"frame_details.csv",detail)
        aggregate=[]
        for m in methods:
            a=dict(method=m,threshold=ctx.thresholds[m],frames=total,
                   mean_predicted_fraction=float(np.mean(fractions[m])),
                   **{k:None for k in (*COUNTS,*METRICS)})
            if rows is not None:
                c=tuple(map(int,acc[m]))
                a.update(dict(zip(COUNTS,c)),**metrics_from_counts(*c,rows[0]["variant"]))
            aggregate.append(a)
        stage5.table(tmp/"method_summary.csv",aggregate)
        manifest=dict(status="completed",mode="demonstration_only",input_kind=request.kind,
                      source=source_info,frames=total,fps=FPS if engine.temporal else None,geometry=geom,
                      seed=request.seed,checkpoint_sha256=digest,protocol_sha256=PROTOCOL_SHA,
                      main_summary_sha256=TEST_SUMMARY_SHA,dataset=ctx.protocol["dataset"],
                      environment=env,code=ctx.code,methods=list(methods),
                      settings={m:ctx.protocol["settings"][m] for m in methods if m!="NCC"},
                      correlation=ctx.protocol["correlation"] if engine.temporal else None,
                      history=ctx.protocol["plan"]["main_history"] if engine.temporal else None,
                      has_reference=rows is not None,auto_cut_reset=request.kind=="video",
                      cut_reset_count=sum(bool(x["cut_reset"]) for x in detail),
                      reference_scope="validation_sequence_only" if rows is not None else "none",
                      scope="Demonstration only, not a new experiment or benchmark. All frames included. "
                            "Predicted area is not accuracy or physical severity. No learning or holdout inference.",
                      files_sha256={f.relative_to(tmp).as_posix():sha256(f) for f in sorted(tmp.rglob("*")) if f.is_file()})
        write_json(tmp/"run.json",manifest)
        check_cancel(cancel)
    return out


class RunView:
    """Read only one completed demo run (images checked as accessed)."""
    def __init__(self,root):
        self.root=Path(root)
        self.manifest=stage5.load_json(self.root/"run.json")
        j=self.manifest
        require(j["status"]=="completed" and j["mode"]=="demonstration_only" and
                j["protocol_sha256"]==PROTOCOL_SHA and j["main_summary_sha256"]==TEST_SUMMARY_SHA,
                "Invalid demo run")
        require(j["methods"]==(["B0"] if j["input_kind"]=="photo" else list(METHODS)) and 1<=j["frames"]<=LIMIT_FRAMES,
                "Invalid demo manifest")
        self.methods=j["methods"]
        self.frames=j["frames"]
        self.details={int(r["frame"]):r for r in read_csv(self.checked("frame_details.csv"))}
        self.records={(int(r["frame"]),r["method"]):r for r in read_csv(self.checked("per_frame.csv"))}
        self.aggregate=read_csv(self.checked("method_summary.csv"))
        require(set(self.details)==set(range(1,self.frames+1)) and
                set(self.records)=={(i,m) for i in self.details for m in self.methods},"Incomplete demo output")

    def checked(self,name):
        require(name in self.manifest["files_sha256"],"File not recorded in demo manifest")
        f=self.root/name
        require(f.resolve().is_relative_to(self.root.resolve()) and sha256(f)==self.manifest["files_sha256"][name],
                f"Changed demo file: {name}")
        return f

    def frame(self,n):
        require(1<=n<=self.frames,"Frame outside run")
        return read_rgb(self.checked(f"observed/{n:04d}.png"))

    def mask(self,n,method=None):
        require(method is None and self.manifest["has_reference"] or method in self.methods,"Unavailable mask")
        name=f"reference/{n:04d}.png" if method is None else f"masks/{method}/{n:04d}.png"
        with Image.open(self.checked(name)) as im:
            require(im.mode=="L" and im.size==SIZE,"Invalid saved mask")
            a=np.asarray(im)
            require(np.logical_or(a==0,a==255).all(),"Nonbinary saved mask")
            return a==255

    def diagnostic(self,n,kind):
        require(kind in ("g","C_minus_S") and self.manifest["input_kind"]!="photo","Unavailable temporal map")
        with Image.open(self.checked(f"diagnostics/{kind}/{n:04d}.png")) as im:
            return im.copy()

    def panel(self,n,method,mode):
        rgb=self.frame(n)
        if mode=="input":
            return Image.fromarray(rgb)
        if mode=="reference":
            return mask_overlay(rgb,self.mask(n),color=(35,210,119))
        if mode=="mask":
            return Image.fromarray(self.mask(n,method).astype(np.uint8)*255)
        if mode in ("g","C_minus_S"):
            return self.diagnostic(n,mode)
        return mask_overlay(rgb,self.mask(n,method))

    def export_figure(self,n,methods):
        """Publication support: actual images/masks, no invented results, ASCII labels."""
        require(len(methods)>0 and all(m in self.methods for m in methods),"Unknown figure method")
        rgb=self.frame(n)
        panels=[("Observed",Image.fromarray(rgb))]
        if self.manifest["has_reference"]:
            panels.append(("Reference",Image.fromarray(self.mask(n).astype(np.uint8)*255)))
        for m in methods:
            panels.append((f'{m} ({float(self.records[n,m]["threshold"]):g})',
                           Image.fromarray(self.mask(n,m).astype(np.uint8)*255)))
        # Two rows of up to four panels; same spatial scale; no screenshot chrome.
        w,h=384,256; gap=12; cols=min(4,len(panels)); rr=math.ceil(len(panels)/cols)
        canvas=Image.new("RGB",(cols*(w+gap)+gap,rr*(h+42)+gap+36),(247,248,250))
        draw=ImageDraw.Draw(canvas)
        draw.text((gap,9),f"Frame {n} | seed {self.manifest['seed']} | {self.manifest['input_kind']} | demonstration",fill="black")
        for j,(label,im) in enumerate(panels):
            x=gap+(j%cols)*(w+gap);y=36+(j//cols)*(h+42)
            draw.text((x,y),label,fill="black");canvas.paste(im.convert("RGB"),(x,y+20))
        folder=self.root/"figures";folder.mkdir(exist_ok=True)
        dest=folder/f"frame_{n:04d}_{uuid.uuid4().hex[:8]}.png"
        canvas.save(dest)
        return dest
