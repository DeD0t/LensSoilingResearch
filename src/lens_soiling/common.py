"""Small, deterministic I/O primitives for the stage-2 data pipeline."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable
import yaml

SPLITS = ("train", "val", "test")
VARIANTS = ("clean", "opaque", "semi")
SOURCE_FIELDS = [
    "source_id", "assembly_group_id", "scene", "kind", "reviewed",
    "single_shot", "start_s", "local_path", "source_url", "download_url",
    "title", "author", "license", "license_url", "attribution", "commons_sha1",
    "media_sha256", "remarks",
]
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return [{k: (v or "").strip() for k, v in row.items() if k is not None}
                for row in reader]


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(*parts) -> int:
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def checked_id(value: str) -> str:
    if not ID_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid source/group ID: {value!r}")
    return value


def new_output(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"Output already exists; choose a fresh path: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def require_tools() -> None:
    for name in ("ffmpeg", "ffprobe"):
        if shutil.which(name) is None:
            raise RuntimeError(f"{name} not found in PATH. Install FFmpeg first.")


def run_command(args: list[str], timeout: int = 180):
    try:
        return subprocess.run(args, check=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.CalledProcessError as e:
        msg = e.stderr.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"{args[0]} failed: {msg}") from e


def load_config(path: Path) -> dict:
    c = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(c, dict):
        raise ValueError("Invalid config")
    if c.get("purpose") not in ("research","pilot"):
        raise ValueError("purpose must be research or pilot")
    for key in ("seed", "width", "height", "fps", "frames_per_sequence"):
        if type(c.get(key)) is not int or c[key] <= 0:
            raise ValueError(f"Invalid positive integer setting {key}")
    if c["width"] < 32 or c["height"] < 32 or c["width"] % 2 or c["height"] % 2:
        raise ValueError("Resolution must be even and at least 32x32")
    if set(c["split_counts"]) != set(SPLITS) or any(
        type(c["split_counts"][s]) is not int or c["split_counts"][s] < 1 for s in SPLITS
    ):
        raise ValueError("All three split counts must be positive integers")
    if not 0 < float(c["alpha_threshold"]) < 1:
        raise ValueError("alpha_threshold must lie strictly inside (0,1)")
    cont = c["contamination"]
    bins = cont["coverage_bins"]
    if not bins or any(not 0 < lo < hi < 1 for lo, hi in bins):
        raise ValueError("Invalid coverage bins")
    if type(cont["max_attempts"]) is not int or cont["max_attempts"] < 1:
        raise ValueError("Invalid max_attempts")
    for v in ("opaque", "semi"):
        for key in ("peak_alpha", "kappa", "sigma"):
            lo, hi = cont[v][key]
            if not 0 <= lo <= hi or (key != "sigma" and hi > 1):
                raise ValueError(f"Invalid {v}.{key} interval")
            if key == "peak_alpha" and lo <= c["alpha_threshold"]:
                raise ValueError("Peak alpha must exceed annotation threshold")
        if cont[v]["kappa"][0] == 0 and cont[v]["sigma"][0] == 0:
            raise ValueError("Do not generate identity dirt")
    return c


def relpath(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()
