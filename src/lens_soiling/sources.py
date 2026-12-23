"""Commons candidate discovery; explicit source approval before any download."""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from .common import SOURCE_FIELDS, checked_id, read_csv, sha256, write_csv

API = "https://commons.wikimedia.org/w/api.php"
# Restrict selection to straightforward licenses; additional rights still require review.
LICENSES = {
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC BY 2.5": "https://creativecommons.org/licenses/by/2.5/",
    "CC BY 2.0": "https://creativecommons.org/licenses/by/2.0/",
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC0 1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
}
MAX_BYTES = 100 * 1024 * 1024


def plain(value: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value or "")).split())


def field(meta: dict, key: str) -> str:
    return plain(meta.get(key, {}).get("value", ""))


def user_agent(contact: str) -> str:
    if not contact.strip() or "\n" in contact or "\r" in contact:
        raise ValueError("Provide a real contact email or project URL via --contact")
    return f"LensSoilingResearch/1.0 ({contact.strip()})"


def get_json(params: dict, contact: str) -> dict:
    url = API + "?" + urlencode(params)
    for i in range(5):
        try:
            with urlopen(Request(url, headers={"User-Agent": user_agent(contact)}),
                         timeout=30) as resp:
                data = json.load(resp)
            if "error" in data:
                error_code = data["error"].get("code")

                if error_code in (
                        "maxlag",
                        "ratelimited",
                        "cirrussearch-too-busy-error",
                ):
                    if i == 4:
                        raise RuntimeError(f"Commons API: {data['error']}")

                    delay = 10 * (2 ** i)

                    print(
                        f"Commons API temporarily unavailable: {error_code}. "
                        f"Retry in {delay} seconds..."
                    )

                    time.sleep(delay)
                    continue

                raise RuntimeError(f"Commons API: {data['error']}")
            return data
        except HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == 4:
                raise
            delay = e.headers.get("Retry-After", "")
            time.sleep(max(2**(i+1), int(delay) if delay.isdigit() else 0))
        except (URLError, TimeoutError):
            if i == 4:
                raise
            time.sleep(2**(i+1))
    raise RuntimeError("Commons API retry limit reached")


def commons_sha1(path: Path) -> str:
    """MediaWiki imageinfo SHA-1 is commonly encoded in base 36."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_matches(value: str, actual_hex: str) -> bool:
    if not value:
        return False
    try:
        if len(value) == 40 and re.fullmatch(r"[a-fA-F0-9]{40}", value):
            return actual_hex.lower() == value.lower()
        return int(value, 36) == int(actual_hex, 16)
    except ValueError:
        return False


def canonical_license(name: str, url: str) -> str | None:
    expected = LICENSES.get(name)
    if not expected:
        return None
    if url.startswith("//"):
        url = "https:" + url
    actual = urlparse(url)
    target = urlparse(expected)
    if (actual.scheme not in ("http", "https") or
        actual.hostname != target.hostname or actual.username or actual.password):
        return None
    path = actual.path.rstrip("/")
    base = target.path.rstrip("/")
    if path == base or (path.startswith(base+"/deed.") and "/" not in path[len(base)+1:]):
        return expected
    return None

def safe_remote(url: str) -> bool:
    p = urlparse(url)
    return p.scheme == "https" and p.hostname == "upload.wikimedia.org" and not p.username and not p.password


def discover(queries_path: Path, out: Path, per_query: int, contact: str) -> int:
    if out.exists():
        raise FileExistsError(out)
    if per_query <= 0:
        raise ValueError("per_query must be positive")
    found: dict[str, dict] = {}
    for line in queries_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        scene, query = [s.strip() for s in line.split(":", 1)]
        params = dict(
            action="query",
            format="json",
            formatversion=2,
            prop="imageinfo",
            iiprop="url|size|mime|sha1|extmetadata",
            maxlag=5,
        )

        if query.startswith("Category:"):
            params.update(
                generator="categorymembers",
                gcmtitle=query,
                gcmtype="file",
                gcmlimit=5,
            )
        else:
            params.update(
                generator="search",
                gsrnamespace=6,
                gsrsearch=query + " filetype:video",
                gsrlimit=5,
            )
        accepted = 0
        # Bound pagination: candidate search, not an unattended full crawl.
        for _ in range(12):
            data = get_json(params, contact)
            for page in data.get("query", {}).get("pages", []):
                info = (page.get("imageinfo") or [{}])[0]
                meta = info.get("extmetadata", {})
                name, url = field(meta, "LicenseShortName"), field(meta, "LicenseUrl")
                src = f"commons-{page.get('pageid')}"
                if src in found or name not in LICENSES:
                    continue
                url = canonical_license(name, url)
                if not url:
                    continue
                if (not str(info.get("mime", "")).startswith("video/") or
                    not safe_remote(info.get("url", "")) or
                    not 0 < int(info.get("size", 0)) <= MAX_BYTES or
                    not info.get("sha1")):
                    continue
                author = field(meta, "Artist")
                if not author or not info.get("descriptionurl"):
                    continue
                found[src] = dict(source_id=src, assembly_group_id=src, scene=scene,
                                  kind="commons", reviewed="no", single_shot="no",
                                  start_s="", local_path="", source_url=info["descriptionurl"],
                                  download_url=info["url"], title=page.get("title",""),
                                  author=author, license=name, license_url=url,
                                  attribution=field(meta,"Attribution") or author,
                                  commons_sha1=info["sha1"],
                                  remarks="Review license, independence, single shot, and start_s.")
                accepted += 1
                if accepted >= per_query:
                    break
            if accepted >= per_query or "continue" not in data:
                break
            params.update(data["continue"])
            time.sleep(0.7)
        print(f"{scene}: {query}: {accepted} candidates")
        time.sleep(0.7)
    write_csv(out, SOURCE_FIELDS, sorted(found.values(), key=lambda x:x["source_id"]))
    return len(found)


def approved_rows(path: Path, allow_fixture: bool = False) -> list[dict]:
    chosen = [r for r in read_csv(path) if r.get("reviewed","").lower() == "yes"]
    if not chosen:
        raise ValueError("No explicitly reviewed rows (reviewed=yes)")
    ids, groups = set(), set()
    for r in chosen:
        sid = checked_id(r["source_id"])
        grp = checked_id(r["assembly_group_id"])
        if sid in ids or grp in groups:
            raise ValueError(f"Duplicate source or assembly group: {sid}/{grp}. One clip per independent recording.")
        ids.add(sid); groups.add(grp)
        if r.get("single_shot","").lower() != "yes":
            raise ValueError(f"{sid}: review a continuous shot first")
        if not r.get("scene"):
            raise ValueError(f"{sid}: scene category required")
        import math
        if not r.get("start_s") or not math.isfinite(float(r["start_s"])) or float(r["start_s"]) < 0:
            raise ValueError(f"{sid}: valid start_s required")
        kind = r.get("kind")
        if kind == "fixture":
            if not allow_fixture:
                raise ValueError("Fixture videos are prohibited in research mode")
        elif kind not in ("commons", "own"):
            raise ValueError(f"{sid}: kind must be commons or own")
        if kind != "fixture":
            for key in ("title", "author", "source_url", "license", "license_url", "attribution"):
                if not r.get(key):
                    raise ValueError(f"{sid}: missing {key}")
            if not canonical_license(r["license"], r["license_url"]):
                raise ValueError(f"{sid}: unsupported license; use reviewed CC BY or CC0 source")
            r["license_url"] = canonical_license(r["license"], r["license_url"])
        if kind == "commons" and (not safe_remote(r.get("download_url","")) or
                                  urlparse(r["source_url"]).hostname != "commons.wikimedia.org"
                                  or not r.get("commons_sha1")):
            raise ValueError(f"{sid}: invalid Commons metadata")
    return chosen


def download(manifest: Path, raw_dir: Path, out: Path, contact: str) -> int:
    if out.exists():
        raise FileExistsError(out)
    rows = approved_rows(manifest)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        sid = r["source_id"]
        if r["kind"] == "own":
            p = Path(r["local_path"])
            if not p.is_absolute():
                p = (manifest.parent/p).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"{sid}: {p}")
        else:
            url = r["download_url"]
            suffix = Path(urlparse(url).path).suffix.lower()
            if suffix not in (".webm", ".ogv", ".ogg", ".mp4", ".mov", ".mpeg", ".mpg", ".avi", ".mkv"):
                raise ValueError(f"{sid}: unsupported video extension {suffix}")
            p = (raw_dir / (sid + suffix)).resolve()
            if not p.exists():
                tmp = p.with_suffix(p.suffix+".part")
                if tmp.exists():
                    tmp.unlink()
                try:
                    with urlopen(Request(url, headers={"User-Agent":user_agent(contact)}),
                                 timeout=60) as resp, tmp.open("xb") as f:
                        if not safe_remote(resp.geturl()):
                            raise ValueError("Unexpected download redirect")
                        n = 0
                        while chunk := resp.read(1024*1024):
                            n += len(chunk)
                            if n > MAX_BYTES:
                                raise ValueError("Download exceeds 100 MiB limit")
                            f.write(chunk)
                    if not sha1_matches(r["commons_sha1"], commons_sha1(tmp)):
                        raise ValueError(f"{sid}: source SHA-1 mismatch")
                    tmp.replace(p)
                finally:
                    tmp.unlink(missing_ok=True)
                time.sleep(1)
            elif not sha1_matches(r["commons_sha1"], commons_sha1(p)):
                raise ValueError(f"{sid}: existing source SHA-1 mismatch")
        r["local_path"] = str(p)
        actual = sha256(p)
        if r.get("media_sha256") and r["media_sha256"] != actual:
            raise ValueError(f"{sid}: input SHA-256 mismatch")
        r["media_sha256"] = actual
        print(f"Verified {sid}")
    write_csv(out, SOURCE_FIELDS, rows)
    return len(rows)
