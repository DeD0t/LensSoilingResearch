"""Research dataset curation tools. No downloading, auto-approval or model inference."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import glob
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import webbrowser

from .common import SOURCE_FIELDS, SPLITS, VARIANTS, checked_id, load_config, read_csv, sha256, stable_seed, write_csv, write_json
from .sources import approved_rows, canonical_license, safe_remote

SCENES = ("urban", "indoor", "nature", "industrial", "open", "low_light")
LOG_FIELDS = ("source_id", "fingerprint", "decision", "scene", "group_id", "start_s", "reason")
PROVENANCE = ("source_id", "source_url", "download_url", "title", "author", "license", "license_url", "attribution", "commons_sha1")
SEED = 2026


def sha1_key(value):
    if not value:
        return ""
    if re.fullmatch(r"[a-fA-F0-9]{40}", value):
        n = int(value, 16)
    elif re.fullmatch(r"[a-zA-Z0-9]+", value):
        n = int(value, 36)
    else:
        raise ValueError(f"Invalid Commons SHA-1: {value}")
    if not 0 <= n < 2**160:
        raise ValueError("Invalid SHA-1 range")
    return f"{n:040x}"


def fingerprint(row):
    values = [row.get(k, "") if k != "commons_sha1" else sha1_key(row.get(k, "")) for k in PROVENANCE]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode("utf-8")).hexdigest()


def no_overwrite(*paths):
    for p in paths:
        if p.exists():
            raise FileExistsError(f"Choose a fresh output: {p}")


def expand(patterns):
    paths = []
    for pattern in patterns:
        hits = sorted(glob.glob(pattern))
        if not hits:
            raise ValueError(f"No files match {pattern}")
        for h in hits:
            path = Path(h).resolve()
            if path not in paths:
                paths.append(path)
    return paths


def excluded(pilot_paths):
    ids, groups, hashes, media = set(), set(), set(), set()
    for path in pilot_paths:
        for r in read_csv(path):
            ids.add(r["source_id"])
            groups.add(r["assembly_group_id"])
            if r.get("commons_sha1"):
                hashes.add(sha1_key(r["commons_sha1"]))
            if r.get("media_sha256"):
                media.add(r["media_sha256"].lower())
    return ids, groups, hashes, media


def in_pilot(r, exclusions):
    ids, groups, hashes, media = exclusions
    return (r["source_id"] in ids or r["assembly_group_id"] in groups
            or sha1_key(r.get("commons_sha1", "")) in hashes
            or r.get("media_sha256", "").lower() in media)


def pool(inputs, pilot, out, report):
    no_overwrite(out, report)
    exc = excluded(pilot)
    rows, seen, by_hash, skipped = {}, {}, {}, Counter()
    input_records = []
    for path in inputs:
        batch = read_csv(path)
        input_records.append({"file": str(path), "sha256": sha256(path), "rows": len(batch)})
        for r in batch:
            if not set(SOURCE_FIELDS) <= set(r):
                raise ValueError(f"Missing source columns: {path}")
            sid = checked_id(r["source_id"])
            if r["kind"] != "commons" or r["scene"] not in SCENES:
                raise ValueError(f"Unexpected candidate {sid}")
            key = sha1_key(r["commons_sha1"])
            if not key or not safe_remote(r["download_url"]) or not canonical_license(r["license"], r["license_url"]):
                raise ValueError(f"Invalid candidate metadata {sid}")
            if in_pilot(r, exc):
                skipped["pilot"] += 1
                continue
            fp = fingerprint(r)
            if sid in seen:
                if seen[sid] != fp:
                    raise ValueError(f"Conflicting provenance for {sid}; review the search batches")
                skipped["same_id"] += 1
                continue
            seen[sid] = fp
            if key in by_hash:
                skipped["same_sha1"] += 1
                continue
            by_hash[key] = sid
            r = dict(r, reviewed="no", single_shot="no", start_s="", local_path="", media_sha256="")
            rows[sid] = r
    ordered = sorted(rows.values(), key=lambda r: r["source_id"])
    if not ordered:
        raise ValueError("No candidates left")
    write_csv(out, SOURCE_FIELDS, ordered)
    result = {"input_files": input_records, "excluded_pilot_files": [{"file": str(p), "sha256": sha256(p)} for p in pilot],
              "input_rows": sum(x["rows"] for x in input_records), "excluded": dict(skipped),
              "candidates": len(ordered), "provisional_scene_counts": dict(Counter(r["scene"] for r in ordered)),
              "pool_sha256": sha256(out)}
    write_json(report, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return ordered


def ledger(path):
    if not path.exists():
        return {}
    rows = read_csv(path)
    result = {}
    for r in rows:
        if not set(LOG_FIELDS) <= set(r) or r["decision"] not in ("accept", "reject"):
            raise ValueError(f"Invalid review log: {path}")
        result[r["source_id"]] = r
    return result


def current_decisions(rows, log):
    current, stale = {}, []
    for r in rows:
        sid = r["source_id"]
        d = log.get(sid)
        if d:
            if d["fingerprint"] == fingerprint(r):
                current[sid] = d
            else:
                stale.append(sid)
    return current, stale


def append_decision(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    # Append-only log; new decision supersedes prior decision for the same source.
    with path.open("a", encoding="utf-8-sig" if not exists else "utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def review(pool_path, log_path, scene=None, source_id=None):
    rows = read_csv(pool_path)
    existing, _ = current_decisions(rows, ledger(log_path))
    chosen = [r for r in rows if (not scene or r["scene"] == scene) and
              (r["source_id"] == source_id if source_id else r["source_id"] not in existing)]
    if not chosen:
        print("No matching pending candidates.")
        return
    chosen.sort(key=lambda r: (SCENES.index(r["scene"]), stable_seed(SEED, "review", r["source_id"])))
    for i, r in enumerate(chosen, 1):
        sid = r["source_id"]
        print(f"\n[{i}/{len(chosen)}] {sid} | {r['scene']} | {r['title']}\n{r['source_url']}\n{r['author']} | {r['license']}")
        while True:
            action = input("[o] open source, [a] accept, [r] reject, [s] skip, [q] quit: ").strip().lower()
            if action == "o":
                if r["source_url"].startswith("https://commons.wikimedia.org/"):
                    webbrowser.open(r["source_url"])
                else:
                    print("Open the printed source URL manually.")
                continue
            if action == "q":
                return
            if action == "s":
                break
            if action == "r":
                reason = input("Reason (license, duplicate, short, montage, dirt, privacy, unsuitable, other): ").strip()
                if not reason:
                    print("A reason is required.")
                    continue
                append_decision(log_path, dict(source_id=sid, fingerprint=fingerprint(r), decision="reject",
                                              scene=r["scene"], group_id="", start_s="", reason=reason))
                break
            if action == "a":
                actual = input(f"Verified scene [{r['scene']}]: ").strip() or r["scene"]
                if actual not in SCENES:
                    print("Use: " + ", ".join(SCENES))
                    continue
                start = input("Reviewed start in seconds [0]: ").strip() or "0"
                try:
                    t = float(start)
                    if not math.isfinite(t) or t < 0:
                        raise ValueError()
                    group = checked_id(input(f"Independent recording group [{sid}]: ").strip() or sid)
                except ValueError:
                    print("Invalid start or group ID.")
                    continue
                print("Confirm license/attribution, clean real scene, privacy, continuous >= 4.8 s, independence.")
                if input("Type yes to confirm: ").strip().lower() != "yes":
                    continue
                append_decision(log_path, dict(source_id=sid, fingerprint=fingerprint(r), decision="accept",
                                              scene=actual, group_id=group, start_s=str(t), reason="reviewed"))
                break
            print("Unknown action.")
    print("Review session completed. Decisions saved in CSV.")


def approved_from_pool(pool_path, log_path):
    rows = read_csv(pool_path)
    current, stale = current_decisions(rows, ledger(log_path))
    accepted = []
    for r in rows:
        d = current.get(r["source_id"])
        if d and d["decision"] == "accept":
            if d["scene"] not in SCENES:
                raise ValueError("Invalid reviewed scene")
            start = float(d["start_s"])
            if not math.isfinite(start) or start < 0:
                raise ValueError("Invalid start")
            accepted.append(dict(r, scene=d["scene"], assembly_group_id=checked_id(d["group_id"]),
                                 reviewed="yes", single_shot="yes", start_s=d["start_s"]))
    return rows, current, stale, accepted


def status(pool_path, log_path):
    rows, current, stale, accepted = approved_from_pool(pool_path, log_path)
    counts, groups = Counter(), set()
    for r in sorted(accepted, key=lambda a: (stable_seed(SEED, "finalize", a["source_id"]), a["source_id"])):
        g = r["assembly_group_id"]
        if g not in groups:
            groups.add(g)
            counts[r["scene"]] += 1
    result = {"pool": len(rows), "reviewed": len(current), "accepted_rows": len(accepted),
              "rejected": sum(d["decision"] == "reject" for d in current.values()),
              "pending": len(rows)-len(current), "accepted_independent_by_scene": {s:counts[s] for s in SCENES},
              "shortfall_to_20_per_scene": {s:max(0,20-counts[s]) for s in SCENES},
              "duplicate_accepted_group_rows": len(accepted)-len(groups),
              "stale_decisions_require_review": stale}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def finalize(pool_path, log_path, pilot, extra, out, report):
    no_overwrite(out, report)
    if not log_path.exists():
        raise FileNotFoundError(log_path)
    _, current, stale, accepted = approved_from_pool(pool_path, log_path)
    if stale:
        raise ValueError(f"Stale review decisions, re-review: {stale}")
    for path in extra:
        for r in approved_rows(path):
            if r["kind"] != "own":
                raise ValueError("--extra is for independently reviewed own videos only")
            p = Path(r["local_path"])
            if not p.is_absolute():
                p = (path.parent / p).resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
            r["local_path"] = str(p)
            r["media_sha256"] = sha256(p)
            accepted.append(r)
    exc = excluded(pilot)
    accepted = [r for r in accepted if not in_pilot(r, exc)]
    ids, groups, hashes, contents = set(), set(), set(), set()
    eligible = []
    # Deduplicate known recording groups *before* taking scene quotas.
    order = sorted(accepted, key=lambda r: (stable_seed(SEED, "finalize", r["source_id"]), r["source_id"]))
    for r in order:
        sid, g = checked_id(r["source_id"]), checked_id(r["assembly_group_id"])
        key, content = sha1_key(r.get("commons_sha1", "")), r.get("media_sha256", "")
        if r["scene"] not in SCENES:
            raise ValueError(f"Invalid scene {sid}")
        if sid in ids or g in groups or (key and key in hashes) or (content and content in contents):
            continue
        ids.add(sid); groups.add(g)
        if key: hashes.add(key)
        if content: contents.add(content)
        eligible.append(r)
    counts = Counter(r["scene"] for r in eligible)
    shortage = {s:20-counts[s] for s in SCENES if counts[s]<20}
    if shortage:
        raise ValueError(f"Insufficient approved independent recordings for balanced plan: {shortage}; no output written")
    selected = [r for s in SCENES for r in [x for x in eligible if x["scene"] == s][:20]]
    write_csv(out, SOURCE_FIELDS, sorted(selected, key=lambda r:r["source_id"]))
    result = {"selected": len(selected), "selected_by_scene": dict(Counter(r["scene"] for r in selected)),
              "eligible_by_scene": dict(counts), "approved_pool_rows": sum(d["decision"] == "accept" for d in current.values()),
              "selection_seed": SEED, "pool_sha256": sha256(pool_path), "review_sha256": sha256(log_path),
              "excluded_pilot_files": [{"file": str(p), "sha256": sha256(p)} for p in pilot],
              "extra_manifests": [{"file":str(p), "sha256":sha256(p)} for p in extra],
              "manifest_sha256": sha256(out),
              "rule": "First 20 per verified scene after stable SHA-256 seed ordering and group de-duplication, before model training"}
    write_json(report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return selected


def stats(root, out):
    if out.exists():
        raise FileExistsError(out)
    info = json.loads((root/"dataset_info.json").read_text(encoding="utf-8"))
    cfg = load_config(root/"dataset.yaml")
    if info["mode"] != "research" or cfg["split_counts"] != {"train":84, "val":18, "test":18}:
        raise ValueError("Statistics command expects the full research dataset")
    for name in ("sources","metadata","sequences"):
        if sha256(root/f"{name}.csv") != info[f"{name}_sha256"]:
            raise ValueError(f"Changed {name}.csv")
    if sha256(root/"dataset.yaml") != info["config_sha256"]:
        raise ValueError("Changed configuration")
    sources, rows, seqs = [read_csv(root/f"{x}.csv") for x in ("sources","metadata","sequences")]
    if (len(sources),len(rows),len(seqs)) != (120,8640,360):
        raise ValueError("Unexpected dataset dimensions")
    counts = [{"scene": s, **{split:sum(r["scene"]==s and r["split"]==split for r in sources) for split in SPLITS},
               "total":sum(r["scene"]==s for r in sources)} for s in SCENES]
    stats_rows = []
    for split in (*SPLITS, "all"):
        for v in VARIANTS:
            subset = [r for r in seqs if r["variant"]==v and (split=="all" or r["split"]==split)]
            a = [float(r["mask_coverage"])*100 for r in subset]
            stats_rows.append(dict(split=split,variant=v,sequences=len(a),mean_pct=statistics.mean(a),
                                   sample_sd_pct=statistics.stdev(a) if len(a)>1 else 0,
                                   min_pct=min(a),max_pct=max(a),
                                   bin_0=sum(r["target_coverage_bin"]=="0" for r in subset),
                                   bin_1=sum(r["target_coverage_bin"]=="1" for r in subset),
                                   bin_2=sum(r["target_coverage_bin"]=="2" for r in subset)))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"scene_split_counts.csv", ["scene",*SPLITS,"total"], counts)
    write_csv(out/"coverage_stats.csv", stats_rows[0].keys(), stats_rows)
    w,h = cfg["width"],cfg["height"]
    pos = sum(round(float(r["mask_coverage"])*w*h) for r in rows)
    result = {"sources":len(sources), "sequences":len(seqs),"pairs":len(rows),
              "pairs_by_split":dict(Counter(r["split"] for r in rows)),
              "pairs_by_variant":dict(Counter(r["variant"] for r in rows)),
              "licenses_by_source":dict(Counter(r["license"] for r in sources)),
              "positive_mask_pixels":pos, "all_mask_pixels":len(rows)*w*h,
              "global_foreground_fraction":pos/(len(rows)*w*h),
              "total_dataset_file_bytes":sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
              "dataset_info_sha256":sha256(root/"dataset_info.json"),
              "note":"Descriptive metadata statistics, not segmentation performance. Run validate --deep separately; no image files validated here."}
    write_json(out/"summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p=sub.add_parser("pool"); p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--exclude", nargs="+", type=Path, required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--report",type=Path,required=True)
    for name in ("review","status","finalize"):
        p=sub.add_parser(name); p.add_argument("--pool",type=Path,required=True); p.add_argument("--log",type=Path,required=True)
        if name=="review":
            p.add_argument("--scene",choices=SCENES); p.add_argument("--id")
        if name=="finalize":
            p.add_argument("--exclude",nargs="+",type=Path,required=True)
            p.add_argument("--extra",nargs="*",type=Path,default=[])
            p.add_argument("--out",type=Path,required=True); p.add_argument("--report",type=Path,required=True)
    p=sub.add_parser("stats"); p.add_argument("--dataset",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if a.cmd=="pool": pool(expand(a.inputs),a.exclude,a.out,a.report)
    elif a.cmd=="review": review(a.pool,a.log,a.scene,a.id)
    elif a.cmd=="status": status(a.pool,a.log)
    elif a.cmd=="finalize": finalize(a.pool,a.log,a.exclude,a.extra,a.out,a.report)
    elif a.cmd=="stats": stats(a.dataset,a.out)


if __name__=="__main__":
    try:
        main()
    except (ValueError, FileExistsError, FileNotFoundError, KeyError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        print("\nReview stopped; completed decisions are saved.")
