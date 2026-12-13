"""Post-build integrity checks only; no scoring or detector evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def raw_sha(x: np.ndarray) -> str:
    payload = np.ascontiguousarray(x, dtype="<f8").view(np.uint8)
    return hashlib.sha256(payload).hexdigest()


def load_one(root: Path, name: str):
    path = root / name
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if sha256_file(path) != manifest["cases_npz_sha256"]:
        raise AssertionError(f"{name}: NPZ sha256 mismatch")
    with np.load(path, allow_pickle=False) as archive:
        x = archive["x"]
        keys = json.loads(str(archive["keys_json"].item()))
        labels = json.loads(str(archive["labels_json"].item()))
        metadata = json.loads(str(archive["meta_json"].item()))
    if x.dtype != np.float64 or x.ndim != 2 or x.shape[1] != 1440:
        raise AssertionError(f"{name}: bad x dtype/shape {x.dtype} {x.shape}")
    if not np.isfinite(x).all():
        raise AssertionError(f"{name}: non-finite sample")
    n = len(x)
    if not (len(keys) == len(labels) == len(metadata) == n):
        raise AssertionError(f"{name}: NPZ arrays do not align")
    if n != manifest["n_cases"] or n * 21 != manifest["n_views"]:
        raise AssertionError(f"{name}: case/view count mismatch")
    if len(manifest["cases"]) != n:
        raise AssertionError(f"{name}: manifest case count mismatch")
    seen = set()
    for i, (key, label, meta, record) in enumerate(
        zip(keys, labels, metadata, manifest["cases"])
    ):
        pair = tuple(key)
        if pair in seen:
            raise AssertionError(f"{name}: duplicate key {pair}")
        seen.add(pair)
        if pair != (record["base"], record["condition"]):
            raise AssertionError(f"{name}: manifest key order mismatch at {i}")
        if raw_sha(x[i]) != record["raw_sha256"]:
            raise AssertionError(f"{name}: raw SHA mismatch at {pair}")
        if len(record["view_pixel_sha256"]) != 21 or any(
            not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in record["view_pixel_sha256"]
        ):
            raise AssertionError(f"{name}: invalid per-view hash list at {pair}")
        if label.get("T") != 1440 or meta.get("base") != pair[0]:
            raise AssertionError(f"{name}: label/meta mismatch at {pair}")
        for event in label.get("events", []):
            if not (0 <= int(event["start"]) < int(event["end"]) <= 1440):
                raise AssertionError(f"{name}: invalid event span at {pair}")
        if len(record.get("events_visibility", [])) != len(
            label.get("events", [])
        ):
            raise AssertionError(f"{name}: visibility manifest count mismatch")
        if any(not row["visible"] for row in record["events_visibility"]):
            raise AssertionError(f"{name}: invisible event in manifest")
    if not manifest["visibility"]["all_visible"]:
        raise AssertionError(f"{name}: aggregate visibility failed")
    return x, keys, labels, metadata, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semi-dir", required=True)
    parser.add_argument("--ucr-dir", required=True)
    args = parser.parse_args()
    semi = load_one(Path(args.semi_dir).expanduser(), "cases.npz")
    ucr = load_one(Path(args.ucr_dir).expanduser(), "cases.npz")
    _, semi_keys, _, semi_meta, semi_manifest = semi
    _, ucr_keys, ucr_labels, ucr_meta, ucr_manifest = ucr

    semi_groups = {}
    for (base, condition) in semi_keys:
        semi_groups.setdefault(base, set()).add(condition)
    if len(semi_groups) != 6 or any(len(v) != 29 for v in semi_groups.values()):
        raise AssertionError("CONF3_SEMI must contain 6 bases x 29 conditions")
    for base in semi_manifest["bases"]:
        a = base["N0_source_range"]
        b = base["N1_source_range"]
        if max(a[0], b[0]) < min(a[1], b[1]):
            raise AssertionError(f"overlapping semi normal slices: {base['name']}")

    ucr_groups = {}
    for (base, condition) in ucr_keys:
        ucr_groups.setdefault(base, set()).add(condition)
    if any(conditions != {"N0", "UCR"} for conditions in ucr_groups.values()):
        raise AssertionError("each CONF3_UCR base must have N0 and UCR only")
    if len(ucr_groups) > 32:
        raise AssertionError("CONF3_UCR exceeds 32 bases")

    semi_files = set(semi_manifest["semi_ucr_excluded_filenames"])
    ucr_files = {
        base["source_file"]
        for base in ucr_manifest["bases"]
        if base.get("source_file")
    }
    if semi_files & ucr_files:
        raise AssertionError("a UCR file appears in both confirmation splits")
    for key, label, meta in zip(ucr_keys, ucr_labels, ucr_meta):
        if key[1] == "UCR":
            events = label.get("events", [])
            if len(events) != 1:
                raise AssertionError(f"{key}: expected exactly one UCR event")
            event = events[0]
            if event["cls"] != ("weak" if event["end"] - event["start"] <= 40 else "strong"):
                raise AssertionError(f"{key}: UCR class/length mismatch")
            if "raw_length=" not in event["type"] or "UCR_" not in event["type"]:
                raise AssertionError(f"{key}: missing original UCR provenance")
    total_views = semi_manifest["n_views"] + ucr_manifest["n_views"]
    if total_views > 5700:
        raise AssertionError(f"view budget exceeded: {total_views}")
    print(
        json.dumps(
            {
                "semi_bases": len(semi_groups),
                "semi_cases": semi_manifest["n_cases"],
                "semi_views": semi_manifest["n_views"],
                "ucr_bases": len(ucr_groups),
                "ucr_cases": ucr_manifest["n_cases"],
                "ucr_views": ucr_manifest["n_views"],
                "total_views": total_views,
                "all_events_visible": (
                    semi_manifest["visibility"]["all_visible"]
                    and ucr_manifest["visibility"]["all_visible"]
                ),
                "no_ucr_filename_overlap": not bool(semi_files & ucr_files),
                "all_npz_raw_hashes_match": True,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
