#!/usr/bin/env python3
"""Stage 4 development-data loader and label-statistics manifest builder.

Raw series and point labels are written only to the remote S4_BENCH data tree.
The local CSV manifest contains hashes, membership flags, and aggregate event
length statistics, never per-point labels or event locations.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

SEED = 202712060001
UCR_MEMBER = "UCR_Anomaly_FullData/"
UCR_OUTER = "UCR_TimeSeriesAnomalyDatasets2021.zip"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(x: np.ndarray) -> str:
    """Hash normalized little-endian float64 values (stable across hosts)."""
    a = np.ascontiguousarray(np.asarray(x, dtype="<f8"))
    return sha256_bytes(a.view(np.uint8).tobytes())


def z_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if not np.isfinite(sd) or sd <= 1e-15:
        return np.zeros_like(x)
    return (x - mu) / sd


def runs(label: np.ndarray) -> list[tuple[int, int]]:
    """Return maximal [start,end) positive runs."""
    y = np.asarray(label, dtype=bool)
    edges = np.diff(np.r_[False, y, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(),
                    np.flatnonzero(edges == -1).tolist()))


def event_stats(label: np.ndarray) -> dict[str, object]:
    lengths = np.asarray([b - a for a, b in runs(label)], dtype=np.int64)
    return {
        "event_count": int(len(lengths)),
        "event_len_min": int(lengths.min()) if len(lengths) else 0,
        "event_len_median": float(np.median(lengths)) if len(lengths) else 0.0,
        "event_len_mean": float(lengths.mean()) if len(lengths) else 0.0,
        "event_len_p90": float(np.quantile(lengths, 0.9)) if len(lengths) else 0.0,
        "event_len_max": int(lengths.max()) if len(lengths) else 0,
        "event_points": int(lengths.sum()) if len(lengths) else 0,
    }


def _csv_name_list(path: Path) -> set[str]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    if frame.empty:
        return set()
    return {PurePosixPath(str(v)).name for v in frame.iloc[:, 0].dropna()}


def _write_remote_record(out_dir: Path, record: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = hashlib.sha256(record["id"].encode()).hexdigest()[:24]
    path = out_dir / f"{safe}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["id"].item()) == record["id"] and str(saved["sha256"].item()) == record["sha256"]:
                return path
        raise RuntimeError(f"remote record collision/corruption: {path}")
    np.savez_compressed(
        path,
        id=np.asarray(record["id"]),
        x=np.asarray(record["x"], dtype=np.float64),
        label=np.asarray(record["label"], dtype=np.uint8),
        sha256=np.asarray(record["sha256"]),
        z_sha256=np.asarray(record["z_sha256"]),
        events_json=np.asarray(json.dumps(runs(record["label"]))),
        meta_json=np.asarray(json.dumps(record["meta"], sort_keys=True)),
    )
    return path


def _load_tsb(zip_path: Path, eva_csv: Path, tuning_csv: Path) -> list[dict]:
    eva, tuning = _csv_name_list(eva_csv), _csv_name_list(tuning_csv)
    out: list[dict] = []
    with zipfile.ZipFile(zip_path) as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if len(csv_members) != 870:
            raise ValueError(f"expected 870 TSB-AD-U CSVs, found {len(csv_members)}")
        by_name = {PurePosixPath(m).name: m for m in csv_members}
        for name in sorted(by_name):
            raw = zf.read(by_name[name])
            df = pd.read_csv(io.BytesIO(raw)).dropna().reset_index(drop=True)
            if "Data" not in df or "Label" not in df:
                raise ValueError(f"{name}: expected Data and Label columns")
            x = df["Data"].to_numpy(dtype=np.float64)
            label = (df["Label"].to_numpy(dtype=np.int64) == 1).astype(np.uint8)
            if not np.isfinite(x).all() or len(x) != len(label):
                raise ValueError(f"{name}: non-finite or mismatched values/labels")
            m = re.search(r"(?:^|_)tr_(\d+)(?:_|$)", name)
            if not m:
                raise ValueError(f"cannot parse train_end from {name}")
            family = name.split("_")[1] if len(name.split("_")) > 1 else "unknown"
            stem = Path(name).stem
            xsha, zsha = array_sha256(x), array_sha256(z_normalize(x))
            rec = {
                "id": f"TSBADU::{stem}", "dataset": "TSB-AD-U", "family": family,
                "T": int(len(x)), "train_end": min(int(m.group(1)), len(x)),
                "source_file": name, "sha256": xsha, "z_sha256": zsha,
                "eva_member": name in eva, "tuning_member": name in tuning,
                "x": x, "label": label, "meta": {"source_dataset": "TSB-AD-U", "source_file": name},
            }
            rec.update(event_stats(label))
            out.append(rec)
    return out


def _load_ucr(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path) as outer:
        members = [m for m in outer.namelist() if PurePosixPath(m).name == UCR_OUTER]
        if len(members) != 1:
            raise ValueError(f"expected one nested {UCR_OUTER}, found {len(members)}")
        inner_bytes = outer.read(members[0])
    out: list[dict] = []
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        members = sorted(m for m in inner.namelist()
                         if UCR_MEMBER in m and m.lower().endswith(".txt"))
        if len(members) != 250:
            raise ValueError(f"expected 250 UCR full-data series, found {len(members)}")
        for member in members:
            name = PurePosixPath(member).name
            m = re.search(r"_(\d+)_(\d+)_(\d+)\.txt$", name)
            if not m:
                raise ValueError(f"cannot parse UCR filename annotations: {name}")
            train_end, start, end = map(int, m.groups())
            x = np.loadtxt(io.BytesIO(inner.read(member)), dtype=np.float64, ndmin=1)
            if not np.isfinite(x).all() or not (0 <= train_end <= start <= end <= len(x)):
                raise ValueError(f"invalid UCR values/annotation in {name}")
            label = np.zeros(len(x), dtype=np.uint8)
            if end > start:
                label[start:end] = 1  # Archive endpoints are interpreted [start,end), per Stage 3 loader.
            stem = Path(name).stem
            family_match = re.search(r"_UCR_Anomaly_(.+?)_\d+_\d+_\d+$", stem)
            family = family_match.group(1) if family_match else "UCR"
            family = re.sub(r"^DISTORTED", "", family)
            xsha, zsha = array_sha256(x), array_sha256(z_normalize(x))
            rec = {
                "id": f"UCR2021::{stem}", "dataset": "UCR-Archive-2021", "family": family,
                "T": int(len(x)), "train_end": train_end, "source_file": name,
                "sha256": xsha, "z_sha256": zsha, "eva_member": False, "tuning_member": False,
                "x": x, "label": label,
                "meta": {"source_dataset": "UCR-Archive-2021", "source_file": name,
                         "annotation_convention": "[start,end); zero-width metadata remains unlabeled",
                         "event_start": start, "event_end": end},
            }
            rec.update(event_stats(label))
            out.append(rec)
    return out


def build_manifest(tsb_zip: Path, eva_csv: Path, tuning_csv: Path, ucr_zip: Path,
                   remote_data_dir: Path, manifest_out: Path) -> pd.DataFrame:
    records = _load_tsb(tsb_zip, eva_csv, tuning_csv) + _load_ucr(ucr_zip)
    raw_index: dict[str, list[dict]] = {}
    z_index: dict[str, list[dict]] = {}
    artifacts = []
    for r in records:
        raw_index.setdefault(r["sha256"], []).append(r)
        z_index.setdefault(r["z_sha256"], []).append(r)
    for r in records:
        if r["dataset"] == "TSB-AD-U":
            candidates = raw_index.get(r["sha256"], [])
            match_type = "raw_sha256"
            if not candidates:
                candidates = z_index.get(r["z_sha256"], [])
                match_type = "z_sha256"
            matches = sorted(c["id"] for c in candidates if c["dataset"] == "UCR-Archive-2021")
        else:
            candidates = raw_index.get(r["sha256"], [])
            match_type = "raw_sha256"
            if not any(c["dataset"] == "TSB-AD-U" for c in candidates):
                candidates = z_index.get(r["z_sha256"], [])
                match_type = "z_sha256"
            matches = sorted(c["id"] for c in candidates if c["dataset"] == "TSB-AD-U")
        r["ucr_archive_match"] = "|".join(matches)
        r["ucr_match_type"] = match_type if matches else ""
        artifact_path = _write_remote_record(remote_data_dir, r)
        artifacts.append({
            "id": r["id"], "raw_sha256": r["sha256"], "z_sha256": r["z_sha256"],
            "remote_file": str(artifact_path), "output_sha256": file_sha256(artifact_path),
        })

    cols = ["id", "dataset", "family", "T", "train_end", "event_count", "event_points",
            "event_len_min", "event_len_median", "event_len_mean", "event_len_p90", "event_len_max",
            "sha256", "z_sha256", "source_file", "eva_member", "tuning_member",
            "ucr_archive_match", "ucr_match_type"]
    frame = pd.DataFrame([{k: r.get(k, "") for k in cols} for r in records], columns=cols)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(manifest_out, index=False)
    versions = {}
    from importlib.metadata import PackageNotFoundError, version
    for package in ("numpy", "pandas"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    remote_data_dir.parent.mkdir(parents=True, exist_ok=True)
    data_artifacts = {
        "seed": SEED, "packages": versions,
        "inputs": {
            "tsb_zip_sha256": file_sha256(tsb_zip), "eva_csv_sha256": file_sha256(eva_csv),
            "tuning_csv_sha256": file_sha256(tuning_csv), "ucr_zip_sha256": file_sha256(ucr_zip),
        },
        "records": artifacts,
    }
    (remote_data_dir.parent / "data_artifact_manifest.json").write_text(json.dumps(data_artifacts, indent=2))
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsb-zip", type=Path, default=Path("~/vlm4ts_phase_r/e_expand/dl/TSB-AD-U.zip").expanduser())
    ap.add_argument("--eva-csv", type=Path, default=Path("~/vlm4ts_phase_r/e_expand_smoke/exs/TSB-AD-U-Eva.csv").expanduser())
    ap.add_argument("--tuning-csv", type=Path, default=None)
    ap.add_argument("--ucr-zip", type=Path,
                    default=Path("~/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip").expanduser())
    ap.add_argument("--remote-data-dir", type=Path,
                    default=Path("~/core2612/S4_BENCH/data/series").expanduser())
    ap.add_argument("--manifest-out", type=Path,
                    default=Path("~/core2612/S4_BENCH/data/dev_series_v1.csv").expanduser())
    args = ap.parse_args()
    if args.tuning_csv is None:
        paths = sorted(Path("~/.claude-science-scratch/.claude-science/jobs").expanduser().glob("*/TSB-AD-U-Tuning.csv"))
        if not paths:
            raise FileNotFoundError("no TSB-AD-U-Tuning.csv found")
        args.tuning_csv = paths[0]
    frame = build_manifest(args.tsb_zip, args.eva_csv, args.tuning_csv, args.ucr_zip,
                           args.remote_data_dir, args.manifest_out)
    print(json.dumps({
        "n_total_keys": int(len(frame)),
        "by_dataset": frame.groupby("dataset").size().to_dict(),
        "n_tsb_eva": int(frame.eva_member.sum()),
        "n_tsb_tuning": int(frame.tuning_member.sum()),
        "n_tsb_ucr_matches": int(frame.query("dataset == 'TSB-AD-U'").ucr_archive_match.ne("").sum()),
        "n_ucr_matched_to_tsb": int(frame.query("dataset == 'UCR-Archive-2021'").ucr_archive_match.ne("").sum()),
        "manifest": str(args.manifest_out), "remote_data": str(args.remote_data_dir),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
