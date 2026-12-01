"""Frozen numeric and LMP fusion probe; archived sources are read-only."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from bank import profile, representations

ARCHIVE = Path.home() / "i96_r1"
sys.path.insert(0, str(ARCHIVE / "code_v5"))
import i96_core as core
import i94_fixture as fx
from stageA_run import STRONG

R2 = ("HAAR", "DILATED", "FIR")
EXTRA = ("DIFF1", "ROLL32", "RAWZN32")
SEALED_VISION = ("BASE_LMP", "BASE_P", "TILE_P")
SEALED_NUMERIC = ("NUM_diff1", "NUM_knn1_m4", "NUM_knn1_m16")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def raw_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view(np.uint8)).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def checked_npz(path, digest=None):
    actual = sha(path)
    if digest is not None and actual != digest:
        raise ValueError(f"archive hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as bundle:
        return {k: bundle[k] for k in bundle.files}, actual


def raw32z(x):
    """Centered 32 points, [-15,+16], edge pad, remove per-subsequence level/RMS."""
    windows = sliding_window_view(np.pad(x, (15, 16), mode="edge"), 32)
    centered = windows - windows.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.mean(centered**2, axis=1, keepdims=True))
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 1e-12)


def local_scores(x, prefix):
    rep = representations(x)
    scores = {name: profile(rep[name]) for name in R2}
    assert set(scores) == set(R2), set(scores)
    scores["DIFF1"] = np.abs(np.diff(x, prepend=x[0]))
    scores["ROLL32"] = profile(rep["ROLL"])
    # Use the same candidate centres, k and Euclidean profile; the representation already removes local scale.
    scores["RAWZN32"] = profile(raw32z(x))
    return {k: np.asarray(v[:prefix], float) for k, v in scores.items()}


def with_fusion(scores):
    if "BASE_LMP" not in scores:
        return scores
    lmp = core.robust_z(scores["BASE_LMP"])
    haar = core.robust_z(scores["HAAR"])
    additions = {f"LMP_{name}": (lmp + core.robust_z(scores[name])) / 2 for name in R2 + EXTRA}
    additions["LMP_HAAR_SHIFT"] = (lmp + np.roll(haar, 120)) / 2
    additions["P_HAAR"] = (core.robust_z(scores["BASE_P"]) + haar) / 2
    return {**scores, **additions}


def dev_cases(base):
    entries = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
    path = ARCHIVE / "stageA"
    orig = read(path / "meta" / f"{base.name}.json")
    num = read(ARCHIVE / "numeric" / "meta" / f"{base.name}.json")
    vision, vhash = checked_npz(path / "scores" / f"{base.name}.npz",
                                 read(path / "run_summary.json")["bases"][base.name]["sha256"])
    numeric, nhash = checked_npz(ARCHIVE / "numeric" / "scores" / f"{base.name}.npz")
    assert set(entries) == set(orig) == set(num)
    cases = []
    for cond, rec in entries.items():
        meta = json.loads(json.dumps({k: rec[k] for k in ("labels", "meta")}))
        assert meta == orig[cond] == num[cond], (base.name, cond)
        scores = {arm: vision[f"{arm}|{cond}"] for arm in SEALED_VISION}
        scores.update({arm: numeric[f"{arm}|{cond}"] for arm in SEALED_NUMERIC})
        cases.append((cond, rec["x"], scores, meta))
    return cases, {"vision": vhash, "numeric": nhash}


def fragments(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]


def real_case(unit, record, label_info, num_info):
    path = Path(record["dir"]) / f"{unit}.csv"
    bench, prefix = record["bench"], record["Tc"]
    assert sha(path) == record["raw_sha256"], path
    frame = pd.read_csv(path)
    assert len(frame) == record["T"] and prefix == (len(frame) - 240) // 60 * 60 + 240
    assert all(num_info[k] == record[k] for k in ("bench", "dir", "T", "Tc"))
    vision, vhash = checked_npz(ARCHIVE / "stageC" / "scores" / f"{unit}.npz", record["scores_sha256"])
    numeric, nhash = checked_npz(ARCHIVE / "stageC_num" / "scores" / f"{unit}.npz", num_info["scores_sha256"])
    scores = {k: vision[k] for k in SEALED_VISION}
    scores.update({k: numeric[k] for k in SEALED_NUMERIC})
    ts = frame.timestamp.to_numpy()[:prefix]
    event_ids = [fragments((ts >= a) & (ts <= b)) for a, b in label_info]
    meta = dict(bench=bench, T=record["T"], Tc=prefix, events_by_original_id=event_ids)
    return [("REAL", frame.value.to_numpy(float), scores, meta)], {"vision": vhash, "numeric": nhash}


def save_unit(out, unit, cases, hashes, prefix_local):
    start = time.monotonic()
    all_scores, all_meta = {}, {}
    for cond, x, sealed, meta in cases:
        prefix = meta["Tc"] if "Tc" in meta else meta["labels"]["T"]
        scores = with_fusion({**sealed, **local_scores(x[:prefix] if prefix_local else x, prefix)})
        assert all(v.shape == (prefix,) and np.isfinite(v).all() for v in scores.values()), (unit, cond)
        all_scores.update({f"{arm}|{cond}": v for arm, v in scores.items()})
        all_meta[cond] = {**meta, "raw_sha256": raw_sha(x)}
    score_path = out / "scores" / f"{unit}.npz"
    meta_path = out / "meta" / f"{unit}.json"
    np.savez_compressed(score_path, **all_scores)
    write(meta_path, all_meta)
    return dict(unit=unit, conditions=len(all_meta), n_scores=len(all_scores), sources=hashes,
                score_sha256=sha(score_path), meta_sha256=sha(meta_path),
                seconds=time.monotonic() - start, peak_worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def job(arg):
    out, mode, unit, src, prefix_local = arg
    if mode == "dev":
        cases, hashes = dev_cases(src)
    elif mode == "real":
        cases, hashes = real_case(unit, *src)
    else:
        cases, hashes = src
    return save_unit(out, unit, cases, hashes, prefix_local)


def jobs(mode, out, clip_store, prefix_local):
    if mode == "dev":
        for base in fx.bases("DEV"):
            yield out, mode, base.name, base, prefix_local
    elif mode == "real":
        manifests = [read(ARCHIVE / d / "run_summary.json")["series"] for d in ("stageC", "stageC_num")]
        primary, numeric = manifests
        assert set(primary) == set(numeric) and len(primary) == 245
        files = {}
        for name, info in sorted(primary.items()):
            path = Path(info["dir"]) / "anomalies.csv"
            if path not in files:
                frame = pd.read_csv(path)
                if frame.signal.duplicated().any():
                    raise ValueError(f"duplicate label source signal in {path}")
                files[path] = dict(zip(frame.signal, frame.events.map(ast.literal_eval)))
            yield out, mode, name, (info, files[path][name], numeric[name]), prefix_local
    else:
        from frequency_fixture import cases
        grouped = defaultdict(list)
        for rec in cases():
            grouped[rec["base"]].append(rec)
        if clip_store:
            hashes = read(clip_store / "manifest.json")["score_hashes"]
            fixture = read(clip_store / "plan.json")["fixture"]
            identities = {(r["base"], r["cond"]): (r["raw_sha256"], r["labels"]) for r in fixture}
            assert len(fixture) == len(identities) == sum(map(len, grouped.values()))
        for base, records in grouped.items():
            scores, digest = checked_npz(clip_store / "scores" / f"{base}.npz", hashes[base]) if clip_store else ({}, None)
            data = []
            for r in records:
                c = r["cond"]
                if clip_store:
                    assert identities[(base, c)] == (raw_sha(r["x"]), r["labels"]), (base, c)
                sealed = {k: scores[f"{k}|{c}"] for k in ("BASE_LMP", "BASE_P")} if clip_store else {}
                details = r.get("details", r.get("meta", {}))
                data.append((c, r["x"], sealed, dict(labels=r["labels"], meta=details)))
            yield out, mode, base, (data, {"frequency_clip": digest}), prefix_local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "real", "frequency"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--frequency-clip", type=Path)
    parser.add_argument("--prefix-local", action="store_true", help="REAL sensitivity: restrict newly scored numeric branches to Tc")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.prefix_local and args.mode != "real":
        parser.error("--prefix-local is a REAL-only sensitivity")
    for sub in ("meta", "scores"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(job, jobs(args.mode, args.out, args.frequency_clip, args.prefix_local)))
    write(args.out / "manifest.json", dict(
        mode=args.mode, prefix_local=args.prefix_local, wall_seconds=time.monotonic() - t0, process_count=args.workers, cases=records,
        code_sha256={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("bank.py"))},
    ))
    print(args.mode, "units", len(records), "conditions", sum(r["conditions"] for r in records))


if __name__ == "__main__":
    main()
