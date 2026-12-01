"""Shared constants / helpers for the P2 erratum of the P1 adapter pilot (CPU only; reads existing scores / CSVs, writes only under erratum/results).
Own re-implementation of the thresholded part of i94_eval (tau calibration, event hit, coverage, point FAR, false episodes)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

P1 = Path("/Users/kuo/Desktop/code/tsrd-i98/research/i98_r2_wavelet_temporal_adapter/reviews/adapter_pilot")
P1_CODE = P1 / "code"
EVAL_ROWS = P1 / "results" / "eval_rows.csv.gz"
SCORES = Path("/private/var/folders/zy/ns3pgk4n6cx4gd97sxt8w77h0000gn/T/opencode/p2/scores")
OUT = Path("/Users/kuo/Desktop/code/tsrd-i98/research/i98_r2_wavelet_temporal_adapter/reviews/p2/erratum/results")
OUT.mkdir(parents=True, exist_ok=True)

FAR, TOL, MERGE_GAP = 0.01, 8, 8
NORMAL = ("N0", "N1")
sys.path.insert(0, str(P1_CODE))
import numeric_controls as nc  # noqa: E402  (fusions RK / ZC5, identical to P1)


def calibrate_tau(arrs, far=FAR):
    v = np.concatenate([np.asarray(a, float).ravel() for a in arrs])
    k = int(np.floor(far * len(v)))
    srt = np.sort(v)[::-1]
    return float(srt[k]) if k < len(v) else float("-inf")


def point_mask(T, spans, pad=0):
    m = np.zeros(T, bool)
    for s, t in spans:
        m[max(0, s - pad):min(T, t + pad)] = True
    return m


def episodes(alarm, gap=MERGE_GAP):
    idx = np.flatnonzero(alarm)
    if len(idx) == 0:
        return []
    eps, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p - 1 > gap:
            eps.append((int(s), int(p) + 1))
            s = i
        p = i
    eps.append((int(s), int(p) + 1))
    return eps


def thresh_metrics(s, lab, tau):
    """event-level recall (max over [start-tol,end+tol) > tau), coverage, point FAR outside events+-tol, false episodes per 1k"""
    s = np.asarray(s, float)
    T = lab["T"]
    ev = [(e["start"], e["end"], e["cls"]) for e in lab["events"]]
    evmask = point_mask(T, [(a, b) for a, b, _ in ev], TOL)
    alarm = s > tau
    out = {}
    for cls in ("weak", "strong"):
        sp = [(a, b) for a, b, c in ev if c == cls]
        out[f"recall_{cls}"] = float(np.mean([s[max(0, a - TOL):min(T, b + TOL)].max() > tau for a, b in sp])) if sp else np.nan
        out[f"cover_{cls}"] = float(np.mean([alarm[a:b].mean() for a, b in sp])) if sp else np.nan
    nonev = ~evmask
    out["far_point"] = float(alarm[nonev].mean()) if nonev.any() else np.nan
    eps = episodes(alarm)
    out["fa_ep_per_1k"] = 1000.0 * sum(1 for a, b in eps if not evmask[a:b].any()) / T
    return out


def load_arms():
    """-> {(arm, readout, seed): {series_key: scores}} ; names follow eval_rows.csv.gz (arm, readout, seed as str)"""
    B = np.load(SCORES / "baselines.npz")
    src = defaultdict(dict)
    for k in B.files:
        sk, nm = k.rsplit("::", 1)
        src[(nm, "-", "-")][sk] = B[k]
    lmp = src[("BASE_LMP", "-", "-")]
    for sk in lmp:
        for g in ("MORLET", "STFT", "RAWD"):
            src[(f"RK(LMP+GO_{g})", "-", "-")][sk] = nc.fuse("RK", lmp[sk], src[(f"GO_{g}", "-", "-")][sk])
        if sk.startswith("E1") and sk in src[("NUM_knn1_m4", "-", "-")]:
            src[("RK(LMP+NUM)", "-", "-")][sk] = nc.fuse("RK", lmp[sk], src[("NUM_knn1_m4", "-", "-")][sk])
    for f in sorted(SCORES.glob("*_s?*.npz")):
        parts = f.stem.split("_")
        arm, seed, var = parts[0], parts[1][1:], "_".join(parts[2:])
        label = "AD-" + arm + (f"[{var}]" if var else "")
        D = np.load(f)
        for k in D.files:
            sk, ro = k.rsplit("::", 1)
            src[(label, ro, seed)][sk] = D[k]
    return src


def load_labels():
    return json.loads((SCORES / "labels.json").read_text())


def boot_ci(x, B=40000, seed=0, level=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))
