#!/usr/bin/env python3
"""CPU-only Stage-3 CONF2 mechanism evaluation using cached layer-12 tokens."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
DATA = HOME / "core2612/S3_MAIN/conf2"
OUT = HOME / "core2612/S4_MECH/conf2"
T, WIN, STRIDE, SIDE, D = 1440, 240, 60, 15, 896
STARTS = np.arange(0, T - WIN + 1, STRIDE)
SEED = 202712060601

# Reuse the pinned Stage-3/Stage-2 readout implementation and the frozen i94 metric code.
REPO = HOME / "core2612/S2_PILOT/tsrd-core"
sys.path.insert(0, str(REPO / "research/i96_r1_temporal_refinement_2026_11_27/code"))
sys.path.insert(0, str(REPO / "research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94"))
import i96_core  # noqa: E402
import i94_eval as ev  # noqa: E402
import torch  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_cov(x: np.ndarray, shrink: float) -> tuple[np.ndarray, np.ndarray]:
    """Population covariance ZCA, matching S4_MAIN/e3_whiten_mech.zca."""
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    xc = x - mean
    cov = xc.T @ xc / len(xc)
    cov *= 1.0 - shrink
    cov.flat[:: cov.shape[0] + 1] += shrink * np.trace(cov) / cov.shape[0]
    w, v = np.linalg.eigh(cov)
    return mean, (v * np.maximum(w, 1e-12) ** -0.5) @ v.T


def nuisance_cov(z: np.ndarray, shrink: float = 0.1):
    """Same-content view differences; return raw covariance, inverse square-root, pair count."""
    n, _, _, d = z.shape
    sums = np.zeros((d, d), dtype=np.float64)
    n_pairs = 0
    for j in (1, 2, 3):
        off = j * STRIDE / 16.0
        i0, frac = int(np.floor(off)), off - np.floor(off)
        cmax = SIDE - 1 - i0 - (1 if frac > 0 else 0)
        cols = np.arange(cmax + 1)
        pairs = np.flatnonzero(STARTS[j:] - STARTS[:-j] == j * STRIDE)
        for wi in pairs:
            a = z[wi + j][:, cols, :].astype(np.float64)
            b0 = z[wi][:, cols + i0, :].astype(np.float64)
            if frac:
                b1 = z[wi][:, cols + i0 + 1, :].astype(np.float64)
                b = (1.0 - frac) * b0 + frac * b1
            else:
                b = b0
            delta = (a - b).reshape(-1, d)
            sums += delta.T @ delta
            n_pairs += len(delta)
    cov = sums / (2.0 * n_pairs)
    invsqrt = invsqrt_cov(cov, shrink)
    return cov, invsqrt, n_pairs


def invsqrt_cov(cov: np.ndarray, shrink: float):
    d = cov.shape[0]
    shrunk = (1.0 - shrink) * cov
    shrunk.flat[:: d + 1] += shrink * np.trace(cov) / d
    w, v = np.linalg.eigh(shrunk)
    floor = max(1e-12, float(w[-1]) * 1e-12)
    return (v * np.maximum(w, floor) ** -0.5) @ v.T


def make_variants(tok: np.ndarray, lambdas=(0.1,)):
    z = np.asarray(tok, dtype=np.float32).reshape(len(tok), SIDE, SIDE, D)
    flat = z.reshape(-1, D).astype(np.float64)
    posmean = z.mean(axis=0, keepdims=True, dtype=np.float64)
    pos = (z.astype(np.float64) - posmean).reshape(-1, D)
    out = {"BASE": z.reshape(len(z), SIDE * SIDE, D)}
    mu, w = fit_cov(flat, 0.1)
    out["W"] = ((flat - mu) @ w).reshape(z.shape).astype(np.float32).reshape(len(z), -1, D)
    mu, w = fit_cov(pos, 0.1)
    out["PW"] = ((pos - mu) @ w).reshape(z.shape).astype(np.float32).reshape(len(z), -1, D)
    raw_n, wn_default, n_pairs = nuisance_cov(z, 0.1)
    ntrace = float(np.trace(raw_n))
    total_trace = float(np.var(flat, axis=0, ddof=1).sum())
    for lam in lambdas:
        wn = wn_default if abs(float(lam) - 0.1) < 1e-12 else invsqrt_cov(raw_n, float(lam))
        key = "NWP" if abs(lam - 0.1) < 1e-12 else f"NWP_lam{lam:g}"
        out[key] = (pos @ wn).reshape(z.shape).astype(np.float32).reshape(len(z), -1, D)
    return out, {
        "nuisance_pair_count": n_pairs,
        "nuisance_pair_available_count": n_pairs,
        "nuisance_covariance_trace": ntrace,
        "token_covariance_trace": total_trace,
        "nuis_trace_ratio": ntrace / total_trace if total_trace else np.nan,
        "shrinkage_lambda": 0.1,
    }


def score_grid(q: np.ndarray, starts=STARTS, k=3):
    """P-scale OEWK, all views as references and temporal-overlap exclusion."""
    n, npos, dim = q.shape
    q = q.astype(np.float32, copy=False)
    norms = np.linalg.norm(q, axis=2, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    ref = q.reshape(n * npos, dim)
    grid = np.empty((n, npos), dtype=np.float32)
    forbidden = np.abs(starts[:, None] - starts[None, :]) < WIN
    for i in range(n):
        # One [225, 4725] SGEMM per query view, then max over ref positions.
        sim = q[i] @ ref.T
        sim = sim.reshape(npos, n, npos).max(axis=2)
        sim[:, forbidden[i]] = -1.0
        kth = np.partition(0.5 * (1.0 - sim), k - 1, axis=1)[:, k - 1]
        grid[i] = kth
    return grid


def readout(grid: np.ndarray):
    g = torch.from_numpy(np.asarray(grid, dtype=np.float64).reshape(-1, SIDE, SIDE))
    vec = i96_core.grid_to_window_vectors(g, i96_core.coarse_centres()).cpu().numpy()
    out = np.zeros(T, dtype=np.float64)
    count = np.zeros(T, dtype=np.float64)
    for v, start in zip(vec, STARTS):
        out[start:start + WIN] += np.interp(
            np.linspace(0, len(v) - 1, WIN), np.arange(len(v)), v
        )
        count[start:start + WIN] += 1
    return out / np.maximum(count, 1)


def span(labels, cls):
    for e in labels.get("events", []):
        if e.get("cls") == cls:
            return int(e["start"]), int(e["end"])
    return None


def distance_to(s, T_=T):
    a, b = s
    t = np.arange(T_)
    return np.maximum(np.maximum(a - t, t - (b - 1)), 0)


def metric_values(scores, labels, tau):
    """Frozen analyze_headroom.metric_values semantics for CONF2."""
    ss, ws = span(labels, "strong"), span(labels, "weak")
    tol = np.zeros(T, bool)
    halo = np.zeros(T, bool)
    for e in labels.get("events", []):
        a, b = int(e["start"]), int(e["end"])
        tol[max(0, a - 8):min(T, b + 8)] = True
        halo[max(0, a - 240):min(T, b + 240)] = True
    alarm = scores > tau
    episodes = ev.alarm_episodes(alarm, merge_gap=8)
    false_eps = [(a, b) for a, b in episodes if not tol[a:b].any()]
    out = {
        "far_point_1pct": float(alarm[~tol].mean()),
        "far_point_halo_1pct": float(alarm[~halo].mean()) if (~halo).any() else np.nan,
        "fa_ep_per_1k_1pct": float(1000 * len(false_eps) / T),
        "false_episodes": int(len(false_eps)),
    }
    if ws:
        out["weak_local_ap"] = float(ev._local_ap(scores, labels, "weak", 16, 240))
        a, b = ws
        out["weak_recall_1pct"] = float(scores[max(0, a - 8):min(T, b + 8)].max() > tau)
        out["weak_coverage_1pct"] = float((scores[a:b] > tau).mean())
    if ss:
        out["strong_local_ap"] = float(ev._local_ap(scores, labels, "strong", 16, 240))
        a, b = ss
        out["strong_recall_1pct"] = float(scores[max(0, a - 8):min(T, b + 8)].max() > tau)
        out["strong_coverage_1pct"] = float((scores[a:b] > tau).mean())
        center = (a + b) // 2
        if b - a == 128:
            out["shift128_inner64_coverage_1pct"] = float(
                (scores[max(a, center - 32):min(b, center + 32)] > tau).mean()
            )
        dist = distance_to(ss)
        weak_ex = np.zeros(T, bool)
        if ws:
            wa, wb = ws
            weak_ex[max(0, wa - 8):min(T, wb + 8)] = True
        for lo, hi in ((9, 16), (17, 32), (33, 60), (61, 120)):
            mask = (dist >= lo) & (dist <= hi) & ~weak_ex
            out[f"halo_far_{lo}_{hi}_rate"] = float(alarm[mask].mean()) if mask.any() else np.nan
        if ws:
            y = np.zeros(T, dtype=int)
            y[ss[0]:ss[1]] = 1
            y[ws[0]:ws[1]] = 1
            out["vus_pr"] = float(ev.vus_pr(y, scores, window=16))
    return out


def group_of(cond):
    if cond.startswith("WS__"):
        return "WS"
    if cond.startswith("S__"):
        return "S"
    if cond.startswith("W__"):
        return "W"
    return cond


def paired_table(df, methods):
    metric_names = [
        "weak_local_ap", "weak_recall_1pct", "weak_coverage_1pct",
        "strong_coverage_1pct", "shift128_inner64_coverage_1pct",
        "far_point_1pct", "far_point_halo_1pct", "fa_ep_per_1k_1pct",
        "vus_pr", "halo_far_9_16_rate", "halo_far_17_32_rate",
        "halo_far_33_60_rate", "halo_far_61_120_rate",
    ]
    rows = []
    rng = np.random.default_rng(SEED)
    for group in ("WS", "S", "W", "N0", "N1", "BEN_LVL", "BEN_AMP"):
        sub = df[df.group == group]
        if sub.empty:
            continue
        pb = sub.groupby(["base", "method"], dropna=False)[metric_names].mean()
        for method in methods:
            if method == "BASE":
                continue
            for metric in metric_names:
                try:
                    a = pb.xs(method, level="method")[metric]
                    b = pb.xs("BASE", level="method")[metric]
                except KeyError:
                    continue
                pair = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
                if pair.empty:
                    continue
                delta = (pair.a - pair.b).to_numpy(float)
                ids = rng.integers(0, len(delta), size=(10_000, len(delta)))
                boot = delta[ids].mean(axis=1)
                rows.append({
                    "group": group, "method": method, "reference": "BASE",
                    "metric": metric, "delta": float(delta.mean()),
                    "ci_low": float(np.quantile(boot, .025)),
                    "ci_high": float(np.quantile(boot, .975)),
                    "n_bases": int(len(delta)),
                    "n_positive": int((delta > 1e-12).sum()),
                    "n_negative": int((delta < -1e-12).sum()),
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda-sensitivity", action="store_true",
                        help="also score NWP shrinkage 0.01 and 0.5")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(DATA.glob("*/*.npz"))
    if len(paths) != 243:
        raise RuntimeError(f"expected 243 immutable CONF2 records, found {len(paths)}")
    lambdas = (0.1, 0.01, 0.5) if args.lambda_sensitivity else (0.1,)
    records, score_map, diags = [], {}, []
    methods = ["BASE", "W", "PW", "NWP"] + (
        ["NWP_lam0.01", "NWP_lam0.5"] if args.lambda_sensitivity else []
    )
    for fi, path in enumerate(paths, 1):
        start_time = time.time()
        zf = np.load(path, allow_pickle=False)
        tok = zf["tok12"]
        labels = json.loads(str(zf["labels_json"]))
        meta = json.loads(str(zf["meta_json"]))
        base, cond = meta["base"], path.stem
        vars_, diag = make_variants(tok, lambdas)
        diag.update({"base": base, "condition": cond, "token_sha256": hashlib.sha256(
            np.ascontiguousarray(tok).view(np.uint8)).hexdigest()})
        diags.append(diag)
        for method in methods:
            grid = score_grid(vars_[method])
            scores = readout(grid)
            score_map[(base, cond, method)] = scores.astype(np.float32)
        print(f"{fi:03d}/243 {base}/{cond} pairs={diag['nuisance_pair_count']} "
              f"sec={time.time()-start_time:.1f}", flush=True)
    # The threshold for each held base is learned only from other bases' N0/N1,
    # after applying each item's own label-free transform and OEWK scorer.
    rows, tau_rows = [], []
    for held in sorted({key[0] for key in score_map}):
        train_keys = [
            (b, c) for b, c, _ in score_map
            if b != held and c in ("N0", "N1")
        ]
        for method in methods:
            tau = float(ev.calibrate_threshold(
                [score_map[(b, c, method)] for b, c in train_keys], 0.01
            )["tau"])
            tau_rows.append({"held_base": held, "method": method, "tau": tau,
                             "n_train_normal_items": len(train_keys)})
            for (b, cond, m), scores in score_map.items():
                if b != held or m != method:
                    continue
                path = DATA / b / f"{cond}.npz"
                zf = np.load(path, allow_pickle=False)
                labels = json.loads(str(zf["labels_json"]))
                metrics = metric_values(scores, labels, tau)
                rows.append({
                    "base": b, "condition": cond, "group": group_of(cond),
                    "method": method, "tau": tau, **metrics,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(tau_rows).to_csv(OUT / "thresholds.csv", index=False)
    pd.DataFrame(diags).to_csv(OUT / "covariance_diagnostics.csv", index=False)
    paired_table(df, methods).to_csv(OUT / "paired_bootstrap.csv", index=False)
    summary_metrics = [c for c in df.columns if c not in ("base", "condition", "group", "method", "tau")]
    summary = (df.groupby(["group", "method"])[summary_metrics]
               .mean(numeric_only=True).reset_index())
    summary.to_csv(OUT / "summary.csv", index=False)
    meta = {
        "n_records": len(paths), "n_bases": len({p.parent.name for p in paths}),
        "methods": methods, "nuisance_shrinkage_primary": 0.1,
        "sensitivity_lambdas": list(lambdas), "seed": SEED,
        "start_points": STARTS.tolist(), "window": WIN, "stride": STRIDE,
        "token_definition": "tok12 float32, immutable S3_MAIN CONF2 cache",
        "script_sha256": sha256(Path(__file__)),
        "inputs_sha256": hashlib.sha256(
            "".join(sha256(p) for p in paths).encode()
        ).hexdigest(),
        "metric_contract": "outer leave-one-base-out; tau at 1% point FAR pooled over other bases N0/N1",
        "runtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
