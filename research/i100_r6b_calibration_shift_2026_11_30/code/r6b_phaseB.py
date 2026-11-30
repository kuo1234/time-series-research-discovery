"""Phase B (PROTOCOL §4): can label-free proxies predict each series' background q99 relative to tau0?

Target y = (q99(bg) - tau0) / s, s = pooled IQR of the TRAINING fold's N0/N1 background (bg8 by default).
Models fit inside each training fold only:
  CONST   training mean of y
  BIN     6 quantile bins of the proxy (training edges), shrunk to the training mean with lambda=5; out-of-range -> edge bin
Splits: LOBO (30), leave-base-x-strong-type-out (test base b, type t; train other bases without type t), leave-generator-out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

NBIN, LAM = 6, 5.0
PROXIES = ("c1", "c2", "c3", "kappa")       # kappa = oracle (needs paired N0), diagnostic only


def fit_bin(c: np.ndarray, y: np.ndarray):
    ok = np.isfinite(c) & np.isfinite(y)
    c, y = c[ok], y[ok]
    edges = np.unique(np.quantile(c, np.linspace(0, 1, NBIN + 1)))
    ybar = float(y.mean())
    idx = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, len(edges) - 2)
    est = []
    for j in range(len(edges) - 1):
        v = y[idx == j]
        est.append((len(v) * v.mean() + LAM * ybar) / (len(v) + LAM) if len(v) else ybar)
    return {"edges": edges, "est": np.array(est), "ybar": ybar, "lo": float(c.min()), "hi": float(c.max())}


def pred_bin(m, c: np.ndarray):
    c = np.asarray(c, float)
    idx = np.clip(np.searchsorted(m["edges"], c, side="right") - 1, 0, len(m["est"]) - 1)
    p = m["est"][idx]
    p = np.where(np.isfinite(c), p, m["ybar"])
    out = (c < m["lo"]) | (c > m["hi"]) | ~np.isfinite(c)
    return p, out


def add_target(df: pd.DataFrame, bg: str = "bg8", alpha: str = "0.01") -> pd.DataFrame:
    """Scale s per (arm, held-out base) = pooled IQR of N0/N1 background of the OTHER bases (fold-internal)."""
    d = df.copy()
    s = {}
    for arm, g in d[d.kind == "N"].groupby("arm"):
        for b in d.base.unique():
            s[(arm, b)] = float(g[g.base != b][f"{bg}_iqr"].median())
    d["s"] = [s[(a, b)] for a, b in zip(d.arm, d.base)]
    d["y"] = (d[f"{bg}_q99"] - d[f"tau0@{alpha}"]) / d["s"]
    return d


def splits(d: pd.DataFrame, scheme: str):
    """yield (name, train_mask, test_mask) over rows of ONE arm."""
    if scheme == "LOBO":
        for b in sorted(d.base.unique()):
            yield b, d.base != b, d.base == b
    elif scheme == "LTYPE":
        for t in sorted(d.strong.dropna().unique()):
            for b in sorted(d.base.unique()):
                yield f"{t}|{b}", (d.base != b) & (d.strong != t), (d.base == b) & (d.strong == t)
    elif scheme == "LGEN":
        for g in sorted(d.gen.unique()):
            yield g, d.gen != g, d.gen == g
    else:
        raise ValueError(scheme)


def heldout(d: pd.DataFrame, proxy: str, scheme: str, train_filter=None) -> pd.DataFrame:
    """Out-of-fold predictions for one arm. train_filter: optional boolean Series restricting training rows (N-only)."""
    rows = []
    for name, tr, te in splits(d, scheme):
        if train_filter is not None:
            tr = tr & train_filter
        if te.sum() == 0 or tr.sum() < 10:
            continue
        m = fit_bin(d.loc[tr, proxy].to_numpy(float), d.loc[tr, "y"].to_numpy(float))
        p, out = pred_bin(m, d.loc[te, proxy].to_numpy(float))
        t = d.loc[te, ["base", "cond", "kind", "strong", "pos", "gen", "y"]].copy()
        t["pred_bin"], t["pred_const"], t["outside"], t["fold"] = p, m["ybar"], out, name
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def mae_ratio(h: pd.DataFrame, kinds=("S", "WS")) -> dict:
    """Base-macro MAE of BIN vs CONST on the given kinds."""
    g = h[h.kind.isin(kinds)].assign(eb=lambda t: (t.pred_bin - t.y).abs(), ec=lambda t: (t.pred_const - t.y).abs())
    pb = g.groupby("base")[["eb", "ec"]].mean()
    return {"mae_bin": float(pb.eb.mean()), "mae_const": float(pb.ec.mean()), "ratio": float(pb.eb.mean() / pb.ec.mean()),
            "n_base_better": int((pb.eb < pb.ec).sum()), "n_base": len(pb), "outside": float(g.outside.mean())}


def spearman_table(d: pd.DataFrame, proxy: str) -> dict:
    sw = d[d.kind.isin(["S", "WS"])]
    out = {"all": spearmanr(d[proxy], d.y, nan_policy="omit")[0], "SWS": spearmanr(sw[proxy], sw.y, nan_policy="omit")[0]}
    for t, g in sw.groupby("strong"):
        out[f"type:{t}"] = spearmanr(g[proxy], g.y, nan_policy="omit")[0]
    wb = [spearmanr(g[proxy], g.y, nan_policy="omit")[0] for _, g in sw.groupby("base")]
    out["within_base_median"] = float(np.nanmedian(wb))
    return out
