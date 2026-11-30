"""Phase C (PROTOCOL §5): threshold-only arms on fixed scores; evaluation with the unchanged i94 evaluator.

All thresholds for test base b are fitted on the other bases only (LOBO), per arm. Scores are never modified.
  T0      pooled N0/N1 points of training bases (existing contract)
  TQ      base-equal mean of per-series q(1-alpha) of training N0/N1
  TMAD    median(s_x) + k * MAD(s_x) of the test series itself; k from training N0/N1 (pooled exceedance = alpha)
  ORACLE  per-series q(1-alpha) of the series' own bg8 points (label-defined, not deployable)
  PH_*    post-hoc only (PROTOCOL gate not met; see DEVIATIONS.md): tau0 + s * g(c), g = shrunk 6-bin fit on all training
          conditions (intervention-aware supervision)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r6b_data as rd
import r6b_phaseB as pB

KEYS = ("far_point", "far_point_halo", "fa_ep_per_1k", "recall_weak", "recall_strong", "cover_weak", "cover_strong",
        "joint_recall")


def mad(v):
    m = np.median(v)
    return m, float(np.median(np.abs(v - m)))


def fit_k(normals: list[np.ndarray], alpha: float) -> float:
    z = []
    for v in normals:
        m, a = mad(v)
        if a > 0:
            z.append((v - m) / a)
    return rd.pooled_tau(z, alpha)          # strict '>' rule on pooled robust z


def thresholds_for_base(store, rows_arm: pd.DataFrame, arm: str, b: str, alpha: float, posthoc_proxies=()):
    """-> dict cond -> {method: tau} for test base b."""
    train = [bb for bb in store if bb != b]
    normals = [store[bb]["scores"][(arm, c)] for bb in train for c in ("N0", "N1")]
    t0 = rd.pooled_tau(normals, alpha)
    tq = float(np.mean([np.mean([rd.series_tau(store[bb]["scores"][(arm, c)], alpha) for c in ("N0", "N1")]) for bb in train]))
    k = fit_k(normals, alpha)
    fits = {}
    if posthoc_proxies:
        d = pB.add_target(rows_arm)
        tr = d[d.base != b]
        s_b = float(d[d.base == b].s.iloc[0])
        for px in posthoc_proxies:
            fits[px] = (pB.fit_bin(tr[px].to_numpy(float), tr.y.to_numpy(float)), s_b)
    out = {}
    te = rows_arm[rows_arm.base == b].set_index("cond")
    for (a, c), s in store[b]["scores"].items():
        if a != arm:
            continue
        m, md = mad(s)
        th = {"T0": t0, "TQ": tq, "TMAD": (m + k * md) if md > 0 else t0, "ORACLE": float(te.loc[c, f"oracle_tau@{alpha:g}"])}
        for px, (f, sb) in fits.items():
            p, _ = pB.pred_bin(f, np.array([te.loc[c, px]], float))
            th[f"PH_{px}"] = t0 + sb * float(p[0])
        out[c] = th
    return out


Z = {0.01: 2.3263478740408408, 0.02: 2.053748910631823}       # norm.ppf(1 - alpha)


def fit_k_ms(normals, alpha):
    return rd.pooled_tau([(v - v.mean()) / v.std() for v in normals if v.std() > 0], alpha)


def tcrc(normals, alpha, grid=None):
    """Smallest tau with mean per-series FAR over training normals <= alpha (empirical, no finite-sample correction)."""
    v = np.unique(np.concatenate(normals))
    lo, hi = 0, len(v) - 1
    f = lambda t: np.mean([(x > t).mean() for x in normals])
    while lo < hi:                                      # mean FAR is non-increasing in tau
        mid = (lo + hi) // 2
        if f(v[mid]) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return float(v[lo])


def slide_tau(s, alpha):
    """VLM4TS@0be0fc5 sliding mean+z*std (win T//3, step T//10); returns per-point effective threshold.
    A point is flagged iff it exceeds the local threshold of ANY window containing it -> effective tau(t) = min over windows."""
    T = len(s)
    win, step = max(1, T // 3), max(1, T // 10)
    t = np.full(T, np.inf)
    for st in range(0, T, step):
        seg = s[st:min(st + win, T)]
        t[st:st + len(seg)] = np.minimum(t[st:st + len(seg)], seg.mean() + Z[alpha] * seg.std())
    return t


def extra_thresholds(store, arm, b, alpha):
    train = [bb for bb in store if bb != b]
    normals = [store[bb]["scores"][(arm, c)] for bb in train for c in ("N0", "N1")]
    return {"k_ms": fit_k_ms(normals, alpha), "tcrc": tcrc(normals, alpha)}


def run_extra(ev, store, arm: str, alpha: float) -> pd.DataFrame:
    """D2 controls (DEVIATIONS.md)."""
    recs = []
    tg = f"@{alpha:g}"
    for b in store:
        P = extra_thresholds(store, arm, b, alpha)
        M = store[b]["meta"]
        for (a, c), s in store[b]["scores"].items():
            if a != arm:
                continue
            lab = M[c]["labels"]
            m, md = mad(s)
            th = {"VLM_MS": s.mean() + Z[alpha] * s.std(), "VLM_MED": m + Z[alpha] * md,
                  "TMS": s.mean() + P["k_ms"] * s.std(), "TSELF": rd.series_tau(s, alpha), "TCRC": P["tcrc"]}
            for meth, tau in th.items():
                e = ev.evaluate(s, lab, thresholds={alpha: float(tau)}, compute_vus=False)
                recs.append({"arm": arm, "alpha": alpha, "base": b, "cond": c, **rd.cond_fields(c), "method": meth, "tau": float(tau),
                             **{kk: e.get(f"{kk}{tg}", np.nan) for kk in KEYS}})
            e = ev.evaluate(s - slide_tau(s, alpha), lab, thresholds={alpha: 0.0}, compute_vus=False)
            recs.append({"arm": arm, "alpha": alpha, "base": b, "cond": c, **rd.cond_fields(c), "method": "VLM_SLIDE", "tau": np.nan,
                         **{kk: e.get(f"{kk}{tg}", np.nan) for kk in KEYS}})
    return pd.DataFrame(recs)


def run(ev, store, rows: pd.DataFrame, arm: str, alpha: float, posthoc_proxies=()) -> pd.DataFrame:
    ra = rows[rows.arm == arm].reset_index(drop=True)
    recs = []
    for b in store:
        TH = thresholds_for_base(store, ra, arm, b, alpha, posthoc_proxies)
        M = store[b]["meta"]
        for c, th in TH.items():
            s = store[b]["scores"][(arm, c)]
            lab = M[c]["labels"]
            for meth, tau in th.items():
                e = ev.evaluate(s, lab, thresholds={alpha: tau}, compute_vus=False)
                tg = f"@{alpha:g}"
                recs.append({"arm": arm, "alpha": alpha, "base": b, "cond": c, **rd.cond_fields(c), "method": meth, "tau": tau,
                             **{kk: e.get(f"{kk}{tg}", np.nan) for kk in KEYS}})
    return pd.DataFrame(recs)
