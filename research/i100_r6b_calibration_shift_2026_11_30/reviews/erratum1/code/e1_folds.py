"""R6-B Review Erratum 1 — fold-contained Phase B targets and post-hoc tau(c) arms (Reviewer 6115017674, P0-1..P0-5).

Every quantity that the original r6b_phaseB.add_target computed globally is rebuilt INSIDE each outer fold:
  tau0_fold   pooled strict-'>' threshold (i94 calibrate rule) of the fold's TRAIN-base N0/N1 points
  s_fold      'pooled'  : IQR of the pooled TRAIN N0/N1 points                       (primary, matches PROTOCOL wording)
              'medser'  : median of per-series IQR of TRAIN N0/N1 series (all points) (control; the original code used the
                          median of per-series bg8 IQR, which for N0/N1 is the same set of points)
  target      y = (q_alpha(series bg8) - tau0_fold) / s_fold for train AND test rows of that fold
              q_alpha 'disc' = strict-'>' order statistic at alpha (the threshold an oracle would deploy, primary)
                      'lin'  = numpy linear quantile 1-alpha (the original estimand, kept for parity)
Splits (rows of one arm): LOBO (test base b), LTYPE (test base b x strong type t; train = other bases without type t; normals from
other bases only), LGEN (test generator g; train rows AND normals from other generators only).
Nothing here reads a held-out base's (or held-out generator's) normal arrays when building the training side.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NBIN, LAM = 6, 5.0


# ----------------------------------------------------------------------------------------------- primitives
def strict_tau(v, alpha):
    """i94_eval.calibrate_threshold rule: tau = sorted_desc[floor(alpha*n)] -> fraction strictly above <= alpha."""
    arr = np.concatenate([np.ravel(a) for a in v]) if isinstance(v, (list, tuple)) else np.ravel(v)
    s = np.sort(arr)[::-1]
    k = int(np.floor(alpha * len(s)))
    return float(s[k]) if k < len(s) else float("-inf")


def iqr(v):
    q = np.quantile(np.ravel(v), [0.25, 0.75])
    return float(q[1] - q[0])


def fit_bin(c, y):
    """Shrunk 6-bin model (same rule as PROTOCOL §5) with explicit fallbacks:
    no finite training pair -> constant 0 model flagged 'empty'; one distinct c -> constant mean; NaN c at predict -> mean."""
    c = np.asarray(c, float)
    y = np.asarray(y, float)
    ok = np.isfinite(c) & np.isfinite(y)
    c, y = c[ok], y[ok]
    if len(c) == 0:
        return {"kind": "empty", "edges": np.array([0.0, 0.0]), "est": np.array([0.0]), "ybar": 0.0, "ymed": 0.0, "lo": np.nan, "hi": np.nan}
    ybar, ymed = float(y.mean()), float(np.median(y))
    edges = np.unique(np.quantile(c, np.linspace(0, 1, NBIN + 1)))
    if len(edges) < 2:
        return {"kind": "const", "edges": np.array([c[0], c[0]]), "est": np.array([ybar]), "ybar": ybar, "ymed": ymed,
                "lo": float(c[0]), "hi": float(c[0])}
    idx = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, len(edges) - 2)
    est = np.array([(np.sum(idx == j) * y[idx == j].mean() + LAM * ybar) / (np.sum(idx == j) + LAM) if np.any(idx == j) else ybar
                    for j in range(len(edges) - 1)])
    return {"kind": "bin", "edges": edges, "est": est, "ybar": ybar, "ymed": ymed, "lo": float(c.min()), "hi": float(c.max())}


def pred_bin(m, c):
    c = np.asarray(c, float)
    idx = np.clip(np.searchsorted(m["edges"], c, side="right") - 1, 0, len(m["est"]) - 1)
    p = np.where(np.isfinite(c), m["est"][idx], m["ybar"])
    if m["kind"] == "empty":
        return p, np.ones(len(c), bool)
    out = ~np.isfinite(c) | (c < m["lo"]) | (c > m["hi"])
    return p, out


# ----------------------------------------------------------------------------------------------- per-series cache
def series_table(store, arms, rd, alphas=(0.01, 0.02), bg_pad=8):
    """One row per (arm, base, cond): discrete and linear q_alpha of the bg8 points, plus label-free fields."""
    rows, normals = [], {}
    for b, D in store.items():
        M = D["meta"]
        for (arm, cond), s in D["scores"].items():
            if arm not in arms:
                continue
            m8 = rd.bg_mask(M[cond]["labels"], bg_pad)
            r = {"arm": arm, "base": b, "cond": cond, "gen": M[cond]["meta"]["gen"], **rd.cond_fields(cond)}
            for a in alphas:
                r[f"qdisc@{a:g}"] = strict_tau(s[m8], a)
                r[f"qlin@{a:g}"] = float(np.quantile(s[m8], 1 - a))
            rows.append(r)
            if cond in ("N0", "N1"):
                normals.setdefault(arm, {}).setdefault(b, []).append(np.asarray(s, float))
    return pd.DataFrame(rows), normals


def fold_coords(normals_arm, train_bases, alpha, s_mode="pooled"):
    arrs = [v for b in train_bases for v in normals_arm.get(b, [])]
    if not arrs:
        raise ValueError("fold has no training normal series")
    tau0 = strict_tau(arrs, alpha)
    if s_mode == "pooled":
        s = iqr(np.concatenate(arrs))
    elif s_mode == "medser":
        s = float(np.median([iqr(v) for v in arrs]))
    else:
        raise ValueError(s_mode)
    if not np.isfinite(s) or s <= 0:
        s = float(np.std(np.concatenate(arrs))) or 1.0
    return tau0, s


def splits(d: pd.DataFrame, scheme: str):
    """yield (name, train_rows, test_rows, train_bases_for_normals)."""
    bases = sorted(d.base.unique())
    if scheme == "LOBO":
        for b in bases:
            yield b, d.base != b, d.base == b, [x for x in bases if x != b]
    elif scheme == "LTYPE":
        for t in sorted(d.strong.dropna().unique()):
            for b in bases:
                yield f"{t}|{b}", (d.base != b) & (d.strong != t), (d.base == b) & (d.strong == t), [x for x in bases if x != b]
    elif scheme == "LGEN":
        g_of = d.drop_duplicates("base").set_index("base").gen
        for g in sorted(d.gen.unique()):
            yield g, d.gen != g, d.gen == g, [x for x in bases if g_of[x] != g]
    else:
        raise ValueError(scheme)


def heldout(T: pd.DataFrame, normals_arm, proxy: str, scheme: str, alpha=0.01, qkind="disc", s_mode="pooled", train_filter=None):
    """Out-of-fold predictions for ONE arm with fold-contained tau0/s/targets."""
    d = T.reset_index(drop=True)
    tf = None if train_filter is None else np.asarray(train_filter, bool)
    out = []
    for name, tr, te, train_bases in splits(d, scheme):
        tr = tr.to_numpy() & (tf if tf is not None else True)
        te = te.to_numpy()
        if te.sum() == 0 or tr.sum() < 10:
            continue
        tau0, s = fold_coords(normals_arm, train_bases, alpha, s_mode)
        y = (d[f"q{qkind}@{alpha:g}"].to_numpy(float) - tau0) / s
        m = fit_bin(d.loc[tr, proxy].to_numpy(float), y[tr])
        p, o = pred_bin(m, d.loc[te, proxy].to_numpy(float))
        t = d.loc[te, ["arm", "base", "cond", "kind", "strong", "pos", "gen"]].copy()
        t["y"], t["pred_bin"], t["pred_mean"], t["pred_median"], t["outside"] = y[te], p, m["ybar"], m["ymed"], o
        t["fold"], t["tau0"], t["s"] = name, tau0, s
        out.append(t)
    return pd.concat(out, ignore_index=True)


def mae_table(h: pd.DataFrame, kinds=("S", "WS")):
    g = h[h.kind.isin(kinds)].assign(eb=lambda t: (t.pred_bin - t.y).abs(), em=lambda t: (t.pred_mean - t.y).abs(),
                                     ed=lambda t: (t.pred_median - t.y).abs())
    pb = g.groupby("base")[["eb", "em", "ed"]].mean()
    return {"mae_bin": pb.eb.mean(), "mae_mean": pb.em.mean(), "mae_median": pb.ed.mean(),
            "ratio_vs_mean": pb.eb.mean() / pb.em.mean(), "ratio_vs_median": pb.eb.mean() / pb.ed.mean(),
            "n_base_better_vs_mean": int((pb.eb < pb.em).sum()), "n_base_better_vs_median": int((pb.eb < pb.ed).sum()),
            "n_base": len(pb), "outside": float(g.outside.mean())}


# ----------------------------------------------------------------------------------------------- post-hoc PH arms (fold-contained)
def ph_thresholds(T, normals_arm, proxy, alpha, scheme="LOBO", qkind="disc", s_mode="pooled"):
    """tau = tau0_fold + s_fold * g_fold(c) for every test row of every fold; returns DataFrame(base, cond, tau, outside, fold)."""
    d = T.reset_index(drop=True)
    out = []
    for name, tr, te, train_bases in splits(d, scheme):
        tr, te = tr.to_numpy(), te.to_numpy()
        if te.sum() == 0 or tr.sum() < 10:
            continue
        tau0, s = fold_coords(normals_arm, train_bases, alpha, s_mode)
        y = (d[f"q{qkind}@{alpha:g}"].to_numpy(float) - tau0) / s
        m = fit_bin(d.loc[tr, proxy].to_numpy(float), y[tr])
        p, o = pred_bin(m, d.loc[te, proxy].to_numpy(float))
        t = d.loc[te, ["arm", "base", "cond", "kind", "strong", "pos"]].copy()
        t["tau"], t["outside"], t["fold"], t["tau0"] = tau0 + s * p, o, name, tau0
        out.append(t)
    return pd.concat(out, ignore_index=True)
