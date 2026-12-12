"""Stage 3 candidate readout for ViT4TS (encode-free; operates on the 21 per-view LMP vectors + raw series).

OAEF  --  Overlap-Attributed, Explaining-away Evidence Fusion
-------------------------------------------------------------
Channels (label-free):
  ctx : ViT4TS window-context evidence.  Per-view vectors S_v(c) are decomposed into a view baseline
        b_v = q25_c S_v(c) and a column excess e_v(c) = S_v(c) - b_v.  Attribution:
          'gt'     : ctx(t) = min_{v covers t} b_v + mean_{v covers t} e_v(t)      (minimum-cover / group-testing)
          'stitch' : ctx(t) = mean_{v covers t} S_v(t)                             (original ViT4TS stitch)
  num : local-shape evidence, NUM_knn1_m4 (m=4 matrix-profile 1-NN), per-series robust-z (narrow support).
  lvl : sustained-level evidence |median_17(prep(x)) - median(prep(x))| on the detrended, MAD-scaled series.
Calibration: every channel -> normal-tail surprise u = -log10 P0(S > s), P0 = pooled N0/N1 of OTHER series
             (empirical below the 99th percentile, exponential tail above).  The ctx channel is NOT per-series
             standardised (its MAD is inflated by events/halo); narrow channels are.
Explaining away: sharp surprise u_s = max(u_num, u_lvl); explaining events E = runs of u_s above the pooled normal
             99.9% level, dilated by `pad`.  Outside E the ctx channel is recomputed from views that do not
             intersect E; if every covering view intersects E the point's context is 'explained' (set to the
             normal median view baseline).  Inside E the full ctx is kept.
Fusion: dense = Stouffer of probit(u_ctx), probit(u_s); sparse = max(u_ctx, u_s); each re-calibrated on the
        normal pool; 'omni' = max(dense, sparse) (also 'dense', 'max').
All fitted quantities come from the other bases' N0/N1 only (outer-LOBO contract of s3_eval).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import norm

import s3_eval as E
import p2x_numeric as pn

STARTS, T, WIN = E.STARTS, E.T, E.WIN
VERSION = "s3_method/OAEF-1.0"


class TailCal:
    """normal-only empirical tail transform with exponential extrapolation: s -> -log10 P_normal(S > s)."""

    def __init__(self, normal_values):
        v = np.sort(np.concatenate([np.ravel(a) for a in normal_values]))
        self.v, self.n = v, len(v)
        top = v[int(0.99 * self.n):]
        self.q = top[0]
        self.beta = max(float(np.mean(top - self.q)), 1e-12)

    def __call__(self, s):
        s = np.asarray(s, float)
        n_gt = self.n - np.searchsorted(self.v, s, side="right")
        out = -np.log10((n_gt + 1.0) / (self.n + 1.0))
        hi = s > self.q
        out[hi] = 2.0 + (s[hi] - self.q) / self.beta / np.log(10)
        return out


def u2z(u):
    return norm.isf(np.clip(10.0 ** (-np.asarray(u, float)), 1e-300, 1.0))


def ch_num(it):
    if "_numz" not in it:
        it["_numz"] = E.robust_z(it["num"])
    return it["_numz"]


def ch_lvl(it, w=17):
    if "_lvl" not in it:
        y = pn.prep(it["raw"])
        it["_lvl"] = np.abs(median_filter(y, size=w, mode="nearest") - np.median(y))
    return it["_lvl"]


SHARP = {"num": ch_num, "lvl": ch_lvl}


def runs(mask):
    idx = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, int), [0]])))
    return list(zip(idx[::2], idx[1::2]))


def dilate(mask, pad):
    out = np.asarray(mask, bool).copy()
    for a, b in runs(mask):
        out[max(0, a - pad):min(T, b + pad)] = True
    return out


def view_hits(mask):
    return np.array([bool(mask[s:s + WIN].any()) for s in STARTS])


def ctx_gt(V, q, hit=None, inside=None, fill=None):
    b = np.quantile(V, q, axis=1)
    loc = E.stitch(V - b[:, None])
    Bm = E.view_matrix(np.repeat(b[:, None], WIN, 1))
    cmin_all = np.nanmin(Bm, 0)
    if hit is None or not hit.any():
        return cmin_all + loc
    Bc = Bm.copy()
    Bc[hit] = np.nan
    avail = np.isfinite(Bc).any(0)
    cmin = np.full(T, fill)
    cmin[avail] = np.nanmin(Bc[:, avail], 0)
    cmin = np.where(inside, cmin_all, cmin)
    return cmin + loc


def ctx_stitch(V, hit=None, inside=None, fill=None):
    base = E.stitch(V)
    if hit is None or not hit.any():
        return base
    sums, cnt = np.zeros(T), np.zeros(T)
    for i, s in enumerate(STARTS):
        if not hit[i]:
            sums[s:s + WIN] += V[i]
            cnt[s:s + WIN] += 1
    out = np.full(T, fill, float)
    ok = cnt > 0
    out[ok] = sums[ok] / cnt[ok]
    return np.where(inside, base, out)


class OAEF(E.Method):
    def __init__(self, name="OAEF", attribution="gt", sharp=("num", "lvl"), explain=True, fusion="omni",
                 q=0.25, pad=8, gate_q=0.999, views_key="lmp_views"):
        self.name, self.attribution, self.sharp, self.explain, self.fusion = name, attribution, tuple(sharp), explain, fusion
        self.q, self.pad, self.gate_q, self.views_key = q, pad, gate_q, views_key

    def config(self):
        return {k: getattr(self, k) for k in ("name", "attribution", "sharp", "explain", "fusion", "q", "pad",
                                              "gate_q", "views_key")} | {"version": VERSION}

    def _sharp_u(self, it, st):
        return np.max([st["sharp_cal"][k](SHARP[k](it)) for k in self.sharp], 0) if self.sharp else np.zeros(T)

    def _ctx(self, it, mask, st):
        V = it[self.views_key]
        hit = inside = None
        if mask is not None and mask.any():
            hit, inside = view_hits(mask), mask
        if self.attribution == "gt":
            return ctx_gt(V, self.q, hit, inside, st["fill"]["gt"])
        return ctx_stitch(V, hit, inside, st["fill"]["stitch"])

    def _mask(self, u_s, st):
        if not self.explain or not self.sharp:
            return None
        return dilate(u_s > st["gate"], self.pad)

    def fit(self, normal):
        st = {}
        if self.sharp:
            st["sharp_cal"] = {k: TailCal([SHARP[k](x) for x in normal]) for k in self.sharp}
        US = [self._sharp_u(x, st) for x in normal]
        st["gate"] = float(np.quantile(np.concatenate(US), self.gate_q)) if self.sharp else np.inf
        st["fill"] = {"gt": float(np.median([np.quantile(x[self.views_key], self.q, axis=1) for x in normal])),
                      "stitch": float(np.median([E.stitch(x[self.views_key]) for x in normal]))}
        C = [self._ctx(x, self._mask(u, st), st) for x, u in zip(normal, US)]
        st["ctx_cal"] = TailCal(C)
        UC = [st["ctx_cal"](c) for c in C]
        if self.sharp:
            st["dense"] = TailCal([(u2z(a) + u2z(b)) / np.sqrt(2) for a, b in zip(UC, US)])
            st["sparse"] = TailCal([np.maximum(a, b) for a, b in zip(UC, US)])
        return st

    def score(self, it, st):
        u_s = self._sharp_u(it, st)
        m = self._mask(u_s, st)
        u_c = st["ctx_cal"](self._ctx(it, m, st))
        if self.fusion == "ctx" or not self.sharp:
            return u_c
        d = st["dense"]((u2z(u_c) + u2z(u_s)) / np.sqrt(2))
        sp = st["sparse"](np.maximum(u_c, u_s))
        return {"omni": np.maximum(d, sp), "dense": d, "max": sp}[self.fusion]

    def diagnostics(self, it, st):
        u_s = self._sharp_u(it, st)
        m = self._mask(u_s, st)
        return {"mask": m if m is not None else np.zeros(T, bool), "u_sharp": u_s}
