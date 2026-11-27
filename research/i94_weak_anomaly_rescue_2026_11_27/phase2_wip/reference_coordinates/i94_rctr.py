"""i94_rctr.py -- Phase-2 track RCTR (reference-conditioned temporal rendering) for Issue #94.

Normalizers (all follow i94_pipeline.Normalizer: fit(x)->params, apply(x,params)->canvas z; hard clipping is done by the renderer's ylim):
  OWN / D1_SAFE / FullFix           : from i94_pipeline (baselines / oracle)
  RobustMAD   ('MAD')               : detrend (OLS), z = 0.5 + (y-med)/(K*1.4826*MAD)            -- non-inflating robust scale
  TrimQ       ('TRIM')              : D1_SAFE with q=(0.02,0.98)                                  -- trimmed range
  WinMed      ('WINMED')            : z = 0.5 + (y-med)/(W * median_k window-range)               -- unit = typical local range
  SelfRef     ('RS_*')              : zero-shot self-reference.  Numeric, label-free selection of 'trusted' windows (range <= rho*median
                                      window range, iterated with a line refit on the trusted points); detrend line and [lo,hi] come from the
                                      POOLED trusted points only; map to [0.1,0.9]; out-of-range handled by tail='clip' (renderer hard clip)
                                      or tail='soft' (log tail slope-break, see soft_tail()).
  SelfRef(oracle_spans)('RSO_*')    : same but the trusted windows are those not touching a labelled event  (DIAGNOSTIC ORACLE, label-using)
  FewShot     ('RH_*')              : reference = independent normal-only series `ref`; scale (range of its OLS-detrended values) comes from the
                                      reference; query supplies only a Theil-Sen line and its median.  (few-shot contract)
Scorer: RCTRScorer adds trust-gated M0/OEWK arms (memory/reference set restricted to numerically trusted windows).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import detrend
from scipy.stats import theilslopes

import i94_pipeline as pl

VERSION = "i94_rctr/1.0"
WIN, STEP = 240, 60
OUT_LO, OUT_HI = 0.1, 0.9
TMAX = 50.0           # soft tail: t=(u-0.9)/0.1 mapped by log1p(t)/log1p(TMAX)  (u up to 5.9 before hard clip at 1.0)
EPS = 1e-9


def starts(T):
    return list(range(0, T - WIN + 1, STEP))


def soft_tail(u, lo=OUT_LO, hi=OUT_HI, tmax=TMAX):
    """Continuous monotone tail compression outside the core [lo,hi]: inside identity; above hi: hi + w*log1p(t)/log1p(tmax), t=(u-hi)/w,
    w=1-hi (=0.1); symmetric below lo.  Slope break at the core boundary (0.25x for tmax=50).  Maps (hi, hi+tmax*w] onto (hi, 1]."""
    u = np.asarray(u, float)
    z = u.copy()
    w = 1.0 - hi
    up = u > hi
    t = (u[up] - hi) / w
    z[up] = hi + w * np.log1p(np.minimum(t, tmax)) / np.log1p(tmax)
    wl = lo
    dn = u < lo
    t = (lo - u[dn]) / wl
    z[dn] = lo - wl * np.log1p(np.minimum(t, tmax)) / np.log1p(tmax)
    return z


def _apply_tail(u, tail):
    return soft_tail(u) if tail == "soft" else u


# ------------------------------------------------------------------------------------------------ trusted windows
def window_ranges(y, T=None):
    T = len(y) if T is None else T
    return np.array([np.ptp(y[s:s + WIN]) for s in starts(T)])


def select_trusted(x, rho=2.0, iters=2, forced=None):
    """Numeric, label-free trusted-window selection.  Returns dict(line, trust(bool per window), mask(bool per point), fallback).
    iter: y=x-line; r_k=window range; trust_k = r_k <= rho*median(r); line := OLS on points of trusted windows.
    forced: optional bool array per window (ORACLE selection) overriding the numeric rule."""
    x = np.asarray(x, float)
    T = len(x)
    st = starts(T)
    n = len(st)
    if not n or (forced is None and iters < 1):
        raise ValueError("trusted selection requires a complete window and a positive iteration count")
    if forced is not None:
        forced = np.asarray(forced, bool)
        if forced.shape != (n,):
            raise ValueError("forced trust requires one flag per view")
    t_idx = np.arange(T, dtype=float)
    line = x - detrend(x)
    scale = float(np.max(np.abs(x))) + 1e-300
    trust = np.ones(n, bool)
    fallback = False
    for it in range(iters if forced is None else 1):
        y = x - line
        r = np.array([np.ptp(y[s:s + WIN]) for s in st])
        m = float(np.median(r))
        if forced is not None:
            trust = forced
            if trust.sum() < 3:
                trust = np.ones(n, bool); fallback = True
        elif m <= EPS * scale:
            trust = np.ones(n, bool); fallback = True
        else:
            trust = r <= rho * m
        mask = np.zeros(T, bool)
        for s, tk in zip(st, trust):
            if tk:
                mask[s:s + WIN] = True
        if forced is not None or mask.sum() >= 3 * WIN // 2:
            co = np.polyfit(t_idx[mask], x[mask], 1)
            line = np.polyval(co, t_idx)
    y = x - line
    r = np.array([np.ptp(y[s:s + WIN]) for s in st])
    return {"line": line, "trust": trust, "mask": mask, "fallback": fallback, "r": r}


def window_trust(x, rho=2.0):
    return select_trusted(x, rho)["trust"]


# ------------------------------------------------------------------------------------------------ normalizers
class RobustMAD(pl.Normalizer):
    name = "MAD"

    def __init__(self, K=8.0):
        self.K = K

    def fit(self, x):
        y = detrend(x)
        med = float(np.median(y))
        s = 1.4826 * float(np.median(np.abs(y - med)))
        if s <= EPS * (np.ptp(y) + 1e-300):
            lo, hi = float(y.min()), float(y.max())
            return {"line": x - y, "med": med, "unit": max(hi - lo, 1e-300) / 0.8 * 1.0, "fb": True}
        return {"line": x - y, "med": med, "unit": s * self.K, "fb": False}

    def apply(self, x, p):
        return 0.5 + (x - p["line"] - p["med"]) / p["unit"]


class TrimQ(pl.D1Safe):
    name = "TRIM"

    def __init__(self):
        super().__init__(q=(0.02, 0.98), out=(OUT_LO, OUT_HI))


class WinMed(pl.Normalizer):
    name = "WINMED"

    def __init__(self, width=0.6):
        self.width = width

    def fit(self, x):
        y = detrend(x)
        r = window_ranges(y)
        u = float(np.median(r))
        if u <= EPS * (np.ptp(y) + 1e-300):
            u = float(np.ptp(y)) + 1e-300
        return {"line": x - y, "med": float(np.median(y)), "unit": u / self.width}

    def apply(self, x, p):
        return 0.5 + (x - p["line"] - p["med"]) / p["unit"]


class SelfRef(pl.Normalizer):
    """Zero-shot self-reference RCTR (see module doc).  oracle_spans: list of (start,end) labelled event spans -> trusted = windows touching none."""
    name = "RS"

    def __init__(self, tail="clip", rho=2.0, oracle_spans=None, out=(OUT_LO, OUT_HI)):
        self.tail, self.rho, self.oracle_spans, self.out = tail, rho, oracle_spans, out
        self.name = ("RSO_" if oracle_spans is not None else "RS_") + tail.upper()

    def _forced(self, T):
        if self.oracle_spans is None:
            return None
        return np.array([not any(s < b and s + WIN > a for a, b in self.oracle_spans) for s in starts(T)])

    def fit(self, x):
        x = np.asarray(x, float)
        sel = select_trusted(x, self.rho, forced=self._forced(len(x)))
        y = x - sel["line"]
        yt = y[sel["mask"]] if sel["mask"].any() else y
        lo, hi = float(yt.min()), float(yt.max())
        const = (hi - lo) <= EPS * (float(np.max(np.abs(x))) + 1e-300)
        return {"line": sel["line"], "lo": lo, "hi": hi, "const": const, "trust": sel["trust"], "fallback": sel["fallback"]}

    def apply(self, x, p):
        if p["const"]:
            return np.full_like(np.asarray(x, float), 0.5)
        a, b = self.out
        u = a + (b - a) * (x - p["line"] - p["lo"]) / (p["hi"] - p["lo"])
        return _apply_tail(u, self.tail)


class FewShot(pl.Normalizer):
    """Few-shot RCTR: scale from an independent normal-only reference series (clean: min-max of its OLS-detrended values, relative to its median);
    the query contributes only its Theil-Sen line and its median.  `amp` multiplies the reference range (wrong-reference stress test)."""
    name = "RH"

    def __init__(self, ref, tail="clip", amp=1.0, out=(OUT_LO, OUT_HI)):
        self.tail, self.out, self.amp = tail, out, amp
        self.name = "RH_" + tail.upper() + ("" if amp == 1.0 else f"x{amp:g}")
        yr = detrend(np.asarray(ref, float))
        m = float(np.median(yr))
        self.d_lo, self.d_hi = float(yr.min() - m) * amp, float(yr.max() - m) * amp

    def fit(self, x):
        x = np.asarray(x, float)
        t = np.arange(len(x), dtype=float)
        sl, ic, _, _ = theilslopes(x[::2], t[::2])      # even subsample (n=720 pairs ~ 0.26M) for speed
        line = ic + sl * t
        y = x - line
        return {"line": line, "med": float(np.median(y))}

    def apply(self, x, p):
        a, b = self.out
        u = a + (b - a) * ((x - p["line"] - p["med"]) - self.d_lo) / (self.d_hi - self.d_lo)
        return _apply_tail(u, self.tail)


def make_norm(spec, **ctx):
    """spec: name string.  ctx may hold ref (few-shot / FULLFIX reference series) and spans (oracle selection)."""
    if spec == "OWN": return pl.Own()
    if spec == "D1_SAFE": return pl.D1Safe()
    if spec == "MAD": return RobustMAD()
    if spec == "TRIM": return TrimQ()
    if spec == "WINMED": return WinMed()
    if spec in ("RS_CLIP", "RS_SOFT"): return SelfRef(spec[3:].lower())
    if spec in ("RSO_CLIP", "RSO_SOFT"): return SelfRef(spec[4:].lower(), oracle_spans=ctx["spans"])
    if spec in ("RH_CLIP", "RH_SOFT"): return FewShot(ctx["ref"], spec[3:].lower())
    if spec.startswith("RH_SOFTx"): return FewShot(ctx["ref"], "soft", amp=float(spec.split("x")[1]))
    if spec == "FULLFIX": return pl.FullFix(ctx["ref"])
    raise ValueError(spec)


# ------------------------------------------------------------------------------------------------ scorer with trust-gated memory
class RCTRScorer(pl.ViT4TSScorer):
    """Adds arms on an arbitrary number of windows (real series) and trust-gated memory variants:
         M0 / OEWK         : as i94_pipeline (all windows in the memory)
         M0g / OEWKg       : memory (median) / kNN references restricted to trusted windows (query windows are still all scored);
                             OEWK falls back to ungated references when <KNN trusted windows are window-disjoint.
         REF               : median memory of `bankP` (few-shot)"""

    def score_images(self, imgs, bank_imgs=None, which=("M0", "OEWK"), *, trust=None):
        import time

        P = self.encode(imgs)
        bankP = self.encode(bank_imgs) if bank_imgs is not None else None
        start = time.monotonic()
        out = self.score_P(P, trust, bankP, which)
        length = WIN + STEP * (len(imgs) - 1)
        for v in out.values():
            assert v.shape == (length,), v.shape
        self.stats["t_score"] += time.monotonic() - start
        self.stats["n_series"] += 1
        return out

    def score_P(self, P, trust=None, bankP=None, which=("M0", "OEWK")):
        pr = self._prims()
        Z, Am, _ = pr["scales"](P)
        n = P.shape[0]
        ids = list(range(n))
        tr = ids if trust is None else [i for i in ids if trust[i]]
        trs = set(tr)
        sc, out = {}, {}
        if "M0" in which:
            sc["M0"] = {s: pr["medref"](Z[s], [ids] * n) for s in ("L", "M", "P")}
        if "M0g" in which:
            sets = [sorted(trs | {i}) if len(tr) >= 3 else ids for i in ids]
            sc["M0g"] = {s: pr["medref"](Z[s], sets) for s in ("L", "M", "P")}
        if "REF" in which:
            Zb, _, _ = pr["scales"](bankP)
            sc["REF"] = {s: pr["medref"](Z[s], [ids] * n, memZ=Zb[s]) for s in ("L", "M", "P")}
        need_pair = [a for a in ("OEWK", "OEWKg") if a in which]
        if need_pair:
            V = [[j for j in ids if abs(i - j) > pl.OVL] for i in ids]
            Vg = []
            for i in ids:
                v = [j for j in V[i] if j in trs]
                Vg.append(v if len(v) >= pl.KNN else V[i])
            for a in need_pair:
                sc[a] = {}
            for s in ("L", "M", "P"):
                Dt = pr["pairdist"](Z[s])
                if "OEWK" in which:
                    sc["OEWK"][s] = pr["ostat"](Dt, V, pl.KNN)
                if "OEWKg" in which:
                    sc["OEWKg"][s] = pr["ostat"](Dt, Vg, pl.KNN)
                del Dt
        for a, v in sc.items():
            out[a] = np.asarray(pr["fuse"](v, Am), dtype=np.float64)
            assert np.isfinite(out[a]).all()
        return out


def window_scores_from_pointscore(v, T=None):
    T = len(v) if T is None else T
    return np.array([float(np.mean(v[s:s + WIN])) for s in starts(T)])
