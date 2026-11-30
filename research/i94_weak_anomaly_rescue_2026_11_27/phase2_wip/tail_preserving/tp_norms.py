"""tp_norms.py -- tail-preserving normalisers for the #94 phase-2 track "tail_preserve" (encode-free, numpy/scipy only).

All classes follow i94_pipeline.Normalizer (fit(x)->params, apply(x,p)->z in canvas coordinates; __call__ = apply(x, fit(x))).
Shared contract with OWN / D1_SAFE: scipy linear detrend first (parity; NOT robust -- a long shift moves the line, see report).

Scale estimate (never the min/max or quantiles of the series; breakdown point 50%, events here cover <= 9% of points):
    sigma = 1.4826*MAD(y)   with cascaded fallbacks for quantised / piece-wise constant series (MAD == 0):
    MAD -> IQR/1.349 -> (q95-q5)/3.29 -> range/6 -> constant canvas.   `mode` is recorded in the params.
Mappings (u = (y - median(y)) / sigma):
    AsinhMM(a)   g(u) = asinh(u/a), then min-max of g over the series to [0,1]   (log-like tails, linear core |u| << a)
    PwlMM(b,rho) g(u) = u inside |u|<=b, slope rho outside (continuous, monotone, piece-wise linear), then min-max
    ClipMM(k)    g(u) = clip(u, -k, k), then min-max   (ViTST-style MAD truncation; crops tails, kept for geometry/ablation only)
    AsinhFixed(a,U) g(u)=asinh(u/a)/asinh(U/a)  mapped so that +-U fill the canvas [0,1]; events beyond +-U are clipped
All outputs are within [0,1] except AsinhFixed beyond +-U (the renderer clips).
"""
from __future__ import annotations
import numpy as np
from scipy.signal import detrend
import sys
sys.path.insert(0, ".")
import i94_pipeline as pl

_NEAR_CONST = 1e-9


def robust_center_scale(y):
    rng = float(y.max() - y.min())
    m = float(np.median(y))
    mad = 1.4826 * float(np.median(np.abs(y - m)))
    if mad > 1e-6 * rng:
        return m, mad, "mad", rng
    q = np.quantile(y, [0.05, 0.25, 0.75, 0.95])
    for s, mode in (((q[2] - q[1]) / 1.349, "iqr"), ((q[3] - q[0]) / 3.29, "q90"), (rng / 6.0, "range")):
        if s > 1e-6 * rng:
            return m, float(s), mode, rng
    return m, 1.0, "const", rng


class _Base(pl.Normalizer):
    def _prep(self, x):
        y = detrend(x)
        m, s, mode, rng = robust_center_scale(y)
        const = rng <= _NEAR_CONST * pl._scale(x)
        return y, m, s, mode, const

    def g(self, u):
        raise NotImplementedError

    def fit(self, x):
        y, m, s, mode, const = self._prep(x)
        p = {"line": x - y, "m": m, "s": s, "mode": mode, "const": const}
        if not const:
            gu = self.g((y - m) / s)
            p["lo"], p["hi"] = float(gu.min()), float(gu.max())
        return p

    def apply(self, x, p):
        if p["const"]:
            return np.full_like(x, 0.5)
        u = (x - p["line"] - p["m"]) / p["s"]
        return (self.g(u) - p["lo"]) / (p["hi"] - p["lo"])


class AsinhMM(_Base):
    def __init__(self, a=0.5):
        self.a = a
        self.name = f"ASINH_a{a:g}"

    def g(self, u):
        return np.arcsinh(u / self.a)


class PwlMM(_Base):
    def __init__(self, b=2.0, rho=0.125):
        self.b, self.rho = b, rho
        self.name = f"PWL_b{b:g}_r{rho:g}"

    def g(self, u):
        a = np.abs(u)
        return np.sign(u) * np.where(a <= self.b, a, self.b + self.rho * (a - self.b))


class ClipMM(_Base):
    def __init__(self, k=3.0):
        self.k = k
        self.name = f"CLIPMAD_k{k:g}"

    def g(self, u):
        return np.clip(u, -self.k, self.k)


class AsinhFixed(_Base):
    """Fixed canvas: +-U (sigma units) map to the canvas edges; nothing depends on the observed extremes."""
    def __init__(self, a=0.5, U=20.0):
        self.a, self.U = a, U
        self.name = f"ASINHFIX_a{a:g}_U{U:g}"

    def g(self, u):
        return np.arcsinh(u / self.a)

    def fit(self, x):
        y, m, s, mode, const = self._prep(x)
        h = float(np.arcsinh(self.U / self.a))
        return {"line": x - y, "m": m, "s": s, "mode": mode, "const": const, "lo": -h, "hi": h}


def make(name):
    """'ASINH_a0.5' / 'PWL_b2_r0.125' / 'CLIPMAD_k3' / 'ASINHFIX_a0.5_U20' / 'OWN' / 'D1_SAFE'"""
    if name == "OWN":
        return pl.Own()
    if name == "D1_SAFE":
        return pl.D1Safe()
    kind, *rest = name.split("_")
    kv = {r[0]: float(r[1:]) for r in rest}
    if kind == "ASINH":
        return AsinhMM(kv["a"])
    if kind == "ASINHFIX":
        return AsinhFixed(kv["a"], kv["U"])
    if kind == "PWL":
        return PwlMM(kv["b"], kv.get("r", 0.125))
    if kind == "CLIPMAD":
        return ClipMM(kv["k"])
    raise ValueError(name)
