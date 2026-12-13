"""Guide features for the #98 R2 adapter pilot (numpy only).

All guides are computed from the OWN canvas coordinate series z (what CLIP actually rendered), PER WINDOW (240 pts, edge padding at the
window borders, i.e. the same visibility as the CLIP view) and are made scale free with a per-series reference computed on the whole
series (median of the whole-series feature), so a series-level affine change does not change them.  They are NOT scores: no kNN,
no label, no event information.

    RAWD     2 channels: standardised raw value, standardised first difference (signed log compression)           support 1-2 pts
    STFT     4 channels: |Hann-windowed Fourier coefficient| at periods P in (4,8,16,32), ONE fixed window length LW  (zero-DC-gain)
    MORLET   4 channels: |complex Morlet(w0=3)| at the same periods, constant-Q (sigma_t = w0 P / 2 pi)                (zero-DC-gain)

STFT and MORLET have the same centres, the same number of channels and the same MEAN effective support (eff99, computed numerically
by `kernel_supports`; LW is the integer that equalises the mean) -- they differ in the property under test: fixed window vs support
that grows with the period.  Per-band supports are reported, never replaced by nominal widths.
Layout: guide(view) -> [15 columns, 16 sub-positions * C] ; column c covers window pixels [16c, 16c+16) = series points s+16c .. s+16c+15.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

WIN, STEP, T, COLS, SUB = 240, 60, 1440, 15, 16
STARTS = list(range(0, T - WIN + 1, STEP))
PERIODS = (4, 8, 16, 32)
W0 = 3.0
GUIDES = ("RAWD", "STFT", "MORLET")


def morlet_kernel(P: float, w0: float = W0) -> np.ndarray:
    sg = w0 * P / (2 * np.pi)
    L = int(np.ceil(3 * sg))
    u = np.arange(-L, L + 1, dtype=float)
    k = np.exp(2j * np.pi * u / P) * np.exp(-0.5 * (u / sg) ** 2)
    k = k - k.mean()
    return k / np.linalg.norm(k)


def stft_kernel(P: float, lw: int) -> np.ndarray:
    h = np.hanning(lw + 2)[1:-1]                     # lw non-zero taps
    tau = np.arange(lw) - (lw - 1) / 2.0
    k = h * np.exp(2j * np.pi * tau / P)
    k = k - (k.sum() / h.sum()) * h                  # zero DC gain: removes the Hann-weighted window mean
    return k / np.linalg.norm(k)


def eff_support(k: np.ndarray, frac: float = 0.99) -> int:
    """shortest contiguous run of taps holding `frac` of the kernel energy (kernel = actual conv taps)"""
    e = np.abs(k) ** 2
    c = np.concatenate([[0.0], np.cumsum(e)]) / e.sum()
    best = len(e)
    for lo in range(len(e)):
        hi = int(np.searchsorted(c, c[lo] + frac, side="left"))
        if hi <= len(e):
            best = min(best, hi - lo)
    return best


def kernel_supports(lw: int) -> dict:
    out = {}
    for name, f in (("MORLET", morlet_kernel), ("STFT", lambda P: stft_kernel(P, lw))):
        ks = [f(P) for P in PERIODS]
        out[name] = dict(span=[len(k) for k in ks],
                         nonzero=[int((np.abs(k) > 1e-12 * np.abs(k).max()).sum()) for k in ks],
                         eff99=[eff_support(k) for k in ks])
        out[name]["mean_eff99"] = float(np.mean(out[name]["eff99"]))
    return out


def matched_lw(lo: int = 8, hi: int = 160) -> int:
    """integer Hann length whose mean eff99 over the four bands is closest to the Morlet mean eff99"""
    target = np.mean([eff_support(morlet_kernel(P)) for P in PERIODS])
    errs = {lw: abs(np.mean([eff_support(stft_kernel(P, lw)) for P in PERIODS]) - target) for lw in range(lo, hi)}
    return min(errs, key=errs.get)


LW = 36  # fixed; `matched_lw()` is asserted equal in the tests (value recorded in the protocol before any training)


def _conv_c(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """centred complex correlation, edge padding; output length = len(x)"""
    L = len(k) // 2
    xp = np.pad(x, L + 1, mode="edge")
    y = fftconvolve(xp, np.conj(k[::-1]), mode="same")
    return y[L + 1:L + 1 + len(x)]


def _energy(x: np.ndarray, kernels) -> np.ndarray:
    return np.stack([np.abs(_conv_c(x, k)) for k in kernels], 1)          # [n, C]


def _compress(v):
    return np.sign(v) * np.log1p(np.abs(v))


def series_reference(z: np.ndarray, guide: str) -> dict:
    """per-series reference constants from the whole series (scale-free guides)"""
    z = np.asarray(z, float)
    if guide == "RAWD":
        med = np.median(z)
        s1 = 1.4826 * np.median(np.abs(z - med)) + 1e-12
        d = np.diff(z, prepend=z[0])
        s2 = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-12
        return dict(med=med, s1=s1, s2=s2)
    ks = [morlet_kernel(P) for P in PERIODS] if guide == "MORLET" else [stft_kernel(P, LW) for P in PERIODS]
    E = _energy(z, ks)
    return dict(scale=np.median(E, 0) + 1e-6 * E.mean(0) + 1e-12)


def window_features(zw: np.ndarray, guide: str, ref: dict) -> np.ndarray:
    """zw: one 240-pt window of z -> [240, C]"""
    zw = np.asarray(zw, float)
    if guide == "RAWD":
        d = np.diff(zw, prepend=zw[0])
        return np.stack([_compress((zw - ref["med"]) / ref["s1"]), _compress(d / ref["s2"])], 1)
    ks = [morlet_kernel(P) for P in PERIODS] if guide == "MORLET" else [stft_kernel(P, LW) for P in PERIODS]
    return np.log1p(_energy(zw, ks) / ref["scale"])


def series_guide(z: np.ndarray, guide: str, starts=STARTS) -> np.ndarray:
    """z: whole OWN canvas series (T,) -> guide tensor [n_views, 15, 16*C] float32"""
    z = np.asarray(z, float)
    ref = series_reference(z, guide)
    out = []
    for s in starts:
        f = window_features(z[s:s + WIN], guide, ref)                      # [240, C]
        out.append(f.reshape(COLS, SUB * f.shape[1]))
    return np.stack(out).astype(np.float32)


GUIDE_DIM = {"RAWD": 2 * SUB, "STFT": 4 * SUB, "MORLET": 4 * SUB}


def guide_only_features(z: np.ndarray, guide: str) -> np.ndarray:
    """whole-series [T, C] feature (for the guide-only kNN control; same kernels / scaling as the adapter input, whole-series conv)"""
    ref = series_reference(z, guide)
    return window_features(np.asarray(z, float), guide, ref)
