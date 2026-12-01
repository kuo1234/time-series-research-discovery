"""Independent re-implementation for re-judging Issue #98 (does NOT import any PR #99 code).

Numeric branches on the raw series x (whole series, centred filters, edge padding):
  HAAR      undecimated Haar detail, widths 2..32: (mean right half - mean left half) * sqrt(w)/2, window [t-w/2+1, t+w/2]
  DIL       endpoint difference (x[t+w/2] - x[t-w/2+1]) / sqrt(2)
  FIR       least-squares slope on the same window (unit-L2 ramp)
  RICKER    Mexican-hat (Ricker) wavelet, sigma = w/4, unit-L2, centred
  MORLET_E  |complex Morlet| (w0=6), centre frequency 1/w cycles/pt, unit-L2  -> phase-invariant scalogram energy
  HAAR_E    sqrt(rolling mean over w of HAAR^2)                               -> local energy
Score: per-column median/MAD (x1.4826; RMS then unit fallback) scaling, Euclidean distance, mean of the 3 nearest rows with
|i-j| >= 240 (brute-force distance matrix). Fusion: (robust_z(LMP) + robust_z(branch)) / 2 with main i96_core.robust_z.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

WIDTHS = (2, 4, 8, 16, 32)


def _box_means(xp, w):
    c = np.concatenate([[0.0], np.cumsum(xp)])
    return (c[w:] - c[:-w]) / w                    # m[i] = mean(xp[i:i+w])


def _centred_conv(x, kern, L):
    xq = np.pad(x, L + 1, mode="edge")
    return fftconvolve(xq, kern[::-1], mode="same")[np.arange(len(x)) + L + 1]


def bank(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    T = len(x)
    P = 64
    xp = np.pad(x, P, mode="edge")
    t = np.arange(T) + P
    out = {k: [] for k in ("HAAR", "DIL", "FIR", "RICKER", "MORLET_E", "HAAR_E")}
    for w in WIDTHS:
        h = w // 2
        mh = _box_means(xp, h)
        haar = (mh[t + 1] - mh[t - h + 1]) * np.sqrt(w) / 2      # right [t+1, t+h] minus left [t-h+1, t]
        out["HAAR"].append(haar)
        out["DIL"].append((xp[t + h] - xp[t - h + 1]) / np.sqrt(2))
        offs = np.arange(-h + 1, h + 1) - 0.5
        r = offs / np.linalg.norm(offs)
        out["FIR"].append(np.stack([xp[t + o] for o in range(-h + 1, h + 1)], 1) @ r)
        s = w / 4.0
        L = int(np.ceil(4 * max(s, 0.5)))
        u = np.arange(-L, L + 1, dtype=float)
        rk = (1 - (u / s) ** 2) * np.exp(-0.5 * (u / s) ** 2)
        rk -= rk.mean()
        rk /= np.linalg.norm(rk)
        out["RICKER"].append(_centred_conv(x, rk, L))
        f = 1.0 / w
        sg = 6.0 / (2 * np.pi * f)
        Lm = int(np.ceil(3 * sg))
        um = np.arange(-Lm, Lm + 1, dtype=float)
        mo = np.exp(2j * np.pi * f * um) * np.exp(-0.5 * (um / sg) ** 2)
        mo -= mo.mean()
        mo /= np.linalg.norm(mo)
        xq = np.pad(x, Lm + 1, mode="edge")
        out["MORLET_E"].append(np.abs(fftconvolve(xq, np.conj(mo[::-1]), mode="same")[np.arange(T) + Lm + 1]))
        hp = np.pad(haar, (h - 1, w - h), mode="edge")
        out["HAAR_E"].append(np.sqrt(_box_means(hp ** 2, w)))
    return {k: np.column_stack(v) for k, v in out.items()}


def scale_cols(F: np.ndarray) -> np.ndarray:
    med = np.median(F, 0)
    dev = np.abs(F - med)
    mad = 1.4826 * np.median(dev, 0)
    rms = np.sqrt(np.mean(dev ** 2, 0))
    tol = np.maximum(np.finfo(float).tiny, np.finfo(float).eps * np.abs(med))
    s = np.where(mad > tol, mad, np.where(rms > tol, rms, 1.0))
    return (F - med) / s


def knn_profile(F: np.ndarray, gap: int = 240, k: int = 3) -> np.ndarray:
    Z = scale_cols(F if F.ndim == 2 else F[:, None])
    sq = (Z ** 2).sum(1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0.0)
    n = len(Z)
    i = np.arange(n)
    D2[np.abs(i[:, None] - i[None, :]) < gap] = np.inf
    part = np.partition(D2, k - 1, axis=1)[:, :k]
    return np.sqrt(part).mean(1)


def robust_z(v):                                   # identical to main i96_core.robust_z
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 1e-12 else (np.std(v) + 1e-12))


def branch_scores(x: np.ndarray) -> dict:
    out = {k: knn_profile(v) for k, v in bank(x).items()}
    out["DIFF1"] = np.abs(np.diff(x, prepend=x[0]))
    return out


def fuse(lmp, s):
    return (robust_z(lmp) + robust_z(s)) / 2
