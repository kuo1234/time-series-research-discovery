"""p2x_numeric.py -- 0-encode numeric baselines for #94 phase 2 (cross-layer track).
All label-free.  Input: raw series x (T,).  Preprocessing common to every baseline: linear detrend (as ViT4TS) then divide by a
robust scale sigma = 1.4826*MAD(detrended)  (so that scores are comparable across series for calibration).
Deployability: m-aligned kNN (m == event length) uses ORACLE knowledge of the event length; `knn_ens` (max over m of robust-z) does not.
"""
from __future__ import annotations
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from scipy.signal import detrend
from scipy.ndimage import median_filter, uniform_filter1d

MS = (4, 16, 32, 64)


def prep(x):
    y = detrend(np.asarray(x, float))
    s = 1.4826 * np.median(np.abs(y - np.median(y)))
    return y / (s if s > 1e-12 else 1.0)


def _cover_max(v, m, T):
    """point score = max over subsequences (start i, length m) that cover t of v[i]."""
    out = np.full(T, -np.inf)
    # v has T-m+1 entries; sliding max of width m
    pad = np.concatenate([np.full(m - 1, -np.inf), v, np.full(m - 1, -np.inf)])
    return swv(pad, m).max(axis=1)[:T]


def knn_profile(y, m, k=1, znorm=False, excl=None):
    """Matrix-profile-style self-join: for each subsequence the k-th nearest non-trivial neighbour distance (Euclid, per-point rms),
    non-trivial = |i-j| >= excl (default m).  Point score = max over covering subsequences."""
    T = len(y)
    excl = m if excl is None else excl
    X = swv(y, m).astype(np.float64)               # n x m
    if znorm:
        X = X - X.mean(1, keepdims=True)
        sd = X.std(1, keepdims=True)
        X = X / np.maximum(sd, 1e-3)
    n = X.shape[0]
    sq = (X ** 2).sum(1)
    D = sq[:, None] + sq[None, :] - 2.0 * X @ X.T
    np.maximum(D, 0, out=D)
    idx = np.arange(n)
    D[np.abs(idx[:, None] - idx[None, :]) < excl] = np.inf
    kk = min(k, n - 1)
    if kk == 1:
        d = D.min(1)
    else:
        d = np.partition(D, kk - 1, axis=1)[:, kk - 1]
    d = np.sqrt(d / m)
    return _cover_max(d, m, T)


def robust_z(s):
    med = np.median(s)
    mad = 1.4826 * np.median(np.abs(s - med))
    return (s - med) / (mad if mad > 1e-12 else 1.0)


def diff1(y):
    d = np.abs(np.diff(y, prepend=y[0]))
    return d


def local_z(y, w):
    """|y_t - rolling median| / rolling MAD, centred window of w points."""
    med = median_filter(y, size=w, mode="nearest")
    dev = np.abs(y - med)
    mad = 1.4826 * median_filter(dev, size=w, mode="nearest")
    return dev / np.maximum(mad, 0.05)


def local_level(y, s, ctx=None):
    """level-shift surprise at scale s: |mean over centred s-window - median over a context window of 4s| / robust scale of that stat."""
    ctx = ctx or 4 * s
    mu = uniform_filter1d(y, size=s, mode="nearest")
    cm = median_filter(y, size=ctx | 1, mode="nearest")
    d = np.abs(mu - cm)
    return d


def local_vol(y, s):
    """volatility surprise: rolling std of first difference over s points."""
    d = np.diff(y, prepend=y[0])
    return np.sqrt(uniform_filter1d(d ** 2, size=s, mode="nearest"))


def amp_range(y, s):
    """PAI-style amplitude side-path proxy: local peak-to-peak range over s points (NOT a replication of PAI 2606.08935)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    return maximum_filter1d(y, s, mode="nearest") - minimum_filter1d(y, s, mode="nearest")


def all_scores(x, with_ens=True):
    y = prep(x)
    T = len(y)
    out = {}
    for m in MS:
        out[f"knn1_m{m}"] = knn_profile(y, m, 1)
        out[f"knn3_m{m}"] = knn_profile(y, m, 3)
        out[f"knn1z_m{m}"] = knn_profile(y, m, 1, znorm=True)
    out["diff1"] = diff1(y)
    out["lz32"] = local_z(y, 33)
    out["lz128"] = local_z(y, 129)
    for s in (8, 32):
        out[f"vol{s}"] = local_vol(y, s)
    for s in (16, 32, 64):
        out[f"lvl{s}"] = local_level(y, s)
    for s in (16, 64):
        out[f"rng{s}"] = amp_range(y, s)
    if with_ens:
        # label-free ensembles (no event-length knowledge): max over scales of per-series robust z
        out["knn_ens"] = np.max([robust_z(out[f"knn1_m{m}"]) for m in MS], axis=0)
        out["knn3_ens"] = np.max([robust_z(out[f"knn3_m{m}"]) for m in MS], axis=0)
        out["num_ens"] = np.max([robust_z(out[k]) for k in ("diff1", "lz32", "vol32", "lvl32", "knn1_m16", "knn1_m64")], axis=0)
    for k, v in out.items():
        assert v.shape == (T,) and np.isfinite(v).all(), k
    return out
