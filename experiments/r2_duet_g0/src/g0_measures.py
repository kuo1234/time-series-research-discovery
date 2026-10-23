"""Untrained channel-relation measures for G0 (Issue #1). All functions take one
history window X of shape (C, L) and return a symmetric (C, C) score matrix
(diagonal = NaN) plus a boolean (C, C) validity matrix. No learned parameters.
"""
import numpy as np

EPS_DUET = 1e-10  # same constant as DUET Mahalanobis_mask: 1 / (dist + 1e-10)


def m0_duet_style_amplitude_proxy(X, drop_dc=False):
    """DUET-style untrained amplitude proxy (A = I). NOT trained DUET.
    DUET: XF = |rfft(X)|; diff = XF_i - XF_j; temp = A @ diff; dist = <temp, temp>;
    score = 1 / (dist + 1e-10). With A = I, dist = ||XF_i - XF_j||^2."""
    F = np.abs(np.fft.rfft(X, axis=-1))
    if drop_dc:
        F = F[:, 1:]
    d = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
    S = 1.0 / (d + EPS_DUET)
    np.fill_diagonal(S, np.nan)
    V = np.isfinite(S)
    np.fill_diagonal(V, False)
    return S, V


def _welch_segments(X, nperseg, noverlap):
    C, L = X.shape
    step = nperseg - noverlap
    starts = np.arange(0, L - nperseg + 1, step)
    seg = np.stack([X[:, s:s + nperseg] for s in starts], axis=1)  # C,K,n
    seg = seg - seg.mean(-1, keepdims=True)  # detrend='constant' (scipy default)
    w = _hann_periodic(nperseg)
    Z = np.fft.rfft(seg * w, axis=-1)  # C,K,F
    return Z, len(starts)


def _hann_periodic(n):
    # scipy.signal.get_window('hann', n) is the periodic (DFT-even) Hann window
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def m1_welch_msc(X, nperseg=24, noverlap=12, rel_tol=1e-12):
    """Welch magnitude-squared coherence, Hann window, per-segment mean removal,
    equal-weight average over non-DC frequency bins. A pair is INVALID if, at any
    used bin, Pxx or Pyy <= rel_tol * max(Pxx over channels at that window)
    (near-zero PSD) -> no silent 0/1 filling."""
    Z, K = _welch_segments(X, nperseg, noverlap)
    Z = Z[:, :, 1:]  # drop DC bin (removed by detrending)
    P = (np.abs(Z) ** 2).mean(1)  # C,F auto-spectra
    Pxy = np.einsum("ikf,jkf->ijf", Z, np.conj(Z)) / K  # C,C,F
    floor = rel_tol * max(P.max(), np.finfo(float).tiny)
    okc = (P > floor).all(-1)  # channel has nonzero PSD at every used bin
    with np.errstate(divide="ignore", invalid="ignore"):
        msc = np.abs(Pxy) ** 2 / (P[:, None, :] * P[None, :, :])
    S = msc.mean(-1)
    V = okc[:, None] & okc[None, :]
    np.fill_diagonal(V, False)
    S = np.where(V, S, np.nan)
    np.fill_diagonal(S, np.nan)
    return S, V, K


def m2_lagged_xcorr(X, lags=range(1, 13)):
    """max over lag l in `lags` and both directions of |corr(x_i[t-l], x_j[t])|,
    computed only inside the window. Undefined (invalid) if any lagged slice is constant."""
    C, L = X.shape
    best = np.full((C, C), -np.inf)
    valid = np.ones((C, C), bool)
    for l in lags:
        a = X[:, :L - l]  # leading part (source, earlier)
        b = X[:, l:]  # lagged part (target, later)
        az = a - a.mean(1, keepdims=True); bz = b - b.mean(1, keepdims=True)
        sa = np.sqrt((az ** 2).sum(1)); sb = np.sqrt((bz ** 2).sum(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            R = (az @ bz.T) / np.outer(sa, sb)  # R[i,j]=corr(x_i[t-l], x_j[t])
        bad = ~np.isfinite(R)
        valid &= ~bad & ~bad.T
        best = np.maximum(best, np.nan_to_num(np.abs(R), nan=-np.inf))
        best = np.maximum(best, best.T)
    S = np.where(valid, best, np.nan)
    np.fill_diagonal(S, np.nan)
    np.fill_diagonal(valid, False)
    return S, valid


def m3_random(C, rng):
    U = rng.random((C, C))
    S = np.triu(U, 1); S = S + S.T
    np.fill_diagonal(S, np.nan)
    V = np.ones((C, C), bool); np.fill_diagonal(V, False)
    return S, V


# ---------------- metrics (tie-aware, no sklearn dependency) ----------------
def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(s)
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def average_precision(y, s):
    """sklearn-compatible AP (step-wise, ties grouped)."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    distinct = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]
    tps = np.cumsum(ys)[distinct]; fps = (distinct + 1) - tps
    prec = tps / (tps + fps); rec = tps / y.sum()
    rec_prev = np.r_[0, rec[:-1]]
    return float(((rec - rec_prev) * prec).sum())


def precision_at_k(y, s, k):
    order = np.argsort(-np.asarray(s, float), kind="mergesort")
    return float(np.asarray(y, bool)[order[:k]].mean())
