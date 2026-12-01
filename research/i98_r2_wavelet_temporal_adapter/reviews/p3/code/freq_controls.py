"""Simple label-free frequency-change controls (no CLIP).  P3 uses SPEC_CENT; GO_STFT (P1 guide-only kNN) is kept as the second control.
SPEC_CENT: detrended raw series -> Hann-windowed complex filters at 12 log-spaced periods 4..64 (window 64, zero-DC) -> local power ->
log-period spectral centroid per point -> |centroid - median| / MAD (whole series).  Responds to a change of the dominant period
(frequency shifts) rather than to amplitude spikes."""
import numpy as np
from scipy.signal import detrend, fftconvolve

PERIODS = np.geomspace(4, 64, 12)
LW = 64


def _kernel(P):
    h = np.hanning(LW + 2)[1:-1]
    tau = np.arange(LW) - (LW - 1) / 2
    k = h * np.exp(2j * np.pi * tau / P)
    k = k - (k.sum() / h.sum()) * h
    return k / np.linalg.norm(k)


_K = [_kernel(P) for P in PERIODS]


def spec_centroid(x):
    y = detrend(np.asarray(x, float))
    L = LW // 2
    yp = np.pad(y, L + 1, mode="edge")
    E = np.stack([np.abs(fftconvolve(yp, np.conj(k[::-1]), mode="same")[L + 1:L + 1 + len(y)]) ** 2 for k in _K], 1)
    c = (E * np.log(PERIODS)).sum(1) / (E.sum(1) + 1e-12)
    med = np.median(c)
    mad = 1.4826 * np.median(np.abs(c - med)) + 1e-12
    return np.abs(c - med) / mad
