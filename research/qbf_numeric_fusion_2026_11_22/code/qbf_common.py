"""Q-BF shared definitions (FUSION_PROTOCOL.md section 2). Label-free. CPU only. 0 CLIP.

The ONLY candidate (no tuning):
    s16  = align(Q-B sealed A16_RAW pre-align stitched vector)   -> length T
    s240 = align(Q-B sealed A240_RAW pre-align stitched vector)  -> length T
    Q(v)_t = rankdata(v, method="average")[t] / (T + 1)            (within-series, label-free empirical quantile)
    MIX  = 0.5 * Q(s16) + 0.5 * Q(s240)
`align` is the upstream VLM4TS evaluation_utils.align_anomaly_vector(v, T, 240, 60, n), applied exactly ONCE, to the
pre-align Q-B vectors (length 240 + (n-1)*60), BEFORE Q and fusion (no double alignment).
Q uses the whole series (transductive, includes unknown anomalies): NOT causal / online.
"""
import numpy as np
from scipy.stats import rankdata

W, S = 240, 60
FUSED = ("A16_RAW", "A240_RAW")          # the two sealed Q-B Line A arms that enter MIX (no other m, no ZN)
NEW_ARMS = ("MIX", "Q16", "Q240")        # MIX = sole candidate; Q16/Q240 = evaluator rank-invariance controls only


class TechStop(RuntimeError):
    pass


def nwin(T):
    return int((T - W) / S) + 1


def prealign_len(T):
    return W + (nwin(T) - 1) * S


def Q(v):
    """Within-series average-rank empirical quantile in (0, 1). Ties -> average rank; constant -> all 0.5."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise TechStop(f"Q: bad shape {v.shape}")
    if not np.isfinite(v).all():
        raise TechStop("Q: non-finite score (TECH_STOP)")
    return rankdata(v, method="average") / (v.size + 1.0)


def mix(s16, s240):
    s16 = np.asarray(s16, np.float64); s240 = np.asarray(s240, np.float64)
    if s16.shape != s240.shape:
        raise TechStop(f"mix: length mismatch {s16.shape} vs {s240.shape}")
    return 0.5 * Q(s16) + 0.5 * Q(s240)


def align_once(eu, v, T):
    """Align a PRE-ALIGN stitched vector to length T exactly once; refuses already-aligned input (double alignment)."""
    v = np.asarray(v, np.float64); L = prealign_len(T)
    if v.shape != (L,):
        raise TechStop(f"align_once: expected pre-align length {L}, got {v.shape} (T={T}); double alignment refused")
    out = np.asarray(eu.align_anomaly_vector(v, T, W, S, nwin(T)), np.float64)
    if out.shape != (T,) or not np.isfinite(out).all():
        raise TechStop(f"align_once: bad aligned vector {out.shape}")
    return out


def fused_arms(eu, npz, T):
    """-> dict(s16, s240, MIX, Q16, Q240) from a Q-B score npz (keys A16_RAW / A240_RAW, pre-align)."""
    s16 = align_once(eu, npz["A16_RAW"], T); s240 = align_once(eu, npz["A240_RAW"], T)
    return dict(s16=s16, s240=s240, MIX=mix(s16, s240), Q16=Q(s16), Q240=Q(s240))
