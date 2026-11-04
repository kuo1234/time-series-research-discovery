"""AUDIT-1 core (d1). Pure functions shared by the L0 runner and the synthetic fixtures. No I/O, no labels.

Readouts on one window's 240x240 bilinear map `up` (float32, from torch F.interpolate of the fused 15x15 map):
  R_off : upstream VLM4TS@0be0fc5 aggregate_anomaly_map(up, 0.25) (verbatim copy below; the runner also calls the
          upstream function itself and asserts equality)
  R_fg  : per column, mean of the top min(60, E) values among "ink-patch reachable rows" (image-only mask)
  R_pl  : R_fg computed on the same mask cyclically shifted along rows by one per-window shift that minimises overlap
          with the original mask (E per column, fragmentation and column smoothness preserved)
"""
import math
import numpy as np

H = W = 240; G = 15; PS = 16; K = int(math.ceil(H * 0.25)); SEED = 20261104


# ---- verbatim copy of upstream VLM4TS@0be0fc5 src/models/model_utils.py L266-291 ----
def aggregate_anomaly_map(anomaly_map, top_percent):
    H, W = anomaly_map.shape
    vector = np.zeros(W, dtype=float)
    for j in range(W):
        col = anomaly_map[:, j]
        k = max(1, int(np.ceil(H * top_percent)))
        sorted_vals = np.sort(col)[::-1]
        vector[j] = np.mean(sorted_vals[:k])
    return vector


def src_index(n_out=H, n_in=G):
    """PyTorch bilinear (align_corners=False) source indices and weights; at the last cell both indices are n_in-1."""
    u = np.maximum(0.0, (n_in / n_out) * (np.arange(n_out) + 0.5) - 0.5)
    i0 = np.minimum(np.floor(u).astype(int), n_in - 1); i1 = np.minimum(i0 + 1, n_in - 1)
    return i0, i1, u - i0


def support_matrix():
    """S[y, i] = 1 iff patch row i contributes to pixel row y with weight > 0 (same matrix for columns)."""
    i0, i1, a = src_index(); S = np.zeros((H, G), dtype=np.int64)
    for y in range(H):
        if 1 - a[y] > 0: S[y, i0[y]] = 1
        if a[y] > 0: S[y, i1[y]] = 1
    return S


S_SUP = support_matrix()


def ink(img):
    """img [3,240,240] in [0,1] (upstream ToTensor) -> ink [240,240] = 1 - min over channels."""
    return 1.0 - img.min(axis=0)


def fg_frac(ink_map):
    return ink_map.reshape(G, PS, G, PS).mean(axis=(1, 3))


def eligible_mask(fgf, thr=0.0):
    """[240,240] bool: pixel (y, x) is reachable iff some contributing patch (weight>0) has fg_frac > thr."""
    B = (fgf > thr).astype(np.int64)
    return (S_SUP @ B @ S_SUP.T) > 0


def readout_masked(up, mask):
    """Per column: mean of top min(60, E) masked values (same np.sort/np.mean arithmetic as upstream).
    E = 0 -> official readout for that column, flagged."""
    out = np.zeros(W, dtype=float); flag = np.zeros(W, dtype=bool)
    for x in range(W):
        vals = up[mask[:, x], x]
        if vals.size == 0:
            out[x] = np.mean(np.sort(up[:, x])[::-1][:K]); flag[x] = True
        else:
            out[x] = np.mean(np.sort(vals)[::-1][:min(K, vals.size)])
    return out, flag


def shift_overlaps(mask):
    """ov[s] = sum_x sum_y mask[y,x] * mask[(y - s) mod H, x] for s = 0..H-1 (circular autocorrelation along rows)."""
    Fm = np.fft.rfft(mask.astype(np.float64), axis=0)
    ac = np.fft.irfft(Fm * np.conj(Fm), n=H, axis=0).sum(axis=1)
    return np.rint(ac).astype(np.int64)


def placebo_shift(mask, series_idx, window_idx):
    """Deterministic min-overlap cyclic row shift s in 1..H-1; ties broken by SeedSequence([SEED, series, window])."""
    ov = shift_overlaps(mask); cand = np.arange(1, H); m = ov[1:].min(); ties = cand[ov[1:] == m]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(series_idx), int(window_idx)]))
    s = int(ties[rng.integers(0, ties.size)]) if ties.size > 1 else int(ties[0])
    return np.roll(mask, s, axis=0), s, int(m)


def stitch_vec(vecs, ratio=4):
    """Vector-level stitching; bitwise equal to upstream stitch_anomaly_maps applied to the maps (fixture X3)."""
    n, Wd = vecs.shape; step = int(Wd / ratio); T = step * (n - 1) + Wd
    s = np.zeros(T, dtype=float); c = np.zeros(T, dtype=int)
    for i in range(n): s[i * step:i * step + Wd] += vecs[i]; c[i * step:i * step + Wd] += 1
    c[c == 0] = 1
    return s / c


def roughness(v):
    return float(np.mean(np.abs(np.diff(v))))


DELTA = 0.01


def inside(ci, d=DELTA):
    return -d < ci[0] and ci[1] < d


def decide(d_fg, ci_fg, d_spec, ci_spec, gate_ok=True):
    """Sealed decision table (ordered, mutually exclusive, exhaustive)."""
    if not gate_ok: return "TECH_BLOCKED_MECHANISM"
    if d_fg <= -DELTA and ci_fg[1] < 0: return "C_FG_READOUT_HARM"
    if inside(ci_fg): return "C_NO_MATERIAL_EFFECT"
    if d_fg >= DELTA and ci_fg[0] > 0:
        if d_spec >= DELTA and ci_spec[0] > 0: return "C_FG_READOUT_GAIN_SPECIFIC"
        if inside(ci_spec) or (d_spec <= -DELTA and ci_spec[1] < 0): return "C_FG_READOUT_GAIN_NOT_SPECIFIC"
        return "C_GAIN_SPECIFICITY_INCONCLUSIVE"
    return "C_INCONCLUSIVE"


def boot_ci(d, idx):
    """Percentile 95% CI of the mean over a fixed index matrix idx [B, n] (shared across contrasts)."""
    d = np.asarray(d, float); m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_index(n, B=10000):
    return np.random.default_rng(SEED).integers(0, n, (B, n))
