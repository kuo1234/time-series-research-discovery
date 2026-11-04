"""AUDIT-1 readout algebra (draft; NOT sealed; synthetic fixtures only).

Implements, for one fused 15x15 ViT4TS map and its 240x240 rendered window:
  * exact bilinear 15->240 weights (PyTorch F.interpolate, align_corners=False semantics),
  * the official column readout (upstream VLM4TS@0be0fc5 model_utils.aggregate_anomaly_map, copied verbatim below),
  * top-60 contributor attribution back to patches,
  * the single primary counterfactual readout R_fg (image-only ink eligibility) and its placebo R_pl
    (random contiguous row band with the same eligible-row count per column, fixed seed).
No tokens, images, labels or model are read here.
"""
import math
import numpy as np

H = W = 240; G = 15; PS = 16; K = int(math.ceil(H * 0.25))          # K = 60


# ---- upstream, copied verbatim from VLM4TS@0be0fc5 src/models/model_utils.py L266-291 ----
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
    """PyTorch area_pixel_compute_source_index (align_corners=False) + upsample_bilinear2d index logic."""
    scale = n_in / n_out
    u = np.maximum(0.0, scale * (np.arange(n_out) + 0.5) - 0.5)
    i0 = np.floor(u).astype(int)
    i0 = np.minimum(i0, n_in - 1)                    # u <= n_in - 1 + scale/2 < n_in, so floor <= n_in - 1
    i1 = np.minimum(i0 + 1, n_in - 1)                # at the last index PyTorch uses offset 0 (same cell)
    w1 = u - i0                                       # lambda for i1; lambda for i0 = 1 - w1
    return i0, i1, w1


def bilinear_upsample(m):
    """m [15,15] -> [240,240] via explicit weights (must equal F.interpolate bilinear, align_corners=False)."""
    r0, r1, a = src_index(); c0, c1, b = src_index()
    top = (1 - a)[:, None] * m[r0][:, c0] + a[:, None] * m[r1][:, c0]
    bot = (1 - a)[:, None] * m[r0][:, c1] + a[:, None] * m[r1][:, c1]
    return (1 - b)[None, :] * top + b[None, :] * bot


def pixel_patch_weights(y, x):
    """The <=4 (patch_row, patch_col, weight) contributions of pixel (y, x); weights sum to 1."""
    r0, r1, a = src_index(); c0, c1, b = src_index()
    out = {}
    for (i, wi) in ((r0[y], 1 - a[y]), (r1[y], a[y])):
        for (j, wj) in ((c0[x], 1 - b[x]), (c1[x], b[x])):
            out[(int(i), int(j))] = out.get((int(i), int(j)), 0.0) + wi * wj
    return out


def stable_top_rows(col, k=K, eligible=None):
    """Indices of the top-k rows by (value desc, row asc); if eligible is given, only among eligible rows."""
    idx = np.arange(len(col)) if eligible is None else np.flatnonzero(eligible)
    if idx.size == 0: return idx
    order = np.lexsort((idx, -col[idx]))
    return idx[order[:min(k, idx.size)]]


def contributors(m15, x):
    """Top-60 contributors of pixel column x as {(patch_row, patch_col): summed weight / 60} plus boundary ties."""
    up = bilinear_upsample(m15); col = up[:, x]; rows = stable_top_rows(col)
    acc = {}
    for y in rows:
        for key, w in pixel_patch_weights(int(y), x).items(): acc[key] = acc.get(key, 0.0) + w / len(rows)
    ties = int(np.sum(col == col[rows[-1]]))
    return acc, ties


def ink(img):
    """img [3,240,240] float in [0,1] (ToTensor) -> ink [240,240] = 1 - min over channels."""
    return 1.0 - img.min(axis=0)


def fg_frac(ink_map):
    return ink_map.reshape(G, PS, G, PS).mean(axis=(1, 3))          # [15,15]


def eligible_rows(fgf, x, thr=0.0):
    """Image-only eligibility of each pixel row y in column x: some contributing patch (weight>0) has fg_frac>thr."""
    r0, r1, a = src_index(); c0, c1, b = src_index()
    el = np.zeros(H, dtype=bool)
    for y in range(H):
        for (i, wi) in ((r0[y], 1 - a[y]), (r1[y], a[y])):
            for (j, wj) in ((c0[x], 1 - b[x]), (c1[x], b[x])):
                if wi * wj > 0 and fgf[i, j] > thr: el[y] = True
    return el


def readout_masked(up, masks):
    """Mean of the top-min(60, E) values among masked rows per column; E = 0 -> official readout, flagged."""
    out = np.zeros(W); flag = np.zeros(W, dtype=bool)
    for x in range(W):
        rows = stable_top_rows(up[:, x], eligible=masks[:, x])
        if rows.size == 0: out[x] = np.mean(np.sort(up[:, x])[::-1][:K]); flag[x] = True
        else: out[x] = up[rows, x].mean()
    return out, flag


def fg_masks(img, thr=0.0):
    f = fg_frac(ink(img)); return np.stack([eligible_rows(f, x, thr) for x in range(W)], axis=1)   # [240,240]


def placebo_masks(fgm, rng):
    """Same eligible-row count E per column, as one contiguous band at a uniformly random start (fixed rng)."""
    pm = np.zeros_like(fgm)
    for x in range(W):
        e = int(fgm[:, x].sum())
        if e == 0: continue
        s = int(rng.integers(0, H - e + 1)); pm[s:s + e, x] = True
    return pm
