"""Differentiable torch re-implementation of the sealed upstream ViT4TS OEWK L/M/P readout (i94_pipeline.ViT4TSScorer.arms(...,'OEWK')).
Same ops, same order:  L = mean over 3x3 patch groups (13x13=169), M = 2x2 groups (14x14=196), P = patches (225);
per scale: cosine distance 0.5(1-cos), min over the tokens of each view, k-th (k=3) smallest over views j with |i-j| > 3 (window-disjoint);
L/M group scores -> patches by harmonic mean over the groups containing the patch (the i94 fixed membership `isin(idx)`);
map = (L + M + P)/3 (nan->0), bilinear upsample 15x15 -> 240x240 (align_corners=False), column top-25% (60 rows) mean, stitch over windows
(step 60) by averaging.  `weights` replaces (1/3,1/3,1/3) to get single-scale readouts through the SAME path (L-only, M-only, P-only).
Parity with the sealed CPU scorer is tested in tests/test_lmp_torch.py (identity / forward parity, finite gradients)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

T, WIN, STEP, NV = 1440, 240, 60, 21
STARTS = list(range(0, T - WIN + 1, STEP))
OVL, KNN, TOPK = 3, 3, 60


def _groups(k):
    board = torch.arange(225, dtype=torch.float32).reshape(1, 1, 15, 15)
    return F.unfold(board, kernel_size=k, stride=1).squeeze(0).long()           # [k*k, G]


_G = {"L": _groups(3), "M": _groups(2)}
_REF = [[j for j in range(NV) if abs(i - j) > OVL] for i in range(NV)]
_CNT = np.zeros(T)
for _s in STARTS:
    _CNT[_s:_s + WIN] += 1


def _member(g):
    A = torch.zeros(225, g.shape[1], dtype=torch.bool)
    for r in range(g.shape[0]):
        A[g[r], torch.arange(g.shape[1])] = True
    return A


_A = {s: _member(g) for s, g in _G.items()}


def pool(P, s):
    """P [n,225,D] -> [n,G,D] mean over group members"""
    g = _G[s].to(P.device)
    return P[:, g, :].mean(dim=1)


def oewk_dist(Z):
    """Z [n,N,D] -> [n,N]: k-th smallest over window-disjoint views of min-token cosine distance"""
    z = F.normalize(Z, dim=-1)
    n, N, D = z.shape
    flat = z.reshape(n * N, D)
    out = []
    for i in range(n):
        d = 0.5 * (1.0 - (z[i] @ flat.T).view(N, n, N).amax(dim=2))             # [N, n]
        v = d[:, _REF[i]]
        out.append(torch.kthvalue(v, min(KNN, v.shape[1]), dim=1).values)
    return torch.stack(out)


def harmonic(d, s):
    A = _A[s].to(d.device)
    inv = 1.0 / d.double()
    num = A.sum(1).double()
    den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64, device=d.device)).sum(-1)
    return (num / den).view(-1, 15, 15)


def scale_maps(P):
    """per-scale patch maps [n,15,15] for L, M, P (float64)"""
    out = {}
    for s in ("L", "M"):
        out[s] = harmonic(oewk_dist(pool(P, s)), s)
    out["P"] = oewk_dist(P).view(-1, 15, 15)
    return out


def readout(P, weights=(1 / 3, 1 / 3, 1 / 3), maps=None):
    """P [21,225,D] tokens -> stitched (1440,) float64 scores.  weights=(wL,wM,wP)."""
    m = scale_maps(P) if maps is None else maps
    if tuple(weights) == (1 / 3, 1 / 3, 1 / 3):
        fz = (m["L"] + m["M"] + m["P"]) / 3.0                                      # exact upstream op order
    else:
        fz = weights[0] * m["L"] + weights[1] * m["M"] + weights[2] * m["P"].double()
    fz = torch.nan_to_num(fz.double(), nan=0.0, posinf=0.0, neginf=0.0)
    up = F.interpolate(fz.unsqueeze(1), size=(WIN, WIN), mode="bilinear").squeeze(1)  # [n,240,240]
    vec = torch.topk(up, TOPK, dim=1).values.mean(dim=1)                          # [n,240]
    out = torch.zeros(T, dtype=vec.dtype, device=vec.device)
    for v, s in zip(vec, STARTS):
        out = out + F.pad(v, (s, T - s - WIN))
    return out / torch.as_tensor(_CNT, dtype=vec.dtype, device=vec.device)


READOUTS = {"LMP": (1 / 3, 1 / 3, 1 / 3), "L": (1.0, 0.0, 0.0), "M": (0.0, 1.0, 0.0), "P3": (0.0, 0.0, 1.0)}


def all_readouts(P):
    m = scale_maps(P)
    return {k: readout(P, w, maps=m) for k, w in READOUTS.items()}
