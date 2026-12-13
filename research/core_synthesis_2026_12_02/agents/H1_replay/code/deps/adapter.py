"""Residual token adapter + differentiable P-scale OEWK readout for the #98 R2 pilot (PILOT_PROTOCOL §4–§5).  Needs torch and i96_core."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CORE_DIR = os.environ.get("I98_CORE_DIR", str(Path.home() / "i96_r1" / "code_v5"))
sys.path.insert(0, CORE_DIR)
sys.path.insert(0, str(Path(CORE_DIR) / "vendor_i94"))
import i96_core as core  # noqa: E402

STARTS = core.STARTS60
SETS = core.disjoint_sets(STARTS)
CENTRES = core.coarse_centres()
T = 1440
WIN = 240
_CNT = np.zeros(T)
for _s in STARTS:
    _CNT[_s:_s + WIN] += 1


class Adapter(nn.Module):
    """x' = base + s * D(GELU(C(GELU(A x + B LN(g)))))   (see protocol §4).  use_tok=False -> 'numeric-only': A is absent, base is a
    constant per-series token passed by the caller; zero_init=True -> x' == base at initialisation (anchor preserved)."""

    def __init__(self, din: int = 64, hid: int = 128, dtok: int = 896, use_tok: bool = True, zero_init: bool = True):
        super().__init__()
        self.use_tok = use_tok
        self.A = nn.Linear(dtok, hid, bias=False) if use_tok else None
        self.ln = nn.LayerNorm(din)
        self.B = nn.Linear(din, hid)
        self.C = nn.Linear(hid, hid)
        self.D = nn.Linear(hid, dtok)
        self.s = nn.Parameter(torch.ones(()))
        if zero_init:
            nn.init.zeros_(self.D.weight)
            nn.init.zeros_(self.D.bias)

    def delta(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = self.B(self.ln(g))
        if self.use_tok:
            h = h + self.A(x)
        return self.s * self.D(F.gelu(self.C(F.gelu(h))))

    def forward(self, x, g, base=None):
        return (x if base is None else base) + self.delta(x, g)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_series(self, n_tok: int = 21 * 225) -> int:
        macs = (896 * 128 if self.use_tok else 0) + self.B.in_features * 128 + 128 * 128 + 128 * 896
        return 2 * macs * n_tok


def tok_guide(G: torch.Tensor) -> torch.Tensor:
    """G [21,15 cols,din] -> per-token guide [21,225,din] (token index = row*15+col; the guide depends on the column only)"""
    n, c, d = G.shape
    return G[:, None, :, :].expand(n, 15, c, d).reshape(n, 15 * c, d)


def stitch_t(vec: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(T, dtype=vec.dtype, device=vec.device)
    for v, s in zip(vec, STARTS):
        out = out + F.pad(v, (s, T - s - WIN))
    return out / torch.as_tensor(_CNT, dtype=vec.dtype, device=vec.device)


def p_scores(tok: torch.Tensor) -> torch.Tensor:
    """tok [21,225,896] (frozen or adapted) -> stitched point scores (1440,) float64; differentiable.  Equals i96_core.score_grid on the same tokens."""
    d = core.oewk(tok, SETS)
    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0).view(21, 15, 15)
    return stitch_t(core.grid_to_window_vectors(d, CENTRES))


def rank_loss(s: torch.Tensor, y: torch.Tensor, halo: torch.Tensor, kappa: float = 4.0) -> torch.Tensor:
    pos, neg = s[y], s[~halo]
    sd = s.detach()
    scale = (torch.quantile(sd, 0.9) - torch.quantile(sd, 0.1)).clamp_min(1e-8)
    return F.softplus((neg[None, :] - pos[:, None]) * (kappa / scale)).mean()


def tail_loss(s: torch.Tensor, frac: float = 0.02, cut: float = 4.0) -> torch.Tensor:
    sd = s.detach()
    med = sd.median()
    mad = 1.4826 * (sd - med).abs().median() + 1e-12
    z = (s - med) / mad
    top = torch.topk(z, max(1, int(frac * len(s)))).values
    return (F.relu(top - cut) ** 2).mean()


def delta_penalty(delta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (delta.pow(2).sum(-1) / x.pow(2).sum(-1).clamp_min(1e-12)).mean()
