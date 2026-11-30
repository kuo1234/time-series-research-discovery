"""Erratum 1 (P0-C, JBU): numerically stable drop-in for stageD_jbu.jbu (offered separately; NOT used to re-score anything).

Original: w = ws * wr ; w / w.sum(-1).clamp_min(1e-12)   (float32)  -> when every ws*wr underflows / is < 1e-12 the
weights no longer sum to 1, and if all products are exactly 0 the refined token is the zero vector.
Stable:   log w = log ws + log wr  (out-of-radius -> -inf) ; w = softmax_j(log w)  -> sums to 1, max weight >= 1/5.
Identical to the original (up to float32 rounding) whenever the original denominator is well above 1e-12."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


def orig_code_dir() -> Path:
    """$S/code locally (this file lives in $S/reviews/erratum1/code), kuo:~/i96_r1/code_v5 remotely, or $I96_CODE."""
    if os.environ.get("I96_CODE"):
        return Path(os.environ["I96_CODE"])
    here = Path(__file__).resolve()
    for cand in (here.parents[3] / "code", Path.home() / "i96_r1" / "code_v5"):
        if (cand / "stageD_jbu.py").exists():
            return cand
    raise SystemExit("original code dir not found (set I96_CODE)")


CODE = orig_code_dir()
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import i96_core as core  # noqa: E402


def log_ws(radius=2, sigma_s=16.0, device="cpu"):
    pc = torch.as_tensor(core.tile_centres(), device=device, dtype=torch.float32)
    qj = torch.as_tensor(core.coarse_centres(), device=device, dtype=torch.float32)
    lw = -(pc[:, None] - qj[None, :]) ** 2 / (2 * sigma_s ** 2)                                         # [60,15]
    near = (pc[:, None] - qj[None, :]).abs() <= 16 * radius + 8
    return lw.masked_fill(~near, float("-inf"))


def jbu_weights_stable(g, h, sigma_r, radius=2, sigma_s=16.0, device="cpu"):
    """g [n,R|1,60] / [n,60], h [n,R|1,15] / [n,15] -> softmax weights [n,R|1,60,15] (float32, rows sum to 1)."""
    g = torch.as_tensor(g, device=device, dtype=torch.float32)
    h = torch.as_tensor(h, device=device, dtype=torch.float32)
    if g.dim() == 2:
        g, h = g[:, None], h[:, None]
    lwr = -(g[..., :, None] - h[..., None, :]) ** 2 / (2 * sigma_r ** 2)                                 # [n,R,60,15]
    return torch.softmax(log_ws(radius, sigma_s, device)[None, None] + lwr, dim=-1)


def jbu_stable(P, g, h, sigma_r, radius=2, sigma_s=16.0):
    """Same signature/semantics as stageD_jbu.jbu: P [n,15,15,D] -> [n,15,60,D] convex combinations of coarse tokens."""
    w = jbu_weights_stable(g, h, sigma_r, radius, sigma_s, P.device)
    w = w.expand(P.shape[0], 15, 60, 15)
    return torch.einsum("nrcj,nrjd->nrcd", w, P.float())
