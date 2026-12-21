"""N2-N7 fusion networks and the synthetic-label losses (MODELS.md sections 3-4).

Input to every network: one series as a [B,T,5] (or [B,T,4,5] for N7) float32
tensor of clipped per-series Z scores. Output: unsmoothed detection logit d [B,T]
and locator logit p [B,T] (p is d for single-head models).
"""
import math

import torch
from torch import nn
import torch.nn.functional as Fn

C_IN, WIDTH, HEAD = 5, 32, 16
DILATIONS = (1, 2, 4, 8, 16, 32)
LN_EPS = 1e-5
N7_WIDTH, N7_SCALE = 16, 4.0
N7_LAYERS = 4  # blocks 3, 6, 9, 12 (one-based); query = block 12 (slot 3)


def _init_linear(m):
    nn.init.xavier_uniform_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


class Block(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH, eps=LN_EPS)
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=r, padding=r)
        self.mix = nn.Conv1d(WIDTH, WIDTH, 1)

    def forward(self, x):  # x [B,32,T]
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return x + self.mix(Fn.gelu(self.conv(h)))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(WIDTH, HEAD, 1)
        self.b = nn.Conv1d(HEAD, 1, 1)

    def forward(self, h):
        return self.b(Fn.gelu(self.a(h)))[:, 0]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Conv1d(C_IN, WIDTH, 1)
        self.blocks = nn.ModuleList(Block(r) for r in DILATIONS)

    def forward(self, x):  # x [B,T,5]
        h = self.inp(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return h


def _init_backbone_and_det(backbone, det):
    # Fixed order: input conv, blocks in dilation order (norm, conv, mix), det head.
    _init_linear(backbone.inp)
    for blk in backbone.blocks:
        nn.init.ones_(blk.norm.weight)
        nn.init.zeros_(blk.norm.bias)
        _init_linear(blk.conv)
        _init_linear(blk.mix)
    _init_linear(det.a)
    _init_linear(det.b)


class N2(nn.Module):
    """d = b + softplus(g) * sum softmax(w)_j x_j; w, b, g start at zero."""
    single = True

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(C_IN))
        self.b = nn.Parameter(torch.zeros(()))
        self.g = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        d = self.b + Fn.softplus(self.g) * (x * torch.softmax(self.w, 0)).sum(-1)
        return d, d


class N3(nn.Module):
    single = True

    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(C_IN, 32), nn.Linear(32, 16), nn.Linear(16, 1)
        for m in (self.l1, self.l2, self.l3):
            _init_linear(m)

    def forward(self, x):
        d = self.l3(Fn.gelu(self.l2(Fn.gelu(self.l1(x)))))[..., 0]
        return d, d


class N4(nn.Module):
    single = True

    def __init__(self):
        super().__init__()
        self.l1, self.l2 = nn.Linear(C_IN, 32), nn.Linear(32, C_IN)
        for m in (self.l1, self.l2):
            _init_linear(m)
        self.b = nn.Parameter(torch.zeros(()))
        self.g = nn.Parameter(torch.zeros(()))
        self.static = None  # N4_static: frozen 5-vector from TRAIN mean gates

    def gates(self, x):
        return torch.softmax(self.l2(Fn.gelu(self.l1(x))), -1)

    def forward(self, x):
        w = self.gates(x) if self.static is None else self.static.to(x.dtype).expand_as(x)
        d = self.b + Fn.softplus(self.g) * (w * x).sum(-1)
        return d, d


class N5(nn.Module):
    single = True

    def __init__(self):
        super().__init__()
        self.backbone, self.det = Backbone(), Head()
        _init_backbone_and_det(self.backbone, self.det)

    def forward(self, x):
        d = self.det(self.backbone(x))
        return d, d


class N6(nn.Module):
    single = False

    def __init__(self):
        super().__init__()
        self.backbone, self.det = Backbone(), Head()
        _init_backbone_and_det(self.backbone, self.det)  # same draws as N5
        self.loc = Head()
        _init_linear(self.loc.a)
        _init_linear(self.loc.b)

    def forward(self, x):
        h = self.backbone(x)
        return self.det(h), self.loc(h)


class N7(nn.Module):
    """Per-time-point attention across depth, then the N6 backbone and two heads.

    mode: 'attn' (main and copy: copy differs only in its input), 'mean' (fixed 1/4),
    drop: index in 0..2 of the masked intermediate layer (block 3, 6, 9)."""
    single = False

    def __init__(self, mode="attn", drop=None):
        super().__init__()
        assert mode in ("attn", "mean") and drop in (None, 0, 1, 2)
        self.mode, self.drop = mode, drop
        self.backbone, self.det = Backbone(), Head()
        _init_backbone_and_det(self.backbone, self.det)
        self.loc = Head()
        _init_linear(self.loc.a)
        _init_linear(self.loc.b)
        self.w_in = nn.Linear(C_IN, N7_WIDTH)
        self.wq = nn.Linear(N7_WIDTH, N7_WIDTH)
        self.wk = nn.Linear(N7_WIDTH, N7_WIDTH)
        self.wv = nn.Linear(N7_WIDTH, N7_WIDTH)
        self.w_out = nn.Linear(N7_WIDTH, C_IN)
        for m in (self.w_in, self.wq, self.wk, self.wv, self.w_out):
            _init_linear(m)
        self.e = nn.Parameter(torch.empty(N7_LAYERS, N7_WIDTH))
        nn.init.normal_(self.e, 0.0, 0.02)

    def attention(self, x):  # x [B,T,4,5] -> weights [B,T,4], mixed [B,T,16]
        h = self.w_in(x) + self.e
        v = self.wv(h)
        if self.mode == "mean":
            a = torch.full(h.shape[:-1], 1.0 / N7_LAYERS, dtype=h.dtype)
        else:
            qv = self.wq(h[..., N7_LAYERS - 1, :])
            k = self.wk(h)
            logits = (k * qv.unsqueeze(-2)).sum(-1) / N7_SCALE
            if self.drop is not None:
                mask = torch.zeros(N7_LAYERS, dtype=torch.bool)
                mask[self.drop] = True
                logits = logits.masked_fill(mask, float("-inf"))
            a = torch.softmax(logits, -1)
        return a, (a.unsqueeze(-1) * v).sum(-2)

    def forward(self, x):
        _, mixed = self.attention(x)
        h = self.backbone(self.w_out(mixed))
        return self.det(h), self.loc(h)


def build(name):
    """Construct with the global torch RNG already seeded by the caller."""
    if name in ("N2", "N3", "N4", "N5", "N6"):
        return {"N2": N2, "N3": N3, "N4": N4, "N5": N5, "N6": N6}[name]()
    if name == "N6_nohard" or name.startswith("N6_drop_"):
        return N6()
    if name in ("N7", "N7_copy"):
        return N7("attn")
    if name == "N7_mean":
        return N7("mean")
    if name.startswith("N7_drop"):
        return N7("attn", {"03": 0, "06": 1, "09": 2}[name[-2:]])
    raise ValueError(name)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------- losses
def _topk_mean_stable(v, k):
    # Ties: earlier coordinates first (stable descending sort).
    vals, _ = torch.sort(v, descending=True, stable=True)
    return vals[:k].mean()


def det_loss(d, events, normal, hard=True):
    """d [T]; events list of (a,b); normal bool tensor [T]. Returns (Ldet, parts)."""
    if events:
        pos = torch.stack([Fn.softplus(-d[a:b]).mean() for a, b in events]).mean()
    else:
        pos = d.new_zeros(())
    n = int(normal.sum())
    if n:
        sp = Fn.softplus(d[normal])
        neg = sp.mean()
        hd = _topk_mean_stable(sp, math.ceil(0.01 * n))
    else:
        neg = hd = d.new_zeros(())
    total = pos + 0.5 * neg + 0.5 * hd if hard else pos + neg
    return total, dict(pos=pos, neg=neg, hard=hd, empty_normal=int(n == 0))


def loc_loss(p, events, T, pad=32):
    if not events:
        return p.new_zeros(())
    others = torch.zeros(T, dtype=torch.bool)
    for a, b in events:
        others[a:b] = True
    num, den = p.new_zeros(()), 0.0
    for a, b in events:
        w_idx = torch.zeros(T, dtype=torch.bool)
        w_idx[max(0, a - pad):min(T, b + pad)] = True
        own = torch.zeros(T, dtype=torch.bool)
        own[a:b] = True
        w_idx &= ~(others & ~own)
        rank = torch.logsumexp(p[w_idx], 0) - torch.logsumexp(p[a:b], 0)
        width = b - a
        weight = 2.0 if width == 1 else (1.0 if width <= 60 else 0.5)
        num = num + weight * rank
        den += weight
    return num / den


def series_loss(model_name, d, p, events, normal, T):
    hard = model_name != "N6_nohard"
    ldet, parts = det_loss(d, events, normal, hard)
    if model_name in ("N2", "N3", "N4", "N5"):
        return ldet, ldet, parts, None
    lloc = loc_loss(p, events, T)
    return ldet + 0.5 * lloc, ldet, parts, lloc
