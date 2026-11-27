"""R1 raw-guided temporal refinement decoder (frozen CLIP; normal-only distillation from timestamp-aligned zoom tiles).

For every fine cell (row r in 0..14, fine column c in 0..59; c spans window pixels [4c, 4c+4)) the decoder sees
    coarse : the 240-window CLIP token linearly interpolated to the fine column centre (896-d)        [CLIP evidence]
    guide  : the SAME canvas values the renderer drew (OWN z), expressed in row units relative to the row centre:
             a 32-point local patch centred on the cell and the 60-point tile segment that contains it   [raw guide]
    pos    : row, tile-local column and tile index embeddings
and predicts the zoom-tile token (4-point token span) at that cell.  Variants (equal parameter count):
    FULL   = coarse + guide, residual on the interpolated coarse token
    GUIDE  = guide only (coarse input zeroed, no residual)                 -> "CLIP-distilled numeric encoder" control
    COARSE = coarse only (guide zeroed, residual)                          -> learned upsampler without raw guide
Loss: 1 - cos(prediction, teacher)."""
from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import i96_core as core

LOCAL, TILEW = 32, 60
ROW_CENTRE = 1.0 - (np.arange(15) + 0.5) / 15.0          # canvas y of each token row (row 0 = top, ylim (0,1))
VARIANTS = ("FULL", "GUIDE", "COARSE")


def guide_features(zw, shift=0):
    """zw [n,240] canvas windows -> [n,15,60,92] row-relative guide.  `shift` moves the guide in time (misalignment control)."""
    zw = torch.as_tensor(zw, dtype=torch.float32)
    n = zw.shape[0]
    pad = torch.cat([zw[:, :1].expand(n, 64), zw, zw[:, -1:].expand(n, 64)], 1)       # edge padding, offset 64
    c = torch.arange(60)
    idx_loc = (4 * c[:, None] - 14 + torch.arange(LOCAL)[None, :] + 64 + shift).clamp(0, pad.shape[1] - 1)   # [60,32]
    q = c // 15
    idx_tile = (60 * q[:, None] + torch.arange(TILEW)[None, :] + 64 + shift).clamp(0, pad.shape[1] - 1)       # [60,60]
    loc, til = pad[:, idx_loc], pad[:, idx_tile]                                                              # [n,60,*]
    g = torch.cat([loc, til], -1)                                                                             # [n,60,92]
    rc = torch.as_tensor(ROW_CENTRE, dtype=torch.float32)
    return (g[:, None, :, :] - rc[None, :, None, None]) * 15.0                                                # [n,15,60,92]


def coarse_fine(P):
    """P [n,15,15,D] -> [n,15,60,D] linear interpolation to fine column centres (TINT)."""
    return core.interp_cols(P, core.coarse_centres(), core.tile_centres())


class Refiner(nn.Module):
    def __init__(self, variant="FULL", D=896, H=1024, G=92):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        self.g = nn.Sequential(nn.Linear(G, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU())
        self.k = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 512), nn.GELU())
        self.row = nn.Embedding(15, 64)
        self.col = nn.Embedding(15, 64)
        self.tile = nn.Embedding(4, 64)
        self.trunk = nn.Sequential(nn.Linear(512 + 512 + 192, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, D))
        self.out_scale = nn.Parameter(torch.ones(1))

    def forward(self, cf, guide):
        """cf [n,15,60,D] interpolated coarse tokens, guide [n,15,60,92] -> [n,15,60,D]"""
        n = cf.shape[0]
        if self.variant == "GUIDE":
            cf_in = torch.zeros_like(cf)
        else:
            cf_in = cf
        if self.variant == "COARSE":
            guide = torch.zeros_like(guide)
        r = torch.arange(15, device=cf.device)
        c = torch.arange(60, device=cf.device)
        pos = torch.cat([self.row(r)[:, None, :].expand(15, 60, -1), self.col(c % 15)[None].expand(15, 60, -1),
                         self.tile(c // 15)[None].expand(15, 60, -1)], -1)
        h = torch.cat([self.g(guide), self.k(cf_in), pos[None].expand(n, -1, -1, -1)], -1)
        d = self.trunk(h)
        if self.variant == "GUIDE":
            return d
        return cf + self.out_scale * d


def cos_loss(pred, tgt):
    return (1 - F.cosine_similarity(pred.float(), tgt.float(), dim=-1)).mean()


def load_split(root, split, device):
    splits = [split] if isinstance(split, str) else list(split)
    coarse = torch.cat([torch.from_numpy(np.load(root / f"{s}_coarse.npy", mmap_mode="r")[:]).to(device) for s in splits])
    tile = torch.cat([torch.from_numpy(np.load(root / f"{s}_tile.npy", mmap_mode="r")[:]).to(device) for s in splits])
    z = np.concatenate([np.load(root / f"{s}_z.npy") for s in splits])
    return coarse, tile, z


@torch.no_grad()
def evaluate_split(model, coarse, tile, z, bs=64, shift=0):
    tot, tint, n = 0.0, 0.0, 0
    for i in range(0, coarse.shape[0], bs):
        cf = coarse_fine(coarse[i:i + bs].float())
        g = guide_features(z[i:i + bs], shift).to(cf.device)
        tgt = tile[i:i + bs].float()
        m = cf.shape[0]
        if model is not None:
            tot += cos_loss(model(cf, g), tgt).item() * m
        tint += cos_loss(cf, tgt).item() * m
        n += m
    return {"loss": tot / n if model is not None else float("nan"), "tint_loss": tint / n}


def train(variant, root, out, steps=6000, bs=24, lr=1e-3, seed=202612130001, device="cuda", splits=("train",),
          val_splits=("val",), tag=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    coarse, tile, z = load_split(root, splits, device)
    vals = {v: load_split(root, v, device) for v in val_splits}
    vc, vt, vz = vals[val_splits[0]]
    model = Refiner(variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    log = []
    t0 = time.time()
    n = coarse.shape[0]
    for step in range(1, steps + 1):
        idx = rng.integers(0, n, bs)
        it = torch.as_tensor(idx, device=device)
        cf = coarse_fine(coarse[it].float())
        g = guide_features(z[idx]).to(device)
        loss = cos_loss(model(cf, g), tile[it])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            model.eval()
            v = evaluate_split(model, vc, vt, vz)
            model.train()
            log.append({"step": step, "train_loss": loss.item(), **v, "sec": round(time.time() - t0, 1)})
            print(variant, log[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / f"refiner_{variant}{tag}.pt")
    model.eval()
    final = {"variant": variant, "tag": tag, "splits": list(splits), "steps": steps, "bs": bs, "lr": lr, "seed": seed,
             "n_params": sum(p.numel() for p in model.parameters()), "log": log}
    for v, (a, b, c) in vals.items():
        final[f"val[{v}]"] = evaluate_split(model, a, b, c)
        final[f"val_mis8[{v}]"] = evaluate_split(model, a, b, c, shift=8)
    (out / f"refiner_{variant}{tag}.json").write_text(json.dumps(final, indent=2))
    return final


def load_refiner(path, variant, device="cuda"):
    variant = variant.split("_")[0]
    m = Refiner(variant).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.eval()


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("teacher", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--val-splits", nargs="+", default=["val"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for v in a.variants:
        train(v, a.teacher, a.out, steps=a.steps, splits=a.splits, val_splits=a.val_splits, tag=a.tag)
