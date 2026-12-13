"""i96_core.py -- token-grid ViT4TS scoring primitives for Issue #96 (R1 temporal feature refinement).

A *grid* is a tensor of per-view tokens [n_views, R=15, C, D] plus the pixel centre of each column inside the 240-px window
(`centres`, length C).  Every arm in this study (coarse 15x15, interpolated 15x60, zoom tiles 15x60, R5 stride-8/4 grids,
learned refinements) is scored by the SAME primitives:

    OEWK distance (k=3 over window-disjoint views, cosine/2, min over all tokens of a reference view)
    -> per-view score grid [n, 15, C]
    -> rows bilinear 15->240 (align_corners=False, identical to the upstream F.interpolate on the 15x15 map)
    -> columns: linear interpolation from token centres to the 240 pixel centres, clamped at the edges
       (for C=15 with centres 16j+7.5 this equals upstream bilinear interpolation exactly)
    -> per column mean of the top 25% rows (upstream aggregate_anomaly_map, k=60)
    -> average over all views covering a time index (upstream stitch_anomaly_maps for stride 60; generic for other strides).

Time contract: pixel column p of the window starting at s shows series point s+p (1 px/pt, upstream renderer).
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor_i94"))

import i94_pipeline as pl  # noqa: E402

T, WIN, STEP = pl.T, pl.WIN, pl.STEP
STARTS60 = list(pl.STARTS)
ROWS, PATCH = 15, 16
OVL_PX = WIN            # reference views must be window-disjoint: |s_i - s_j| >= 240
KNN = 3
TOPK_ROWS = 60          # ceil(240 * 0.25)


def coarse_centres(C=15, stride=16):
    return np.arange(C) * stride + (PATCH - 1) / 2.0


def tile_centres():
    """15x60 grid of 4 zoom tiles: fine column 15q+c covers window pixels [60q+4c, 60q+4c+4)."""
    return np.arange(60) * 4 + 1.5


def disjoint_sets(starts, win=WIN):
    st = np.asarray(starts)
    return [np.nonzero(np.abs(st - s) >= win)[0].tolist() for s in st]


# ============================================================================================== encoder
class Encoder:
    """Frozen open_clip ViT-B-16-plus-240 (VLM4TS@0be0fc5 contract: grayscale [0,1] replicated to 3 channels, no CLIP mean/std).

    tokens(imgs, stride_w=16, layers=(12,)) -> {layer: float32 tensor [n, 15, C, 896]} on `device`.
    stride_w != 16 implements the R5 overlapping patch embedding (pretrained kernel, horizontal stride s, positional
    embedding bicubic-resized from 15x15 to 15xC).  Layer 12 = final tokens after ln_post (== encode_image()[1]);
    other layers = residual stream after that block, passed through ln_post (shared-LN read-out)."""

    def __init__(self, weights, device="cuda", bs=64):
        import torch
        import open_clip
        self.torch, self.device, self.bs = torch, device, bs
        h = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
        assert h == pl.WEIGHTS_SHA, h
        vision_cfg = {"output_tokens": True, "width": 896, "image_size": 240, "layers": 12, "patch_size": 16}
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-plus-240", pretrained=str(weights), vision_cfg=vision_cfg)
        model.eval().to(device)
        self.model, self.visual = model, model.visual
        self.versions = {"torch": torch.__version__, "open_clip": open_clip.__version__, "device": device}
        self.n_images = 0
        self.t_encode = 0.0
        self._pos = {}

    def _posemb(self, C):
        torch = self.torch
        if C not in self._pos:
            pe = self.visual.positional_embedding
            cls, grid = pe[:1], pe[1:].reshape(1, 15, 15, -1).permute(0, 3, 1, 2)
            if C != 15:
                grid = torch.nn.functional.interpolate(grid, size=(15, C), mode="bicubic", align_corners=False)
            self._pos[C] = torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(15 * C, -1)], 0)
        return self._pos[C]

    def _forward(self, x, stride_w, layers):
        torch, v = self.torch, self.visual
        F = torch.nn.functional
        x = F.conv2d(x, v.conv1.weight, v.conv1.bias, stride=(16, stride_w))
        C = x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], 1) + self._posemb(C).to(x.dtype)
        x = v.ln_pre(x)
        out = {}
        tr = v.transformer
        if not getattr(tr, "batch_first", True):
            x = x.transpose(0, 1)
        for li, blk in enumerate(tr.resblocks, start=1):
            x = blk(x)
            if li in layers:
                y = x if getattr(tr, "batch_first", True) else x.transpose(0, 1)
                out[li] = v.ln_post(y)[:, 1:].reshape(y.shape[0], 15, C, -1)
        return out

    def tokens(self, imgs, stride_w=16, layers=(12,)):
        torch = self.torch
        imgs = np.ascontiguousarray(np.asarray(imgs))
        res = {l: [] for l in layers}
        t0 = time.time()
        with torch.inference_mode():
            for i in range(0, len(imgs), self.bs):
                x = torch.from_numpy(imgs[i:i + self.bs]).to(self.device).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
                o = self._forward(x, stride_w, set(layers))
                for l in layers:
                    res[l].append(o[l].float())
        self.n_images += len(imgs)
        self.t_encode += time.time() - t0
        return {l: torch.cat(v) for l, v in res.items()}

    def reference_tokens(self, imgs):
        """upstream encode_image()[1] for parity checks -> [n,225,896]"""
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.device).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
            return self.model.encode_image(x)[1].float()


# ============================================================================================== rendering helpers
def tiles_of(img, q=4):
    """zoom tiles (E-CAUSE U): window image 240x240 -> q tiles, each 240/q columns nearest-neighbour stretched x q."""
    w = img.shape[1] // q
    return [np.repeat(img[:, k * w:(k + 1) * w], q, axis=1) for k in range(q)]


def assemble_tiles(tok, n_views, q=4):
    """tok [n_views*q, 15, 15, D] (view-major) -> [n_views, 15, 15*q, D]"""
    n, R, C, D = tok.shape
    return tok.reshape(n_views, q, R, C, D).permute(0, 2, 1, 3, 4).reshape(n_views, R, q * C, D)


def interp_cols(G, src_c, dst_c):
    """linear interpolation of a grid [n,R,C,D] (or score grid [n,R,C]) along columns from centres src_c to dst_c, clamped."""
    torch = __import__("torch")
    src_c, dst_c = np.asarray(src_c, float), np.asarray(dst_c, float)
    pos = np.clip(np.interp(dst_c, src_c, np.arange(len(src_c))), 0, len(src_c) - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(src_c) - 1)
    w = torch.as_tensor(pos - i0, dtype=G.dtype, device=G.device)
    shape = (1, 1, -1) + (1,) * (G.dim() - 3)
    return G[:, :, i0] * (1 - w.view(shape)) + G[:, :, i1] * w.view(shape)


# ============================================================================================== scoring
def oewk(Z, sets, k=KNN, chunk=None):
    """Z [n, N, D] -> [n, N]: k-th smallest over reference views j in sets[i] of min_token 0.5*(1-cos).
    `chunk` only bounds memory (default: <= ~3e8 similarity entries per block); it does not change the result."""
    torch = __import__("torch")
    F = torch.nn.functional
    z = F.normalize(Z.float(), dim=-1)
    n, N, D = z.shape
    if chunk is None:
        chunk = max(1, min(4, int(3e8 // (N * n * N))))
    flat = z.reshape(n * N, D)
    out = []
    for a in range(0, n, chunk):
        sim = (z[a:a + chunk] @ flat.T).view(-1, N, n, N).amax(dim=3)       # [c, N, n]
        d = 0.5 * (1.0 - sim)
        for ii, i in enumerate(range(a, min(a + chunk, n))):
            v = d[ii][:, sets[i]]
            out.append(torch.kthvalue(v, min(k, v.shape[1]), dim=1).values)
    return torch.stack(out)


def grid_to_window_vectors(S, centres):
    """S [n, R, C] score grid -> [n, 240] window vectors (rows bilinear, columns centre-linear, top-25% row mean)."""
    torch = __import__("torch")
    F = torch.nn.functional
    S = S.double()
    n, R, C = S.shape
    rows = F.interpolate(S.unsqueeze(1), size=(WIN, C), mode="bilinear", align_corners=False).squeeze(1)   # [n,240,C]
    full = interp_cols(rows, centres, np.arange(WIN))                                                       # [n,240,240]
    top = torch.topk(full, TOPK_ROWS, dim=1).values
    return top.mean(1)


def stitch(vectors, starts, T_=None):
    v = np.asarray(vectors, float)
    T_ = starts[-1] + WIN if T_ is None else T_
    out, cnt = np.zeros(T_), np.zeros(T_)
    for vec, s in zip(v, starts):
        out[s:s + WIN] += vec
        cnt[s:s + WIN] += 1
    assert (cnt > 0).all()
    return out / cnt


def score_grid(G, centres, starts, k=KNN):
    """G [n, R, C, D] -> stitched point scores (T,)"""
    torch = __import__("torch")
    n, R, C, D = G.shape
    d = oewk(G.reshape(n, R * C, D), disjoint_sets(starts), k).view(n, R, C)
    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    return stitch(grid_to_window_vectors(d, centres).cpu().numpy(), starts)


def robust_z(v):
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 1e-12 else (np.std(v) + 1e-12))
