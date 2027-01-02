"""S12-X shared helpers (workstreams A and B). Runs on kuo.

Rendering follows S12_PERIOD/visual.py (fixed 240x240 Agg canvas, W raw points,
x-range [s, s+W-1]); scoring mirrors T-A1 ta1.py (16-query / 128-reference CUDA
chunks, TF32 off, S7 x30) and s7_p1.patch_grids_to_official_points.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

X = Path(__file__).resolve().parents[1]          # .../stage12/S12_X
DATA = Path.home()/'core2612'
STORE = DATA/'S7/out/S7_A3_G1_PILOT025_20261210/scores'
CACHE = X/'cache'
QB, RB = 16, 128


def key(sid):
    return hashlib.sha256(sid.encode()).hexdigest()[:24]


def load(sid):
    with np.load(DATA/f'S4_BENCH/data/series/{key(sid)}.npz') as f:
        assert str(f['id'].item()) == sid
        return f['x'].reshape(-1).astype(float), f['label'].reshape(-1).astype(int)


def rows():
    return list(csv.DictReader(open(X/'A/series.csv')))


def sha_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


# ---------------------------------------------------------------- geometry
def s_rel(p):
    return max(1, min(60, round(p/4)))


def anchor(x, cut, p):
    """Phase anchor from the training prefix only: trough of the folded mean profile."""
    from scipy.signal import detrend
    n = cut//p*p
    prof = detrend(x[:cut])[:n].reshape(-1, p).mean(0)
    return int(np.argmin(prof))


def grid(T, W, S, offset=0):
    """On-grid starts plus off-grid head/tail windows (query-only) for full coverage."""
    on = np.arange(offset, T-W+1, S, dtype=np.int64)
    extra = []
    if len(on) == 0 or on[0] > 0:
        extra.append(0)
    if len(on) == 0 or on[-1] != T-W:
        extra.append(T-W)
    return on, np.array(sorted(set(extra)-set(on.tolist())), dtype=np.int64)


# ---------------------------------------------------------------- render/encode
def render(z, w, starts, batch=32):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(2.4, 2.4), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    line, = ax.plot([], [], linestyle='-', linewidth=1, marker='*', markersize=.1, color='black')
    ax.set(ylim=(0, 1), xticks=[], yticks=[])
    for j in range(0, len(starts), batch):
        ids = starts[j:j+batch]
        images = np.empty((len(ids), 3, 240, 240), np.float32)
        for i, s in enumerate(ids):
            line.set_data(np.arange(s, s+w, dtype=float), z[s:s+w])
            ax.set_xlim(s, s+w-1)
            canvas.draw()
            rgb = np.asarray(canvas.buffer_rgba())[:, :, :3]
            images[i] = rgb.transpose(2, 0, 1).astype(np.float32)/255
        yield j, images


def encode(model, z, w, starts, out, patch=16):
    import torch
    for j, images in render(z, w, starts):
        with torch.no_grad():
            tok = model.encode_image(torch.from_numpy(images).cuda(), patch, use_mask=False)[2]
        out[j:j+len(images)] = tok.squeeze(2).float().cpu().numpy()


# ---------------------------------------------------------------- scoring
def normalize(t):
    return t/t.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def bank_of(feats, refs):
    import torch
    return normalize(torch.as_tensor(np.ascontiguousarray(feats[refs]), device='cuda'))


def sim_blocks(feats, bank, ids):
    """Yield (r0, r1, sim[Q,225,r1-r0,225]) for query ids (T-A1 chunking)."""
    import torch
    q = normalize(torch.as_tensor(np.ascontiguousarray(feats[ids]), device='cuda'))
    Q, R = len(ids), bank.shape[0]
    for r0 in range(0, R, RB):
        r1 = min(R, r0+RB)
        sim = (q.reshape(-1, q.shape[-1]) @ bank[r0:r1].reshape(-1, q.shape[-1]).T)
        yield r0, r1, sim.reshape(Q, q.shape[1], r1-r0, q.shape[1])


def knn_unrestricted(feats, starts, refs, W, b0):
    """B0-style x30 over legal (|ds| >= W) references; returns grids [n,225], legal counts."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = bank_of(feats, refs)
    n, R = len(starts), len(refs)
    grids = np.empty((n, 225), np.float32)
    nlegal = np.empty(n, np.int64)
    with torch.no_grad():
        for q0 in range(0, n, QB):
            ids = np.arange(q0, min(q0+QB, n))
            d = torch.empty((len(ids), 225, R), device='cuda')
            for r0, r1, sim in sim_blocks(feats, bank, ids):
                d[:, :, r0:r1] = 0.5*(1-sim.amax(-1))
            legal = np.abs(starts[refs][None, :]-starts[ids][:, None]) >= W
            grids[ids] = b0.x30_patch_reduce_many(d.cpu().numpy(), legal, device='cuda')
            nlegal[ids] = legal.sum(1)
    return grids, nlegal


def columns(grids, W, s4, device='cuda'):
    """15x15 grids -> per-window score vectors of length W (bilinear + top-1/4 rows)."""
    import torch
    import torch.nn.functional as F
    out = np.empty((len(grids), W), np.float32)
    with torch.no_grad():
        for i in range(0, len(grids), 128):
            g = torch.as_tensor(np.ascontiguousarray(grids[i:i+128]), device=device).reshape(-1, 1, 15, 15)
            img = F.interpolate(g, size=(240, W), mode='bilinear').squeeze(1)
            out[i:i+128] = s4.view_reduce(img, torch, F).cpu().numpy()
    return out


def stitch(grids, starts, T, W, s4, device='cuda'):
    """Explicit raw-time overlap mean; returns points (nan where uncovered) and coverage."""
    vec = columns(grids, W, s4, device)
    acc, cnt = np.zeros(T), np.zeros(T)
    for v, s in zip(vec, starts):
        acc[s:s+W] += v
        cnt[s:s+W] += 1
    cov = cnt > 0
    pts = np.full(T, np.nan)
    pts[cov] = acc[cov]/cnt[cov]
    return pts.astype(np.float32), cov


def stitch_per1(grids, starts, T, W, s4, device='cuda'):
    """Exact S12_PERIOD/visual.py stitch (s4.W patched; align_upstream implicit STEP 60)."""
    vec = columns(grids, W, s4, device)
    old = s4.W
    try:
        s4.W = W
        off = int(starts[0])
        v = s4.stitch_vectors(vec, starts-off, T-off)
        return s4.align_upstream(None, v, T-off, len(starts)).astype(np.float32), off
    finally:
        s4.W = old


def save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem+'.tmp.npz')
    np.savez(tmp, **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in arrays.items()})
    tmp.replace(path)


def quantiles(v):
    v = np.asarray(v, float)
    if not len(v):
        return {}
    q = np.quantile(v, [0, .05, .25, .5, .75, .95, 1])
    return dict(zip(['min', 'p05', 'p25', 'p50', 'p75', 'p95', 'max'], map(float, q)))


def legal_hist(counts, R):
    return dict(n=int(len(counts)), frac=quantiles(np.asarray(counts)/max(R, 1)),
                lt3=int((np.asarray(counts) < 3).sum()), zero=int((np.asarray(counts) == 0).sum()))


def ceil_div(a, b):
    return -(-a//b)


__all__ = [n for n in dir() if not n.startswith('_')]
_ = math
