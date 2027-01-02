"""S12 window adapter for the Stage 7 B0 scoring path. One GPU process."""
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import encode_s7_tokens as enc
import s4_vit4ts as s4
import s7_p1 as b0
from evaluate import cohort, score_file, width
from period import ROOT, SRC, frozen

HARNESS = Path(s4.__file__).parent


def prefix_normalize(x, cut):
    # scipy.signal.detrend design matrix, extended without refitting.
    t = np.ones((len(x), 2))
    t[:, 0] = np.arange(1, len(x)+1) / cut
    z = x - t @ scipy.linalg.lstsq(t[:cut], x[:cut])[0]
    span = np.ptp(z[:cut])
    return (z-z[:cut].min())/span if span else np.zeros_like(z)


def render(z, w, starts, batch=32):
    fig = Figure(figsize=(2.4, 2.4), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    line, = ax.plot([], [], linestyle="-", linewidth=1, marker="*",
                    markersize=.1, color="black")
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


def plan(n, cut, w, pref):
    starts = np.arange(0, n-w+1, 60)
    first = int(np.searchsorted(starts+w, cut, side="right"))
    fit = first if pref else len(starts)
    refs = b0.reference_ids(fit)
    # Later test queries can only gain legal prefix references.
    if pref and b0.legal_reference_mask(starts, first, refs, w).sum() < 3:
        return None
    return starts, first, fit, refs


def prefix_pcw(x, fit, path, device):
    """S4 center_positions + fit_zca, fitting exclusively on fully contained views."""
    n, p, d = x.shape
    pos = np.zeros((p, d), np.float64)
    for i in range(0, fit, 8):
        pos += x[i:min(i+8, fit)].sum(0, dtype=np.float64)
    pos = (pos/fit).astype(np.float32)

    def block(i, stop):
        return torch.as_tensor(x[i:min(i+8, stop)]-pos, dtype=torch.float64, device=device)

    total = torch.zeros((p, d), dtype=torch.float64, device=device)
    for i in range(0, fit, 8):
        total += block(i, fit).sum(0)
    mean = total.sum(0)/(fit*p)
    cov = torch.zeros((d, d), dtype=torch.float64, device=device)
    for i in range(0, fit, 8):
        centered = block(i, fit).reshape(-1, d)-mean
        cov.addmm_(centered.T, centered)
    cov /= fit*p
    shrink = b0.PCW_SHRINKAGE
    shrunk = (1-shrink)*cov
    shrunk.diagonal().add_(shrink*cov.trace()/d)
    vals, vecs = torch.linalg.eigh(shrunk)
    inv = (vecs * vals.clamp_min(max(1e-12, float(vals[-1])*1e-8)).rsqrt()) @ vecs.T
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=x.shape)
    for i in range(0, n, 8):
        z = (block(i, n).reshape(-1, d)-mean) @ inv
        out[i:i+8] = z.reshape(-1, p, d).float().cpu().numpy()
    return out


def stitch(grids, starts, n, w, device):
    vectors = np.empty((len(starts), w), np.float32)
    for i in range(0, len(starts), 64):
        t = torch.as_tensor(grids[i:i+64], device=device).reshape(-1, 1, 15, 15)
        img = F.interpolate(t, size=(240, w), mode="bilinear").squeeze(1)
        vectors[i:i+64] = s4.view_reduce(img, torch, F).cpu().numpy()
    old = s4.W
    try:
        s4.W = w
        offset = int(starts[0])
        v = s4.stitch_vectors(vectors, starts-offset, n-offset)
        return s4.align_upstream(None, v, n-offset, len(starts)).astype(np.float32)
    finally:
        s4.W = old


def score(x, cut, w, pref, model, preprocess):
    layout = plan(len(x), cut, w, pref)
    if layout is None:
        return np.empty(0, np.float32)
    starts, first, fit, refs = layout
    z = prefix_normalize(x, cut) if pref else preprocess(x)
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        tmp = Path(scratch)
        tokens = np.lib.format.open_memmap(tmp/"tokens.npy", dtype=np.float32,
                                          mode="w+", shape=(len(starts), 225, 896))
        for j, images in render(z, w, starts):
            batch = torch.from_numpy(images).cuda()
            patch = model.encode_image(batch, s4.PATCH, use_mask=False)[2]
            tokens[j:j+len(batch)] = patch.squeeze(2).float().cpu().numpy()
        feats = (prefix_pcw(tokens, fit, tmp/"pcw.npy", "cuda") if pref else
                 b0.fit_pcw_official(tokens, harness_dir=HARNESS, scratch_dir=tmp))
        old = b0.W
        try:
            b0.W = w
            grids = b0.score_patch_grid_variants(feats, starts, refs, schemes=["B0"],
                query_batch=16, ref_batch=128, device="cuda", query_start=first)["B0"]
        finally:
            b0.W = old
        points = stitch(grids, starts[first:], len(x), w, "cuda")[cut-starts[first]:]
        assert len(points) == len(x)-cut and np.isfinite(points).all()
        return points


@torch.no_grad()
def main():
    from period import load
    from test_visual import synthetic
    frozen("switches.json")
    rows = cohort()
    synthetic()
    assert json.loads((SRC/"STATUS.json").read_text())["step"] == "COMPLETE"
    assert not Path("/proc/155975").exists()
    args = SimpleNamespace(harness_dir=HARNESS, upstream_src=ROOT/"src",
                           expected_commit="0be0fc5", weights=ROOT/"model.pt")
    _, _, _, model, preprocess, *_ = enc.load_encoder(args)
    os.chdir(ROOT)
    demo = np.sin(np.arange(1080)/12)
    for w, pref in [(240, False), (173, True)]:
        assert len(score(demo, 660, w, pref, model, preprocess)) == 420
    print("GPU_SMOKE_PASS")
    for i, row in enumerate(sorted(rows, key=lambda r: int(r["T"]))):
        x, cut = load(row["id"]), int(row["train_end"])
        cache = {}
        for arm in ("PERk", "PER1", "FIX240-PREF", "PERk-PREF"):
            w, pref = width(row, arm), arm.endswith("PREF")
            path = score_file(row, arm)
            if not w or path.exists():
                continue
            while enc.free_available_gib() < 6:
                time.sleep(30)
            if (w, pref) not in cache:
                cache[w, pref] = score(x, cut, w, pref, model, preprocess)
            path.parent.mkdir(exist_ok=True, parents=True)
            temp = path.with_suffix(".tmp.npy")
            np.save(temp, cache[w, pref])
            temp.replace(path)
        print(time.strftime("%FT%T"), i+1, row["id"])


if __name__ == "__main__":
    main()
