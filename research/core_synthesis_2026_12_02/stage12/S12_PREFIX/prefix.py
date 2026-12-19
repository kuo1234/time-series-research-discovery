"""S12-PREFIX GPU scorer: 8 cells (N x C x R), F1, F1+L inputs, F2. One GPU process.

Reuses S12-PERIOD visual.py (render, prefix_normalize, prefix_pcw, stitch) and the
S7 B0 kNN unchanged.  Tokens live only in a per-series scratch directory and are
deleted after scoring; only test-segment point scores (+ prefix calibration scores
for F1+L) and aggregate F2 moments are written.

Pass 1 (validation half, then dev half, each by length):
  encode N=f -> cells f??; encode N=p -> cells p?? + moments for the F2 prior +
  token digest; encode per-window F1 -> F1.  When the other half's prior is complete
  (dev series, since validation goes first) F2 is scored from the same N=p tokens.
Pass 2 (series still lacking F2, i.e. validation): re-encode N=p, assert the token
  digest equals pass 1, score F2 with the dev-half prior.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import visual as v
from period import load, sha
from evaluate import cohort
import cells as K

HERE = Path(os.environ.get("S12_PREFIX_OUT", Path.cwd()))
OUT, MOM = HERE/"scores", HERE/"moments"
DEVICE = "cuda"


def encode(model, starts, images_of, path):
    tokens = np.lib.format.open_memmap(path, dtype=np.float32, mode="w+",
                                       shape=(len(starts), 225, 896))
    for j, images in images_of(starts):
        patch = model.encode_image(torch.from_numpy(images).to(DEVICE), v.s4.PATCH,
                                   use_mask=False)[2]
        tokens[j:j+len(images)] = patch.squeeze(2).float().cpu().numpy()
    tokens.flush()
    return tokens


def render_windows(windows, starts, batch=32):
    """visual.render with one pre-normalised array per window (F1); same canvas."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(2.4, 2.4), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    line, = ax.plot([], [], linestyle="-", linewidth=1, marker="*",
                    markersize=.1, color="black")
    ax.set(ylim=(0, 1), xticks=[], yticks=[])
    for j in range(0, len(starts), batch):
        ids = range(j, min(j+batch, len(starts)))
        images = np.empty((len(ids), 3, 240, 240), np.float32)
        for i, k in enumerate(ids):
            s = starts[k]
            line.set_data(np.arange(s, s+K.W, dtype=float), windows[k])
            ax.set_xlim(s, s+K.W-1)
            canvas.draw()
            rgb = np.asarray(canvas.buffer_rgba())[:, :, :3]
            images[i] = rgb.transpose(2, 0, 1).astype(np.float32)/255
        yield j, images


def pcw(tokens, c, fit, tmp):
    d = Path(tempfile.mkdtemp(dir=tmp))
    if c == "f":
        assert fit == len(tokens)
        return v.b0.fit_pcw_official(tokens, harness_dir=v.HARNESS, scratch_dir=d)
    return v.prefix_pcw(tokens, fit, d/"pcw.npy", DEVICE)


def f2_pcw(tokens, fit, prior, path, k=K.ALPHA_K):
    """visual.prefix_pcw with position mean / covariance shrunk toward `prior`."""
    n, p, d = tokens.shape
    pos = np.zeros((p, d), np.float64)
    for i in range(0, fit, 8):
        pos += tokens[i:min(i+8, fit)].sum(0, dtype=np.float64)
    pos = (pos/fit).astype(np.float32)
    dev = DEVICE

    def block(i, stop, centre):
        return torch.as_tensor(tokens[i:min(i+8, stop)]-centre, dtype=torch.float64, device=dev)

    total = torch.zeros((p, d), dtype=torch.float64, device=dev)
    for i in range(0, fit, 8):
        total += block(i, fit, pos).sum(0)
    mean = total.sum(0)/(fit*p)
    cov = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for i in range(0, fit, 8):
        centered = block(i, fit, pos).reshape(-1, d)-mean
        cov.addmm_(centered.T, centered)
    cov /= fit*p
    a = fit/(fit+k)
    mu = torch.as_tensor(prior[0], dtype=torch.float64, device=dev)
    sigma = torch.as_tensor(prior[1], dtype=torch.float64, device=dev)
    centre = (a*torch.as_tensor(pos, dtype=torch.float64, device=dev)+(1-a)*mu)
    centre32 = centre.float().cpu().numpy()
    mean, cov = a*mean, a*cov+(1-a)*sigma
    shrink = v.b0.PCW_SHRINKAGE
    shrunk = (1-shrink)*cov
    shrunk.diagonal().add_(shrink*cov.trace()/d)
    vals, vecs = torch.linalg.eigh(shrunk)
    inv = (vecs * vals.clamp_min(max(1e-12, float(vals[-1])*1e-8)).rsqrt()) @ vecs.T
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=tokens.shape)
    for i in range(0, n, 8):
        z = (block(i, n, centre32).reshape(-1, d)-mean) @ inv
        out[i:i+8] = z.reshape(-1, p, d).float().cpu().numpy()
    return out, a


def grid(feats, starts, refs, q0, q1=None):
    old = v.b0.W
    try:
        v.b0.W = K.W
        return v.b0.score_patch_grid_variants(feats, starts, refs, schemes=["B0"],
            query_batch=16, ref_batch=128, device=DEVICE, query_start=q0, query_stop=q1)["B0"]
    finally:
        v.b0.W = old


def test_points(feats, starts, first, refs, n, cut):
    """Identical to S12-PERIOD visual.score after encoding."""
    g = grid(feats, starts, refs, first)
    pts = v.stitch(g, starts[first:], n, K.W, DEVICE)[cut-starts[first]:]
    assert len(pts) == n-cut and np.isfinite(pts).all()
    return pts


def prefix_points(feats, starts, first, refs, cut):
    """F1 calibration: prefix windows with >= 1 legal prefix reference, covered points only."""
    legal = np.array([v.b0.legal_reference_mask(starts, i, refs, K.W).sum() for i in range(first)])
    q0 = int(np.flatnonzero(legal >= 1)[0])
    g = grid(feats, starts, refs, q0, first)
    s = starts[q0:first]
    pts = v.stitch(g, s, cut, K.W, DEVICE)[:int(s[-1])+K.W-int(s[0])]
    assert np.isfinite(pts).all()
    return pts


def digest(tokens):
    h = hashlib.sha256()
    for i in range(0, len(tokens), 256):
        h.update(np.ascontiguousarray(tokens[i:i+256]).view(np.uint8))
    return h.hexdigest()


def prior(half, rows):
    """Pooled moments over every series of `half`; None until all are present."""
    ids = [r["id"] for r in rows if r["half"] == half]
    paths = [MOM/(sha(i)[:24]+".npz") for i in ids]
    if not all(p.exists() for p in paths):
        return None
    count, pos, xx = 0, 0., 0.
    for p in paths:
        with np.load(p) as f:
            assert str(f["half"]) == half
            count += int(f["count"])
            pos = pos + f["pos"]
            xx = xx + f["xx"]
    return K.prior_from_moments(count, pos, xx) + (ids,)


def other_half(half):
    """F2 cross-fitting: a series is always shrunk toward the opposite half's prior."""
    return {"dev": "validation", "validation": "dev"}[half]


def save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def series(model, preprocess, row, priors, pass2=False):
    sid, cut = row["id"], int(row["train_end"])
    key = sha(sid)[:24]
    path = OUT/(key+".npz")
    x = load(sid)
    lay = K.layout(len(x), cut, v.b0.reference_ids, v.b0.legal_reference_mask)
    other = other_half(row["half"])
    with tempfile.TemporaryDirectory(dir=HERE/"scratch") as scratch:
        tmp = Path(scratch)
        if pass2:
            starts, first, refs = lay
            tok = encode(model, starts, lambda s: v.render(v.prefix_normalize(x, cut), K.W, s),
                         tmp/"p.npy")
            with np.load(path) as f:
                old = dict(f)
            assert digest(tok) == str(old["digest_p"]), sid
            feats, a = f2_pcw(tok, first, priors[other][:2], tmp/"f2.npy")
            old.update(F2=test_points(feats, starts, first, refs["p"], len(x), cut),
                       alpha=np.float64(a))
            save(path, **old)
            return
        starts = np.arange(0, len(x)-K.W+1, K.STEP)
        mom = MOM/(key+".npz")
        if lay is None:
            # Outside the common cohort: only the N=p moments for the F2 prior.
            if not mom.exists():
                tok = encode(model, starts, lambda s: v.render(v.prefix_normalize(x, cut), K.W, s),
                             tmp/"p.npy")
                c, pos, xx = K.token_moments(tok, 0, len(tok), torch, DEVICE)
                save(mom, half=row["half"], count=c, pos=pos.cpu().numpy(), xx=xx.cpu().numpy())
            save(path, status="insufficient")
            return
        starts, first, refs = lay
        n = len(x)
        scores = {}
        tokens = {}
        for nf, z in (("f", preprocess(x)), ("p", v.prefix_normalize(x, cut))):
            tokens[nf] = encode(model, starts, lambda s, z=z: v.render(z, K.W, s), tmp/(nf+".npy"))
        scores.update(K.run_cells(tokens, starts, first, refs,
                                  lambda t, c, fit: pcw(t, c, fit, tmp),
                                  lambda f, r: test_points(f, starts, first, r, n, cut)))
        tp = tokens["p"]
        c, pos, xx = K.token_moments(tp, 0, len(tp), torch, DEVICE)
        save(mom, half=row["half"], count=c, pos=pos.cpu().numpy(), xx=xx.cpu().numpy())
        scores["digest_p"] = digest(tp)
        if priors.get(other) is not None:
            feats, a = f2_pcw(tp, first, priors[other][:2], tmp/"f2.npy")
            scores["F2"] = test_points(feats, starts, first, refs["p"], n, cut)
            scores["alpha"] = np.float64(a)
            del feats
        del tokens
        for f in tmp.glob("*.npy"):
            f.unlink()
        # F1: per-window upstream detrend + min-max, no clipping; C, R prefix only.
        wins = K.window_normalize(x, starts, preprocess)
        tok = encode(model, starts, lambda s: render_windows(wins, s), tmp/"f1.npy")
        feats = pcw(tok, "p", first, tmp)
        scores["F1"] = test_points(feats, starts, first, refs["p"], n, cut)
        scores["F1_prefix"] = prefix_points(feats, starts, first, refs["p"], cut)
        lev = K.level_expert(x, cut)
        scores["L"], scores["L_prefix"] = lev[cut:], lev[:cut]
        scores["first"] = np.int64(first)
        save(path, status="ok", **scores)


def corner_gap(row):
    """Log-only: max |point diff| of ppp vs S12-PERIOD FIX240-PREF.npy, fff vs P1 OFF."""
    key = sha(row["id"])
    with np.load(OUT/(key[:24]+".npz")) as f:
        if str(f["status"]) != "ok":
            return "insufficient"
        ppp = float(np.abs(f["ppp"]-np.load(v.ROOT/"scores"/key[:24]/"FIX240-PREF.npy")).max())
        with np.load(v.ROOT.parent/"S12_PROBES"/"points"/(key+".npz")) as g:
            fff = float(np.abs(f["fff"]-g["OFF"]).max())
    return f"ppp_gap={ppp:.3g} fff_vs_P1OFF={fff:.3g}"


@torch.no_grad()
def main():
    rows = cohort()
    for d in (OUT, MOM, HERE/"scratch"):
        d.mkdir(exist_ok=True)
    args = SimpleNamespace(harness_dir=v.HARNESS, upstream_src=v.ROOT/"src",
                           expected_commit="0be0fc5", weights=v.ROOT/"model.pt")
    _, _, _, model, preprocess, *_ = v.enc.load_encoder(args)
    os.chdir(HERE)
    order = sorted(rows, key=lambda r: (r["half"] != "validation", int(r["T"])))
    priors = {}
    for i, row in enumerate(order):
        priors = {h: priors.get(h) or prior(h, rows) for h in ("dev", "validation")}
        if (OUT/(sha(row["id"])[:24]+".npz")).exists():
            continue
        while v.enc.free_available_gib() < 6:
            time.sleep(30)
        series(model, preprocess, row, priors)
        print(time.strftime("%FT%T"), "P1", i+1, row["id"], corner_gap(row), flush=True)
    priors = {h: prior(h, rows) for h in ("dev", "validation")}
    assert all(p is not None for p in priors.values())
    for h in priors:   # cross-fitting: no series contributes to its own half's F2 prior
        assert not set(priors[h][2]) & {r["id"] for r in rows if r["half"] != h}
    json.dump({h: dict(series=len(p[2])) for h, p in priors.items()},
              open(HERE/"priors.json", "w"))
    for i, row in enumerate(order):
        with np.load(OUT/(sha(row["id"])[:24]+".npz")) as f:
            if str(f["status"]) != "ok" or "F2" in f:
                continue
        while v.enc.free_available_gib() < 6:
            time.sleep(30)
        series(model, preprocess, row, priors, pass2=True)
        print(time.strftime("%FT%T"), "P2", i+1, row["id"], flush=True)
    print("GPU_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
