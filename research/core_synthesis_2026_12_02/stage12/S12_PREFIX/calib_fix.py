"""Masked F1 prefix calibration (Codex PR #123 review §二-1, 23d2bae).

prefix.py `prefix_points` took the first prefix query with >= 1 legal prefix reference
(q0) and scored every window q0..first-1.  A window in between with ZERO legal
references gets 0 from the Stage 7 x30 reduction, passes the finite check and enters
the overlap average of the F1+L calibration distribution.

Fix: keep only legal queries (per-window mask), score each contiguous run of legal
windows, then accumulate the per-window column vectors at their ORIGINAL starts with a
per-point coverage count (denominator = valid windows only) and keep covered points
only.  No equal-spacing tail extrapolation is applied to the sparse set.  For a
contiguous legal set this equals visual.stitch over the covered span (unit-tested).

    python calib_fix.py   (GPU)  -> calib_fix/<key>.npz for every common-cohort series
                                    whose prefix queries have a zero-legal hole after q0
"""
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cells as K


def legal_counts(starts, first, refs, legal_reference_mask):
    return np.array([legal_reference_mask(starts, i, refs, K.W).sum() for i in range(first)])


def needs_fix(counts):
    """True when some prefix query after the first legal one has zero legal references."""
    ok = np.flatnonzero(counts >= 1)
    return bool(len(ok)) and bool((counts[ok[0]:] == 0).any())


def runs(mask):
    """[start, stop) index runs where mask is True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def sparse_stitch(vectors, starts, w=K.W):
    """Overlap-average window vectors at their original starts; covered points only.

    Returns (points, positions): float32 values at absolute positions with coverage>0."""
    starts = np.asarray(starts, np.int64)
    lo, hi = int(starts.min()), int(starts.max())+w
    out, count = np.zeros(hi-lo), np.zeros(hi-lo)
    for vec, s in zip(vectors, starts):
        out[s-lo:s-lo+w] += vec
        count[s-lo:s-lo+w] += 1
    keep = count > 0
    return (out[keep]/count[keep]).astype(np.float32), np.arange(lo, hi)[keep]


def masked_calibration(starts, first, refs, legal_reference_mask, grid_fn, vectors_fn):
    """grid_fn(q0, q1) -> [q1-q0, 225] grids; vectors_fn(grids) -> [n, W] column vectors."""
    counts = legal_counts(starts, first, refs, legal_reference_mask)
    valid = counts >= 1
    assert valid.any()
    ids, vecs = [], []
    for a, b in runs(valid):
        vecs.append(vectors_fn(grid_fn(int(a), int(b))))
        ids.append(np.arange(a, b))
    ids = np.concatenate(ids)
    pts, pos = sparse_stitch(np.concatenate(vecs), starts[ids])
    return pts, pos, counts


def main():
    import torch
    import torch.nn.functional as F
    import prefix as P
    import visual as v
    from evaluate import cohort
    from period import load, sha
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out_dir = P.HERE/"calib_fix"
    out_dir.mkdir(exist_ok=True)
    (P.HERE/"scratch").mkdir(exist_ok=True)
    todo = []
    for r in cohort():
        x_len, cut = int(r["T"]), int(r["train_end"])
        lay = K.layout(x_len, cut, v.b0.reference_ids, v.b0.legal_reference_mask)
        if lay is None:
            continue
        starts, first, refs = lay
        c = legal_counts(starts, first, refs["p"], v.b0.legal_reference_mask)
        if needs_fix(c):
            todo.append((r, c))
    print("affected", [(r["id"], c.tolist()) for r, c in todo], flush=True)
    args = SimpleNamespace(harness_dir=v.HARNESS, upstream_src=v.ROOT/"src",
                           expected_commit="0be0fc5", weights=v.ROOT/"model.pt")
    _, _, _, model, preprocess, *_ = v.enc.load_encoder(args)
    os.chdir(P.HERE)

    def vectors(g):
        out = np.empty((len(g), K.W), np.float32)
        for i in range(0, len(g), 64):
            t = torch.as_tensor(g[i:i+64], device=P.DEVICE).reshape(-1, 1, 15, 15)
            img = F.interpolate(t, size=(240, K.W), mode="bilinear").squeeze(1)
            out[i:i+64] = v.s4.view_reduce(img, torch, F).cpu().numpy()
        return out

    with torch.no_grad():
        for r, counts in todo:
            sid, cut = r["id"], int(r["train_end"])
            key = sha(sid)[:24]
            x = load(sid)
            starts, first, refs = K.layout(len(x), cut, v.b0.reference_ids,
                                           v.b0.legal_reference_mask)
            with tempfile.TemporaryDirectory(dir=P.HERE/"scratch") as scratch:
                wins = K.window_normalize(x, starts, preprocess)
                tok = P.encode(model, starts, lambda s: P.render_windows(wins, s),
                               Path(scratch)/"f1.npy")
                feats = P.pcw(tok, "p", first, Path(scratch))
                pts, pos, _ = masked_calibration(
                    starts, first, refs["p"], v.b0.legal_reference_mask,
                    lambda a, b: P.grid(feats, starts, refs["p"], a, b), vectors)
                f1 = P.test_points(feats, starts, first, refs["p"], len(x), cut)
            assert np.isfinite(pts).all() and pos.max() < cut
            P.save(out_dir/(key+".npz"), F1_prefix=pts, positions=pos, legal_counts=counts,
                   F1_recomputed=f1, sid=sid, cut=cut, version=version)
            print(time.strftime("%FT%T"), "calib", sid, counts.tolist(), len(pts), flush=True)
    print("CALIB_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
