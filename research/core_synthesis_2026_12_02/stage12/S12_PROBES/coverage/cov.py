"""P4 visual arms with stride S <= W (Codex PR #123 review §二-3). Run with cwd = S12_PROBES.

python coverage/cov.py SP   # P0 < 60 series, S = min(60, P0) = P0 for all three arms
python coverage/cov.py S60  # same series, S = 60 (reproduces the original lab layout on this host)
"""
import json
import sys
import tempfile
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ARMS = [("V0-PREF", 240, True), ("V0-PER", None, True), ("V0-OFF", 240, False)]


def layout(n, w, s, d):
    """Clean grid plus injected-copy window starts; S <= W leaves no gap, incl. the junction."""
    starts = np.arange(0, n-w+1, s)
    a, m, h = d["a"], d["length"], d["target"]
    left = np.flatnonzero(starts+w <= a)
    right = np.flatnonzero(starts >= a+m)
    stop = n+h-m-w+1
    if len(right):
        # ponytail: the original views.shifted stopped at a+h; that leaves a gap of up to 2S-1
        # before the shifted clean windows when h != m. Fill it on the same S grid.
        stop = min(stop, starts[right[0]]+h-m)
    middle = np.arange(s*len(left), stop, s)
    ids = np.r_[starts[left], middle, starts[right]+h-m]
    assert (np.diff(ids) > 0).all()
    return starts, ids, left, middle, right


def stride(tag, p):
    return min(60, p) if tag == "SP" else 60


def p4(views, model, x, jobs, s):
    v = views.v
    c, p = jobs[0][1]["c"], jobs[0][1]["p"]
    out = {i: {} for i, _ in jobs}
    for name, w, pref in ARMS:
        w = w or p
        fit = c if pref else len(x)
        z = v.prefix_normalize(x, fit)
        starts = np.arange(0, len(x)-w+1, s)
        with tempfile.TemporaryDirectory(dir=OUT) as scratch:
            tmp = Path(scratch)
            clean = views.encode(model, z, w, starts, tmp/"clean.npy")
            for i, d in jobs:
                if "y" in d:
                    y = d["y"]
                else:
                    with np.load(f"cpu/{i}.npz") as f:
                        y = f["x"]
                _, ids, left, middle, right = layout(len(x), w, s, d)
                tokens = np.lib.format.open_memmap(tmp/"mix.npy", mode="w+", dtype=np.float32,
                                                   shape=(len(ids), 225, 896))
                tokens[:len(left)] = clean[:len(left)]
                if len(right):
                    tokens[-len(right):] = clean[-len(right):]
                if len(middle):
                    a, m, h = d["a"], d["length"], d["target"]
                    trend = x-views.residual(x, fit)
                    warped = np.r_[trend[:a], np.linspace(trend[a], trend[a+m-1], h), trend[a+m:]]
                    r = x[:fit]-trend[:fit]
                    norm = (y-warped-r.min())/np.ptp(r) if np.ptp(r) else np.zeros_like(y)
                    tokens[len(left):len(left)+len(middle)] = views.encode(
                        model, norm, w, middle, tmp/"new.npy")
                count = int((ids+w <= c).sum()) if pref else len(ids)
                g = views.grids(tokens, ids, w, count, 0, pref, tmp)
                out[i][name] = views.stitch(g, ids, len(y), w)
                out[i]["enc_"+name] = np.array([len(starts), len(middle), s, w])
                del tokens
    return out


@torch.no_grad()
def main(tag):
    import views
    v = views.v
    v.enc.MEMORY_FRACTION = 0.15  # kuo shares the GPU; load_encoder applies this fraction
    args = views.SimpleNamespace(harness_dir=v.HARNESS, upstream_src=v.ROOT/"src",
                                 expected_commit="0be0fc5", weights=v.ROOT/"model.pt")
    _, _, _, model, *_ = v.enc.load_encoder(args)
    views.os.chdir(views.HERE)  # load_source changes directory, as in views.main
    x = np.sin(np.arange(2400)/4.)
    demo = dict(n=len(x), c=1440, p=25, a=1900, length=1, target=1, kind="SPIKE")
    demo["y"] = views.inject(x, demo, 1.)
    smoke = p4(views, model, x, [(0, demo)], 25)[0]
    assert all(np.isfinite(smoke[k][1900]) for k, _, _ in ARMS), "short-stride smoke"
    print("GPU_SMOKE_PASS", flush=True)
    folder = OUT/("gpu_"+tag)
    folder.mkdir(exist_ok=True)
    design = json.loads(Path("design.json").read_text())
    jobs = [(i, d) for i, d in enumerate(design) if d["a"] is not None and d["p"] < 60]
    for sid, group in groupby(jobs, key=lambda t: t[1]["id"]):
        todo = [(i, d) for i, d in group if not (folder/f"{i}.npz").exists()]
        if not todo:
            continue
        while v.enc.free_available_gib() < 6:
            views.time.sleep(30)
        x = views.load(sid)[:todo[0][1]["n"]].astype(float)
        for i, scores in p4(views, model, x, todo, stride(tag, todo[0][1]["p"])).items():
            views.save(folder/f"{i}.npz", scores)
        print(tag, sid, flush=True)
    print("DONE", tag, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
