"""Normal-only teacher data for the R1 refinement decoder (no anomaly is ever injected; no label is read).

Series: i94 generator families under a NEW namespace ("i96train"/"i96val", seeds 202612110001+ / 202612120001+; disjoint
from the #94 DEV/CONFIRM/SMOKE seeds by value AND namespace) plus four extra families defined here.
Per series: OWN canvas -> 21 windows (stride 60) -> coarse tokens [21,15,15,896] (1 encode/window) and zoom-tile teacher
tokens [21,15,60,896] (4 encodes/window), stored as float16 memmaps together with the canvas windows [21,240]."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import i96_core as core
from i96_core import pl
import i94_fixture as fx

TRAIN_SEEDS = tuple(range(202612110001, 202612110001 + 400))
VAL_SEEDS = tuple(range(202612120001, 202612120001 + 40))
FAMILIES = ("AR2", "SEAS", "RWS", "MULTISIN", "SAW", "PWLIN", "AR1N")
assert not (set(TRAIN_SEEDS) | set(VAL_SEEDS)) & (set(fx.DEV_SEEDS) | set(fx.CONFIRM_SEEDS) | set(fx.SMOKE_SEEDS))


def extra_series(gen, seed, ns):
    g = fx.rng(seed, f"i96:{gen}:{ns}")
    t = np.arange(fx.T, dtype=float)
    if gen == "MULTISIN":
        k = int(g.integers(2, 5))
        x = sum(g.uniform(0.2, 1.0) * np.sin(2 * np.pi * t / g.uniform(20, 300) + g.uniform(0, 2 * np.pi)) for _ in range(k))
        return x + g.normal(0, g.uniform(0.01, 0.1), fx.T)
    if gen == "SAW":
        p = g.uniform(30, 200)
        ph = (t / p + g.uniform()) % 1.0
        x = ph if g.uniform() < 0.5 else (ph < g.uniform(0.3, 0.7)).astype(float)
        return np.convolve(x, np.ones(3) / 3, "same") + g.normal(0, 0.03, fx.T)
    if gen == "PWLIN":
        knots = np.sort(g.choice(np.arange(20, fx.T - 20), int(g.integers(6, 30)), replace=False))
        vals = np.cumsum(g.normal(0, 1, len(knots) + 2))
        x = np.interp(t, np.r_[0, knots, fx.T - 1], vals)
        return x + g.normal(0, 0.05 * np.std(x) + 1e-3, fx.T)
    if gen == "AR1N":
        phi = g.uniform(0.3, 0.95)
        e = g.normal(0, 1, fx.T)
        x = np.zeros(fx.T)
        for i in range(1, fx.T):
            x[i] = phi * x[i - 1] + e[i]
        return x
    raise ValueError(gen)


AUG_SEEDS = tuple(range(202612140001, 202612140001 + 600))
AUGVAL_SEEDS = tuple(range(202612150001, 202612150001 + 40))
assert not (set(AUG_SEEDS) | set(AUGVAL_SEEDS)) & (set(fx.DEV_SEEDS) | set(fx.CONFIRM_SEEDS) | set(fx.SMOKE_SEEDS) | set(TRAIN_SEEDS) | set(VAL_SEEDS))


def perturb(x, seed, ns):
    """Generic local perturbations for distillation-data diversity (NOT the #94 event library; no label is produced or kept).
    0-6 perturbations: gaussian bump (sigma 0.5-24 pts), permanent step, noise burst, segment reversal, linear ramp segment;
    amplitudes log-uniform in units of the detrended range."""
    from scipy.signal import detrend
    g = fx.rng(seed, f"i96:perturb:{ns}")
    y = x.copy()
    R = float(np.ptp(detrend(x))) + 1e-12
    t = np.arange(len(x), dtype=float)
    for _ in range(int(g.integers(0, 7))):
        kind = g.choice(["bump", "step", "noise", "reverse", "ramp"])
        c = int(g.integers(30, len(x) - 30))
        amp = float(np.exp(g.uniform(np.log(0.05), np.log(3.0)))) * R * g.choice([-1, 1])
        if kind == "bump":
            y += amp * np.exp(-0.5 * ((t - c) / g.uniform(0.5, 24)) ** 2)
        elif kind == "step":
            y[c:] += amp * 0.3
        elif kind == "noise":
            L = int(g.integers(4, 97))
            y[c:c + L] += abs(amp) * 0.1 * g.standard_normal(len(y[c:c + L]))
        elif kind == "reverse":
            L = int(g.integers(4, 33))
            y[c:c + L] = y[c:c + L][::-1].copy()
        else:
            L = int(g.integers(8, 129))
            seg = y[c:c + L]
            y[c:c + L] = seg + np.linspace(0, amp * 0.5, len(seg))
    return y


def series(gen, seed, split):
    ns = {"train": "i96train", "val": "i96val", "aug": "i96aug", "augval": "i96augval"}[split]
    x = fx.base_series(gen, seed, ns=ns) if gen in fx.GENERATORS else extra_series(gen, seed, ns)
    return perturb(x, seed, ns) if split in ("aug", "augval") else x


def plan(split):
    seeds = {"train": TRAIN_SEEDS, "val": VAL_SEEDS, "aug": AUG_SEEDS, "augval": AUGVAL_SEEDS}[split]
    return [(FAMILIES[i % len(FAMILIES)], s) for i, s in enumerate(seeds)]


def render(job):
    gen, seed, split = job
    z = pl.Own()(series(gen, seed, split))
    return gen, seed, np.stack([z[s:s + core.WIN] for s in core.STARTS60]), np.stack([pl.draw(z[s:s + core.WIN], s) for s in core.STARTS60])


def main():
    ap = ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=("train", "val", "aug", "augval"), required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(g, s, a.split) for g, s in plan(a.split)]
    n = len(jobs) * 21
    coarse = np.lib.format.open_memmap(a.out / f"{a.split}_coarse.npy", "w+", np.float16, (n, 15, 15, 896))
    tile = np.lib.format.open_memmap(a.out / f"{a.split}_tile.npy", "w+", np.float16, (n, 15, 60, 896))
    zwin = np.zeros((n, 240), np.float32)
    enc = core.Encoder(a.weights, device="cuda", bs=64)
    meta = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, (gen, seed, zw, imgs) in enumerate(pool.imap(render, jobs, chunksize=2)):
            sl = slice(21 * i, 21 * i + 21)
            coarse[sl] = enc.tokens(imgs)[12].cpu().numpy().astype(np.float16)
            tiles = np.stack([t for im in imgs for t in core.tiles_of(im)])
            tile[sl] = core.assemble_tiles(enc.tokens(tiles)[12], 21).cpu().numpy().astype(np.float16)
            zwin[sl] = zw
            meta.append({"gen": gen, "seed": seed, "rows": [21 * i, 21 * i + 21],
                         "img_sha1": hashlib.sha1(imgs.tobytes()).hexdigest()})
            if i % 50 == 0:
                print(i, gen, seed, round(enc.t_encode, 1), flush=True)
    coarse.flush()
    tile.flush()
    np.save(a.out / f"{a.split}_z.npy", zwin)
    (a.out / f"{a.split}_meta.json").write_text(json.dumps({"series": meta, "n_images": enc.n_images, "t_encode": enc.t_encode}))


if __name__ == "__main__":
    main()
