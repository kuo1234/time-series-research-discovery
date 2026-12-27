"""Synthetic-only positional stability probe. No P3, labels or real-data loader."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
from base16 import ROOT, digest, io, require, shared
sys.path.insert(0, str(ROOT/"night14_plan"))
from gpu14 import setup
from deps14 import cf


def fixtures(seed):
    rng = np.random.default_rng(seed)
    n = 2884
    t = np.arange(n)
    p = int(60*rng.integers(12, 36)+rng.choice([0, 1, 3, 4, 17, 30, 58, 59]))
    phase = rng.uniform(0, 2*np.pi)
    eps = rng.normal(0, .003, n)
    gap = int(rng.choice([2, 3, 6, 16, 59]))
    for period in (60, 83):
        base = .5+.075*np.sin(phase+2*np.pi*t/period)+eps
        for sign in (-1, 1):
            pulse = (t == p).astype(float)
            pair = pulse+(t == p+gap)
            long = ((t >= p-120) & (t < p-35)).astype(float)
            for name, delta in dict(clean=0., single=pulse, pair=pair, mixed=.45*long+pulse,
                                    repeat=((t-p) % period == 0), drift=.3*t/n).items():
                x = base+sign*.25*delta
                require(x.min() >= 0 and x.max() <= 1, "range")
                yield (seed, period, sign, name), x, p, gap


def project(starts, cols, n):
    """Raster-to-token map, no detected position or label in this transformation."""
    index = np.asarray([cf.column(i, 60) for i in range(60)])
    out = np.full(n, np.nan)
    out[(starts[:, None]+np.arange(60)).ravel()] = cols[:, index].ravel()
    return out


def infer(x, eng, encode, device):
    import torch
    ans = []
    for phase in range(4):
        starts = np.arange(phase, len(x)-59, 60)
        require(len(starts) == 48, "view roster")
        banks = []
        for a in range(0, len(starts), 8):
            crop = x[starts[a:a+8, None]+np.arange(60)]
            layers = encode(eng.raster(torch.as_tensor(crop, dtype=torch.float32, device=device)))
            banks.append(torch.stack([v.mean(1) for v in layers]))
        raw = torch.cat(banks, dim=1)
        # Leave the target and immediate neighbours out of the column reference.
        row = torch.arange(len(starts), device=device)
        far = (row[:, None]-row[None, :]).abs() >= 2
        ref = torch.einsum("ij,ljcd->licd", far.float(), raw)
        dist = (1-torch.nn.functional.cosine_similarity(raw, ref, dim=-1)).cpu().numpy()
        require(np.isfinite(dist).all() and dist.shape == (3, 48, 15), "invalid visual features")
        ans.append([project(starts, layer, len(x)) for layer in dist])
    # Every position in [3,2880) has four actual observations. No tail imputation.
    stack = np.asarray(ans)[:, :, 3:2880]
    require(np.isfinite(stack).all(), "projection")
    return stack


def readout(stack):
    from scipy.stats import rankdata
    ranks = rankdata(stack, axis=-1, method="average")/stack.shape[-1]
    four = ranks[:, 0]
    shifted = np.stack([np.roll(v, i) for i, v in enumerate(four)])
    score = {"zero": four[0], "phase_mean": four.mean(0), "G16": np.median(four, axis=0),
             "wrong_offset": np.median(shifted, axis=0),
             "L8": np.median(ranks[:, 1], axis=0), "L12": np.median(ranks[:, 2], axis=0)}
    result = {}
    for name, v in score.items():
        s, p = shared.select(v, np.arange(len(v)-60), 1)[0]
        result[name] = dict(start=s+3, point=p+3, strength=float(v[p]))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("panel", choices=("smoke","dev","holdout"))
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    seeds = dict(smoke=[16000], dev=range(16001,16009), holdout=range(16101,16121))[a.panel]
    eng, encode = setup(a.engine, a.weights, "cuda")
    import torch
    jobs = [(k, x) for seed in seeds for k, x, _, _ in fixtures(seed)]
    a.out.mkdir(parents=True, exist_ok=False)
    records = {}
    with torch.inference_mode():
        for key, x in (reversed(jobs) if a.reverse else jobs):
            predictions = readout(infer(x, eng, encode, "cuda"))
            records["_".join(map(str, key))] = predictions
    print("SYNTHETIC_ONLY", len(jobs), io.save(a.out/"pred.json",
          dict(panel=a.panel, code=digest(Path(__file__)), records=records)))


if __name__ == "__main__":
    main()
