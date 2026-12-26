"""Post-open experiment. Rebudget the outgoing points and independently rank all legal peaks."""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from blind import digest, encoded
from geometry import require, validate, safe
from predict import SEED, REPS, pool, exchanges, rank, flank, control, version

THRESHOLDS = (20, 25, 30, 101)
POLICIES = ("G", "GT", "FILL")
ORDERS = ("RAW", "G", "L4", "W60", "SPIRE", "TWO", "BAL", "L75", "L25", "LOCAL",
          "REG", "NEG", "POS", "SHIFT", "EDGE", "WIDTH", "SPIKE", "VOTE")


def experiments(p, x):
    f, l = rank(x["fine"]), rank(x["local"])
    z = np.stack([v-flank(v) for v in (p.h, f, l)])
    local = np.median(maximum_filter1d(z, 5, axis=1, mode="nearest"), axis=0)
    g = p.g
    registered = np.sqrt(p.h*np.minimum(maximum_filter1d(f, 5), maximum_filter1d(l, 5)))
    width = uniform_filter1d(l, 9, mode="nearest")
    # Stable order by ascending coordinate for tied scores.
    scores = dict(RAW=p.raw, G=g, L4=l, W60=f, SPIRE=p.spire, TWO=p.m,
                  BAL=g+l, L75=g+3*l, L25=3*g+l, LOCAL=l+.25*local, REG=registered+l,
                  NEG=g+np.roll(l, -1), POS=g+np.roll(l, 1), SHIFT=g+np.roll(l, p.n//2),
                  EDGE=g+.4*p.sharp, WIDTH=l+.25*(l-width),
                  SPIKE=g+.25*np.median(z, axis=0), VOTE=rank(l)+rank(g)+rank(p.spire))
    require(tuple(scores) == ORDERS, "order list")
    order = {k: p.top(v) for k, v in scores.items()}
    gdrop = [v for v, _ in exchanges(p, "GAIN")]
    tdrop = [v for v, _ in exchanges(p, "TWO")]
    rest = sorted(p.d-p.p, key=lambda v: (g[v], v))
    for policy, donors in zip(POLICIES, [gdrop, gdrop+tdrop, rest]):
        for threshold in THRESHOLDS:
            drop = set()
            for v in donors:
                if len(drop) == min(4, len(p.cells)):
                    break
                if local[v] < threshold/100 and safe(p.n, p.d, p.d-drop-{v}):
                    drop.add(v)
            for k, locs in order.items():
                yield f"{policy}_{threshold}_{k}", sorted(drop), sorted(locs[:len(drop)])


def extra_version(extension=False):
    files = dict(**version(), refine=digest(Path(__file__).read_bytes()))
    if extension:
        files["extension"] = digest(Path(__file__).with_name("extension.py").read_bytes())
    return files


def seal(folder, dest, extension=False):
    choose = experiments
    if extension:
        from extension import experiments as choose
    require(not dest.exists(), "fresh directory")
    dest.mkdir(mode=0o700)
    receipt = dict(source=extra_version(extension), seed=SEED, repetitions=REPS, files={})
    for file in sorted(folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as a:
            x = dict(a)
        require(set(x) == {"d", "fine", "local", "pts", "p0", "boxes"}, "input fields")
        p = pool(x)
        data = digest(file.read_bytes())
        arms, controls = {}, {}
        for name, drop, new in choose(p, x):
            key = ",".join(map(str, drop))
            validate(p.n, p.d, p.p, p.q, (p.d-set(drop)) | set(new))
            arms[name] = [key, new]
            if key not in controls:
                raw, draws = control(p, drop, digest(encoded([SEED, data, drop])))
                for row in [raw, *draws]:
                    validate(p.n, p.d, p.p, p.q, (p.d-set(drop)) | set(row))
                controls[key] = [raw, draws]
        raw = encoded(dict(inputs=data, arms=arms, controls=controls))
        receipt["files"][file.stem] = digest(raw)
        (dest/(file.stem+".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
    require(len(receipt["files"]) == 30 and receipt["source"] == extra_version(extension), "incomplete batch")
    (dest/"seal.json").write_bytes(encoded(receipt))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    seal(args.inputs, args.dest, args.extension)
