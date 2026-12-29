"""Create deterministic anonymous prediction receipts before any scoring."""
import argparse
import gzip
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from proxy import perturb, scene
from rules import Pool, Matched
from geometry import Paths, require, validate


ROOT = Path(__file__).resolve().parent
LOCK = ("PLAN.md", "config.json", "proxy.py", "rules.py", "geometry.py", "proof.py", "blind.py")


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    return {f: digest((ROOT/f).read_bytes()) for f in LOCK}


def task(args):
    i, variant, cfg, work = args
    name = f"{variant}_{i+1:02d}"
    # The generator knows the fixture. Pool, its solvers and Matched never receive labels.
    v = perturb(scene(cfg, i)[0], variant)
    u = Pool(v, cfg)
    data = digest(v.visual.astype("<f8").tobytes()+encoded([v.old, v.locks, v.boxes]))
    out = u.predict()
    matched = {}
    for method in cfg["matched"]:
        m = Matched(u, out[method])
        rng = random.Random(cfg["seed"]*100+i)  # common random stream across arms
        rows = [m.draw(rng) for _ in range(cfg["repeat"])]
        for x in [m.raw, *rows]:
            validate(u.n, u.d, u.p, u.q, x)
            require((u.d-set(x)) == (u.d-set(out[method])), "different removed anchors")
        matched[method] = dict(raw=m.raw, random=rows, mass=m.acceptance)
    caps = {}
    for k, offers in (("old", set()), ("peaks", u.q),
                      ("strong", {x for x in u.q if u.m[x] >= cfg["gate"]})):
        opt = Paths(u.n, u.d, u.p, offers).capacity()
        for r, (_, path) in opt.items():
            validate(u.n, u.d, u.p, offers, path, len(u.d))
            require(len(set(path)-u.d) == r, "bad exact allocation")
        caps[k] = opt
    payload = encoded(dict(name=name, data=data, out=out, controls=matched, capacity=caps))
    (work/(name+".json.gz")).write_bytes(gzip.compress(payload, mtime=0))
    return name, digest(payload)


def freeze(work, jobs):
    work.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT/"config.json").read_bytes())
    rules = sources()
    args = [(i, v, cfg, work) for v in cfg["stress"] for i in range(len(cfg["cases"]))]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        seals = dict(pool.map(task, args))
    require(len(seals) == len(args) and rules == sources(), "partial run or rule drift")
    receipt = encoded(dict(inputs=rules, outputs=seals, scope=cfg["study"]))
    (work/"sealed.json").write_bytes(receipt)
    print(digest(receipt))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="a fresh directory outside the source tree")
    cli.add_argument("--jobs", type=int, default=2)
    o = cli.parse_args()
    freeze(o.work, o.jobs)
