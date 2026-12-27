"""Secondary NIGHT09 reproduction, fixed separately from the already sealed main experiment."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as p
from pipeline import np, world
from scipy.ndimage import minimum_filter1d

FILE = p.SEAL.parent/"replica_seal.json"


def norm(x):
    a = x / np.maximum(np.abs(x).max(axis=1, keepdims=True), np.finfo(float).tiny)
    d = a - np.median(a, axis=1, keepdims=True)
    mad = np.median(np.abs(d), axis=1, keepdims=True)*1.4826
    den = np.where(mad > 0, mad, d.max(axis=1, keepdims=True)/12)
    return np.clip(d/np.maximum(1e-12, den), 0, 12)


def sustain(x):
    v = np.convolve(x, np.full(15, 1/15), mode="valid")
    return minimum_filter1d(v, size=47)[23:-23]


def peak_select(x, radius, cutoff, gap, locked):
    # Left and right endpoints of equal runs. Include both one-sided extrema.
    l = np.flatnonzero(np.r_[True, np.diff(x) != 0])
    r = np.r_[l[1:]-1, len(x)-1]
    v = x[l]
    test = (v >= cutoff) & (v > np.r_[-np.inf, v[:-1]]) & (v > np.r_[v[1:], -np.inf])
    ix = ((l[test]+r[test])//2)
    blocked = np.zeros(len(x)+2*radius, bool)
    def ban(k):
        blocked[max(0, k-gap+1):k+gap] = True
    for k in locked:
        ban(k)
    ans = []
    for j in ix[np.argsort(-x[ix], kind="stable")]:
        k = int(j+radius)
        if not blocked[k]:
            ban(k)
            ans.append(k)
    return ans


def infer(x):
    m, f, local, ink, c, c2, deep = norm(x)
    ink[x[3] <= 0] = 0
    coarse = np.minimum(c, c2) if len(c) >= 2640 else c
    strength = np.maximum(sustain(coarse), sustain(deep))
    locked = peak_select(strength, 30, 3.5, 61, [])
    inside = np.zeros(len(c), bool)
    for k in locked:
        inside[k-30:k+31] = True
    short = np.partition(np.array([m, f, local, ink]), 1, axis=0)[1]
    lists = []
    for factor in (0., .5, 1.):
        z = np.where(inside, factor*short, short)
        lists.append(peak_select(z[2:-2], 2, 3, 5, locked))
    return [locked, *lists]


def challenge():
    # Same +9 deep-only fixture as public duration.py; independent implementation.
    for i in (10, 25, 45, 50, 55, 75):
        n = 3000
        l = (n-30*i)//2
        for j in range(100):
            g = np.random.default_rng([20261227, j])
            c, c2, m, deep, f, local, ink = g.normal(size=(7, n))
            deep[l:l+30*i] += 9
            for x in (m, f, local):
                x[n//2] += 10
            yield infer(np.array([m, f, local, ink, c, c2, deep]))


def path(work, i):
    return work/f"rep-{i:03d}.gz"


def job(work, i, code):
    t = time.process_time()
    rows = list(challenge()) if i == 512 else [
        infer(x) for r in range(i, i+16) for b in range(16) for x in world.views(3, r, b)]
    body = gzip.compress(p.pack([code, i, rows]), mtime=0)
    p.atomic(path(work, i), p.digest(body).encode()+b"\n"+body)
    return time.process_time()-t


def read(work, i, code):
    data = path(work, i).read_bytes()
    assert data[:65] == p.digest(data[65:]).encode()+b"\n"
    tag, index, rows = p.load(gzip.decompress(data[65:]))
    assert code == tag and i == index and len(rows) == (600 if i == 512 else 1024)
    for ll, *sets in rows:
        assert len(sets) == 3
        assert all(b-a >= 61 for a, b in zip(sorted(ll), sorted(ll)[1:]))
        for short in sets:
            q = sorted(ll+short)
            assert all(b-a >= 5 for a, b in zip(q, q[1:]))
    return p.digest(data), rows


def code_hash():
    return p.digest(p.pack([p.lock(), p.digest(Path(__file__).read_bytes()),
                            "5f08140dec1a1bbf599851b53dac8a21d61b4d38"]))


def run(work, workers):
    t0 = time.monotonic()
    work.mkdir(exist_ok=True, parents=True)
    code = code_hash()
    nums = range(0, 513, 16)
    assert set(work.glob("*.gz")) <= {path(work, i) for i in nums}
    todo = []
    for i in nums:
        if path(work, i).exists():
            read(work, i, code)
        else:
            todo.append(i)
    cgroup = Path("/sys/fs/cgroup/cpu.max")
    limits = cgroup.read_text().split() if cgroup.exists() else ["max"]
    cap = 4 if limits[0] == "max" else max(1, int(limits[0])//int(limits[1]))
    with concurrent.futures.ProcessPoolExecutor(max(1, min(workers, 4, cap))) as ex:
        jobs = [ex.submit(job, work, i, code) for i in todo]
        cpu = sum(job.result() for job in jobs)
    seal = {path(work, i).name: read(work, i, code)[0] for i in nums}
    p.atomic(FILE, json.dumps(dict(code=code, pins=seal), sort_keys=True, indent=2).encode()+b"\n")
    print("replica shards", len(todo), "worker CPU", cpu, "wall", time.monotonic()-t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run(args.work, args.workers)
