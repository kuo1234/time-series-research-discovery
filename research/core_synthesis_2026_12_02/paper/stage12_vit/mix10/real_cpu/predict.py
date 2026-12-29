"""Use only the six archived inputs. Run from mix10 with PYTHONPATH=. ."""
import argparse
import gzip
import json
import os
import random
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from blind import ROOT, digest, encoded
from geometry import require, safe, validate, windows
from portable import counts
from proxy import View
from rules import Pool, rank, flank
from transfer import propose

HERE = Path(__file__).resolve().parent
SEED, REPS = 4218431, 200
SOURCES = ["blind.py", "proxy.py", "geometry.py", "portable.py", "config.json", "transfer.py",
           "explore.py", "rules.py", "score.py", "real_cpu/predict.py", "real_cpu/PLAN.md"]


def version():
    return {f: digest((ROOT/f).read_bytes()) for f in SOURCES}


def view(x):
    return View(np.stack([x[k] for k in ("d", "fine", "local")]), tuple(x["pts"].tolist()),
                tuple(x["p0"].tolist()), tuple(map(tuple, x["boxes"].tolist())))


def pool(x):
    return Pool(view(x), json.loads((ROOT/"config.json").read_bytes()))


def control(p, drop, seed):
    """Uniform cell subset then uniform peak, conditioned on final 61-safety.

    Iterative suffix DP for long series, maximizing summed raw M2 in parallel.
    """
    keep = p.d-set(drop)
    r = len(drop)
    if not r:
        return [], [[] for _ in range(REPS)]
    cells = list(p.cells.values())
    mask = windows(p.n, p.d) & ~windows(p.n, keep)
    holes = []
    while mask:
        holes.append((mask & -mask).bit_length()-1)
        mask &= mask-1
    rng = random.Random(seed)
    if not holes:
        raw = p.top(p.raw)[:r]
        return raw, [[rng.choice(c) for c in rng.sample(cells, r)] for _ in range(REPS)]
    # Reachable states only. Every next selected peak covers the earliest
    # missing window, precedes it, or makes the suffix infeasible.
    layers = [{(r, 0)}]
    edges = []
    for i, cell in enumerate(cells):
        reach, outgoing = set(), {}
        for left, j in layers[-1]:
            opts = []
            if left < len(cells)-i:
                opts.append((None, (left, j)))
            if left:
                for t in cell:
                    if j == len(holes) or t <= holes[j]+60:
                        opts.append((t, (left-1, bisect_right(holes, t, lo=j))))
            outgoing[left, j] = opts
            reach.update(nxt for _, nxt in opts)
        layers.append(reach)
        edges.append(outgoing)
    tab = {(0, len(holes)): (1., 0., ())}
    for i in reversed(range(len(cells))):
        now = {}
        for state, opts in edges[i].items():
            mass, best, acc = 0., None, []
            for t, nxt in opts:
                if nxt not in tab:
                    continue
                m, s, path = tab[nxt]
                if t is not None:
                    m /= len(cells[i])
                    s += float(p.raw[t])
                    path = (t,) + path
                mass += m
                acc.append((mass, t, nxt))
                if best is None or (-s, path) < best:
                    best = (-s, path)
            edges[i][state] = acc
            if mass:
                now[state] = mass, -best[0], best[1]
        tab = now
    draws = []
    for _ in range(REPS):
        state, out = (r, 0), []
        for layer in edges:
            if not state[0]:
                break
            opts = layer[state]
            u = rng.random()*opts[-1][0]
            _, t, state = next(z for z in opts if z[0] > u)
            if t is not None:
                out.append(t)
        draws.append(out)
    return list(tab[r, 0][2]), draws


def exchanges(p, name):
    """Keep the lab's ordered donor/incoming pairs for veto and subset controls."""
    keep = p.d.copy()
    floor = np.median(p.g[sorted(p.d-p.p)]) if p.d-p.p else 1.
    pairs = []
    for t in p.order(name):
        donors = [v for v in keep-p.p if safe(p.n, p.d, keep-{v})]
        if name == "GAIN":
            donors = [v for v in donors if p.g[t] > floor and p.h[t] > p.h[v] and p.a[t] > p.a[v]]
        elif p.m[t] < .99:
            continue
        if donors:
            v = min(donors, key=lambda a: (p.g[a], a))
            keep.remove(v)
            pairs.append((v, t))
    return pairs


def apply(d, pairs):
    return (d-{v for v, t in pairs}) | {t for v, t in pairs}


def sweep(p, x, arms):
    """Separate vetoes from choosing a new center. All thresholds shared across cases."""
    h, f, l = [rank(x[k]) for k in ("d", "fine", "local")]
    lanes = np.stack((h, f, l))
    high = maximum_filter1d(lanes, 5, axis=1, mode="nearest")
    halo = np.median(high, axis=0)
    z = np.stack([v-flank(v) for v in lanes])
    local = np.median(maximum_filter1d(z, 5, axis=1, mode="nearest"), axis=0)
    # A donor on the same high band as its locked peak has a second witness.
    linked, bridge = {}, {}
    for v in p.d-p.p:
        anchor = next(int(t) for (a, b), t in zip(x["boxes"], x["p0"]) if a <= v < b)
        a, b = sorted((v, anchor))
        linked[v] = b-a <= 60 and np.mean(p.m[a:b+1] >= .70) >= .8
        bridge[v] = b-a <= 60 and sum(np.min(w[a:b+1]) >= min(w[v], w[anchor])-.10
                                      for w in lanes) >= 2
    weak = p.m < .90
    width = uniform_filter1d(p.m, 9, mode="nearest")
    alternatives = dict(M2=h, FINE=f, L4=l, MIN=p.a, TWO=p.m, GAIN=p.g, SPIRE=p.spire,
                        EDGE=p.g+.4*p.sharp, HALO=p.g+.5*halo, NARROW=p.m+.5*(p.m-width),
                        SHIFT=np.roll(p.g, p.n//2))
    incoming = {name: p.top(a) for name, a in alternatives.items()}
    orders = {}
    for base in ("GAIN", "TWO"):
        pairs = exchanges(p, base)
        require(apply(p.d, pairs) == arms[base], "ordered pairs drift")
        orders[base] = pairs
        for name in ("ALL", "LOW", "LINK", "EITHER", "QUIET", "SADDLE", "FLAT", "HALO",
                     "CONTRAST", "DOM", "REVERSE"):
            def allow(v, t):
                return dict(ALL=True, LOW=weak[v], LINK=linked[v], EITHER=weak[v] or linked[v],
                            QUIET=(weak[v] or linked[v]) and local[v] < .25,
                            SADDLE=weak[v] or bridge[v], FLAT=local[v] < .25,
                            HALO=halo[v] < .95 or linked[v], CONTRAST=local[v] < local[t],
                            DOM=np.all(lanes[:, t] > lanes[:, v]),
                            REVERSE=not (weak[v] or linked[v]))[name]

            kept = [(v, t) for v, t in pairs if allow(v, t)]
            arm = base+"_"+name
            if name != "ALL":
                arms[arm] = apply(p.d, kept)
            if name in ("ALL", "LOW", "EITHER", "QUIET"):
                # Same outgoing set and count. The new ordering is independent
                # of whether the original proposal passed the evidence gate.
                for key, locs in incoming.items():
                    arms[arm+"_"+key] = apply(p.d, list(zip([v for v, _ in kept], locs)))
    return orders


def predict(file):
    with np.load(file, allow_pickle=False) as a:
        x = dict(a)
    require(set(x) == {"d", "fine", "local", "pts", "p0", "boxes"}, "input allow-list")
    p = pool(x)
    proposals, cap = propose(*[x[k] for k in ("d", "fine", "local", "pts", "p0", "boxes")])
    arms = {k: set(v) for k, v in proposals.items()}
    strong = {t for t in p.q if p.m[t] >= .99}
    cap["peaks"] = len(p.q)
    cap["strong"] = len(strong)
    cap.update({"strong_"+k: v for k, v in counts(p.n, p.d, p.p, strong).items()})
    arms["COVER"] = p.path_rule("COVER")
    arms["RIDGE"] = p.guarded("RIDGE")
    arms["AGREE"] = p.lab("AGREE")
    arms["BRAID"] = p.lab("BRAID")
    orders = sweep(p, x, arms)
    for name in ("RAW", "GAIN", "TWO_ORDER", "COVER_ORDER"):
        arms["PLUS_"+name] = p.d.union(p.order(name))
    controls, compact = {}, {}
    data = digest(file.read_bytes())
    for name, final in arms.items():
        added = name.startswith("PLUS_")
        validate(p.n, p.d, p.p, p.q, final, added=added)
        drop = sorted(p.d-final)
        key = ",".join(map(str, drop))
        compact[name] = [key, sorted(final-p.d)]
        if not added and key not in controls:
            seed = digest(encoded([SEED, data, drop]))
            raw, draws = control(p, drop, seed)
            for new in [raw, *draws]:
                require(len(new) == len(drop), "count")
                validate(p.n, p.d, p.p, p.q, (p.d-set(drop)) | set(new))
            controls[key] = [raw, draws]
    result = dict(inputs=data, cap=cap, arms=compact, controls=controls, pairs=orders)
    return file.stem, encoded(result)


def seal(folder, dest, jobs):
    files = sorted(folder.glob("*.npz"))
    require(len(files) == 30 and not dest.exists(), "30 inputs, fresh private work directory")
    dest.mkdir(mode=0o700)
    receipt = dict(source=version(), seed=SEED, repetitions=REPS, files={})
    with ProcessPoolExecutor(jobs) as executor:
        for name, raw in executor.map(predict, files):
            receipt["files"][name] = digest(raw)
            (dest/(name+".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
    require(version() == receipt["source"], "source changed")
    (dest/"seal.json").write_bytes(encoded(receipt))
    print("sealed", len(files), "private predictions")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    seal(args.inputs, args.dest, args.jobs)
