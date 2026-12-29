"""Controlled score fixtures only. The selector never receives the scenario or intervals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N, REPS, SEED = 1800, 320, 2026122703
SCENES = ("blank", "one", "two", "dense", "weak", "offset", "clutter", "twin")
LANE = np.arange(N)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def version():
    return {name: digest((ROOT/name).read_bytes()) for name in ("PLAN.md", "synthetic.py")}


def fixture(i, scene, calibration=False):
    """Same background across paired scenarios. No real recording or neural forward pass."""
    rng = np.random.default_rng([SEED, i, int(calibration)])
    common = rng.normal(size=N)
    maps = .30*common + .47*rng.normal(size=(4, N))
    maps[:3] += .23*np.repeat(rng.normal(size=(3, N//4)), 4, axis=1)
    cells = rng.permutation(np.arange(1, 29))
    # Keep complete frames clear of the exterior pulse cells.
    frame_cells = list(map(int, rng.permutation([4, 14, 24])))
    free = [int(c) for c in cells if all(abs(c-f) > 1 for f in frame_cells)]
    boxes, events, old, locks = [], [], [], []

    def blob(center, amplitudes, width, offsets=(0, 0, 0, 0)):
        lo, hi = max(0, center-100), min(N, center+101)
        t = LANE[lo:hi]-center
        for lane, (a, lag) in enumerate(zip(amplitudes, offsets)):
            maps[lane, lo:hi] += a*np.exp(-.5*((t-lag)/width)**2)

    for role, cell in enumerate(frame_cells):
        v = 60*cell+30
        locks.append(v-22)
        old.extend([v-22, v, v+22])
        boxes.append((v-46, v+47))
        blob(v-22, [4., 4., 4., 3.], 1.4)
        blob(v+22, [3., 3., 3., 3.], 1.5)
        if role == 0:
            events.append((v-39, v+40))
            blob(v, [3.4, 3., 3., .5], 23.)
        else:
            events.append((v-24, v-19))
            if role == 1:
                events.append((v, v+[1, 3, 11][i % 3]))
                blob(v, rng.uniform(.5, 3., 4), 1.2)
            else:
                # A nuisance peak can look exactly like a unique event.
                blob(v, rng.uniform(.4, 2.6, 4), 1.2)
                if scene == "twin":
                    events.append((v, v+1))
            if rng.random() < .25:
                blob(v-10, [2., 2., 2., .2], 14.)

    # Spurious edges and false visual consensus, not all occurring at the same point.
    for j in range(8):
        v = free[j]*60+int(rng.integers(8, 52))
        amp = rng.uniform(.3, 2.1, 4)
        amp[rng.integers(4)] += rng.uniform(1., 3.)
        blob(v, amp, rng.uniform(.7, 2.7))
    a_cell = free[-1]
    b_cell = next(c for c in free[-2:7:-1] if a_cell-c != 1 and c+2 not in frame_cells)
    a, b = [cell*60+int(rng.integers(10, 38)) for cell in (a_cell, b_cell)]
    strength = rng.uniform(2.2, 5.5, (2, 4))
    jitter = rng.integers(-1, 2, (2, 4))
    if scene not in ("blank", "clutter"):
        targets = [(a, 1)]
        if scene == "two":
            targets.append((b, [1, 4, 12, 76][i % 4]))
        if scene == "dense":
            targets.append((a+int(rng.integers(3, 11)), 2))
        for j, (center, length) in enumerate(targets):
            if scene != "twin":
                events.append((center, center+length))
            amp = strength[j]*(.54 if scene == "weak" else 1.)
            lag = [*jitter[j, :3], 2 if scene == "offset" else 0]
            blob(center, amp, .9, lag)
    if scene == "clutter":
        for v in (a, b):
            blob(v, rng.uniform(2., 5., 4), 1.)
    events.sort()
    assert all(u[1] < v[0] for u, v in zip(events, events[1:]))
    return (maps, sorted(boxes), sorted(old), sorted(locks)), events


def rank(a):
    _, idx, count = np.unique(a, return_inverse=True, return_counts=True)
    return ((count.cumsum()-.5*count)/len(a))[idx]


def top(points, score, k):
    chosen = {}
    for t in sorted(points, key=lambda t: (-score[t], t)):
        chosen.setdefault(t//60, t)
        if len(chosen) == k:
            break
    return list(chosen.values())


def legal_pool(maps, boxes):
    good = (LANE % 60 >= 2) & (LANE % 60 <= 57)
    outside = np.ones(N, bool)
    for lo, hi in boxes:
        good[lo-2:hi+2] = False
        outside[lo:hi] = False
    peaks = set()
    for lane in maps[:3]:
        start = np.r_[0, np.flatnonzero(np.diff(lane))+1]
        if len(start) > 1:
            vals = np.r_[-np.inf, lane[start], -np.inf]
            peaks.update(start[good[start] & (vals[1:-1] > vals[:-2]) & (vals[1:-1] > vals[2:])].tolist())
    return peaks, outside


def robust(lane, outside):
    median = np.median(lane[outside])
    scale = 1.4826*np.median(np.abs(lane[outside]-median))
    return (lane-median)/max(scale, 1e-8)


def features(view):
    maps, boxes, old, locks = view
    d, f, l, ink = maps
    peaks, outside = legal_pool(maps, boxes)
    agreement = np.minimum(rank(f), rank(l))
    raw, agree = top(peaks, d, 12), top(peaks, agreement, 12)
    q = sorted(set(raw+agree))
    # First covering W60, with non-overlapping views on this synthetic grid.
    t = np.arange(60)
    dist = abs(t[:, None]-t[None, :])
    ix = np.where((dist >= 3) & (dist <= 8), t, -1)
    grid = ink.reshape(-1, 60)
    context = np.nanmedian(np.where(ix[None] >= 0, grid[:, ix], np.nan), axis=2).ravel()
    edge = np.maximum(0., ink-context)
    strength = np.median([robust(x, outside) for x in maps[:3]], axis=0)
    stroke = robust(ink-context, outside)
    seeds = {p: min(range(p-2, p+3), key=lambda u: (-edge[u], abs(u-p), u)) for p in q}
    val = rank(agreement[q])+rank(np.array([edge[seeds[p]] for p in q]))
    order = top(q, dict(zip(q, val)), 24)
    signals = {}
    for p in q:
        a, b = (float(v[p-2:p+3].max()) for v in (strength, stroke))
        signals[p] = (min(a, b), a, b)
    return raw, agree, order, seeds, signals


def protect(old, keep):
    # Old anchors alone must cover every 61-window that touched an old point.
    return all(any(s <= t <= s+60 for t in keep)
               for v in set(old)-set(keep) for s in range(max(0, v-60), min(v, N-61)+1))


def predict(view, cut):
    maps, boxes, old, locks = view
    raw, agree, order, locator, conf = features(view)
    arms = {}

    def send(name, windows, drop=(), center=False):
        pts = [p if center else locator[p] for p in windows]
        assert all(2 <= p % 60 <= 57 and all(p+2 < lo or p-2 >= hi for lo, hi in boxes)
                   and abs(p-t) <= 2 for p, t in zip(windows, pts))
        assert len(windows) == len({p//60 for p in windows})
        assert set(drop) <= set(old)-set(locks) and protect(old, set(old)-set(drop))
        assert len(drop) == 0 or len(drop) == len(pts)
        arms[name] = (windows, pts, list(drop))

    send("D", [])
    send("EDGE4", order[:4])
    assert len(order) >= 4
    for limit in (1, 2):
        prefix = order[:limit]
        accept = [v for v in prefix if conf[v][0] > cut[0]]
        for tag, offer in [("EDGE", prefix), ("AGREE", agree[:limit]), ("RAW", raw[:limit]),
                           ("ASK", accept), ("QUOTA", prefix[:len(accept)]),
                           ("REFILL", [v for v in order if conf[v][0] > cut[0]][:limit]),
                           ("VIS", [v for v in prefix if conf[v][1] > cut[1]]),
                           ("INK", [v for v in prefix if conf[v][2] > cut[2]])]:
            send(tag+str(limit), offer)
        send("CENTER"+str(limit), prefix, center=True)

    # Each frame has a locked left center. The right-most old point also
    # cannot move under the 61-window certificate. Rank only removable points.
    m = np.median([rank(s) for s in maps[:3]], axis=0)
    eligible = [v for v in old if v not in locks and protect(old, set(old)-{v})]
    weak = sorted(eligible, key=lambda v: (m[v], v))

    def band(v):
        a = next(t for (lo, hi), t in zip(boxes, locks) if lo <= v < hi)
        return float(np.mean(m[min(a, v):max(a, v)+1] >= .70))

    shared = sorted(eligible, key=lambda v: (-band(v), m[v], v))
    for cap in (1, 2):
        q = order[:cap]
        accepted = [v for v in shared if band(v) >= .80][:cap]
        send("K_WEAK"+str(cap), q, weak[:cap])
        send("K_SHARE"+str(cap), q, shared[:cap])
        send("K_SAFE"+str(cap), q[:len(accepted)], accepted)
        send("K_MATCH"+str(cap), q[:len(accepted)], weak[:len(accepted)])
        ask = arms["ASK"+str(cap)][0][:len(accepted)]
        send("K_BOTH"+str(cap), ask, accepted[:len(ask)])
        send("K_PAIR"+str(cap), ask, weak[:len(ask)])
    return dict(old=old, locks=locks, arms=arms)


def one(task):
    i, cut = task
    predictions = {}
    for scene in SCENES:
        view, _ = fixture(i, scene)
        predictions[scene] = predict(view, cut)
    assert predictions["one"] == predictions["twin"]
    return encode(predictions)+b"\n"


def run(dest, jobs):
    if not __debug__:
        raise RuntimeError("checks required")
    dest.mkdir()
    manifest = version()
    maxima = []
    for i in range(199):
        conf = features(fixture(i, "blank", calibration=True)[0])[-1]
        maxima.append(np.max(list(conf.values()), axis=0))
    cut = np.sort(maxima, axis=0)[179].tolist()
    with ProcessPoolExecutor(jobs) as pool:
        buf = b"".join(pool.map(one, [(i, cut) for i in range(REPS)], chunksize=8))
    assert version() == manifest
    (dest/"predictions.gz").write_bytes(gzip.compress(buf, mtime=0))
    receipt = dict(files=manifest, prediction=digest(buf), cut=cut, seed=SEED, backgrounds=REPS,
                   calibration=199, scenes=SCENES)
    (dest/"seal.json").write_bytes(encode(receipt)+b"\n")
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.dest, args.jobs)
