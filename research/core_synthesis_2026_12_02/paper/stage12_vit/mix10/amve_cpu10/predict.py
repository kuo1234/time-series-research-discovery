"""CPU10. File-local decisions from visual maps only. No scoring or event reads."""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import concurrent.futures
import functools
import gzip
import io
import json
import math
import resource
import sys
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"amve_cpu09"
OUT = HERE/"results"
sys.path.insert(0, str(PREV))
import pipeline as prev
from pipeline import np, rules, world, digest, pack, atomic
import replicate
from scipy.ndimage import minimum_filter1d

METHODS = ("FILE", "BANK", "SHRINK", "LOW", "LEAVE", "TEXTURE", "ANCHOR",
           "BOUNDED", "LOWER", "TILE", "SLOPE", "RING")
LOCKS = ("HARD", "E2", "ALT", "A4")
GROUPS = ("ALL", "LEN", "NOISE")
RISK = (0, 1, 5, 10, 20, 50, 100)  # per thousand
SETS = {"cal": (101, 1024, 2048), "dev": (102, 4096, 128),
        "new": (103, 5120, 512), "shift": (104, 6144, 128), "old": (3, 0, 512)}
OLD = prev.params(prev.load(prev.SEAL.read_bytes())["calibration"])
SLICE = 16


def protocol():
    return dict(parent="d1249beee9100d0a0014f8df23c85341ec2adefd",
                code={k: digest((HERE/k).read_bytes()) for k in
                      ("PLAN.md", "predict.py", "select_arm.py")},
                old={k: digest((PREV/k).read_bytes()) for k in
                     ("LOCK.json", "replicate.py", "results/seal.json", "results/replica_seal.json")},
                methods=METHODS, panels=SETS, baselines=LOCKS, groups=GROUPS, risk_per_1000=RISK)


def validate():
    prev.lock()
    f = (HERE/"LOCK.json").read_bytes()
    if pack(prev.load(f)) != pack(protocol()):
        raise ValueError("changed program or protocol")
    return digest(f)


def fit():
    # Fixed equal contribution from independent background roots, never a test-map fit.
    xs = [next(world.views(100, 768+i, (i//8+3*i) % 16, True))[4:] for i in range(256)]
    ref = np.concatenate([x[:, np.linspace(0, x.shape[1]-1, 600, dtype=int)] for x in xs], 1)
    return rules.location(ref)


def views(panel, r, b):
    stage = SETS[panel][0]
    for x in world.views(stage, r, b, panel == "cal"):
        if panel == "shift":
            # Add a new, target-independent visual disturbance to all four versions.
            n = x.shape[1]
            rng = np.random.default_rng([10190102, r, b])
            j = int(rng.integers(68, n-180))
            x[4:] *= 1.25
            x[4:] += np.linspace(-.5, 1.5, n)
            x[4:, j:j+150] += rng.uniform(4., 7.)
        yield x


def frozen(x):
    """Invoke the original decisions first. The new background cannot veto old points."""
    mu, s = rules.location(x)
    g = rules.route((x-mu)/s)
    h = rules.choose(g)
    raw = x[0].copy()
    raw[~rules.masks(len(raw))[0]] = -np.inf
    e = rules.take(raw, 2)
    alt = rules.route((x-OLD[0])/OLD[1])
    a = rules.choose(alt, thresholds=tuple(np.nextafter(v, np.inf) for v in OLD[2]))
    ll, _, _, ss = replicate.infer(x)
    def outside(c):
        return all(c+2 < lo or c-2 >= hi for lo, hi in world.BOX)
    al = [p for p in ll if outside(p)]
    a4 = al+[p for p in ss if outside(p)]
    return [(h, int(g[0].max() >= 3.5)), (e, 0),
            (a, int(alt[0].max() > OLD[2][0])), (a4, len(al))]


@functools.lru_cache(None)
def geometry(n):
    i = np.arange(n)
    side = (i >= 30) & (i+30 < n) & (i % 60 >= 2) & (i % 60 <= 57)
    for a, b in world.BOX:
        side &= (i+2 < a) | (i-2 >= b)
    return side, side & rules.masks(n)[1]


def allowed(n, lock):
    pts, k = lock
    mask = np.ones(n, bool)
    for c in (*world.D, *pts):
        mask[c//60*60:c//60*60+60] = False
        mask[max(0, c-4):c+5] = False
    for c in pts[:k]:
        mask[max(0, c-60):c+61] = False
    return [np.flatnonzero(mask & valid) for valid in geometry(n)]


def texture(y):
    # Robust variance of the two neighboring columns on the coarse score maps.
    # Only a noise scale, not a new point detector.
    return np.maximum(.15, np.median(np.abs(y[:, 1::2]-y[:, ::2]), axis=1,
                                     keepdims=True)*1.4826/(.7*np.sqrt(2)))


def backgrounds(y, ref, sigma):
    """All methods return standardized versions of exactly the same three lanes."""
    m, s = rules.location(y)
    center, scale = ref
    yield (y-m)/s
    yield (y-center)/scale
    yield (y-(.4*m+.6*center))/(.4*s+.6*scale)
    yield rules.low(y)
    yield rules.blockwise(y)
    yield (y-m)/sigma
    q = np.quantile(y, .1, axis=1)[:, None]+1.2815515655*sigma
    yield (y-q)/sigma
    yield (y-np.clip(q, center-.65*scale, center+.65*scale))/np.clip(sigma, .7*scale, 1.5*scale)
    # 60-column tiles. Estimate the baseline on low blocks or against independent centers.
    n = y.shape[1]
    tiles = y.reshape(3, -1, 60)
    med = np.median(tiles, axis=2)
    floor = np.quantile(med, .1, axis=1)[:, None]
    yield (y-np.clip(floor+.36*sigma, center-1.3*scale, center+1.3*scale))/sigma
    local = np.median(np.abs(tiles[:, :, 1::2]-tiles[:, :, ::2]), axis=2)*1.4826/(.7*np.sqrt(2))
    noise = np.clip(.5*local+.5*sigma, .6*scale, 1.65*scale)
    yield ((tiles-center[:, :, None])/noise[:, :, None]).reshape(y.shape)
    # Bound local offset estimates so a platform cannot freely become its own background.
    anchors = np.clip(med, center-1.4*scale, center+1.4*scale)
    c = np.arange(anchors.shape[1])*60+29.5
    trend = np.array([np.interp(np.arange(n), c, z) for z in anchors])
    yield (y-trend)/sigma
    # Two-sided local background, excluding the tile and its direct neighbors.
    w = np.lib.stride_tricks.sliding_window_view(np.pad(med, ((0, 0), (4, 4)), mode="reflect"), 9, 1)
    near = np.minimum(np.median(w[:, :, :3], axis=2), np.median(w[:, :, -3:], axis=2))
    yield ((tiles-near[:, :, None])/sigma[:, :, None]).reshape(y.shape)


def sustained(z):
    a = np.empty(z.size+1)
    a[0] = 0
    np.cumsum(z, out=a[1:])
    return minimum_filter1d((a[15:]-a[:-15])/15, 47)[23:-23]


def long_maps(y, ref, locks):
    assert y.shape[0] == 3 and np.isfinite(y).all()
    n = y.shape[1]
    sigma = texture(y)
    # Each geometry draws from the identical sustained scan, only legal coordinates differ.
    ix = [a for lock in locks for a in allowed(n, lock)]
    pos = np.full((len(ix), len(METHODS)), -1, np.int16)
    strength = np.full(pos.shape, -1., np.float64)
    for j, zz in enumerate(backgrounds(y, ref, sigma)):
        z = np.clip(zz, 0, 12)
        coarse = np.minimum(z[0], z[1]) if n >= 2640 else z[0]
        score = np.maximum(sustained(coarse), sustained(z[2]))
        for k, eligible in enumerate(ix):
            if eligible.size:
                s = score[eligible-30]
                win = int(s.argmax())
                pos[k, j] = eligible[win]
                strength[k, j] = round(float(s[win]), 8)
    assert j+1 == len(METHODS)
    # Fixed scale categories; no family or label routing.
    return pos, strength, int(np.searchsorted([1.15, 1.45], np.median(sigma)))


def blocks(panel):
    _, start, size = SETS[panel]
    step = 256 if panel == "cal" else SLICE
    return [(panel, r) for r in range(start, start+size, step)]


def cases(panel, first):
    if panel == "cal":
        for r in range(first, first+256):
            yield r, (r//8+3*r) % 16
    else:
        for r in range(first, first+SLICE):
            for b in range(16):
                yield r, b


def key(panel, first):
    return f"{panel}-{first:04d}.gz"


def worker(folder, panel, first, pin, ref):
    t = time.process_time()
    records, scores, coords = [], [], []
    for r, b in cases(panel, first):
        for v, x in enumerate(views(panel, r, b)):
            locks = frozen(x)
            pos, values, noise = long_maps(x[4:], ref, locks)
            records.append([r, 4*b+v, x.shape[1], noise, locks])
            coords.append(pos)
            scores.append(values)
    stream = io.BytesIO()
    for value in (np.array(coords), np.array(scores)):
        np.save(stream, value, allow_pickle=False)
    blob = gzip.compress(pack([pin, panel, first, records])+b"\n"+stream.getvalue(), compresslevel=3, mtime=0)
    f = folder/key(panel, first)
    atomic(f, digest(blob).encode()+b"\n"+blob)
    return (f.name, round(time.process_time()-t, 4), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def read(path, panel, first, pin, expected=None):
    data = path.read_bytes()
    if expected is not None:
        assert digest(data) == expected
    assert data[:65] == digest(data[65:]).encode()+b"\n"
    stream = io.BytesIO(gzip.decompress(data[65:]))
    h, a, b, rows = prev.load(stream.readline())
    assert (h, a, b) == (pin, panel, first)
    ix = [(r, 4*b+v) for r, b in cases(panel, first) for v in range(1 if panel == "cal" else 4)]
    assert [(z[0], z[1]) for z in rows] == ix
    pos, score = [np.load(stream, allow_pickle=False) for _ in range(2)]
    assert not stream.read() and pos.shape == score.shape == (len(rows), 8, len(METHODS))
    assert np.isfinite(score).all() and np.array_equal(pos == -1, score == -1)
    assert (score >= -1).all() and (score <= 12).all()
    for i, (_, _, n, noise, locks) in enumerate(rows):
        assert n in world.LENS and noise in range(3) and len(locks) == len(LOCKS)
        for k, (pts, nl) in enumerate(locks):
            assert 0 <= nl <= len(pts) == len(set(pts))
            for geo in range(2):
                for c in set(pos[i, 2*k+geo].tolist()):
                    if c == -1:
                        continue
                    assert geometry(n)[geo][c] and rules.legal((*world.D, *pts), c)
                    assert all(abs(c-t) >= 61 for t in pts[:nl])
    return rows, pos, score, digest(data)


def load_panel(work, panel):
    seal = prev.load((OUT/(panel+".json")).read_bytes())
    pin = validate()
    assert pin == seal["code"]
    folder = work/panel
    assert sorted(x.name for x in folder.glob("*.gz")) == sorted(seal["shards"])
    sets = [read(folder/key(*s), *s, pin, seal["shards"][key(*s)]) for s in blocks(panel)]
    return sum([x[0] for x in sets], []), np.concatenate([x[1] for x in sets]), np.concatenate([x[2] for x in sets])


def run(work, panels, jobs):
    pin = validate()
    ref = fit()
    OUT.mkdir(exist_ok=True)
    limits = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    count = min(4, jobs, len(os.sched_getaffinity(0)), 4 if limits[0] == "max" else max(1, int(limits[0])//int(limits[1])))
    for panel in panels:
        if panel not in ("cal", "dev"):
            assert (OUT/"choice.json").is_file()
        folder = work/panel
        folder.mkdir(exist_ok=True, parents=True)
        begin = time.monotonic()
        path = OUT/(panel+".json")
        old = prev.load(path.read_bytes())["shards"] if path.exists() else {}
        pieces = blocks(panel)
        assert {x.name for x in folder.glob("*.gz")} <= {key(*s) for s in pieces}
        todo = []
        for s in pieces:
            f = folder/key(*s)
            if f.exists():
                read(f, *s, pin, old.get(f.name))
            else:
                todo.append(s)
        cost = folder/"cpu.json"
        usage = prev.load(cost.read_bytes()) if cost.exists() else {}
        if todo and panel == "cal":
            start = time.monotonic()
            for b in range(3):
                for x in world.views(106, 7500, b):
                    long_maps(x[4:], ref, frozen(x))
            print("pilot 12", time.monotonic()-start, flush=True)
        with concurrent.futures.ProcessPoolExecutor(count) as pool:
            tasks = [pool.submit(worker, folder, *s, pin, ref) for s in todo]
            for job in concurrent.futures.as_completed(tasks):
                k, cpu, rss = job.result()
                usage[k] = [cpu, rss]
                atomic(cost, pack(usage), True)
                print(k, cpu, rss, flush=True)
        pins = {}
        for s in pieces:
            name = key(*s)
            pins[name] = read(folder/name, *s, pin, old.get(name))[-1]
        record = dict(code=pin, fit=[v.ravel().tolist() for v in ref], shards=pins)
        if panel not in ("cal", "dev"):
            record["choice"] = digest((OUT/"choice.json").read_bytes())
        atomic(path, pack(record)+b"\n")
        print("sealed", panel, len(pins), "recomputed", len(todo), "wall", time.monotonic()-begin, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("panels", nargs="+", choices=SETS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.work.resolve(), args.panels, args.jobs)
