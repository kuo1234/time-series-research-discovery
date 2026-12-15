import csv
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from period import peak, frozen, load, sha

SEED = 202712161500
KINDS = "SPIKE LEVEL NOISE PER×2 PER×0.5 SHAPE SCALE DRIFT".split()
SETTINGS = [(k, d) for k in (3, 5, 10) for d in (5, 10, 20)]


def rows():
    return list(csv.DictReader(io.StringIO(frozen("periods.csv").decode())))


def residual(x, c):
    t = np.ones((len(x), 2))
    t[:, 0] = np.arange(1, len(x)+1)/c
    return x - t @ lstsq(t[:c], x[:c])[0]


def track(x, c, p):
    length = max(4*p, 960)
    for end in range(c+60, len(x)+1, 60):
        if end >= length:
            yield end-1, *peak(x[end-length:end], (p+1)//2, 2*p)


def switches(candidates, p, k, d):
    pending, out = [], []
    for t, q, _ in candidates:
        if q is None or abs(q-p)*100 <= d*p:
            pending.clear()
            continue
        pending.append(q)
        pending = pending[-k:]
        if len(pending) == k and (max(pending)-min(pending))*20 <= min(pending):
            out.append([t, p, q])
            p, pending = q, []
    return out


def rebounds(changes):
    return sum(any(u-t <= 600 and abs(q-p)*20 <= p
                   for u, _, q in changes[i+1:i+11])
               for i, (t, p, _) in enumerate(changes))


def decide(r):
    sid, c = r["id"], int(r["train_end"])
    z = residual(load(sid), c)
    lo, hi = z[:c].min(), z[:c].max()
    masks = [(z[c:] < lo-b) | (z[c:] > hi+b) for b in (0, .05*(hi-lo))]
    np.save("ranges/"+sha(sid)+".npy", masks)
    changes = {}
    if int(r["reliable"]):
        p = int(r["P0"])
        candidates = list(track(load(sid), c, p))
        changes = {f"{k}-{d}": switches(candidates, p, k, d) for k, d in SETTINGS}
    return sid, dict(bounds=[lo, hi], rates=[m.mean() for m in masks], changes=changes)


def online(cols, n, delay):
    out, count = np.zeros(n), np.zeros(n)
    first = np.maximum(0, (np.arange(n)-240+60)//60)
    for i, v in enumerate(cols):
        sl = slice(60*i, 60*i+240)
        keep = i <= first[sl]+delay//60
        out[sl] += np.repeat(v, 16)*keep
        count[sl] += keep
    stop = (len(cols)-1)*60+240
    out[:stop] /= count[:stop]
    out[stop:] = out[stop-1]
    return out


def designs():
    rng = np.random.default_rng(SEED)
    for r in sorted(rows(), key=lambda a: a["id"]):
        if not r["id"].startswith("UCR") or not int(r["reliable"]):
            continue
        p, n = int(r["P0"]), int(r["train_end"])
        c, margin = 3*n//5, 2*max(p, 240)
        room = n-c-2*margin
        for kind, size, factor in zip(KINDS, [1, max(p, 60), 4*p, 2*p, 4*p, p, 3*p, 1],
                                      [1, 1, 1, 2, .5, 1, 1.5, 1]):
            length = max(0, min(room, size))
            a = int(rng.integers(c+margin, n-margin-length+1)) if length else None
            target = max(1, round(length*factor)) if length else 0
            if kind == "DRIFT" and a is not None:
                target = length = n-a
            yield dict(id=r["id"], group_id=r["group_id"], n=n, c=c, p=p, kind=kind,
                       a=a, length=length, target=target, short=length < size)


def inject(x, d, sigma):
    a, m, h, kind = (d[k] for k in ("a", "length", "target", "kind"))
    v = x[a:a+m].copy()
    if kind == "SPIKE":
        v += 5*sigma
    elif kind == "LEVEL":
        v += 2*sigma
    elif kind == "NOISE":
        rng = np.random.default_rng([SEED, int(sha(d["id"])[:8], 16)])
        v += rng.normal(0, 1.5*sigma, m)
    elif kind == "SHAPE":
        v = v[::-1]
    elif kind == "DRIFT":
        v += np.linspace(0, sigma, m)
    else:
        v = np.interp(np.linspace(0, m-1, h), np.arange(m), v)
    return np.r_[x[:a], v, x[a+m:]]


def cpu_scores(x, c, p):
    import stumpy
    dx = np.diff(x, prepend=np.nan)
    med = np.median(dx[1:c])
    dev = np.abs(dx-med)
    diff = dev/max(1e-12, 1.4826*np.median(dev[1:c]))
    mp = stumpy.stump(x, m=p)
    left = np.full(len(x), np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(x, p)
    idx = mp.left_I_
    for block in np.array_split(np.flatnonzero(idx >= 0), 1+len(x)//2048):
        def norm(i):
            v = windows[i]
            return (v-v.mean(1, keepdims=True))/np.maximum(v.std(1, keepdims=True), 1e-12)
        left[block+p-1] = np.linalg.norm(norm(block)-norm(idx[block]), axis=1)
    rhythm = np.full(len(x), np.nan)
    _, base = peak(x[:c], (p+1)//2, 2*p)
    if base and base > 0:
        for t, q, strength in track(x, c % 60, p):
            rhythm[t:t+60] = max(abs(q-p)/p, 1-strength/base) if q else 1.
    return dict(T=rhythm, D=diff, LEFT_MP=left)


def run_cpu(item):
    i, d = item
    if d["a"] is None:
        return
    path = Path(f"cpu/{i}.npz")
    if path.exists():
        return
    x = load(d["id"])[:d["n"]].astype(float)
    c = d["c"]
    y = inject(x, d, residual(x, c)[:c].std())
    np.savez(path.with_suffix(".tmp.npz"), x=y, **cpu_scores(y, c, d["p"]))
    path.with_suffix(".tmp.npz").replace(path)
    print(i, d["kind"])


if __name__ == "__main__":
    if sys.argv[1] == "decide":
        Path("ranges").mkdir(exist_ok=True)
        with Pool(8) as pool:
            out = dict(pool.map(decide, rows()))
        assert {s: a["changes"]["3-5"] for s, a in out.items()
                if a["changes"]} == json.loads(frozen("switches.json"))
        Path("decisions.json").write_text(json.dumps(out, allow_nan=False))
        Path("design.json").write_text(json.dumps(list(designs())))
    else:
        Path("cpu").mkdir(exist_ok=True)
        jobs = list(enumerate(json.loads(Path("design.json").read_text())))
        with Pool(10) as pool:
            pool.map(run_cpu, sorted(jobs, key=lambda t: -t[1]["n"]), chunksize=1)
