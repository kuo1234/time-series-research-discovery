"""Resume-safe, CPU-only prediction. This entry point does not score any event."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import scipy
import rules
import world

LOCK = HERE/"LOCK.json"
SEAL = HERE/"results"/"seal.json"
SHARDS = [(stage, start) for stage, count in ((2, 128), (3, 512))
          for start in range(0, count, 16)]


def pack(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError("duplicate key "+k)
        out[k] = v
    return out


def load(data):
    return json.loads(data, object_pairs_hook=unique)


def atomic(path, data, replace=False):
    tmp = path.with_suffix(path.suffix+".part")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if not replace and path.exists():
        if path.read_bytes() != data:
            raise ValueError("refusing overwrite: "+path.name)
        tmp.unlink()
    else:
        os.replace(tmp, path)


def runtime():
    return dict(code={p: digest((HERE/p).read_bytes()) for p in
                      ("PLAN.md", "world.py", "rules.py", "pipeline.py")},
                versions=[platform.python_version(), np.__version__, scipy.__version__],
                baseline="21da430acb5e0f14b7b5dc659d6f7f6f042f20c4",
                public="b8c7002c4f46212f9f32d7298298bebbd86fef10",
                stages=[128, 128, 128*64, 512*64], workers=4, arms=rules.ALL)


def lock():
    if not __debug__ or pack(runtime()) != pack(load(LOCK.read_bytes())):
        raise ValueError("locked runtime required")
    return digest(LOCK.read_bytes())


def calibrate():
    def normals(stage):
        for r in range(128):
            yield next(world.views(stage, r, (r//8+3*(r % 8)) % 16, True))
    # Equal mass per fit root. The held-out null thresholds use whole files.
    ref = np.concatenate([x[:, np.linspace(0, x.shape[1]-1, 600, dtype=int)]
                          for x in normals(0)], axis=1)
    mu, s = rules.location(ref)
    peaks = np.array([[l.max(), t.max()] for l, t in
                      (rules.route((x-mu)/s) for x in normals(1))])
    return dict(mu=mu.tolist(), scale=s.tolist(), thresholds=np.maximum(
        [3.5, 3.], np.sort(peaks, axis=0)[122]).tolist(), maxima=digest(pack(peaks.tolist())))


def params(cal):
    return tuple(np.asarray(cal[k]) for k in ("mu", "scale", "thresholds"))


def name(stage, first):
    return f"s{stage}-{first:03d}.gz"


def read(path, stage, first, code, ch):
    data = path.read_bytes()
    if len(data) < 66 or data[:65] != digest(data[65:]).encode()+b"\n":
        raise ValueError("damaged shard "+str(path))
    item = load(gzip.decompress(data[65:]))
    assert item["code"] == code and item["cal"] == ch
    assert (item["stage"], item["start"]) == (stage, first)
    rows = item["rows"]
    assert len(rows) == 1024 and len({r["key"] for r in rows}) == len(rows)
    for i, r in enumerate(rows):
        n = world.LENS[((first+i//64)//8+(i % 64)//4+(first+i//64) % 8) % 3]
        assert set(r["picks"]) == set(rules.ALL[:12])
        assert len(r["maxima"]) == len(rules.STATS)
        assert all(len(r[k]) == 4 for k in ("alt", "raw", "more"))
        assert r["picks"]["E2"] == [p for p, v in r["raw"][:2]]
        for q in list(r["picks"].values())+[[p for p, _ in r[k]] for k in ("alt","raw","more")]:
            assert len(q) <= 4 and all(0 <= p < n and rules.masks(n)[0][p]
                                       and rules.legal(q[:j], p) for j, p in enumerate(q))
    return rows, digest(data)


def worker(work, stage, first, code, cal):
    t = time.process_time()
    rows = []
    values = params(cal)
    for r in range(first, first+16):
        for b in range(16):
            rows.extend(rules.analyze(x, values) for x in world.views(stage, r, b))
    item = dict(stage=stage, start=first, code=code, cal=digest(pack(cal)), rows=rows)
    data = gzip.compress(pack(item), compresslevel=3, mtime=0)
    path = work/name(stage, first)
    atomic(path, digest(data).encode()+b"\n"+data)
    return [path.name, round(time.process_time()-t, 4),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, len(data)+65]


def groups(work, stage, first, code, ch, pins):
    block = []
    for k in range(first, first+128, 16):
        path = work/name(stage, k)
        rows, h = read(path, stage, k, code, ch)
        assert pins[path.name] == h
        block.extend(rows)
    for shift in range(64):
        ix = [(first+i, (shift+17*i) % 64) for i in range(128)]
        rows = [block[64*(r-first)+v] for r, v in ix]
        choices = rules.allocate(rows)
        yield ix, rows, choices


def audit(work, cal, code):
    pins, allocations, keys = {}, {}, set()
    ch = digest(pack(cal))
    assert {p.name for p in work.glob("*.gz")} == {name(*s) for s in SHARDS}
    for stage, first in SHARDS:
        path = work/name(stage, first)
        rows, h = read(path, stage, first, code, ch)
        assert all(r["key"] not in keys for r in rows)
        keys.update(r["key"] for r in rows)
        pins[path.name] = h
    assert len(keys) == 40960
    for stage, first in SHARDS:
        if first % 128:
            continue
        h = hashlib.sha256()
        seen = set()
        for ix, rows, choices in groups(work, stage, first, code, ch, pins):
            assert len(set(ix)) == len(ix) == 128 and not seen.intersection(ix)
            seen.update(ix)
            for z in choices:
                assert set(z) == set(rules.ALL)
                assert all(len(v) <= 4 and all(rules.legal(v[:j], p) for j, p in enumerate(v))
                           for v in z.values())
            h.update(pack([ix, choices]))
        assert len(seen) == 8192
        allocations[f"{stage}-{first}"] = h.hexdigest()
    return dict(code=code, calibration=cal, shards=pins, allocations=allocations,
                versions=len(keys), methods=len(rules.ALL))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hours", type=float, default=6.)
    args = parser.parse_args()
    code = lock()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    deadline = t0+min(6., args.hours)*3600
    quota = Path("/sys/fs/cgroup/cpu.max")
    lim = quota.read_text().split() if quota.exists() else ["max"]
    cpus = 4 if lim[0] == "max" else max(1, int(lim[0])//int(lim[1]))
    count = max(1, min(4, args.workers, cpus, len(os.sched_getaffinity(0))))
    assert not {p.name for p in work.glob("*.gz")}-{name(*s) for s in SHARDS}
    cal = calibrate()
    atomic(work/"cal.json", pack(cal))
    ch = digest(pack(cal))
    old = load(SEAL.read_bytes()) if SEAL.exists() else None
    if old:
        assert old["code"] == code and old["calibration"] == cal
    todo = []
    for s in SHARDS:
        path = work/name(*s)
        if path.exists():
            _, h = read(path, *s, code, ch)
            if old:
                assert old["shards"][path.name] == h
        else:
            todo.append(s)
    timing = work/"cost.json"
    cost = load(timing.read_bytes()) if timing.exists() else {"shards": {}, "runs": []}
    if todo:
        start = time.monotonic()
        for i in range(3):
            for x in world.views(4, 0, i):
                rules.analyze(x, params(cal))
        cost["pilot"] = dict(cases=12, seconds=round(time.monotonic()-start, 5))
        print("pilot", cost["pilot"], "workers", count, "missing", len(todo), flush=True)
    with concurrent.futures.ProcessPoolExecutor(count) as ex:
        for i in range(0, len(todo), count):
            if time.monotonic() >= deadline:
                print("paused; rerun same command")
                return
            jobs = [ex.submit(worker, work, *s, code, cal) for s in todo[i:i+count]]
            for job in jobs:
                k, *info = job.result()
                cost["shards"][k] = info
                print(k, info, flush=True)
            atomic(timing, pack(cost), True)
    seal = audit(work, cal, code)
    SEAL.parent.mkdir(exist_ok=True)
    atomic(SEAL, json.dumps(seal, sort_keys=True, indent=2).encode()+b"\n")
    cost["runs"].append([count, len(todo), round(time.monotonic()-t0, 4)])
    atomic(timing, pack(cost), True)
    print("sealed", seal["versions"], "versions", seal["methods"], "arms")


if __name__ == "__main__":
    main()
