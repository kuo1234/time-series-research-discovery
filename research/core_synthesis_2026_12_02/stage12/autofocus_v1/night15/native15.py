"""Score side only. Run from night14, with a pin published on the PR."""
import fcntl
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent/"night15_plan"), str(ROOT)]
import score15 as s
import seal15 as io

BASE = ("M2", "J14", "LOCAL")
ARMS = s.CANDIDATES
HISTORY = "2812b94f3d442b40d732127d8177fbc4e054d3e27a8fad710feb125e658dc7c7"


def queue(rows):
    arms = ("R15", "R_SAFE") + tuple(a for a in ARMS if a not in ("R15", "R_SAFE"))
    for k in sorted((k for k,r in rows.items() if not r["clean"]), key=lambda k:-rows[k]["n"]):
        for a in arms:
            yield k,a


def validate(v):
    if (not all(np.isfinite(t) for t in v.values()) or not 0 <= v["check"] <= 1e-9 or
            abs(v["AUC-PR"]-v["AP"]) > 1e-9 or
            not all(0 <= v[f] <= 1 for f in ("VUS-PR", "AP", "Standard-F1"))):
        raise ValueError("failed official metrics check")


def opened(pin):
    receipt = io.read(ROOT/"opened.json", pin)
    assert receipt["driver"] == io.sha(Path(__file__)) and receipt["book"] == s.BOOK
    pub = io.read(ROOT/"freeze_public.json", receipt["public"])
    return pub,io.read(ROOT/"rank/sealed.json", pub["rank"])["files"]


def check_open(public, announced):
    pub = io.read(ROOT/"freeze_public.json", public)
    assert pub["at"] <= announced < time.time()
    keys = io.blind(ROOT.parent/"night11")
    files = {a:io.verify(ROOT/a, pub[a], a, keys) for a in ("rank","boxes")}
    extra = io.read(ROOT/"extra.json", pub["extra"])
    assert set(extra) == set(keys)
    for k,(shard,h) in extra.items():
        assert io.read(ROOT/f"controls{shard}/{k}.json", h)["primary"] == files["boxes"][k]["meta"]
    # This is the first step which permits the scoring process to open the book.
    print("OPENED", io.save(ROOT/"opened.json", dict(public=public, at=time.time(),
          book=s.BOOK, driver=io.sha(Path(__file__)), announcement=announced)))
    for a,pins in files.items():
        s.aliases(ROOT/a, pins, a)
    s.aliases(ROOT, {k:dict(meta=h) for k,(_,h) in extra.items()}, "extra")
    import opening14 as op
    book = op.load(s.BOOK)
    assert len(book["rows"]) == 366 and book["duplicates"] == 30
    print("ALIASES", 30, "BOOK", s.BOOK)


def run(pin):
    pub,files = opened(pin)
    import opening14 as op
    import score14, rankwork, cache
    from judge13 import native
    from rank14 import normalized
    book = op.load(s.BOOK)
    io.check(Path(cache.__file__), rankwork.CACHE)
    io.check(Path(cache.basic_metrics.__file__), score14.UPSTREAM)
    fn = rankwork.evaluator(cache)
    out = ROOT/"native"
    out.mkdir(exist_ok=True)
    store,quick = cache.Store("native"),cache.Store("quick")
    prior = io.read(Path("rank_private.json"), HISTORY)["files"]
    done = 0
    last = None
    for k,a in queue(book["rows"]):
        dest = out/f"{k}_{a}.json"
        if dest.exists():
            continue
        with dest.with_suffix(".lock").open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            row = book["rows"][k]
            if k != last:
                lab = op.array(op.VP/"private/REAL/labels"/(row["key"]+".npz"), row["truth"])
                y,w = lab["y"].astype(int),int(lab["w"])
                assert 0 < w == lab["w"] and np.array_equal(y, lab["y"])
                last = k
            source,h = ((op.CPU/f"pred/{k}.npz", row["cpu"]["sha"]) if a in BASE
                        else (ROOT/f"rank/{k}.npz", files[k]["pred"]))
            with np.load(io.check(source,h), allow_pickle=False) as data:
                x = data[a]
            assert x.shape == y.shape and x.dtype == np.float64
            start = time.monotonic()
            val,state,_ = store.score(x,y,w,pub["rank"],native=fn)
            validate(val)
            assert set(val) == cache.native_keys
            t1 = time.monotonic()
            digest = cache.digest(x)
            if a in BASE:
                old = io.read(Path("native")/dest.name, prior[dest.name])
                assert old["curve"] == digest and old["value"] == val
            q,qs,_ = quick.score(x,y,w,pub["rank"])
            f = cache.basic_metrics.basic_metricor().metric_PointF1(y,normalized(x),preds=None)
            t2 = time.monotonic()
            # One independent opt-250 execution per distinct file/curve pair.
            path = out/f"{k}_{digest}.check"
            with path.with_suffix(".guard").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                fresh = not path.exists()
                if fresh:
                    value = native(y,x,w,cache.basic_metrics.generate_curve)
                    io.save(path, dict(pin=pin, curve=digest, vus=value))
                import json
                verify = json.loads(path.read_bytes())
                assert verify["pin"] == pin and verify["curve"] == digest
            err = [abs(val["VUS-PR"]-verify["vus"]),abs(val["VUS-PR"]-q["fast250"]),
                   abs(val["AP"]-q["AP"]),abs(val["Standard-F1"]-float(f))]
            assert max(err) <= 1e-9
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            io.save(tmp,dict(pin=pin, arm=a, curve=digest, key=k, value=val, errors=err,
                    native=state, quick=qs, independent=fresh, seconds=t1-start,
                    q_seconds=t2-t1, check_seconds=time.monotonic()-t2))
            os.link(tmp,dest)
            tmp.unlink()
            done += 1
    store.close()
    quick.close()
    print("DONE", done, "RSS_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    if sys.argv[1] == "open":
        check_open(sys.argv[2], float(sys.argv[3]))
    elif sys.argv[1] == "worker":
        run(sys.argv[2])
