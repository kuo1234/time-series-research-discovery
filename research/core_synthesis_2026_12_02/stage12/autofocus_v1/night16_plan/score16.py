"""Run in the original night14 directory, only AFTER publishing BOTH output seals."""
from pathlib import Path as P
import argparse
import json
import os
import sys
import numpy as np
from base16 import require, io
from rank16 import NAMES
from seal16 import verify
from evidence16 import alarms, score_outside
from rel16 import handoff
import score15 as prev


def check_aliases(pred, files, lane):
    links = io.read(P("../night11/links.json"), prev.LINKS)
    origin = io.read(P("../night10u/links.json"), prev.ORIGIN)
    pilot = {j:k for k,(f,j) in links.items() if f == "night10"}
    real = {j:k for k,(f,j) in links.items() if f == "night10u"}
    count = 0
    for j, z in origin.items():
        if not z["pilot"]:
            continue
        a, b = pilot[z["pilot"]], real[j]
        require(files[a]["meta"] == files[b]["meta"], "alias metadata")
        if lane == "rank":
            with np.load(pred/(a+".npz"), allow_pickle=False) as x, np.load(
                    pred/(b+".npz"), allow_pickle=False) as y:
                require(all(x[name].tobytes() == y[name].tobytes() for name in NAMES), "alias")
        count += 1
    require(count == 30, "alias count")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("native", "alarm", "outside"))
    p.add_argument("pred", type=P)
    p.add_argument("pin")
    p.add_argument("out", type=P)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    require(__debug__ and 0 <= a.shard < a.parts, "assertions and sharding")
    os.umask(0o077)
    lane = "outside" if a.job == "outside" else "rank"
    files = verify(a.pred, a.pin, lane, io.blind(P("../night11")))
    for key, pins in files.items():
        io.check(a.pred/(key+".json"), pins["meta"])
        if lane == "rank":
            io.check(a.pred/(key+".npz"), pins["pred"])
    check_aliases(a.pred, files, lane)
    sys.path.insert(0, str(P.cwd()))
    import opening14 as op
    import score14
    import alarm13
    book = op.load(prev.BOOK)
    if a.job == "native":
        import rankwork
        import cache
        from judge13 import native
        from rank14 import normalized
        io.check(P(cache.__file__), rankwork.CACHE)
        io.check(P(cache.basic_metrics.__file__), score14.UPSTREAM)
        fn, store = rankwork.evaluator(cache), cache.Store("native")
    a.out.mkdir(parents=True, exist_ok=False)
    done = set()
    for k, _, y, meta, d0, _ in op.cases(book):
        row = book["rows"][k]
        if int(k, 16) % a.parts != a.shard or (a.job == "native" and row["clean"]):
            continue
        detail = io.read(a.pred/(k+".json"), files[k]["meta"])
        if lane == "outside":
            x = op.blind(book, k)
            require(handoff(x) == detail["handoff"], "M2/P0 drift")
            result = score_outside(y, x, detail, d0, meta, prev.supplement)
        else:
            z = op.array(a.pred/(k+".npz"), files[k]["pred"])
            parent = op.curves(book, k)
            require(tuple(z) == NAMES and all(np.array_equal(z[t], parent[t]) for t in ("J14","M2")),
                    "rank baseline")
            if a.job == "alarm":
                result = alarms(z, alarm13.Truth(y, d0), alarm13, score14.threshold)
            else:
                lab = op.array(op.VP/"private/REAL/labels"/(row["key"]+".npz"), row["truth"])
                w = int(lab["w"])
                require(np.array_equal(y, lab["y"]) and w > 0 and w == lab["w"], "official inputs")
                result, independent = {}, {}
                for name in NAMES:
                    require(z[name].shape == y.shape and z[name].dtype == np.float64, "curve")
                    h = cache.digest(z[name])
                    v, state, _ = store.score(z[name], y.astype(int), w, a.pin, native=fn)
                    require(all(0 <= v[m] <= 1 for m in ("VUS-PR","AP","Standard-F1")), "metrics")
                    require(set(v) == cache.native_keys and all(np.isfinite(t) for t in v.values()),
                            "incomplete native result")
                    fresh = h not in independent
                    if fresh:
                        independent[h] = native(y.astype(int), z[name], w, cache.basic_metrics.generate_curve)
                    point = cache.basic_metrics.basic_metricor().metric_PointF1(
                        y.astype(int), normalized(z[name]), preds=None)
                    err = [abs(v["VUS-PR"]-independent[h]), abs(v["AP"]-v["AUC-PR"]),
                           abs(v["Standard-F1"]-float(point)), abs(v["check"])]
                    require(all(e <= 1e-9 for e in err), "independent native check")
                    result[name] = dict(metrics=v, state=state, curve=h, errors=err, independent=fresh)
        with (a.out/(k+".json")).open("x") as stream:
            json.dump(dict(pin=a.pin, book=prev.BOOK, job=a.job, data=result), stream,
                      allow_nan=False, sort_keys=True, default=lambda x:x.item())
        done.add(k)
    expected = {k for k, row in book["rows"].items() if int(k, 16) % a.parts == a.shard
                and not (a.job == "native" and row["clean"])}
    require(done == expected, "shard roster")
    print("PRIVATE_ROWS", len(done))


if __name__ == "__main__":
    main()
