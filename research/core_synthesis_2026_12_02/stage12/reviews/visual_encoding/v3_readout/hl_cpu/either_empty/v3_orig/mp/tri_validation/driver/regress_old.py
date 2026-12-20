"""Read-only OLD replay. Compare every old cell at its published precision."""
import csv
import gzip
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MP = HERE.parents[1]
sys.path[:0] = [str(HERE), str(MP.parents[1])]
import cohort
import detect as d
import evaluate as ev

REFERENCE = MP / "review/synthetic/fusion"


def compare(name, actual, keys):
    expected = pd.read_csv(REFERENCE / (name+".csv")).set_index(keys).sort_index()
    actual = actual.set_index(keys).sort_index()
    assert expected.index.is_unique and actual.index.is_unique
    assert expected.index.equals(actual.index), expected.index.symmetric_difference(actual.index)
    counts = {}
    for col in expected:
        got = actual[col]
        if col in ("F1", "F1max"):
            got = got.map(lambda x: float("%.10g" % x))
        diff = expected[col].compare(got)
        counts[col] = len(got)-len(diff)
        if len(diff):
            print(name, col, diff.to_string())
    print(name, counts, flush=True)
    assert min(counts.values()) == len(expected)
    return counts


def compressed(rows, columns, key):
    buf = io.StringIO()
    w = csv.DictWriter(buf, ["batch", "key"] + columns)
    w.writerows(dict(r, batch="OLD", key=key) for r in rows)
    return len(gzip.compress(buf.getvalue().encode(), compresslevel=6))


def run(work):
    assert ev.digest(work/"seal.json") == "5a4db05f95b05b7b1213358ebc9b0028936518ef7ad651883467a5347336e50f"
    assert ev.digest(work/"mp_full.zip") == "5dc873fe43fef3731b32722b9944338c1b112441e9657aed45b9660a13f78078"
    receipts = json.loads((work/"seal.json").read_bytes())["receipts"]
    assert len(receipts) == 576
    eu = ev.author()
    series, events = [], []
    sizes = np.zeros(2, int)
    start = time.monotonic()
    cohort.SEED = 2026122002  # standalone OLD process only
    for i, ((m, _, y), receipt) in enumerate(zip(cohort.stress(), receipts, strict=True)):
        for name in ("key", "pair"):
            m[name] = cohort.sha(f"mp/2026122002/{m[name]}".encode())[:24]
        assert all(receipt[k] == m[k] for k in ("key", "pair", "T", "input_sha", "source", "windows"))
        with np.load(work/"local"/(m["key"]+".npz"), allow_pickle=False) as f:
            v = dict(f)
        assert {k: cohort.sha(x.tobytes()) for k,x in v.items()} == receipt["scores"]
        pred = d.predict(v, len(y))
        if i % 12 in (0, 1):
            sizes += [compressed(rows, cols, m["key"]) for rows, cols in
                      zip(pred, (d.ALARM_COLUMNS, d.MARKER_COLUMNS))]
        s, e = ev.assess(v, y, pred, eu)
        for r in s:
            if r["arm"] in d.LEGACY:
                series.append(dict(r, source=m["source"], batch="OLD"))
        if e:
            hits = {}
            for r in e:
                if r["arm"] not in d.LEGACY:
                    continue
                k = r["arm"] + ("_both" if r["direction"] == "Bi" else ""), r["alpha"]
                a = hits.setdefault(k, dict(detector=k[0], alpha=k[1], length=r["length"],
                                            covered=r["covered"], events=1))
                if r["marker"] in d.MARKS + ("B","C"):
                    a[r["marker"]] = r["peak"]
            for r in hits.values():
                l, g, m0, mm = (r[k] for k in ("local_P", "overview_P", "D000", "D"))
                r.update(L_only=l*(1-g)*(1-m0), G_only=g*(1-l)*(1-m0), M0_only=m0*(1-l)*(1-g),
                         union_M0=max(l,g,m0), M0_gain_M=m0*(1-mm), M0_lost_M=mm*(1-m0))
                events.append(r)
    t = ev.thresholds(pd.DataFrame(series))
    t.loc[t.direction=="Bi", "arm"] += "_both"
    a = t.groupby(["arm","alpha"])
    det = a[ev.COUNTS].sum().join(a[["F1","F1max"]].mean()).reset_index()
    det["scope"] = "synthetic"
    mark = pd.DataFrame(events).groupby(["detector","alpha","length"], as_index=False).sum()
    mark["scope"] = "synthetic"
    results = {"detectors": compare("detectors", det, ["scope","arm","alpha"]),
               "markers": compare("markers", mark[mark.alpha != .01], ["scope","detector","alpha","length"])}
    print("Additional .01 marker rows", len(mark[mark.alpha == .01]))
    print("Estimated OLD gzip bytes", (sizes*6).tolist(), "elapsed", round(time.monotonic()-start, 2))
    print("OLD PASS 576 series, 14400 arrays, 3456 author checks")
    return dict(status="PASS", batch="OLD", series=576, arrays=14400, author=3456,
                new_alpha_01_rows=66, common=results,
                implementation={p:ev.digest(HERE/p) for p in ("detect.py","evaluate.py","regress_old.py")})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    report = run(Path(sys.argv[1]))
    if len(sys.argv)>2:
        with Path(sys.argv[2]).open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
