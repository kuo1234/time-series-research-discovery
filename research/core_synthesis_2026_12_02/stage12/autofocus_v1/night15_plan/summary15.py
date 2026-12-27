"""Starter source-paired tables. Only reads the sealed private score side."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score15 import BOOK, CANDIDATES
from boxes15 import ARMS
from seal15 import read


def f1(rows, one):
    names = ("tp11", "fp11", "fn11") if one else ("edges", "empty", "missed")
    a, b, c = [sum(r[k] for r in rows) for k in names]
    return 2*a/(2*a+b+c) if a else 0.


def paired(totals, counts, draws):
    # Reweight intact sources. For source-macro scores pass 1 per source.
    y = np.asarray(totals, dtype=float)
    n = np.asarray(counts, dtype=float)
    avg = float(y.sum()/n.sum())
    lo, hi = np.quantile((draws@y)/(draws@n), [.025, .975])
    loo = (y.sum()-y)/(n.sum()-n)
    keep = np.ones(len(y), bool)
    positive = np.flatnonzero(y>0)
    keep[positive[np.argsort(-y[positive], kind="stable")[:2]]] = False
    return dict(mean=avg, low=lo, high=hi, macro=np.mean(y/n),
                pos=int((y>0).sum()), neg=int((y<0).sum()),
                loo_min=loo.min(), loo_max=loo.max(), trim=y[keep].sum()/n[keep].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("native", "alarm", "priority"))
    ap.add_argument("pin")
    ap.add_argument("output", type=Path)
    ap.add_argument("parts", type=Path, nargs="+")
    a = ap.parse_args()
    os.umask(0o077)
    book = read(Path("book.json"), BOOK)["rows"]
    groups, clean, seen = {}, [], set()
    for folder in a.parts:
        for path in sorted(folder.glob("*.json")):
            key = path.stem
            obj = json.loads(path.read_bytes())
            if (key in seen or key not in book or obj["job"] != a.job
                    or obj["pin"] != a.pin or obj["book"] != BOOK):
                raise ValueError("foreign or duplicate score")
            seen.add(key)
            m = book[key]
            if m["clean"]:
                clean.append(obj["data"])
            else:
                groups.setdefault(m["source"], []).append((key, obj["data"]))
    if len(groups) != 23 or len(seen)-len(clean) != 350 or len(clean) != (0 if a.job=="native" else 16):
        raise ValueError("incomplete panel")
    groups = [[x for _, x in sorted(groups[k])] for k in sorted(groups)]
    counts = [len(rows) for rows in groups]
    draws = np.random.default_rng(15).multinomial(23, [1/23]*23, size=10000)
    report = []
    def metric(arm, ref, label, fn, *, macro=False):
        def values(method):
            return np.array([fn(g, method) if macro else sum(float(fn(x, method)) for x in g)
                             for g in groups], float)
        left = values(arm)
        y = left-values(ref) if ref else left
        report.append(dict(arm=arm, reference=ref or "absolute", metric=label,
                           **paired(y, np.ones(23) if macro else counts, draws)))
    if a.job == "native":
        for name in CANDIDATES:
            for ref in (None, "J14", "M2"):
                if name != ref:
                    for label in ("VUS-PR","AP","Standard-F1"):
                        metric(name, ref, label, lambda x, a:x[a]["metrics"][label])
    elif a.job == "priority":
        def val(x, a, label):
            p = x["priority"]
            return 0 if p["empty_file"] else p["arms"][a][label]
        for name in ("PEAK","SCORE",*ARMS):
            for ref in (None,"PEAK","MISPAIR","SAME","RANDOM","SCORE"):
                if ref == name or (ref and name != "CROSS"):
                    continue
                for label in ("box","window","inside","point","normal","changed","outside_only"):
                    metric(name,ref,label,lambda x,a:val(x,a,label))
        for ref in ("LOW","NARROW"):
            for label in ("normal","empty","lost_long","lost_short"):
                metric("VETO",ref,label,lambda x,a:x["veto"][a][label])
    else:
        for mode in ("Bi","CAP240"):
            for policy in ("0.1","points","boxes_points"):
                for ref in ("M2","J14"):
                    def row(x, a):
                        return x[f"{mode}/{policy}/{a}/{ref}"]
                    for a0 in ("R15","R_SAFE"):
                        for label in ("normal","empty","point_f1","long","short","peak_single"):
                            metric(a0,ref,f"{mode}/{policy}/{label}",lambda x,a:row(x,a)[label])
                        for one in (False,True):
                            metric(a0,ref,f"{mode}/{policy}/{'one' if one else 'author'}",
                                   lambda rows,a:f1([row(x,a) for x in rows],one),macro=True)
    with a.output.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print("U350 ONLY", len(report), "CLEAN rows separately required", len(clean))


if __name__ == "__main__":
    main()
