"""Lab post-seal starter report. Preserve source pairing, count unserved files, fail on gaps."""
import argparse
import csv
import json
import os
from pathlib import Path
from base16 import io, require
from rank16 import NAMES
from score15 import BOOK
from stats16 import paired


def f1(rows, one):
    names = ("tp11","fp11","fn11") if one else ("edges","empty","missed")
    tp, fp, fn = [sum(x[k] for x in rows) for k in names]
    return 2*tp/(2*tp+fp+fn) if tp else 0.


def read_rows(job, pin, folders):
    book = io.read(Path("book.json"), BOOK)["rows"]
    groups, seen, clean = {}, set(), []
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            k = path.stem
            v = json.loads(path.read_bytes())
            require(k in book and k not in seen and (v["job"],v["pin"],v["book"]) == (job,pin,BOOK),
                    "unexpected score")
            seen.add(k)
            if book[k]["clean"]:
                clean.append(v["data"])
            else:
                groups.setdefault(book[k]["source"], {})[k] = v["data"]
    require(len(groups) == 23 and len(seen)-len(clean) == 350
            and len(clean) == (0 if job == "native" else 16), "roster")
    return [[g[k] for k in sorted(g)] for _,g in sorted(groups.items())], clean


def report(job, groups):
    out = []
    def measure(name, ref, metric, fn, direction=1, macro=False):
        src, values = [], []
        for j, cluster in enumerate(groups):
            for row in ([cluster] if macro else cluster):
                values.append(float(fn(row, name))-(float(fn(row, ref)) if ref else 0.))
                src.append(j)
        z = paired(values, src, direction)
        out.append(dict(arm=name, reference=ref or "absolute", metric=metric, n=len(src),
                        unit="source" if macro else "file", delta=z.pop("mean"), **z))
    if job == "native":
        for name in NAMES:
            for ref in (None, "J14", "M2", "R_FLOOR", "R_SHIFT"):
                if name == ref or (ref == "R_SHIFT" and name != "R16"):
                    continue
                for label in ("VUS-PR","AP","Standard-F1"):
                    measure(name,ref,label,lambda x,a:x[a]["metrics"][label])
    elif job == "outside":
        for k in ("1","3","5"):
            for name, ref in [("B16","CTX"), ("CTX_C16","CTX"), ("B16_C16","B16"),
                              ("B16_C16","CTX"), ("B16","B_RANDOM"), ("B16","B_SHIFT")]:
                def value(x, a, label):
                    if x["reason"] == "no_parent":
                        return 0
                    r = x["rows"][a+"/"+k]
                    return r["events"][0] if label == "single" else r[label]
                for field in ("single", "new", "repeat_global", "normal", "empty", "visible", "pool_escape"):
                    measure(name, ref, "K"+k+"/"+field, lambda x,a:value(x,a,field),
                            -1 if field in ("normal","repeat_global","empty") else 1)
    else:
        for mode in ("Bi","CAP240"):
            for policy in ("0.1","points","boxes_points"):
                for ref in ("M2","J14"):
                    tag = mode+"/"+policy+"/"
                    def row(x, a):
                        return x[tag+a+"/"+ref]
                    for name in ("R16","R_FLOOR","R_PICK","R_PICK16","R_SAFE16"):
                        for label in ("normal","empty","short","long","peak_single","peak_long","point_f1"):
                            measure(name,ref,tag+label,lambda x,a:row(x,a)[label],
                                    -1 if label in ("normal","empty") else 1)
                        for one in (False, True):
                            measure(name,ref,tag+("one" if one else "author"),
                                    lambda g,a:f1([row(x,a) for x in g],one),macro=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("native","outside","alarm"))
    p.add_argument("pin")
    p.add_argument("output", type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    grouped, clean = read_rows(a.job, a.pin, a.parts)
    rows = report(a.job, grouped)
    with a.output.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("U350", len(rows), "statistics; report CLEAN separately", len(clean))


if __name__ == "__main__":
    main()
