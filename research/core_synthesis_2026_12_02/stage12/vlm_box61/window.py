"""One equal-size review per file, using the previously sealed first boxes."""
import csv
import hashlib
import os
from pathlib import Path
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from priority import BASE, LINKS, hash_file, read, save


FIRST = "38286377621a5fc05a4f695e1b49a4ba444ed171a8947e762fc0e7a199817c5d"


def windows(row, chosen):
    n, boxes = row["n"], row["boxes"]
    assert n >= 61
    i = chosen["PEAK"]
    l, r = boxes[i]
    anchors = chosen["peaks"] + [(l+r-1)//2]
    return [[min(max(p-30, 0), n-61), p] for p in anchors]


def predict():
    base = read(Path("pred.json"), BASE)["files"]
    first = read(Path("first.json"), FIRST)["rows"]
    assert len(base) == 350 and first.keys() == base.keys()
    rows = {k: windows(v, first[k]) for k, v in base.items()}
    print("SEALED", save(Path("windows.json"), dict(rows=rows, code=hash_file(Path(__file__)))))


def measure(boxes, choices, views, y):
    a, b = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2).T
    values = []
    for (left, p), (l, r) in zip(views, boxes+[boxes[choices["PEAK"]]], strict=True):
        assert 0 <= left <= p < left+61 <= len(y) and l <= p < r
        mask = (a < left+61) & (b > left)
        widths = (b-a)[mask]
        values.append(dict(hit=int(mask.any()), exact=int(y[p]),
                           normal=61-int(y[left:left+61].sum()),
                           short=int((widths <= 60).sum()), long=int((widths > 60).sum()),
                           outside_only=int(mask.any() and not y[max(l, left):min(r, left+61)].any())))
    rows = {tag: values[choices[tag]] for tag in ("PEAK", "WIDTH", "EARLY")}
    rows["MID"] = values.pop()
    rows["RANDOM"] = {k: sum(v[k] for v in values)/len(boxes) for k in values[0]}
    return rows


def score(pin, universe, roster, truth):
    pred = read(Path("windows.json"), pin)
    assert hash_file(Path(__file__)) == pred["code"]
    links = read(Path(universe)/"links.json", LINKS)
    base = read(Path("pred.json"), BASE)["files"]
    first = read(Path("first.json"), FIRST)["rows"]
    assert len(base) == 350 and base.keys() == pred["rows"].keys() == first.keys() == links.keys()
    save(Path("windows_opened.json"), dict(pin=pin, at=time.time()))
    assert hash_file(Path(roster)) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with open(roster) as f:
        meta = {r["key"]: r for r in csv.DictReader(f)}
    totals, sources = defaultdict(Counter), defaultdict(Counter)
    for token, views in pred["rows"].items():
        key = links[token]["key"]
        y = np.load(Path(truth)/(key+".npy")).astype(np.int8)
        assert hashlib.sha256(y.tobytes()).hexdigest() == meta[key]["label_sha256"]
        assert views == windows(base[token], first[token])
        rows = measure(base[token]["boxes"], first[token], views, y)
        for arm, row in rows.items():
            totals[arm].update(row)
            sources[meta[key]["source"]][arm] += row["hit"]
    assert len(sources) == 23
    a = totals["PEAK"]
    worst = {k: min(a["hit"]-totals[k]["hit"]-s["PEAK"]+s[k] for s in sources.values())
             for k in ("WIDTH", "RANDOM")}
    ok = all(a["hit"] > totals[k]["hit"] and worst[k] > 0
             and a["normal"] <= totals[k]["normal"]
             and all(a[group] >= totals[k][group] for group in ("short", "long")) for k in worst)
    report = dict(totals=totals, worst=worst, decision="EXPLORE" if ok else "STOP")
    print("RESULT", save(Path("windows_result.json"), report), report)


if __name__ == "__main__":
    if not __debug__ or os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only with checks enabled")
    os.umask(0o077)
    {"predict": predict, "score": score}[sys.argv[1]](*sys.argv[2:])
