"""Historical first-box review. Does not modify any alarms."""
import csv
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np

from box61 import hash_file, read, save


BASE = "e6824f1cd3196d709a91e8ecf2066013a0dddf62c029af7224add75f16d95c52"
LINKS = "d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81"


def first(d, boxes):
    peaks = [l+int(d[l:r].argmax()) for l, r in boxes]
    return dict(peaks=peaks, PEAK=int(d[peaks].argmax()),
                WIDTH=int(np.argmax([r-l for l, r in boxes])), EARLY=0)


def predict(outside, universe):
    base = read(Path("pred.json"), BASE)["files"]
    links = read(Path(universe)/"links.json", LINKS)
    root = Path(outside)
    seal = read(root/"seal.json", "5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551")
    data = read(root/"inputs.json", seal["input"])
    ids = {k: i for i, (p, k) in read(root/"mapping.json", data["mapping"]).items() if p == "REAL"}
    rows = {}
    for token, row in base.items():
        key = ids[links[token]["u"]]
        p = root/"blind"/(key+".npz")
        assert hash_file(p) == data["files"][key]
        with np.load(p) as src:
            chosen = first(src["d"], row["boxes"])
        assert chosen["peaks"] == read(root/"pred"/(key+".json"), seal["files"][key])["p0"]
        rows[token] = chosen
    print("SEALED", save(Path("first.json"), dict(rows=rows, code=hash_file(Path(__file__)))))


def stats(boxes, chosen, y):
    starts, ends = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2).T
    widths = ends-starts
    values = []
    for (l, r), peak in zip(boxes, chosen["peaks"], strict=True):
        hit = (starts < r) & (ends > l)
        values.append(dict(hit=int(hit.any()), exact=int(y[peak]), points=r-l,
                           normal=r-l-int(y[l:r].sum()), short=int(sum(widths[hit] <= 60)),
                           long=int(sum(widths[hit] > 60))))
    rows = {arm: values[chosen[arm]] for arm in ("PEAK", "WIDTH", "EARLY")}
    rows["RANDOM"] = {k: sum(v[k] for v in values)/len(values) for k in values[0]}
    return rows


def score(pin, universe, roster, truth):
    pred = read(Path("first.json"), pin)
    assert hash_file(Path(__file__)) == pred["code"]
    links = read(Path(universe)/"links.json", LINKS)
    base = read(Path("pred.json"), BASE)["files"]
    assert len(base) == 350 and base.keys() == links.keys() == pred["rows"].keys()
    save(Path("first_opened.json"), dict(pin=pin, at=time.time()))
    assert hash_file(Path(roster)) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with open(roster) as f:
        meta = {r["key"]: r for r in csv.DictReader(f)}
    totals = defaultdict(lambda: defaultdict(Counter))
    sources = defaultdict(Counter)
    counts = Counter()
    for token, choices in pred["rows"].items():
        key = links[token]["key"]
        y = np.load(Path(truth)/(key+".npy")).astype(np.int8)
        assert hashlib.sha256(y.tobytes()).hexdigest() == meta[key]["label_sha256"]
        rows = stats(base[token]["boxes"], choices, y)
        groups = ["all"]
        if 0 < rows["RANDOM"]["hit"] < 1:
            groups.append("mixed")
        if choices["PEAK"] != choices["WIDTH"]:
            groups.append("different")
        for group in groups:
            counts[group] += 1
            for arm, v in rows.items():
                totals[group][arm].update(v)
        sources[meta[key]["source"]].update({arm: v["hit"] for arm, v in rows.items()})
    assert counts["mixed"] == 259 and len(sources) == 23
    a = totals["all"]
    worst = {arm: min(a["PEAK"]["hit"]-a[arm]["hit"]-s["PEAK"]+s[arm] for s in sources.values())
             for arm in ("WIDTH", "RANDOM")}
    ok = (all(a["PEAK"]["hit"] > a[k]["hit"] and worst[k] > 0 for k in worst)
          and a["PEAK"]["normal"] <= a["RANDOM"]["normal"])
    report = dict(counts=counts, groups=totals, worst=worst, decision="EXPLORE" if ok else "STOP")
    print("RESULT", save(Path("first_result.json"), report), report)


if __name__ == "__main__":
    if not __debug__ or os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only with checks enabled")
    os.umask(0o077)
    {"predict": predict, "score": score}[sys.argv[1]](*sys.argv[2:])
