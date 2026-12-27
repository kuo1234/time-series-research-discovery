"""Recount sealed historical priority results using connected-component IDs."""
import csv
from collections import Counter, defaultdict
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label

from window import BASE, FIRST, LINKS, hash_file, read, save


def audit(universe, roster, truth):
    win_pin = "5725ad559f64062a978f8b6d42e6267106d371eee5c5af37c393779c0905d643"
    for stem, pin, opening in (
        ("first", FIRST, "1d6d419d6117eea63622b308ec019409017d3678fbbb599bd9b8db7f11dfe4da"),
        ("windows", win_pin, "12c0380247a61264d232f7c98c97edb6f0e960a2daa8d83cff6db6304b5358cb"),
    ):
        p = Path(stem+".json")
        opened = Path(stem+"_opened.json")
        assert read(opened, opening)["pin"] == pin
        assert p.stat().st_mtime <= opened.stat().st_mtime <= Path(stem+"_result.json").stat().st_mtime
    base = read(Path("pred.json"), BASE)["files"]
    first = read(Path("first.json"), FIRST)["rows"]
    views = read(Path("windows.json"), win_pin)["rows"]
    links = read(Path(universe)/"links.json", LINKS)
    full = read(Path("first_result.json"), "1fc4b4124aa42136de31c2daae599053c12d702429f41fd243e47b408b304188")
    win = read(Path("windows_result.json"), "3477c47b2ff91e15a577e8fe6989b33e914fbc213c8de28384a4950c4090f0c7")
    assert hash_file(Path(roster)) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with open(roster) as f:
        meta = {r["key"]: r for r in csv.DictReader(f)}
    sums = defaultdict(lambda: defaultdict(Counter))
    pairs, sources = defaultdict(Counter), defaultdict(Counter)
    for token, row in base.items():
        k = links[token]["key"]
        y = np.load(Path(truth)/(k+".npy")).astype(np.int8)
        assert hashlib.sha256(y.tobytes()).hexdigest() == meta[k]["label_sha256"]
        ids, _ = label(y)
        sizes = np.bincount(ids)
        boxes, c = row["boxes"], first[token]
        assert c["WIDTH"] == max(range(len(boxes)), key=lambda i: boxes[i][1]-boxes[i][0])
        assert c["EARLY"] == 0
        groups = ["all"]
        if len({bool(y[l:r].any()) for l, r in boxes}) == 2:
            groups.append("mixed")
        if c["WIDTH"] != c["PEAK"]:
            groups.append("different")
        events = {}
        for arm in ("PEAK", "WIDTH", "EARLY", "MID", "RANDOM"):
            indices = range(len(boxes)) if arm == "RANDOM" else [c["PEAK" if arm == "MID" else arm]]
            for i in indices:
                l, r = boxes[i]
                p = (l+r-1)//2 if arm == "MID" else c["peaks"][i]
                a = int(np.clip(p, 30, len(y)-31))-30
                assert views[token][-1 if arm == "MID" else i] == [a, p]
                for panel, left, right in (("windows", a, a+61), ("full", l, r)):
                    if panel == "full" and arm == "MID":
                        continue
                    seen = set(np.unique(ids[left:right]))-{0}
                    values = dict(hit=bool(seen), exact=bool(y[p]), normal=np.count_nonzero(y[left:right] == 0),
                                  short=sum(int(sizes[j] <= 60) for j in seen),
                                  long=sum(int(sizes[j] > 60) for j in seen))
                    if panel == "full":
                        values["points"] = r-l
                    else:
                        values["outside_only"] = bool(seen) and not any(y[max(l, left):min(r, right)])
                        if arm != "RANDOM":
                            events[arm] = seen
                        sources[meta[k]["source"]][arm] += bool(seen)/len(indices)
                    for g in (groups if panel == "full" else ["windows"]):
                        sums[g][arm].update({v: n/len(indices) for v, n in values.items()})
        for alt in ("WIDTH", "MID"):
            for side, a, b in (("gain", events["PEAK"], events[alt]), ("loss", events[alt], events["PEAK"])):
                pairs[alt][side+"_files"] += int(bool(a) and not b)
                for j in a-b:
                    pairs[alt][side+("_long" if sizes[j] > 60 else "_short")] += 1
    expected = dict(full["groups"], windows=win["totals"])
    checked = 0
    for group, arms in expected.items():
        for arm, metrics in arms.items():
            for key, value in metrics.items():
                assert math.isclose(value, sums[group][arm][key], abs_tol=1e-8)
                checked += 1
    for arm in ("WIDTH", "RANDOM"):
        worst = min(sum(s["PEAK"]-s[arm] for src, s in sources.items() if src != leave) for leave in sources)
        assert math.isclose(worst, win["worst"][arm])
    report = dict(checked=checked, pairs=pairs, sources=len(sources))
    print("AUDIT", save(Path("audit.json"), report), report)


if __name__ == "__main__":
    if not __debug__ or os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only with checks enabled")
    os.umask(0o077)
    audit(*sys.argv[1:])
