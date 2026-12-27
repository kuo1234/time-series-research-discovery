"""Replay the fixed FIRST slots and compare a policy that stops before FIRST."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from inner1 import center, load, save, sections, sha, tally


def choose(box, windows, d, use_first):
    l, r, p = box
    peak = center(l, r, p, min(5, r-l))
    feasible = {}
    for j in windows:
        grid = [a for a in range(j*60, j*60+60, 5)
                if l <= a and a+5 <= r and (a+5 <= peak[0] or a >= peak[1])]
        if grid:
            feasible[j] = grid
    height = lambda a: d[a:a+5].max()
    best = {j: max(grid, key=height) for j, grid in feasible.items()}
    if use_first:
        starts = [e["start"] for e in windows.values() if e["sign"] == 1 and type(e["start"]) is int]
        vlm, vit, n = sections(box, starts, d, True)
        selected = [a//60 for a, _ in vlm[1:]]
        assert len(set(selected)) == n
        assert all(a in feasible[a//60] for a, _ in vlm[1:])
    else:
        selected = [j for j in feasible if windows[j]["sign"] == 1][:2]
        n = len(selected)

    def spans(indices):
        return [peak] + [(best[j], best[j]+5) for j in indices]

    matched = spans(selected)
    ordered = spans(list(best)[:n])
    high = spans(sorted(best, key=lambda j: (-height(best[j]), j))[:n])
    arms = dict(p0=[peak], local=matched, ordered=ordered, high=high,
                vlm=vlm if use_first else matched, vit=vit if use_first else ordered)
    arms.update(first=arms["vlm"][:2], localfirst=matched[:2])
    assert all(len(arms[k]) == n+1 for k in ("vlm", "vit", "local", "ordered", "high"))
    return arms, [feasible[j] for j in selected], len(feasible)


def evaluate(y, rows, options):
    c = tally(y, rows)
    c["slots"] = len(options)
    c["active"] = sum(len(a["vlm"]) > 1 for _, a in rows)
    c["second"] = c["slots"]-c["active"]
    c["matches"] = sum(len(set(a["vlm"][1:]) & set(a["local"][1:])) for _, a in rows)
    c["random_normal"] = c["p0_normal"]+sum(
        sum(int((y[x:x+5] == 0).sum()) for x in grid)/len(grid) for grid in options)
    for l, r in np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2):
        tag = "single" if r-l == 1 else "short" if r-l <= 60 else "long"
        found = {name for _, arms in rows for name, spans in arms.items()
                 if any(l < b and r > a for a, b in spans)}
        c["random_"+tag] += 1 if "p0" in found else 1-math.prod(
            sum(int(x >= r or x+5 <= l) for x in grid)/len(grid) for grid in options)
        for ref in ("local", "ordered", "high"):
            c[ref+"_gain_"+tag] += int("vlm" in found and ref not in found)
            c[ref+"_lost_"+tag] += int("vlm" not in found and ref in found)
    return c


def replay(root, base, truth):
    sample = load(root/"real3-v1/selection.json", "008e38ba9e049e83ddb4006c1fdae85edaac9290d2dafa3c069cba5b59e70019")
    sealed = load(root/"public/pred_seal.json", "688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda")
    scores = load(base/"out/pred_seal.json", "447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a")
    table = base/"out/roster.csv"
    assert sha(table.read_bytes()) == "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"
    with table.open() as f:
        labels = {r["key"]: r["label_sha256"] for r in csv.DictReader(f)}
    totals = defaultdict(Counter)
    for t in sample:
        k = t["key"]
        path = root/"private"/(k+".json.gz")
        assert sha(path.read_bytes()) == sealed["files"][k]
        with gzip.open(path) as f:
            rec = json.load(f)
        path = base/"private"/(k+".npz")
        assert sha(path.read_bytes()) == scores["files"][k]
        with np.load(path) as f:
            d = f["M2_NONE"]
        orig, = [r for r in rec["records"] if r["smooth"] == "Bi" and r["alpha"] == "0.1"]
        for use_first, name in [(False, "early"), (True, "fixed")]:
            windows = {e["j"]: e if use_first else {"sign": e["sign"]}
                       for e in rec["evidence"] if e["W"] == 60 and e["asked"]}
            rows, options = [], []
            competitive = 0
            for parent in orig["parents"]:
                arms, grids, size = choose(parent["b"], windows, d, use_first)
                competitive += int(0 < len(grids) < size)
                rows.append((parent["b"][:2], arms))
                options.extend(grids)
            y = np.load(truth/(k+".npy")).astype(np.int8)
            assert sha(y.tobytes()) == labels[k] and len(y) == len(d)
            c = evaluate(y, rows, options)
            c["competitive"] = competitive
            totals[name].update(c)
            if t["domain"] not in ("Finance", "Environment"):
                totals[name+"_other"].update(c)
    return totals


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    report = replay(*map(Path, sys.argv[1:]))
    print("RESULT", save("inner1_stage.json", report))
    for group, c in report.items():
        print(group, {k: c[k] for k in ("active", "competitive", "slots", "matches", "wins", "losses")})
        for name in ("p0", "vit", "ordered", "high", "local", "vlm", "random", "first", "localfirst"):
            print(name, *[round(c[name+"_"+s], 3) for s in
                          ("single", "short", "long", "normal", "parents", "samples")])
