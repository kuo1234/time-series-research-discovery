"""REVIEW8: read-only recomputation of Part V results. Run from stage12/: python3 -B reviews/review8_scripts/partv_checks.py
Reads only S12_FUSE/V/results/*.csv, S12_FUSE/V/evaluation_metadata.csv and S12_X/pooling/*. Writes nothing.
Everything below the estimate/hit checks is post-hoc description on exposed data."""
import collections
import csv
import json

import numpy as np

V = "S12_FUSE/V/"
SEED = 202712161000
S = ["B0", "W6", "B0_max", "B0+W6_mean", "B0+W6_max", "B0+L12OM_mean", "B0+L6B0_mean"]
rows = list(csv.DictReader(open(V + "results/series.csv")))
idx = {(r["id"], r["system"]): r for r in rows}
ids = [r["id"] for r in rows if r["system"] == "B0"]
eventful = [i for i in ids if idx[i, "B0"]["events"] != "0"]
events = collections.defaultdict(list)
for e in csv.DictReader(open(V + "results/events.csv")):
    events[e["id"]].append(e)
meta = {r["id"]: r for r in csv.DictReader(open(V + "evaluation_metadata.csv"))}


def boot(groups):
    v = np.array([np.mean(groups[g]) for g in sorted(groups)])
    d = v[np.random.default_rng(SEED).integers(len(v), size=(10000, len(v)))].mean(1)
    lo, hi = np.quantile(d, [.025, .975])
    return v.mean(), lo, hi


def gw(f, keep=lambda i: True):
    g = collections.defaultdict(list)
    for i in eventful:
        if keep(i):
            g[idx[i, "B0"]["group"]].append(f(i))
    return boot(g), len(g)


rc = lambda i, s: float(idx[i, s]["event_recall"])

# 1. estimates.csv reproduces from series.csv
est = {(e["left"], e["right"], e["metric"]): e for e in csv.DictReader(open(V + "results/estimates.csv"))}
worst = 0
for left in S:
    for right in ("", "B0", "B0+W6_mean"):
        if right and (left == "B0" or left == right):
            continue
        for m in ("event_recall", "AUC-PR", "VUS-PR"):
            g = collections.defaultdict(list)
            for i in ids:
                a, b = idx[i, left], (idx[i, right] if right else None)
                if a[m] == "" or (b is not None and b[m] == ""):
                    continue
                g[a["group"]].append(float(a[m]) - (float(b[m]) if b else 0))
            e = est[left, right, m]
            worst = max(worst, *(abs(x - float(e[k])) for x, k in zip(boot(g), ("mean", "lower", "upper"))))
print("estimates max abs diff", worst)

# 2. hits, K, NMS, grid
bad = 0
for r in rows:
    cut, T, st = int(r["train_end"]), int(r["T"]), json.loads(r["starts"])
    grid = range(cut, T // 60 * 60 - 240 + 1, 60)
    bad += int(r["K"]) != (int(r["candidates"]) + 99) // 100 or int(r["candidates"]) != len(grid)
    bad += any(s not in grid for s in st) or any(abs(x - y) < 120 for k, x in enumerate(st) for y in st[k + 1:])
    if r["events"] != "0":
        h = [any(int(e["start"]) + cut < s + 240 and int(e["end"]) + cut > s for s in st) for e in events[r["id"]]]
        bad += sum(h) != int(r["event_hits"]) or any(int(x) != int(e[r["system"]]) for x, e in zip(h, events[r["id"]]))
print("hit/K/grid mismatches", bad)
print("official_nonfinite values", collections.Counter(r["official_nonfinite"] for r in rows))

# 3. B0max identical to T-A2 max (already label-evaluated before the prereg)
P = {r["id"]: r for r in csv.DictReader(open("S12_X/pooling/series.csv"))}
same = sum(int(P[i]["max_hits"]) == int(idx[i, "B0_max"]["event_hits"]) for i in eventful)
diff = [i for i in eventful if int(P[i]["mean_hits"]) != int(idx[i, "B0"]["event_hits"])]
print(f"B0max == T-A2 max: {same}/{len(eventful)}; B0 != T-A2 mean: {diff}")

# 4. post-hoc subsets
ev = np.array([int(idx[i, "B0"]["events"]) for i in eventful])
print("events median", np.median(ev), "single-event series", int((ev == 1).sum()))
for name, keep in (("single-event", lambda i: idx[i, "B0"]["events"] == "1"),
                   ("UCR", lambda i: meta[i]["stratum"] == "UCR")):
    for s in ("B0_max", "W6", "B0+W6_mean"):
        (m, lo, hi), n = gw(lambda i: rc(i, s) - rc(i, "B0"), keep)
        print(f"{name:12s} {s:11s} groups {n} {100*m:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")

# 5. per-series oracle ceilings (same K) and window-level interleaving
for arms in (["B0", "W6"], ["B0", "W6", "B0_max"], S):
    (m, _, _), _ = gw(lambda i: max(rc(i, s) for s in arms) - rc(i, "B0"))
    print("oracle", arms, f"{100*m:+.2f}")


def interleave(i, a, b, first):
    K = int(idx[i, "B0"]["K"])
    la, lb = json.loads(idx[i, a]["starts"]), json.loads(idx[i, b]["starts"])
    out, ia, ib, turn = [], 0, 0, first
    while len(out) < K and (ia < len(la) or ib < len(lb)):
        if (turn == 0 and ia < len(la)) or ib >= len(lb):
            c, ia = la[ia], ia + 1
        else:
            c, ib = lb[ib], ib + 1
        turn ^= 1
        if all(abs(c - s) >= 120 for s in out):
            out.append(c)
    cut = int(idx[i, "B0"]["train_end"])
    return np.mean([any(int(e["start"]) + cut < s + 240 and int(e["end"]) + cut > s for s in out) for e in events[i]])


for a, b in (("B0", "W6"), ("B0", "B0_max")):
    for first in (0, 1):
        (m, lo, hi), _ = gw(lambda i: interleave(i, a, b, first) - rc(i, "B0"))
        print(f"interleave {a}/{b} first={(a, b)[first]}: {100*m:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")
