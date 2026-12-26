"""Truth-only bounds, never called by predict.py."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from evaluate import cases
from geometry import require, validate, windows, safe
from score import write


def optimize(e, q, patch=True, normal=True, singles=False, cap=4, retain=True, universal=True):
    p = e.u
    covered = windows(p.n, p.d)
    # Candidates with equal cell, event and mask of old 61-windows
    # are interchangeable. A cell has capacity one.
    # Use a short local integer plus its offset to avoid large table keys.
    near = set()
    for v in p.d:
        near.update(range(v-60, v+61))
    reps = {}
    for t in sorted(q):
        key = t//60, e.seg[t], t if patch and t in near else None
        reps.setdefault(key, t)
    old = sorted(p.d)
    new = list(reps.values())
    k = len(old)
    pos = old+new
    cell, touch, win = (defaultdict(list) for _ in range(3))
    bg = []
    for i, t in enumerate(pos):
        if i >= k:
            cell[t//60].append(i)
        if e.seg[t] < 0:
            bg.append(i)
        else:
            touch[e.seg[t]].append(i)
        if i < k or (patch and t in near):
            for a in range(max(0, t-60), min(t, p.n-61)+1):
                if i < k or a in win:
                    win[a].append(i)
    require(len(win) == covered.bit_count(), "window coverage")
    goal = sorted((e.single if singles else e.short).intersection(touch)-e.old)
    size = len(pos)+len(goal)
    if not k or not goal:
        return 0
    ii, jj, data, low, high = [], [], [], [], []

    def constrain(indices, lower, upper, minus=None):
        for col in indices:
            ii.append(len(low))
            jj.append(col)
            data.append(1.)
        if minus is not None:
            ii.append(len(low))
            jj.append(minus)
            data.append(-1.)
        low.append(lower)
        high.append(upper)

    constrain(range(len(pos)), k, k)
    constrain(range(k, len(pos)), 0, cap)
    constrain([i for i, v in enumerate(old) if v in p.p], len(p.p), len(p.p))
    for cols in cell.values():
        constrain(cols, 0, 1)
    for cols in (set(map(tuple, win.values())) if universal else []):
        constrain(cols, 1, k)
    for event in sorted(e.old if retain else e.old & e.long):
        constrain(touch[event], 1, k)
    if normal:
        constrain(bg, 0, e.old_norm)
    for j, event in enumerate(goal):
        constrain(touch[event], 0, k, len(pos)+j)
    matrix = coo_matrix((data, (ii, jj)), shape=(len(low), size)).tocsc()
    result = milp(np.r_[np.zeros(len(pos)), -np.ones(len(goal))],
                  integrality=np.ones(size), bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix, low, high), options={"mip_rel_gap": 0.})
    require(result.success and result.mip_gap == 0, "no optimal certificate")
    chosen = {v for v, a in zip(pos, result.x) if a > .5}
    if universal:
        validate(p.n, p.d, p.p, q, chosen, cap=cap)
    else:
        require(len(chosen) == k and p.p <= chosen and chosen-p.d <= q and
                len({t//60 for t in chosen-p.d}) == len(chosen-p.d) <= cap, "relaxed geometry")
    require(patch or safe(p.n, p.d, chosen & p.d), "paid patch")
    require((e.old if retain else e.old & e.long) <= e.hits(chosen) and (not normal or e.normal(chosen) <= e.old_norm), "retention")
    gains = len((e.hits(chosen)-e.old).intersection(goal))
    require(abs(gains+result.fun) < 1e-6, "objective replay")
    return gains


def bounds(e):
    p = e.u
    strong = {t for t in p.q if p.m[t] >= .99}
    hits = e.hits(p.q)-e.old
    row = Counter(reachable_s=len(hits & e.short), reachable_single=len(hits & e.single),
                  reachable_strong=len((e.hits(strong)-e.old) & e.short))
    for title, opts in (("full", {}), ("strong", dict(q=strong)), ("anchors", dict(patch=False)),
                        ("no_cost_limit", dict(normal=False)), ("single_only", dict(singles=True)),
                        ("one", dict(cap=1)), ("two", dict(cap=2)), ("eight", dict(cap=8))):
        row[title] = optimize(e, **{"q": p.q, **opts})
    require(row["one"] <= row["two"] <= row["full"] <= row["eight"]
            and max(row["single_only"], row["strong"], row["anchors"]) <= row["full"]
            <= row["no_cost_limit"] <= row["reachable_s"], "nested bounds")
    row.update(paid_bonus_files=int(row["anchors"] < row["full"]), feasible_files=int(row["full"] > 0))
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("folder", "work", "dest"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    totals = defaultdict(Counter)
    for panel, _, _, e in cases(args.folder, args.work):
        totals[panel].update(bounds(e))
    write(args.dest, "ceiling.csv", [dict(panel=p, **v) for p, v in sorted(totals.items())])
