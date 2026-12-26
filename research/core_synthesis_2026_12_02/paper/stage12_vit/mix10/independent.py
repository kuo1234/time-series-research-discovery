"""Second solution by integer programming on the ten synthetic scenes only.

No path edges. One inequality per old-hit length-61 window. Uses HiGHS.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from geometry import require
from rules import Pool
from proxy import scene
from score import ROOT, write


def solve(pool, events, only, mode, cap, exact=None, powerful=False, per_cell=1):
    """only: certification must use retained old positions, even after adding."""
    d, p0, k = pool.d, pool.p, len(pool.d)
    q = sorted(x for x in pool.q if not powerful or pool.m[x] >= .99)
    points = sorted(d)+q
    old, new = list(range(k)), list(range(k, len(points)))
    groups = defaultdict(list)
    for i in new:
        groups[points[i]//60].append(i)
    segments = [[i for i, x in enumerate(points) if a <= x < b] for a, b in events]
    unseen = [s for s, (a, b) in zip(segments, events) if b-a <= 60 and not set(s) & set(old)]
    nv = len(points) + (len(unseen) if mode in ("hit", "clean") else 0)
    obj, low, high = np.zeros(nv), np.zeros(nv), np.ones(nv)
    for i in old:
        low[i] = int(points[i] in p0)
    rr, cc, vv, lo, hi = [], [], [], [], []

    def row(ids, minimum, maximum, subtract=None):
        for j in ids:
            rr.append(len(lo))
            cc.append(j)
            vv.append(1.)
        if subtract is not None:
            rr.append(len(lo))
            cc.append(subtract)
            vv.append(-1.)
        lo.append(minimum)
        hi.append(maximum)

    row(range(len(points)), 0 if mode == "size" else k, k)
    row(new, 0 if exact is None else exact, cap if exact is None else exact)
    for g in groups.values():
        row(g, 0, per_cell)
    # A change to the incoming set cannot bypass any protected window.
    for a in range(pool.n-60):
        eligible = [j for j in old if a <= points[j] < a+61]
        if eligible:
            if not only:
                eligible.extend(j for j in new if a <= points[j] < a+61)
            row(eligible, 1, k)
    if mode == "size":
        obj[:] = 1
    elif mode == "far":
        for j in new:
            if min(abs(points[j]-v) for v in d) >= 61:
                obj[j] = -1
    elif mode == "count":
        obj[new] = -1
    else:
        # All actually covered identities must remain, including old shorts.
        covered = set()
        for s in segments:
            if set(s).intersection(old):
                row(s, 1, k)
            covered.update(s)
        if mode == "clean":
            row(set(range(len(points)))-covered, 0, len(set(old)-covered))
        for i, s in enumerate(unseen, len(points)):
            obj[i] = -1
            row(s, 0, k, i)
    mat = csr_matrix((vv, (rr, cc)), shape=(len(lo), nv))
    opt = milp(obj, integrality=np.ones(nv), bounds=Bounds(low, high),
               constraints=LinearConstraint(mat, lo, hi), options={"mip_rel_gap": 0.})
    if opt.status == 2:
        return "NA"
    require(opt.success and opt.mip_gap == 0 and abs(opt.fun-round(opt.fun)) < 1e-6, "MILP gap")
    x = np.rint(opt.x)
    require(np.all((lo <= mat@x) & (mat@x <= hi)) and np.all((low <= x) & (x <= high)), "MILP replay")
    return abs(round(opt.fun))


def run(out):
    cfg = json.loads((ROOT/"config.json").read_bytes())
    with (out/"frontier.csv").open() as f:
        front = list(csv.DictReader(f))
    with (out/"oracle.csv").open() as f:
        oracle = list(csv.DictReader(f))
    records, count = [], 0
    for i, case in enumerate(cfg["cases"]):
        view, events = scene(cfg, i)
        u = Pool(view, cfg)
        k = len(u.d)

        def bound(p, col, cap=k):
            return max(int(r[col]) for r in front if r["case"] == case and r["condition"] == "base"
                       and r["pool"] == p and int(r["changes"]) <= cap)
        row = dict(case=case, K=k, old_spare=bound("old", "spare"), mixed_spare=bound("peaks", "spare"),
                   max_mixed=bound("peaks", "changes"), old_four=min(4, bound("old", "spare")),
                   mixed_four=bound("peaks", "changes", 4), strong_four=bound("strong", "changes", 4))
        tests = [(True, "size", 0, k-row["old_spare"]), (False, "size", k, k-row["mixed_spare"]),
                 (True, "count", 4, row["old_four"]), (False, "count", k, row["max_mixed"]),
                 (False, "count", 4, row["mixed_four"])]
        for only, mode, cap, target in tests:
            require(solve(u, events, only, mode, cap) == target, "MILP vs capacity")
        require(solve(u, events, False, "count", 4, powerful=True) == row["strong_four"], "strong")
        count += 6
        for only, col, goal in [(True, "old_only_gain", "old"), (False, "full_gain", "mixed")]:
            scores = []
            for rec in oracle:
                if rec["case"] == case:
                    v = solve(u, events, only, "hit", 4, exact=int(rec["changes"]))
                    require(str(v) == rec[col], "MILP vs oracle")
                    if v != "NA":
                        scores.append(v)
                    count += 1
            row[goal+"_gain"] = max(scores)
            row[goal+"_clean"] = solve(u, events, only, "clean", 4)
            count += 1
        # A center >=61 from every old point can never be necessary for
        # the 61-window certificate. Count verified remote placements.
        for only, col in ((True, "old_far4"), (False, "mixed_far4")):
            row[col] = solve(u, events, only, "far", 4)
            count += 1
        row["mixed_far"] = solve(u, events, False, "far", k)
        count += 1
        require(row["old_far4"] <= row["mixed_far4"] <= row["mixed_far"] <= row["mixed_spare"],
                "unpaid transfers")
        # Diagnostics only: hold K and P0 fixed. No learned candidate is
        # granted a second center per cell in the scored trial.
        row["strong_clean"] = solve(u, events, False, "clean", 4, powerful=True)
        row["two_per_cell"] = solve(u, events, False, "clean", 4, per_cell=2)
        row["no_cell_cap"] = solve(u, events, False, "clean", 4, per_cell=4)
        require(row["strong_clean"] <= row["mixed_clean"] <= row["two_per_cell"]
                <= row["no_cell_cap"] <= 4, "cell relaxation")
        count += 3
        records.append(row)
    require(count == 240, "coverage")
    write(out, "capacity.csv", records)
    print(count, "MILPs incl. exact infeasibility and 50 normal-budget optimizations")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    run(cli.parse_args().out)
