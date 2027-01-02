"""NIGHT14 synthetic JSONL only. Re-evaluate the stored measurements on CPU."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys
import time

from launch import read, check, save
import numpy as np

RECEIPT = "e9e57353885c55f34588e6f63dacd7845ae601d1bd13d6c8a5e6ea8fa5757201"
TABLE = "60346d5d19a469f98564f7a83cb822d7d504022434b6ddc2a9066df315353de3"


def near(d):
    m = median(d)
    threshold = max(1e-12, .1*m)
    return m, sorted(d)[1], threshold, [x <= threshold for x in d]


def replay(row):
    width = row["width"]
    length = {"crop": 2700, "tail": 2643}.get(row["panel"], 2880)
    slots = (length-width+59)//60+1
    third = {int(j): i for i, g in enumerate(np.array_split(np.arange(slots), 3)) for j in g}
    seen = {}
    assert len(row["arms"]) == (0 if row["panel"] == "short_grid" else 5)
    for name, arm in row["arms"].items():
        c, f, donors = (arm[k] for k in ("central", "flank", "donors"))
        assert len(c) == len(f) == len(set(donors)) == 6 and min(c+f) >= 0 and np.isfinite(c+f).all()
        for j, x, y in zip(donors, c, f, strict=True):
            assert seen.setdefault(j, (x, y)) == (x, y)
        if name in ("spread", "recall"):
            assert [third[j] for j in donors] == [0, 0, 1, 1, 2, 2]
        real, sham = (np.asarray(arm[k], dtype=np.float32) for k in ("real", "sham"))
        def margin(x):
            return np.minimum(x[..., 0], x[..., 1])-x[..., 2]
        net = margin(real)-np.maximum(0, margin(sham))
        passed = (net > 0) & (real[..., 3] > 0)
        votes = passed[:, 0] if width == 60 else passed[:, 1:].all(axis=1)
        assert np.array_equal(arm["net"], net) and np.array_equal(arm["passed"], passed)
        assert arm["votes"] == votes.tolist()
        m, second, threshold, hit = near(c)
        segments = len({third[j] for j, good in zip(donors, hit) if good})
        pass4 = int(votes.sum()) >= 4
        kept = pass4 and sum(hit) < 2
        assert (arm["near_copies"], arm["pass4"], arm["pass_veto"]) == (sum(hit), pass4, kept)
        assert (second <= threshold) == (sum(hit) >= 2)
        ref = near(row["arms"]["early"]["central"])
        yield name, dict(votes=int(votes.sum()), pass4=pass4, kept=kept, near=sum(hit),
                         near2=sum(hit) >= 2, segments2=segments >= 2, visible=arm.get("visible"),
                         median=m, second=second, threshold=threshold, flank=median(f),
                         floor=threshold == 1e-12, smaller=threshold < ref[2],
                         lost_by_shrink=threshold < second <= ref[2])


def summary(rows):
    n = len(rows)
    stats = {k: sum(r[k] for r in rows) for k in
             ("votes", "pass4", "kept", "near", "near2", "segments2", "floor", "smaller", "lost_by_shrink")}
    if n:
        stats.update({k: sum(r[k] for r in rows)/n for k in ("median", "second", "threshold", "flank")})
        if rows[0]["visible"] is not None:
            stats["visible2"] = sum(r["visible"] >= 2 for r in rows)
    return stats


def run(root, dest):
    t = time.perf_counter()
    rec = read(root/"receipt.json", RECEIPT)
    orders = [check(root/(k+".jsonl"), rec["orders"][k]["sha256"]) for k in ("forward", "reverse")]
    groups = defaultdict(list)
    with orders[1].open("rb") as rev:
        for idx, (a, b) in enumerate(zip(orders[0].read_bytes().splitlines()[::-1], rev, strict=True)):
            row = json.loads(a)
            assert row == json.loads(b) and row["idx"] == 1421-idx
            key = row["panel"], row["case"], row["width"]
            for name, data in replay(row):
                groups[key, name].append(data)
    assert idx == 1421
    records = []
    with check(root/"gpu_controls.csv", TABLE).open(newline="") as f:
        for meta in csv.DictReader(f):
            if meta["policy"] != "pass_veto":
                continue
            panel, case, arm = (meta[k] for k in ("panel", "case", "arm"))
            width = int(meta["mode"].split("_")[0][1:])
            rows = groups.pop(((panel, case, width), arm), [])
            assert len(rows) == int(meta["matched"])
            stats = summary(rows)
            if rows:
                for field, old in zip(("votes", "near", "pass4", "kept"),
                                      ("votes", "near_copies", "pass4_count", "accepted")):
                    assert stats[field] == int(meta[old])
            base = dict(panel="G2_old_"+panel, arm=arm, reference="early", policy="all",
                        n=int(meta["n"]), status="REPLAYED" if rows else "NO_SIX", case=case,
                        width=width, matched=len(rows))
            records.append(dict(base, **stats))
            if panel == "holdout" and "visible2" in stats:
                for flag in (True, False):
                    sub = [r for r in rows if r["kept"] == flag]
                    if sub:
                        records.append(dict(base, policy="kept" if flag else "blocked",
                                            n=len(sub), matched=len(sub), **summary(sub)))
    assert not groups and sum(r["matched"] for r in records if r["policy"] == "all") == 1418*5
    print("REPLAY", len(records), save(dest, dict(rows=records, seconds=time.perf_counter()-t)))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
