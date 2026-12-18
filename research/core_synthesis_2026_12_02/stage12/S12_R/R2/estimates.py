"""Paired group resampling of the fixed, out-of-group predictions."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
G2 = "G7f61bb3c10e6"
ARMS = ["G120/mean", "G120/max", "G60/mean", "G60/max"]


def sample(rows, unit):
    counts = Counter(r[unit] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    order = sorted(groups)
    weights = np.array([sum(1/counts[r[unit]] for r in groups[g]) for g in order])
    if unit == "group":
        weights[:] = 1
    draw = np.random.default_rng(202712161000).integers(len(order), size=(10000, len(order)))
    return groups, order, weights, draw, counts


def estimate(rows, unit, value, base):
    groups, order, weights, draw, counts = sample(rows, unit)
    def avg(g, scores):
        return np.average([value(scores[r["id"]]) for r in groups[g]],
                          weights=[1/counts[r[unit]] for r in groups[g]])
    lookup = {r["id"]: r for r in rows}
    ref = np.array([avg(g, base) for g in order])
    diff = np.array([avg(g, lookup) for g in order])-ref
    draws = (diff*weights)[draw].sum(axis=1)/weights[draw].sum(axis=1)
    lo, hi = np.quantile(draws, [.025,.975])
    return dict(n=len(rows), groups=len(order), sha=len({r["sha"] for r in rows}),
                base=np.average(ref, weights=weights), delta=np.average(diff, weights=weights),
                lo=lo, hi=hi)


def generate():
    with (ROOT/"series.csv").open() as f:
        data = list(csv.DictReader(f))
    base = {r["id"]: r for r in data if r["system"] == "B0"}
    arms = ARMS[:2] if len(data)==1677 else ARMS
    assert len(data) == 559*(1+len(arms)) and len(base) == 559
    assert len({r["group"] for r in base.values()}) == 226
    assert len({(r["sha"], r["group"]) for r in base.values()}) == len({r["sha"] for r in base.values()})
    for arm in arms:
        allrows = [r for r in data if r["system"] == arm]
        assert len(allrows) == len(base) and {r["id"] for r in allrows} == set(base)
        for pool in ("E0", "ALL", "E1"):
            poolrows = [r for r in allrows if pool == "ALL" or pool == "E"+r["E"]]
            regular = [r for r in poolrows if int(r["events"])]
            if pool == "E0":
                assert len(regular) == 449 and len({r["group"] for r in regular}) == 216
            subsets = dict(group=regular, id=regular, sha=regular,
                           no_g2=[r for r in regular if r["group"] != G2])
            for st in sorted({r["stratum"] for r in regular}):
                subsets[st] = [r for r in regular if r["stratum"] == st]
            for name, subset in subsets.items():
                unit = name if name in ("sha","id") else "group"
                for metric in ("recall", "AUC-PR", "VUS-PR"):
                    def value(r):
                        return 100*int(r["hits"])/int(r["events"]) if metric=="recall" else float(r[metric])
                    yield dict(pool=pool, arm=arm, subset=name, metric=metric,
                               **estimate(subset, unit, value, base))
            for name in ("short","medium","long"):
                subset = [r for r in regular if int(r[name])]
                if subset:
                    yield dict(pool=pool, arm=arm, subset=name, metric="recall",
                               **estimate(subset, "group", lambda r: 100*int(r[name+"_hits"])/int(r[name]), base))
            for metric, num, den, scale in [("late","late","events",100), ("cost","views","T",1000),
                                             ("p99","false","normal",100)]:
                subset = [r for r in poolrows if int(r[den])]
                yield dict(pool=pool, arm=arm, subset="group", metric=metric,
                           **estimate(subset, "group", lambda r: scale*int(r[num])/int(r[den]), base))


if __name__ == "__main__":
    out = list(generate())
    with (ROOT/"estimates.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)
