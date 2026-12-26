"""Self-contained synthetic result checks plus optional exhaustive geometry tests."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
from blind import ROOT, sources, digest
from score import PIN
from rules import Matched
from geometry import require, safe, validate, Paths
from portable import frontier
from proxy import scene, perturb
from rules import Pool
from proof import exhaustive, examples


def sampling():
    """Check the conditional mass and every valid completion on small pools."""
    rng = random.Random(31583)
    tested = 0
    for _ in range(60):
        old = {13, 41, 70, 107, 153, 209}
        cells = {j: sorted(rng.sample(sorted(set(range(j*60+2, j*60+58))-old), j+1)) for j in range(4)}
        pool = SimpleNamespace(n=240, d=old, cells=cells,
                               q=set().union(*map(set, cells.values())),
                               raw=[rng.random() for _ in range(240)])
        require(not pool.d & pool.q, "fixture overlap")
        for r in range(1, 4):
            drop = set(rng.sample(sorted(pool.d), r))
            keep = pool.d-drop
            weights = {}
            for chosen in combinations(cells, r):
                for t in product(*(cells[c] for c in chosen)):
                    if safe(240, pool.d, keep.union(t)):
                        weights[t] = 1/math.prod(len(cells[c]) for c in chosen)
            if not weights:
                continue
            m = Matched(pool, keep.union(next(iter(weights))))
            mass = sum(weights.values())
            require(math.isclose(m.acceptance, mass/math.comb(4, r)), "random mass")
            def replay(state, path, prob):
                if state[1] == 0:
                    require(math.isclose(prob, weights.pop(path)/mass), "conditional probability")
                    return
                options = m.steps[state]
                prior = 0
                for cumulative, t, next_state in options:
                    replay(next_state, path if t is None else path+(t,),
                           prob*(cumulative-prior)/options[-1][0])
                    prior = cumulative
            value = lambda q: sum(pool.raw[x] for x in q)
            require(math.isclose(value(set(m.raw)-keep), max(map(value, weights))), "paired RAW")
            replay((0, r, 0), (), 1.)
            require(not weights, "missing support")
            tested += 1
    return tested


def tables(out):
    def load(f):
        with (out/f).open() as stream:
            return list(csv.DictReader(stream))
    require(digest((ROOT/"results/sealed.json").read_bytes()) == PIN, "seal")
    cfg = json.loads((ROOT/"config.json").read_bytes())
    require(json.loads((ROOT/"results/sealed.json").read_bytes())["inputs"] == sources(), "frozen rules")
    counts = Counter()
    for prefix in ("", "posthoc_"):
        masks = load(prefix+"events.csv")
        old = load("events.csv")
        require(len(masks) == len(old) == 152, "synthetic events")
        eligible = list(masks[0])[3 if prefix else 5:]
        groups = defaultdict(Counter)
        cases = set()
        for row in load(prefix+"files.csv" if prefix else "by_file.csv"):
            c, arm, case = row["condition"], row["arm"], row["case"]
            require((c, arm, case) not in cases, "file repeat")
            cases.add((c, arm, case))
            vals = {k: int(v) for k, v in row.items() if k not in ("arm", "case", "condition", "random_net")}
            require(vals["lost_l"] == 0 and vals["long"]+vals["short"]+vals["normal"]+vals["dup"] ==
                    vals["kept"]+vals["moved"] == vals["K"], "accounting")
            require((vals["moved"] == 4 and vals["removed"] == 0) if arm.startswith("PLUS_")
                    else vals["removed"] == vals["moved"] <= 4, "budget")
            if c == "base" and arm in eligible:
                events = Counter()
                for b, hit in zip(old, masks, strict=True):
                    require((b["case"], b["event"]) == (hit["case"], hit["event"]), "event alignment")
                    if case != b["case"]:
                        continue
                    h, d = int(hit[arm]), int(b["D"])
                    kind = "s" if int(hit["length"]) <= 60 else "l"
                    events["new_"+kind] += int(h > d)
                    events["lost_"+kind] += int(h < d)
                    events["short" if kind == "s" else "long"] += h
                    if int(hit["length"]) == 1:
                        events["one"] += h
                require(all(v == vals[k] for k, v in events.items()), "identity summary")
            groups[c, arm].update(vals)
        summary = load(prefix+"summary.csv")
        require(len(summary) == len(groups) and len(cases) == 10*len(summary), "case count")
        for row in summary:
            agg = groups[row["condition"], row["arm"]]
            require(all(int(row[k]) == v for k, v in agg.items()), "total")
        counts["file_arms"] += len(cases)
    seen = set()
    for row in load("random_reps.csv"):
        key = row["condition"], row["arm"], row["rep"]
        require(key not in seen and int(row["K"]) == 147 and int(row["lost_l"]) == 0, "paired draw")
        seen.add(key)
    require(len(seen) == len(cfg["stress"])*len(cfg["matched"])*cfg["repeat"], "paired roster")
    counts["replicates"] = len(seen)
    return counts


def fast_check(out):
    cfg = json.loads((ROOT/"config.json").read_bytes())
    with (out/"frontier.csv").open() as f:
        rows = list(csv.DictReader(f))
    checked = 0
    for i, case in enumerate(cfg["cases"]):
        for cond in cfg["stress"]:
            u = Pool(perturb(scene(cfg, i)[0], cond), cfg)
            for pool, q in [("peaks", u.q), ("strong", {t for t in u.q if u.m[t] >= .99})]:
                ref = {int(r["changes"]): int(r["min_size"]) for r in rows
                       if r["case"] == case and r["condition"] == cond and r["pool"] == pool}
                require(frontier(u.n, u.d, u.p, q, None) == ref, "unlimited frontier")
                require(frontier(u.n, u.d, u.p, q) == {j: v for j, v in ref.items() if j <= 4}, "cap four")
                checked += 2
    rng = random.Random(4218435)
    for _ in range(1000):
        n, cell, length, cap = rng.randint(1, 150), rng.randint(1, 60), rng.randint(1, 80), rng.randint(0, 8)
        labels = [rng.randrange(4) for j in range(n)]
        d = {j for j, v in enumerate(labels) if v in (1, 2)}
        p = {j for j in d if labels[j] == 1}
        q = {j for j, v in enumerate(labels) if v == 3}
        ref = Paths(n, d, p, q, length, cell).capacity(cap)
        require(frontier(n, d, p, q, cap, length, cell) == {j: v[0] for j, v in ref.items()}, "deque")
        checked += 1
    return checked


def handover(out):
    from transfer import propose
    from score import Events
    cfg = json.loads((ROOT/"config.json").read_bytes())
    rows = {}
    for f in ("by_file.csv", "posthoc_files.csv"):
        with (out/f).open() as stream:
            for row in csv.DictReader(stream):
                rows[row["condition"], row["case"], row["arm"]] = row
    tested = 0
    for i, case in enumerate(cfg["cases"]):
        v, truth = scene(cfg, i)
        for cond in cfg["stress"]:
            sample = perturb(v, cond)
            arms, sizes = propose(*sample.visual, sample.old, sample.locks, sample.boxes)
            truth_check = Events(Pool(sample, cfg), truth)
            for arm, x in arms.items():
                expected = rows[cond, case, arm]
                got = truth_check.score(x)
                require(all(str(val) == expected[k] for k, val in got.items()), "transfer")
                require(got["moved"] <= sizes["patched_moves"], "capacity")
                tested += 1
    return tested


def rejection_tests():
    items = [[0, 62, 130, 188], [0, 20, 40], [0, 20, 40, 40], [20, 40, 62, 134],
             [0, 20, 40, 131], [0, 40, 70, 95]]
    for x in items:
        try:
            validate(200, {0, 20, 40, 62}, {0}, {70, 95, 130, 134, 188}, x)
        except ValueError:
            continue
        raise ValueError("unsafe change accepted")
    return len(items)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    cli.add_argument("--proof", action="store_true")
    args = cli.parse_args()
    print(dict(tables(args.out)), examples(), "negative tests", rejection_tests())
    print("exact conditional sampling checks", sampling())
    print("sliding frontier", fast_check(args.out))
    if args.proof:
        print(exhaustive())
        print("transfer file-arms", handover(args.out))
