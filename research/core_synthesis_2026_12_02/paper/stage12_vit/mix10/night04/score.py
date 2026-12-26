"""Regenerate or verify the frozen predictions, then open labels and check the public CSVs."""
import argparse
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, groupby, product
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind as b

RESULT = b.HERE/"results"


def save(name, rows, write):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = RESULT/name
    if write:
        path.write_bytes(out.getvalue().encode())
    else:
        assert path.read_bytes() == out.getvalue().encode(), path


def overlaps(event, box):
    return max(event[0], box[0]) < min(event[1], box[1])


def geometry(ws):
    assert len(ws) == len({s//60 for s, *_ in ws}) <= 4
    for s, c, f, _ in ws:
        assert s-2 >= 0 and s+2 < b.T and (s-2)//60 == (s+2)//60
        assert abs(c-s) <= 2 and abs(f-s) <= 2
        assert not any(overlaps((s-2, s+3), box) for box in b.BOX)


def hits(events, points):
    return {e for e in events if any(e[0] <= i < e[1] for i in points)}


def centers(ws, five=False):
    return [w[2 if five else 1] for w in ws]


def capacity(events, ws):
    # Maximum independent one-to-one matching by exhaustive optional choices.
    edges = [[None]+[e for e in events if overlaps(e, (s-2, s+3))] for s, *_ in ws]
    return max(len(set(choice)-{None}) for choice in product(*edges))


def truth(m, v):
    pos = {j for p, n in b.injected(m, v) for j in range(p, p+n)}
    all_events = set()
    for _, run in groupby(enumerate(sorted(pos)), lambda pair: pair[1]-pair[0]):
        ix = [i for _, i in run]
        all_events.add((ix[0], ix[-1]+1))
    keep = {e for e in all_events if not any(overlaps(e, box) for box in b.BOX)}
    assert len(all_events-keep) == (3 if v >= 2 else 0)
    return pos, all_events, keep


def score(d, truth_set, arm, n, tau):
    pos, events, uncovered = truth_set
    short = {e for e in uncovered if e[1]-e[0] <= 60}
    single = {e for e in short if e[1]-e[0] == 1}
    long = uncovered-short
    pool = arm.split("_")[0] if arm not in ("D", "FIVE", "E2_FIXED") else "E"
    ws, base, prefix = d[pool][:n], d["E"][:2], d["E"][:n]
    geometry(ws)
    x, old, eq = centers(ws, arm == "FIVE"), centers(base), centers(prefix)
    assert len(set(x) | set(b.D)) == n+len(b.D)
    retained = hits(events, b.D)
    assert retained <= hits(events, list(b.D)+x)
    h, ref, pre = [hits(uncovered, points) for points in (x, old, eq)]
    aux = hits(short, centers(d["A"]))
    lost = (ref-h) & short
    windows = [set(range(s-2, s+3)) for s, *_ in ws]
    normal = len(set(x)-pos)
    n5 = sum(len(w-pos) for w in windows)
    out = dict(files=1, d_short=sum(e[1]-e[0] <= 60 for e in retained),
               d_long=sum(e[1]-e[0] > 60 for e in retained), d_lost=0,
               sent=n, active=int(n > 0), normal=normal, empty=sum(not w & pos for w in windows),
               normal5=n5, up=int(normal > len(set(old)-pos)), eq_normal=len(set(eq)-pos),
               eq_normal5=sum(5-len(pos & set(range(s-2, s+3))) for s, *_ in prefix),
               touch=len(hits(short, set().union(*windows))), cap=capacity(short, ws),
               e_unique=len((ref & short)-aux), lost_unique=len(lost-aux))
    for j in range(5):
        out[f"q{j}"] = int(n == j)
    for name, eligible in (("s", short), ("i", single), ("l", long)):
        out.update({name+"_den": len(eligible), name: len(h & eligible),
                    "gain_"+name: len((h-ref) & eligible), "lost_"+name: len((ref-h) & eligible),
                    "eq_"+name: len(pre & eligible), "eq_gain_"+name: len((h-pre) & eligible),
                    "eq_lost_"+name: len((pre-h) & eligible)})
    assert out["s"] <= out["cap"] <= min(n, out["touch"])
    out.update(cell=0, gate=0, budget=0, other=0)
    if pool == "U":
        reps = hits(short, centers(d["U"]))
        admitted = d["U"] if arm != "U_GATE" else [w for w in d["U"] if w[3] > tau["U"]]
        passed = hits(short, centers(admitted))
        assert (h & short) <= passed <= reps
        out.update(cell=len(lost-reps), gate=len((lost & reps)-passed), budget=len(lost & passed))
    else:
        out["other"] = len(lost)
    assert sum(out[j] for j in ("cell", "gate", "budget", "other")) == len(lost)
    return out


def oracle(cases, truth_sets):
    """Multiple-choice DP. Exactly 2N windows, fixed centers, at most one per cell."""
    rows = []
    for name in ("U_RAW", "U", "E", "I4"):
        opts = []
        for k, d in cases.items():
            pos, _, unc = truth_sets[k]
            short = {e for e in unc if e[1]-e[0] <= 60}
            old = centers(d["E"][:2])
            oldhits = hits(unc, old)
            pool = d["E"][:2]+d["A"] if name == "U_RAW" else d[name]
            choices = []
            for j in range(5):
                for q in combinations(pool, j):
                    if len({s//60 for s, *_ in q}) != j:
                        continue
                    h = hits(unc, centers(q))
                    choices.append((j, len(h & short), oldhits <= h,
                                    len(set(centers(q))-pos) <= len(set(old)-pos)))
            opts.append(choices)
        for mode in ("free", "keep", "keep_cost"):
            dp = {0: 0}
            fixed = 0
            for choices in opts:
                best = {}
                for j, s, preserve, cost in choices:
                    if mode != "free" and not preserve or mode == "keep_cost" and not cost:
                        continue
                    best[j] = max(s, best.get(j, -1))
                if fixed is not None:
                    fixed = fixed+best[2] if 2 in best else None
                new = {}
                for n, prev in dp.items():
                    for j, s in best.items():
                        if n+j <= 2*len(cases):
                            new[n+j] = max(new.get(n+j, -1), prev+s)
                dp = new
            rows.append(dict(pool=name, mode=mode, fixed=fixed, exact=dp.get(2*len(cases)),
                             at_most=max(dp.values(), default=None)))
    return rows


def run(data, write):
    assert b.seal(data) == json.loads((RESULT/"seal.json").read_bytes())
    cases, design, tau, _ = data
    truth_sets = {k: truth(*pair) for k, pair in design.items()}
    summary, strata, stress, clean = [], [], [], []
    grouped = defaultdict(list)
    qhist = defaultdict(set)
    primary = {}
    # Same file, arm and quota imply the identical prefix in every batch.
    @lru_cache(None)
    def measure(key, arm, n):
        return score(cases[key], truth_sets[key], arm, n, tau)

    parts = dict(b.batches(design))
    for split, arm, out in b.decisions(cases, design, tau):
        a = Counter()
        sub = defaultdict(Counter)
        assert len(out) == len(cases)
        for k, ws in out.items():
            m, v = design[k]
            metrics = measure(k, arm, len(ws))
            a.update(metrics)
            if split == "all":
                sub[b.KINDS[v]].update(metrics)
                if v in (4, 5):
                    p = b.injected(m, v)[3][0]
                    sub["pair_" + ("same" if p//60 == (p+9)//60 else "cross")].update(metrics)
            if split.startswith("r"):
                qhist[arm, k].add(len(ws))
        assert a["d_short"] == a["d_long"] == 800
        assert a["s_den"] == 1200 and a["i_den"] == 600 and a["l_den"] == 200
        if split == "all":
            primary[arm] = out
            summary.append(dict(arm=arm, **a))
            strata.extend(dict(arm=arm, group=g, **z) for g, z in sorted(sub.items()))
        if split == "variant":
            for v in range(2):
                groups = [ks for ks in parts[split] if design[ks[0]][1] == v]
                assert all(design[k][1] == v for ks in groups for k in ks)
                clean.append(dict(arm=arm, variant=b.KINDS[v], batches=len(groups),
                                  silent=sum(not any(out[k] for k in ks) for ks in groups),
                                  active=sum(bool(out[k]) for ks in groups for k in ks),
                                  sent=sum(len(out[k]) for ks in groups for k in ks)))
        z = {j: a[j] for j in ("sent", "active", "s", "gain_s", "lost_s", "lost_unique",
                                "i", "l", "lost_l", "normal", "normal5", "up", "budget")}
        z["changed"] = sum(ws != primary[arm][k] for k, ws in out.items())
        baseline = summary[1] if len(summary) > 1 else None
        z["pass_rule"] = int(bool(baseline) and a["s"] > baseline["s"] and
                             not a["lost_s"] and not a["lost_l"] and
                             all(a[j] <= baseline[j] for j in ("normal", "normal5")))
        if split.startswith("r"):
            grouped[arm].append(z)
        else:
            stress.append(dict(arm=arm, split=split, **z))
    for arm, samples in grouped.items():
        assert len(samples) == 100
        for label, fn in (("min", min), ("avg", mean), ("max", max)):
            stress.append(dict(arm=arm, split="random_"+label,
                               **{k: fn(z[k] for z in samples) for k in samples[0]}))
    for row in summary:
        arm = row["arm"]
        row["unstable"] = sum(len(qhist[arm, k]) > 1 for k in cases)
        row["random_safe"] = sum(not (z["lost_s"] or z["lost_l"]) for z in grouped[arm])
    for path, rows in (("main", summary), ("strata", strata), ("stress", stress),
                       ("normal", clean), ("oracle", oracle(cases, truth_sets))):
        save(path+".csv", rows, write)
    print("OK: seal, 100 mothers, 103 partitions, 11 arms, six output files including seal")


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="optional local prediction cache verified against seal")
    parser.add_argument("--write", action="store_true", help="write aggregate CSVs instead of checking")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Assertions required")
    run(json.loads(args.cache.read_bytes()) if args.cache else b.make(), args.write)
