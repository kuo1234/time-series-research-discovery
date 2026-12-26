"""Score sealed synthetic decisions. Do not import or call this from the selector."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path

from synthetic import N, REPS, ROOT, SCENES, SEED, digest, fixture, version


def write(folder, name, rows):
    with (folder/name).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bitset(points):
    bits = 0
    for p in points:
        a, b = max(0, p-60), min(p, N-61)
        bits |= ((1 << (b-a+1))-1) << a
    return bits


def evaluate(scene, index, pred):
    (maps, boxes, old, p0), events = fixture(index, scene)
    assert old == pred["old"] and p0 == pred["locks"]
    old, p0 = set(old), set(p0)
    ids = [-1]*N
    for j, (a, b) in enumerate(events):
        ids[a:b] = [j]*(b-a)
    hits = lambda pts: {ids[p] for p in pts}-{-1}
    normal = lambda pts: sum(ids[p] < 0 for p in pts)
    short = {j for j, (a, b) in enumerate(events) if b-a <= 60}
    single = {j for j, (a, b) in enumerate(events) if b-a == 1}
    prior, mask = hits(old), bitset(old)
    feasible = {r: [set(drop) for drop in combinations(old-p0, r)
                    if mask & ~bitset(old-set(drop)) == 0] for r in (0, 1, 2)}

    def score(windows, take, drop, fixed):
        keep = old-set(drop)
        assert len(windows) == len(take) == len(set(take)) == len({t//60 for t in windows})
        assert all(2 <= t % 60 <= 57 and abs(t-u) <= 2 and
                   not any(t+2 >= a and t-2 < b for a, b in boxes) for t, u in zip(windows, take))
        assert (len(drop) == len(take) if fixed else not drop) and set(drop) <= old-p0
        assert mask & ~bitset(keep) == 0 and not set(take) & old
        x = keep | set(take)
        h = hits(x)
        gained, lost = h-prior, prior-h
        assert lost <= short
        touches = [hits(range(t-2, t+3)) for t in windows]
        added = len(gained & short)
        assert len(x) == len(old)+(0 if fixed else len(take))
        row = Counter(files=1, active=int(bool(windows)), moves=len(windows), K=len(x),
                      gain_s=added, gain_i=len(gained & single), gain_l=len(gained-short),
                      lost_s=len(lost), lost_i=len(lost & single), lost_l=0,
                      net=added-len(lost), normal_in=normal(take), dn=normal(x)-normal(old),
                      up=int(normal(x) > normal(old)), empty=sum(not a for a in touches),
                      normal5=sum(normal(range(t-2, t+3)) for t in windows),
                      touch_s=len((set().union(*touches)-prior) & short),
                      pair=int(scene == "dense" and added == 2),
                      wins=int(added > len(lost)), losses=int(len(lost) > added))
        if fixed:
            options = [old-z | set(take) for z in feasible[len(drop)]]
            row["min_loss"] = min(len(prior-hits(v)) for v in options)
            row["infeasible_clean"] = int(not any(prior <= hits(v) and normal(v) <= normal(old)
                                                  for v in options))
            row["at_risk"] = sum(1 for v in drop if ids[v] in short and ids[v] not in hits(old-{v}))
        return row, gained

    arms = pred["arms"]
    scores = {k: score(*val, k.startswith("K_")) for k, val in arms.items()}
    compares = {}
    for k in ("1", "2"):
        ask, actual = scores["ASK"+k]
        full, base = scores["EDGE"+k]
        quota, other = scores["QUOTA"+k]
        assert actual <= base and ask["moves"] == quota["moves"]
        w, t, _ = arms["EDGE"+k]
        opts = [score([w[j] for j in sel], [t[j] for j in sel], [], False)[0]
                for sel in combinations(range(len(w)), ask["moves"])]
        # Only k=2, accepted=1 has more than one possible subset.
        def mean(field):
            return sum(z[field] for z in opts)/len(opts)
        compares[k] = Counter(files=1, tied_quota=int(len(opts) == 1),
                              informative=int(len(opts) > 1), kept=ask["moves"],
                              rejected=full["moves"]-ask["moves"], lost_vs_full_s=len((base-actual) & short),
                              lost_vs_full_i=len((base-actual) & single), lost_vs_full_l=len((base-actual)-short),
                              saved_centers=full["normal_in"]-ask["normal_in"],
                              saved_empty=full["empty"]-ask["empty"], saved5=full["normal5"]-ask["normal5"],
                              vs_prefix_s=ask["gain_s"]-quota["gain_s"], vs_prefix_normal=ask["normal_in"]-quota["normal_in"],
                              vs_prefix5=ask["normal5"]-quota["normal5"], unique=len((actual-other) & short),
                              missing=len((other-actual) & short), vs_random_s=ask["gain_s"]-mean("gain_s"),
                              vs_random_normal=ask["normal_in"]-mean("normal_in"),
                              vs_random5=ask["normal5"]-mean("normal5"))
    return {k: v[0] for k, v in scores.items()}, compares


def run(folder, dest):
    assert (folder/"seal.json").read_bytes() == (ROOT/"results/seal.json").read_bytes()
    seal = json.loads((folder/"seal.json").read_bytes())
    buf = gzip.decompress((folder/"predictions.gz").read_bytes())
    assert seal["files"] == version() and seal["prediction"] == digest(buf)
    assert len(buf.splitlines()) == REPS and seal["seed"] == SEED
    totals, paired = defaultdict(Counter), defaultdict(Counter)
    for i, line in enumerate(buf.splitlines()):
        predictions = json.loads(line)
        assert set(predictions) == set(SCENES) and predictions["one"] == predictions["twin"]
        for scene, pred in predictions.items():
            scores, comparisons = evaluate(scene, i, pred)
            for arm, row in scores.items():
                totals[scene, arm].update(row)
            for k, row in comparisons.items():
                paired[scene, k].update(row)
    for fixed, name in [(False, "synthetic_added.csv"), (True, "synthetic_fixed.csv")]:
        rows = [dict(scene=s, arm=a, **r) for (s, a), r in sorted(totals.items())
                if a.startswith("K_") == fixed]
        assert all(r["files"] == REPS and r["lost_l"] == 0 for r in rows)
        write(dest, name, rows)
    write(dest, "synthetic_paired.csv", [dict(scene=s, cap=k, **r) for (s, k), r in sorted(paired.items())])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks required")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.folder, args.dest)
