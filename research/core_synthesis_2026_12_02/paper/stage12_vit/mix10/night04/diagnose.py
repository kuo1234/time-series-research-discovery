"""Post-opening stress tests. Never part of the prediction seal."""
import argparse
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score
from score import b, centers, hits


def broad(maps, exterior):
    # Count sustained spatial evidence, independent of the synthetic event list.
    zs = list(map(median, zip(*(b.scale(x) for x in maps[1:]))))
    high = [z > 1.5 for z in zs]
    return max(sum(high[i:i+60]) for i in range(0, b.T-59, 10)
               if not exterior or not any(score.overlaps((i, i+60), box) for box in b.BOX)) >= 40


def policy(cases, tau, flags, prefer, lock, gate):
    outputs = {}
    unassigned = []
    for key, d in cases.items():
        if lock and flags[key]:
            outputs[key] = d["E"][:2]
            continue
        outputs[key] = []
        rows = d["U"]
        if prefer:
            rows = b.top(d["E"][:2]+d["A"], 4)
        for j, w in enumerate(rows):
            if not gate or w[3] > tau["U"]:
                unassigned.append((-w[3], key, j, w))
    remaining = 2*len(cases)-sum(map(len, outputs.values()))
    for _, key, j, w in sorted(unassigned)[:remaining]:
        outputs[key].append(w)
    return outputs


def long_risk(old, new):
    # Is there ANY 61-point interval outside all boxes containing a removed
    # center and no surviving/new center? A long witness can be shrunk to 61.
    blockers = {-1, b.T, *new}
    for lo, hi in b.BOX:
        blockers.update((lo, hi-1))
    for c in set(old)-set(new):
        lo = max(p for p in blockers if p < c)
        hi = min(p for p in blockers if p > c)
        if hi-lo-1 >= 61:
            return True
    return False


def evaluate(cases, facts, chosen, flags, base):
    totals = Counter()
    for key, rows in chosen.items():
        score.geometry(rows)
        pos, events, outside = facts[key]
        old, new = centers(base[key]), centers(rows)
        prev, now = hits(outside, old), hits(outside, new)
        short = {e for e in outside if e[1]-e[0] <= 60}
        long = outside-short
        risk = long_risk(old, new)
        assert not ((prev-now) & long) or risk
        totals.update(dict(sent=len(rows), locked=len(rows) if flags[key] else 0,
                           changed_files=int(set(new) != set(old)), risk_long=int(risk),
                           removed_centers=len(set(old)-set(new)),
                           normal=len(set(new)-pos), up=int(len(set(new)-pos) > len(set(old)-pos)),
                           normal5=sum(5-len(set(range(s-2, s+3)) & pos) for s, *_ in rows),
                           spill=sum(any(a <= c < z for a, z in events-outside) for c in new),
                           duplicate=len(set(new) & pos)-len(hits(events, new)),
                           short=len(now & short), gain_s=len((now-prev) & short),
                           lost_s=len((prev-now) & short), long=len(now & long),
                           lost_l=len((prev-now) & long)))
    assert totals["sent"] <= 2000
    return dict(totals)


def run(data, write):
    assert b.seal(data) == json.loads((score.RESULT/"seal.json").read_text())
    cases, design, tau, _ = data
    flags, exterior = {}, {}
    for k, (m, v) in design.items():
        maps = b.render(94132000+m, m, v)[0]
        flags[k], exterior[k] = broad(maps, False), broad(maps, True)
    base = {k: d["E"][:2] for k, d in cases.items()}
    facts = {k: score.truth(*pair) for k, pair in design.items()}
    runs = {"E2": base}
    for gate in (False, True):
        for prefer, lock, name in [(False, False, "U"), (True, False, "PRIOR"),
                                    (False, True, "BROAD"), (True, True, "BOTH")]:
            runs[name+("_GATE" if gate else "_FULL")] = policy(cases, tau, flags, prefer, lock, gate)
        for prefer, name in [(False, "OUT"), (True, "OUT_PRIOR")]:
            runs[name+("_GATE" if gate else "_FULL")] = policy(cases, tau, exterior, prefer, True, gate)
    rows = []
    for arm, out in runs.items():
        if arm.startswith("U_"):
            assert out == b.allocate(cases, sorted(cases), arm, tau)
        applied = flags if arm.startswith(("BROAD", "BOTH")) else dict.fromkeys(flags, False)
        if arm.startswith("OUT"):
            applied = exterior
        long_locked = sum(applied[k] and any(e[1]-e[0] > 60 for e in facts[k][2]) for k in facts)
        rows.append(dict(arm=arm, long_locked=long_locked, **evaluate(cases, facts, out, applied, base)))
    score.save("post.csv", rows, write)
    # Under independent continuous common null scores, threshold = tenth largest
    # of 99. >=17/100 exceed it iff >=17 of the top 26 pooled scores are test.
    print("Pr[>=17/100 clean triggers, random calibration, no ties]",
          sum(comb(100, j)*comb(99, 26-j) for j in range(17, 27))/comb(199, 26))
    print("OK: post-opening ablations, full-cohort only")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(json.loads(args.cache.read_bytes()) if args.cache else b.make(), args.write)
