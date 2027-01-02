"""Locked synthetic scoring only. No image model, training or real input."""
from collections import Counter
import hashlib
import json
from statistics import median
import sys
from pathlib import Path

from launch import SEEDS, gpu15, read, code
import boxes15
import numpy as np

NEG = ("regular", "late", "period83", "seam", "background", "noise")
POS = ("single", "changed", "pair", "step", "mixed")
REPEAT = ("regular", "late", "period83", "changed")
MAIN = tuple(("single", k) for k in REPEAT[:3]) + (("changed", "regular"),)
PAIRS = MAIN + tuple((k, j) for k in ("single", "pair", "step", "mixed") for j in NEG[3:])
DIST = boxes15.ARMS[:5]
ST = np.arange(96)*60
POOL = boxes15.candidates(ST, 48, 5760, [])


def stop(d):
    # pick() stops on the first insufficient third. Its comparison count identifies it.
    hs = min(7, d["col"])+min(7, 14-d["col"])+1
    possible = (16*hs*np.cumsum(list(map(len, POOL)))).tolist()
    last = possible.index(d["flank_pairs"])+1
    if d["reason"] == "matched":
        assert last == 3
        return 0
    return last


def veto(d):
    if d["reason"] != "matched":
        return False
    a, b = [np.asarray(d["central"][k]).reshape(3, 2).min(1) for k in ("CROSS", "MISPAIR")]
    return bool((a < b).all() and median(a) <= .5*median(b))


def pair(a, b):
    return ["abstain" if x is None or y is None else "win" if x > y else "tie" if x == y
            else "loss" for x, y in zip(a, b, strict=True)]


def interval(values):
    # Adjacent entries always come from the two signs of one seed.
    m = np.asarray(values, dtype=float).reshape(-1, 2).mean(1)
    ix = np.random.default_rng(15).integers(len(m), size=(10000, len(m)))
    return tuple(np.percentile(m[ix].mean(1), [2.5, 97.5]).tolist())


def donors(d, arm):
    for r in d["plan"]:
        if arm in ("RANDOM", "EARLY"):
            yield tuple(r[arm.lower()])
        else:
            yield r["miss" if arm == "MISPAIR" else "j"], 0 if arm == "SAME" else r["h"]


def visibility(d, mask):
    if mask is None or d["reason"] != "matched":
        return {}
    def seen(j, h):
        start = 60*j+4*(d["col"]+h)
        return bool(mask[start:start+4].any())
    return {k: [seen(*ref) for ref in donors(d, k)] for k in DIST}


def inspect(d, p, mask, visible):
    assert d["view"] == 48 and d["col"] == p%60//4
    assert d["reason"] in ("matched", "phase_or_quality") and d["flank_pairs"] > 0
    if d["reason"] != "matched":
        assert not d["plan"] and visible is None and "scores" not in d
        return
    assert len(d["plan"]) == 6
    for k in DIST:
        refs = list(donors(d, k))
        assert len(set(j for j, h in refs)) == 6
        assert all(j in POOL[s//2] and abs(h) <= 7 and 0 <= d["col"]+h < 15
                   for s, (j, h) in enumerate(refs))
        vals = d["central"][k]
        assert len(vals) == 6 and all(0 <= x <= 2 for x in vals)
        assert median([min(vals[i:i+2]) for i in (0, 2, 4)]) == d["scores"][k]
    assert {r["j"] for r in d["plan"]}.isdisjoint(r["miss"] for r in d["plan"])
    assert gpu15.visibility(ST, p, mask, d) == visible
    if visible:
        assert all(visibility(d, mask)[k] == v for k, v in visible.items())
    assert veto(d) == bool(boxes15.veto([dict(d, a=0, b=1, height=1.),
                                        dict(reason="fixed", a=1, b=100)], 100))


def load(work, panel, done_pin):
    root = work/panel
    done = read(work/(panel+".done"), done_pin)
    start = read(work/(panel+".start"), done["start_pin"])
    seal = read(root/"sealed.json", done["seal"])
    pins = seal["files"].copy()
    cfg = read(root/"freeze.json", pins.pop("freeze.json"))
    assert cfg == dict(code=code(), pins=gpu15.PINS, seeds=SEEDS[panel])
    assert start["start"] == done["start"] < done["end"] and start["panel"] == panel
    assert start["config"]["prototype"] == code()
    groups = {(bg, case): [] for bg in (60, 83) for case in NEG+POS}
    distinct = set()
    equal = 0
    for seed in SEEDS[panel]:
        for sign in (-1, 1):
            queries = {}
            for bg, case, z, p, mask in gpu15.panel(seed, sign):
                name = f"{seed}_{sign}_{bg}_{case}.json"
                obj = read(root/name, pins.pop(name))
                assert (obj["seed"], obj["sign"], obj["period"], obj["case"]) == (seed, sign, bg, case)
                grid = z.astype("<f4").reshape(96, 60)
                distinct.update(hashlib.sha256(x).digest() for x in grid)
                if case in ("single", *REPEAT):
                    assert queries.setdefault(bg, grid[p//60].tobytes()) == grid[p//60].tobytes()
                    equal += case != "single"
                d = obj["result"]
                inspect(d, p, mask, obj["visible"])
                groups[bg, case].append((d, mask))
    n = len(SEEDS[panel])*44
    assert not pins and equal == len(SEEDS[panel])*16 and seal["images"] == n*192
    rows = [d for group in groups.values() for d, _ in group]
    valid = sum(d["reason"] == "matched" for d in rows)
    return groups, dict(panel=panel, arm="G1", reference="reverse", policy="two_orders", n=n,
                        status="PASS", matched=valid, images=n*192, renders=n*192, padding=0,
                        distinct_windows=len(distinct), query_pairs=equal, failures=0, replay_diff=0,
                        flank_pairs=2*sum(d["flank_pairs"] for d in rows), central_pairs=valid*60,
                        seconds=done["seconds"], peak_bytes=seal["peak"], start=done["start"],
                        end=done["end"], lock=start["lock"] or "NA", freeze=seal["files"]["freeze.json"],
                        seal=done["seal"], done=done_pin)


def rate(flags):
    low, high = interval(flags)
    return dict(rate=sum(flags)/len(flags), low=low, high=high)


def status(passed):
    return "PASS" if passed else "FAIL"


def summarize(panel, groups):
    test = panel == "holdout"
    for bg in (60, 83):
        values = {case: [d for d, _ in groups[bg, case]] for case in NEG+POS}
        n = len(values["single"])
        base = dict(panel=panel, bg=bg, n=n, status="DIAGNOSTIC")
        for case, decisions in values.items():
            matched = [d for d in decisions if d["reason"] == "matched"]
            m = len(matched)
            valid = [d["reason"] == "matched" for d in decisions]
            assert len(valid) == n
            flags = [veto(d) for d in decisions]
            failure = Counter(map(stop, decisions))
            passes = 10*sum(flags) >= 9*n if case in NEG else 10*sum(flags) <= n
            strict = sum(all(min(d["central"]["CROSS"][s:s+2]) < min(d["central"]["MISPAIR"][s:s+2])
                             for s in (0, 2, 4)) for d in matched)
            half = sum(d["scores"]["CROSS"] <= .5*d["scores"]["MISPAIR"] for d in matched)
            yield dict(base, case=case, arm="CROSS", reference="MISPAIR", policy="downgrade",
                       target="reject" if case in NEG else "retain", matched=m, abstain=n-m,
                       valid_rate=m/n, valid_low=interval(valid)[0], valid_high=interval(valid)[1],
                       strict=strict, half=half, dropped=sum(flags), matched_rate=sum(flags)/m if m else "NA",
                       stop1=failure[1], stop2=failure[2], stop3=failure[3],
                       flank_pairs=sum(d["flank_pairs"] for d in decisions),
                       valid_gate=status(10*m >= 9*n) if test else "DIAGNOSTIC",
                       status=status(passes) if test else "DIAGNOSTIC", **rate(flags))
            if case not in REPEAT:
                continue
            seen = [visibility(d, mask) for d, mask in groups[bg, case]]
            v = {}
            for k in DIST:
                marks = [r[k] for r in seen if r]
                segs = [sum(any(x[s:s+2]) for s in (0, 2, 4)) for x in marks]
                v[k] = [bool(r) and sum(any(r[k][s:s+2]) for s in (0, 2, 4)) >= 2 for r in seen]
                a, b = MAIN[REPEAT.index(case)]
                outcomes = pair(*[[d.get("scores", {}).get(k) for d in values[c]] for c in (a, b)])
                win_seen = sum(o == "win" and yes for o, yes in zip(outcomes, v[k]))
                miss_seen = sum(o == "abstain" and yes for o, yes in zip(outcomes, v[k]))
                refs = [(d, j, h, mask) for d, mask in groups[bg, case] for j, h in donors(d, k)]
                present = sum(mask[j*60:(j+1)*60].any() for d, j, h, mask in refs)
                total = sum(map(sum, marks))
                yield dict(base, arm=k, reference="injection", policy="visibility", case=case,
                           matched=m, abstain=n-m, donors=6*m, visible=total, off_column=int(present)-total,
                           absent=6*m-int(present), same_col=sum(h == 0 for d, j, h, mask in refs),
                           edge=sum(d["col"]+h in (0, 14) for d, j, h, mask in refs),
                           visible2=sum(sum(r) >= 2 for r in marks), segments2=sum(v[k]),
                           win_seen=win_seen, missing_seen=miss_seen,
                           **{f"segments_{i}": segs.count(i) for i in range(4)}, **rate(v[k]))
                for idx in range(3):
                    s = slice(2*idx, 2*idx+2)
                    for count in range(3):
                        data = [(x[s], d["central"][k][s]) for x, d in zip(marks, matched, strict=True)
                                if sum(x[s]) == count]
                        hits = [y for x, ds in data for y, a in zip(ds, x) if a]
                        misses = [y for x, ds in data for y, a in zip(ds, x) if not a]
                        yield dict(base, case=case, arm=k, reference="injection", policy="third",
                                   n=len(data), third=idx+1, seen=count, hit_sum=sum(hits),
                                   miss_sum=sum(misses), nearest_sum=sum(min(ds) for x, ds in data))
            if bg == 83 and case == "period83":
                yield from phase(base, "segments2", v, test)
        for a, b in PAIRS:
            wins = {}
            for k in boxes15.ARMS:
                x, y = [[d.get("scores", {}).get(k) for d in values[c]] for c in (a, b)]
                result = pair(x, y)
                ct = Counter(result)
                wins[k] = [r == "win" for r in result]
                yield dict(base, case=a, arm=k, reference=b, policy="rank", wins=ct["win"],
                           ties=ct["tie"], losses=ct["loss"], abstain=ct["abstain"],
                           missing_both=sum(u is v is None for u, v in zip(x, y)),
                           missing_left=x.count(None), missing_right=y.count(None),
                           status=status(10*ct["win"] >= 9*n) if test and k == "CROSS"
                           and (a, b) in MAIN else "DIAGNOSTIC", **rate(wins[k]))
            if bg == 83 and b == "period83":
                yield from phase(base, "win", wins, test)


def phase(base, target, flags, test):
    for ref in ("SAME", "MISPAIR"):
        gains = [int(a)-int(b) for a, b in zip(flags["CROSS"], flags[ref], strict=True)]
        yield dict(base, case="period83", arm="CROSS", reference=ref, policy="phase_"+target,
                   wins=gains.count(1), losses=gains.count(-1), ties=gains.count(0),
                   status=status(sum(gains) > 0) if test else "DIAGNOSTIC", **rate(gains))


if __name__ == "__main__":
    g, cost = load(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    print(json.dumps(cost, sort_keys=True))
    print(Counter((r["policy"], r["status"]) for r in summarize(sys.argv[2], g)))
