"""Opening only. Event credits exclude anything touched by M2 or the original first window."""
from itertools import combinations
import numpy as np
from base16 import require, old
from local16 import preserves


def score_outside(y, x, plan, d0, meta, supplement):
    require(len(y) == len(x["d"]) and np.isin(y, [0, 1]).all(), "labels")
    if not plan["output"]:
        require(not len(x["boxes"]), "unaccounted file")
        return dict(reason="no_parent", rows={}, capacity={})
    # Reuse the archived scorer for geometry, matching CTX and the historic repeated count.
    prior = supplement(y, plan, meta)
    eid = np.cumsum(np.diff(y.astype(int), prepend=0) > 0)*y
    lengths = np.bincount(eid, minlength=1)
    free = np.ones(len(y), bool)
    for l, r in x["boxes"]:
        free[l:r] = False
    free[plan["first"]:plan["first"]+61] = False
    require(all(not free[t] for t in d0), "D0 outside M2")
    seen = set(eid[~free]) | {0}
    singles = {int(t) for t in np.flatnonzero(free & (lengths[eid] == 1) & (eid != 0))}
    old_ten = set(t for s in plan["pools"]["CTX"] for t in range(s, s+61))

    def ids(points):
        return {int(eid[t]) for t in points}-seen

    def hits(starts):
        return ids(t for l in starts for t in range(l, l+61))

    def types(s):
        return [sum(lengths[t] == 1 for t in s), sum(2 <= lengths[t] <= 60 for t in s),
                sum(lengths[t] >= 61 for t in s)]

    cap = {}
    for arm, pool in plan["pools"].items():
        require(len(set(pool)) == len(pool) == len(plan["pools"]["CTX"]) <= 10
                and all(free[l:l+61].all() and 0 <= l <= len(y)-61 for l in pool)
                and all(b-a >= 61 for a, b in zip(sorted(pool), sorted(pool)[1:])), "pool")
        pos = {l:sorted(t for t in range(l, l+61) if t in singles) for l in pool}
        attainable = set().union(*(set(v) for v in pos.values()))
        cap[arm] = dict(inside=len(attainable), rescued=len(attainable-old_ten),
                        lost=len((old_ten & singles)-attainable), outside=len(singles-attainable))
        for k in (1, 3, 5):
            budget = min(k, len(pool))
            upper = [0, 0, 0]
            for combo in combinations(pool, budget):
                s = sorted(t for l in combo for t in pos[l])
                last, num = -3, 0
                for p in s:
                    if p-last >= 3:
                        num += 1
                        last = p
                # Relaxed single-only upper bound, before long protection and exact fill.
                curr = [sum(bool(pos[l]) for l in combo), len(s), min(5*budget, num)]
                upper = list(map(max, upper, curr))
            cap[arm][str(k)] = upper
    rows = {}
    for arm, spec in plan["output"].items():
        name, k = arm.split("/")
        prefix = name.split("_")[0] if name.startswith(("CTX_", "B16_")) else "CTX"
        ref = plan["output"][prefix+"/"+k]
        pts = spec["marks"]
        require(len(pts) == len(ref["marks"]) and all(free[p] for p in pts), "point parity")
        if prefix != "CTX" or name.startswith("CTX_"):
            require(spec["starts"] == ref["starts"], "changed windows")
        got, was = ids(pts), ids(ref["marks"])
        cover = hits(spec["starts"])
        old_cover = hits(ref["starts"])
        repeat = len(pts)-prior[arm]["normal"]-len(got)
        require(repeat >= 0, "credit mismatch")
        if name.endswith("_C16"):
            require(preserves(ref["marks"], pts, len(y)) and not types(was-got)[2], "C16 guard")
        rows[arm] = dict(**prior[arm], ref=prefix, new=len(got), repeat_global=repeat,
                         cover_gain=types(cover-old_cover), cover_loss=types(old_cover-cover),
                         mark_gain=types(got-was), mark_loss=types(was-got),
                         pool_escape=sum(t in singles and t not in old_ten for t in pts),
                         event_ids=sorted(got), visible_ids=sorted(cover))
    return dict(reason=plan["reason"], targets=len(singles), outside_ten=len(singles-old_ten),
                rows=rows, capacity=cap)


def alarms(curves, truth, alarm13, threshold):
    results = {}
    for mode in ("Bi", "CAP240"):
        series = {name:old.smooth(v, mode == "CAP240") for name, v in curves.items()}
        baseline = series["M2"]
        fixed = baseline > threshold(baseline)
        points, boxes = int(fixed.sum()), len(old.runs(fixed))
        for policy in (.1, .01, .001, "points", "boxes_points"):
            measured, weights = {}, {}
            for name, v in series.items():
                weights[name] = 1.
                if isinstance(policy, float):
                    mask = v > threshold(v, policy)
                else:
                    mask = alarm13.top(v, points)
                    if policy == "boxes_points":
                        v, mask, weights[name] = alarm13.equal_boxes(baseline, v, mask, points, boxes)
                        require(len(old.runs(mask)) == boxes, "boxes")
                    require(mask.sum() == points, "points")
                measured[name] = truth.measure(v, mask)
            for name, item in measured.items():
                for ref in ("M2", "J14", "R_FLOOR"):
                    row = truth.compare(measured[ref], item)
                    row["weight"] = weights[name]
                    if policy == .1 and name == "R_SAFE16" and ref == "M2":
                        require(not row["lost_long"], "long contact lost")
                    results[f"{mode}/{policy}/{name}/{ref}"] = row
    return results


def oracle(native, alarm, libraries):
    """Post-seal per-file diagnostic from score16 'data'. M2 only on infeasibility."""
    values = {a:r["metrics"]["VUS-PR"] for a,r in native.items()}
    out = {}
    for name, arms in libraries.items():
        require(len(arms) == len(set(arms)) and "M2" not in arms and set(arms) <= values.keys(),
                "oracle library")
        allowed = list(arms)
        for policy, field in (("free", None), ("cover", "lost_long"), ("cover_peak","lost_peak_long")):
            if field:
                allowed = [a for a in allowed if all(alarm[f"{mode}/0.1/{a}/M2"][field] == 0
                                                     for mode in ("Bi", "CAP240"))]
            pick = max(allowed, key=values.get) if allowed else "M2"
            out[name+"/"+policy] = dict(choice=pick, value=values[pick], eligible=len(allowed),
                                        fallback=not allowed, delta=values[pick]-values["J14"])
    return out


def union_audit(y, locked, inside, outside, old_inside, old_outside):
    """Opening only. Compare two paid ledgers on the same file with one locked set."""
    y = np.asarray(y)
    require(y.ndim == 1 and np.isin(y, [0,1]).all(), "binary truth")
    require(len(inside) == len(old_inside) and len(outside) == len(old_outside), "unfair budget")
    eid = np.cumsum(np.diff(y.astype(int), prepend=0) > 0)*y.astype(int)
    sizes = np.bincount(eid)
    def events(points):
        require(all(0 <= i < len(y) for i in points), "bad location")
        return {int(eid[i]) for i in points}-{0}
    def types(ids):
        return [sum(sizes[i] == 1 for i in ids), sum(2 <= sizes[i] <= 60 for i in ids),
                sum(sizes[i] >= 61 for i in ids)]
    paid = len(inside)+len(outside)
    seen = events(locked)
    def item(a, b):
        first, second = events(a)-seen, events(b)-seen
        got = first | second
        normal = sum(int(eid[i] == 0) for i in [*a, *b])
        duplicate = paid-normal-len(got)
        require(duplicate >= 0, "duplicate count")
        return got, dict(paid=paid, normal=normal, duplicate=duplicate, new=types(got),
                         inner_first=[len(first),len(second-first)],
                         outer_first=[len(second),len(first-second)], shared_events=len(first & second))
    was, ref = item(old_inside, old_outside)
    got, new = item(inside, outside)
    return dict(before=ref, after=new, gain=types(got-was), loss=types(was-got))
