"""Private lab adapters. Run from the original night14 working directory, post-seal only."""
import argparse
import json
import os
from pathlib import Path as P
import sys
import numpy as np
sys.path.insert(0, str(P(__file__).resolve().parent))
import seal15 as io
import rank15 as r
import boxes15 as b
from outside15 import supplement

BOOK = "5f5f11b6b09dc9761b63291a77340d0fb81f0b495bb1dc0bd441abd2a1d89537"
LINKS = "595afcedf47e733aa2629e98f4a9ae72a25b664996508cd45a13938c265ed3b1"
ORIGIN = "d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81"
CANDIDATES = ("M2", "J14", "LOCAL", "R15", "R_SAFE")+tuple(k for k in r.NEW if k not in ("R15","R_SAFE"))


def aliases(root, files, lane):
    links = io.read(P("../night11/links.json"), LINKS)
    origin = io.read(P("../night10u/links.json"), ORIGIN)
    pilot = {j:k for k,(folder,j) in links.items() if folder == "night10"}
    real = {j:k for k,(folder,j) in links.items() if folder == "night10u"}
    count = 0
    for j, z in origin.items():
        if not z["pilot"]:
            continue
        i, k = real[j], pilot[z["pilot"]]
        if files[i]["meta"] != files[k]["meta"]:
            raise ValueError("duplicate decisions")
        if lane == "rank":
            with np.load(root/(i+".npz"), allow_pickle=False) as a, np.load(
                    root/(k+".npz"), allow_pickle=False) as other:
                if any(a[arm].tobytes() != other[arm].tobytes() for arm in r.NEW):
                    raise ValueError("duplicate predictions")
        count += 1
    if count != 30:
        raise ValueError("aliases")


def reviews(y, plan, x):
    y = np.asarray(y, dtype=bool)
    event = np.cumsum(np.diff(y.astype(int), prepend=0) > 0)*y
    sizes = np.bincount(event, minlength=1)
    rows, orders = plan["rows"], plan["orders"]
    if orders != b.rerank(rows) or plan["drops"] != b.veto(rows, len(y)):
        raise ValueError("priority replay")
    if [(w["a"], w["b"]) for w in rows] != [tuple(w) for w in x["boxes"]]:
        raise ValueError("box identity")
    def hits(a, t):
        return set(event[a:t])-{0}
    def bins(ids):
        z = sizes[list(ids)]
        return [int((z == 1).sum()), int(((z >= 2) & (z <= 60)).sum()), int((z > 60).sum())]
    states = []
    for row in rows:
        a, t, p, s = (row[k] for k in ("a", "b", "p", "start"))
        if p != a+np.argmax(x["d"][a:t]) or s != min(max(p-30, 0), len(y)-61):
            raise ValueError("P0 or display drift")
        states.append((hits(a, t), hits(s, s+61), hits(p, p+1), hits(max(a,s), min(t,s+61))))
    if not states:
        return dict(empty_file=True)
    first = orders["PEAK"][0]
    original = states[first]
    mandatory = {eid for eid in original[1] if sizes[eid] >= 61}
    movable = [j for j,w in enumerate(rows) if w["reason"] == "matched"]
    possible = movable if first in movable else [first]
    upper = dict(any_window=any(t[1] for t in states),
                 movable=any(states[k][1] for k in possible),
                 protected=any(states[k][1] and mandatory <= states[k][1] for k in possible),
                 # Require a hit inside the selected box and preserve the same old long IDs.
                 in_box=any(states[k][3] and mandatory <= states[k][1] for k in possible),
                 max_events=max(len(states[k][1]) for k in possible),
                 max_safe_events=max(len(states[k][1]) for k in possible if mandatory <= states[k][1]),
                 min_safe_normal=min(int(61-y[rows[k]["start"]:rows[k]["start"]+61].sum())
                                     for k in possible if mandatory <= states[k][1]),
                 movable_count=len(possible))
    out = {}
    for arm, ids in orders.items():
        k = ids[0]
        bx, win, point, inside = states[k]
        first_three = ids[:3]
        union = set()
        for j in first_three:
            s = rows[j]["start"]
            union.update(range(s, s+61))
        triple = set().union(*(states[j][1] for j in first_three))
        out[arm] = dict(changed=k != first, box=bool(bx), window=bool(win), inside=bool(inside),
                         outside_only=bool(win and not inside), point=bool(point),
                         normal=int(61-y[rows[k]["start"]:rows[k]["start"]+61].sum()),
                         correct_swap=bool(win and not original[1]), wrong_swap=bool(original[1] and not win),
                         events=bins(win), gained=bins(win-original[1]), lost=bins(original[1]-win),
                         anchors=bins(point), anchors_lost=bins(original[2]-point),
                         anchors_gained=bins(point-original[2]), box_lost=bins(original[0]-bx),
                         triple_n=len(first_three), triple_points=len(union), triple_events=bins(triple))
    return dict(empty_file=False, oracle=upper, arms=out)


def vetoes(t, plan, d0, x):
    base = r.alarm(x["d"], False)
    initial = t.measure(x["d"], base)
    result = {}
    for arm in ("VETO", "LOW", "NARROW"):
        mask = base.copy()
        if arm in plan["drops"]:
            row = plan["rows"][plan["drops"][arm]]
            mask[row["a"]:row["b"]] = False
        if r.lost_possible(base, mask):
            raise ValueError("unsafe veto")
        result[arm] = dict(t.compare(initial, t.measure(x["d"], mask)),
                           d0_outside=int((~mask[np.asarray(d0, dtype=int)]).sum()))
    return result


def alarms(y, z, t, alarm13, threshold):
    results = {}
    for mode in ("Bi", "CAP240"):
        h = {k:r.smooth(z[k], mode == "CAP240") for k in CANDIDATES}
        base = h["M2"]
        old = base > threshold(base)
        budget, count = int(old.sum()), len(r.runs(old))
        for policy in (.1, .01, .001, "points", "boxes_points"):
            current, weights = {}, {}
            for name, value in h.items():
                v = value
                weights[name] = 1.
                if isinstance(policy, float):
                    mask = v > threshold(v, policy)
                else:
                    mask = alarm13.top(v, budget)
                    if policy == "boxes_points":
                        v, mask, weights[name] = alarm13.equal_boxes(base, v, mask, budget, count)
                    if mask.sum() != budget or (policy == "boxes_points" and len(r.runs(mask)) != count):
                        raise ValueError("budget drift")
                current[name] = t.measure(v, mask)
            for name, result in current.items():
                for ref in ("M2", "J14"):
                    row = t.compare(current[ref], result)
                    if policy == .1 and name == "R_SAFE" and ref == "M2" and row["lost_long"]:
                        raise ValueError("long guarantee")
                    row["weight"] = weights[name]
                    results[f"{mode}/{policy}/{name}/{ref}"] = row
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("native", "alarm", "priority"))
    ap.add_argument("pred", type=P)
    ap.add_argument("pin")
    ap.add_argument("out", type=P)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    if not __debug__ or not 0 <= a.shard < a.parts:
        raise ValueError("enable assertions and use valid shard")
    os.umask(0o077)
    lane = "boxes" if a.job == "priority" else "rank"
    files = io.verify(a.pred, a.pin, lane, io.blind(P("../night11")))
    aliases(a.pred, files, lane)
    sys.path.insert(0, str(P.cwd()))
    import opening14 as op
    import score14
    import alarm13
    book = op.load(BOOK)
    if a.job == "native":
        import rankwork
        import cache
        io.check(P(cache.__file__), rankwork.CACHE)
        io.check(P(cache.basic_metrics.__file__), score14.UPSTREAM)
        fn = rankwork.evaluator(cache)
        store = cache.Store("native")
    a.out.mkdir(parents=True)
    n = 0
    for k, _, y, meta, d0, _ in op.cases(book):
        if int(k, 16) % a.parts != a.shard:
            continue
        row = book["rows"][k]
        if a.job == "priority":
            plan = io.read(a.pred/(k+".json"), files[k]["meta"])
            x = op.blind(book, k)
            result = dict(priority=reviews(y, plan, x), outside=supplement(y, plan["outside"], meta),
                          veto=vetoes(alarm13.Truth(y, d0), plan, d0, x))
        else:
            z = op.curves(book, k)
            z.update(op.array(a.pred/(k+".npz"), files[k]["pred"]))
            if a.job == "alarm":
                result = alarms(y, z, alarm13.Truth(y, d0), alarm13, score14.threshold)
            elif not row["clean"]:
                lab = op.array(op.VP/"private/REAL/labels"/(row["key"]+".npz"), row["truth"])
                w = int(lab["w"])
                if not np.array_equal(y, lab["y"]) or w <= 0 or w != lab["w"]:
                    raise ValueError("official inputs")
                result = {}
                for name in CANDIDATES:
                    v, state, _ = store.score(z[name], y.astype(int), w, a.pin, native=fn)
                    if any(not 0 <= v[m] <= 1 for m in ("VUS-PR", "AP", "Standard-F1")):
                        raise ValueError("invalid metrics")
                    result[name] = dict(metrics=v, state=state)
            else:
                continue
        p = a.out/(k+".json")
        with p.open("x") as stream:
            json.dump(dict(pin=a.pin, book=BOOK, job=a.job, data=result), stream, allow_nan=False,
                      sort_keys=True, default=lambda x:x.item())
        n += 1
    print("PRIVATE_ROWS", n, "OF_SHARD", a.shard, a.parts)


if __name__ == "__main__":
    main()
