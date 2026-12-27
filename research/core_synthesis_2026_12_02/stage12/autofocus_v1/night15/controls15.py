"""Blind supplementary B controls. No mapping, labels or cross-file allocation."""
from pathlib import Path
import hashlib
import os
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "night15_plan"))
import seal15 as io
import boxes15 as b

MODES = ("shuffle", "clean")
CACHE = HERE.parent / "night11"
BANK = HERE / "bank"


def shuffle(shifts):
    return np.random.default_rng(15).permutation(shifts).tolist()


def order(base, scores):
    movable = iter(sorted((i for i in base if scores[i] is not None), key=lambda i: -scores[i]))
    return [i if scores[i] is None else next(movable) for i in base]


def marks(options, ids, ink, count):
    starts = [options[k]["start"] for k in ids[:count]]
    candidates = [i for l in starts for i in range(l, l+61)]
    pts = []
    for i in sorted(candidates, key=lambda i: (-ink[i], i)):
        if all(abs(j-i) >= 3 for j in pts):
            pts.append(i)
        if len(pts) == 5*len(starts):
            break
    assert len(pts) == 5*len(starts)
    return dict(starts=starts, marks=pts)


def audit(st, v, row, excluded, boxes):
    if "view" not in row:
        return {}
    i, col, n = row["view"], row["col"], int(st[-1]+60)
    groups = b.candidates(st, i, n, excluded)
    # All three views in any group are disjoint from the query centre.
    # Flip only that centre, rerun selection, and restore before reading D.
    original = v[i].copy()
    try:
        v[i] = -original
        plan, reason, cost = b.pick(v, groups, i, col)
    finally:
        v[i] = original
    assert plan == row["plan"] and cost == row["flank_pairs"]
    assert reason == row["reason"] or (plan and row["reason"] == "zero_center")
    # Counts: candidate minimax shifts, selected, legal, D, same-column D,
    # side cost, mispaired D. Only count thirds actually visited by pick.
    by_h = [[0]*7 for _ in range(15)]
    remaining = cost
    for g in groups:
        if not remaining:
            break
        js = np.array(g)
        shifts, _, legal, comparisons = b.flank(v[i-1], v[i+1], v[js-1], v[js+1], col)
        for h, ok in zip(shifts, legal):
            by_h[h+7][0] += 1
            by_h[h+7][2] += int(ok)
        remaining -= comparisons
    assert remaining == 0
    alt = b.query(st, v, n, row["p"], boxes)
    out = dict(audit=1, h=by_h, clean_reason=alt["reason"],
               clean_cost=alt.get("flank_pairs", 0), changed=0)
    if alt["reason"] == "matched":
        out["clean"] = alt["scores"]["CROSS"]
    if row["reason"] == "matched":
        hs = [z["h"] for z in plan]
        wrong = shuffle(hs)
        out["changed"] = sum(x != y for x, y in zip(wrong, hs))
        ds = []
        for k, (z, h) in enumerate(zip(plan, wrong)):
            ref = v[z["j"], col+h]
            assert np.linalg.norm(ref) >= .5
            ds.append(float(np.clip(1-v[i, col]@ref, 0, 2)))
            block = by_h[z["h"]+7]
            block[1] += 1
            for j, label in [(3, "CROSS"), (4, "SAME"), (6, "MISPAIR")]:
                block[j] += row["central"][label][k]
            block[5] += z["g"]
        out["shuffle"] = b.cross_stat(ds)
        out["errors"] = dict(shuffle=sum(ds), **{k:sum(d) for k,d in row["central"].items()})
    return out


def controls(x, bank):
    base = b.select(x, **bank) if bank else b.select(x)
    out = dict(primary=hashlib.sha256(io.encode(base)).hexdigest())
    if not bank:
        return out
    st = bank["st"].astype(np.int64)
    v = b.prepare(st, bank["raw"], len(x["d"]))
    boxes = x["boxes"].tolist()
    options = base["outside"].get("options", [])
    for name, rows in [("first", base["rows"]), ("extra", options)]:
        audits = [audit(st, v, z, [boxes[i]] if name == "first" else [], boxes)
                  for i,z in enumerate(rows)]
        prior = base["orders"]["PEAK"] if name == "first" else list(range(len(rows)))
        orders = {m:order(prior, [a.get(m) for a in audits]) for m in MODES}
        out[name] = dict(audits=audits, orders=orders)
        if name == "extra":
            out["output"] = {f"{m}/{k}":marks(options, ids, x["ink"], k)
                             for m,ids in orders.items() for k in (1, 3, 5)}
    # Independent blind probes away from M2, first window and candidate windows.
    free = np.ones(len(x["d"]), bool)
    for l,r in boxes:
        free[l:r] = False
    if base["outside"]:
        for l in [base["outside"]["first"]] + [z["start"] for z in options]:
            free[l:l+61] = False
    eligible = [int(a+30) for a in st[1:-1] if free[a:a+60].all()]
    out["probes"] = []
    for p in np.random.default_rng(15).permutation(eligible)[:3].tolist():
        row = dict(b.query(st, v, len(free), p, []), p=p)
        out["probes"].append(audit(st, v, row, [], boxes))
    out["views"] = len(st)
    return out


def run(pin, parts, shard, smoke):
    os.umask(0o077)
    sig = io.sha(Path(__file__))
    inputs = io.read(BANK/"index.json", pin)["files"]
    roster = io.blind(CACHE)
    assert inputs.keys() == roster.keys() and 0 <= shard < parts
    keys = sorted(roster, key=lambda k: inputs[k] is None)
    keys = sorted(keys) if not smoke else sorted(keys, key=lambda k: (inputs[k] is None,k))[:4]
    keys = keys[shard::parts]
    out = HERE/("smoke_x" if smoke else f"controls{shard}")
    out.mkdir()
    freeze = io.save(out/"freeze.json", dict(at=time.time(), code=sig, plan=io.code(),
                     bank=pin, cache=io.N11, parts=parts, shard=shard, smoke=smoke))
    results = {}
    for replay in (False, True):
        for k in reversed(keys) if replay else keys:
            x = io.load(CACHE, k, roster[k])
            bank = {}
            if inputs[k]:
                with np.load(io.check(BANK/f"{k}.npz", inputs[k]), allow_pickle=False) as z:
                    bank = dict(st=z["s60"], raw=z["embed"])
            row = controls(x, bank)
            path = out/f"{k}.json"
            if replay:
                assert io.check(path, results[k]).read_bytes() == io.encode(row)
            else:
                results[k] = io.save(path, row)
    io.check(Path(__file__), sig)
    print(shard, len(results), io.save(out/"sealed.json", dict(at=time.time(), files=results,
           freeze=freeze, replayed=len(results))))


if __name__ == "__main__":
    assert __debug__
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--smoke" in sys.argv)
