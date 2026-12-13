"""Second pass: evaluate persisted plans, append explicitly label-informed ceilings."""
import json
from pathlib import Path
from time import process_time

import numpy as np
from select_dira import ROOT, width
from g0_ledger import event_spans


def best_k(pool, k, hits, priority):
    # Ordered equal-length windows: if a new event was seen before, it must
    # intersect the previous window too. Thus only the last index matters.
    def value(mask):
        return (mask & priority).bit_count(), mask.bit_count()
    order = sorted(pool)
    dp = [(value(hits[s]), [s]) for s in order]
    for _ in range(1, k):
        nxt = []
        for j, s in enumerate(order):
            opts = []
            for score, plan in dp[:j]:
                if plan:
                    a, b = value(hits[s] & ~hits[plan[-1]])
                    opts.append(((score[0]+a, score[1]+b), plan+[s]))
            nxt.append(max(opts, default=((0, 0), [])))
        dp = nxt
    return max(dp)[1]


def evaluate(r, ref):
    labels = np.load(ROOT/"core2612/S5_P4/store/labels"/(r["series"]+".npy"))
    if r["crop"]:
        labels = labels[:40000]
    spans = event_spans(labels)
    starts, ends = np.array(spans).T
    n = len(spans)
    pools, choices = r["pools"], r["choices"]
    h = choices["H0"]
    k = len(h)
    assert len(labels) == r["T"] and n == ref["event_count"] and k == ref["k_fixed"]
    assert pools["A"] == [a["start"] for a in ref["candidates"]]
    assert all(r[x] == ref[x] for x in ("group_id", "stratum"))
    hits = {}
    for s in set().union(*pools.values(), *choices.values()):
        lo, hi = int(ends.searchsorted(s, "right")), int(starts.searchsorted(s+240))
        hits[s] = (1 << hi) - (1 << lo)
    def union(a):
        u = 0
        for s in a:
            u |= hits[s]
        return u
    original, oldpool = union(h), union(pools["A"])
    assert original.bit_count() == ref["h0_hit_events"]
    oracle = {}
    for key, pool in pools.items():
        source, sep, seed = key.partition(":")
        base = pool[:k]
        before = union(base)
        options = [base]+[base[:i]+[j]+base[i+1:] for i in range(k) for j in pool[k:]]
        one = max((a for a in options if not before & ~union(a)), key=lambda a: union(a).bit_count())
        multi = best_k(pool, k, hits, original)
        if source == "D":
            r["D_cannot_keep_H0"] = bool(original & ~union(multi))
            oracle["D.multi_own"] = best_k(pool, k, hits, before)
            feasible = [a for a in options if not original & ~union(a)]
            r["D_one_from_D_cannot_keep_H0"] = not feasible
            oracle["D.one_H0_priority"] = max(feasible, key=lambda a: union(a).bit_count()) if feasible else h
        else:
            assert not original & ~union(multi)
        for method, plan in (("one", one), ("multi", multi), ("max", best_k(pool, k, hits, 0))):
            oracle[source+"."+method+sep+seed] = plan
    r["oracle"] = oracle
    r["events"] = n
    stats = {}
    def record(key, a, base, compare):
        m = union(a)
        g, l = (m & ~base).bit_count(), (base & ~m).bit_count()
        stats[key] = [100*m.bit_count()/n, 100*(m.bit_count()-base.bit_count())/n,
                      m.bit_count(), g, l, g-l, width(a), int(set(a) != set(compare)),
                      (m & ~oldpool).bit_count(), (oldpool & ~m).bit_count(), base.bit_count()]
    for key, a in {**choices, **oracle}.items():
        assert len(set(a)) == len(a) == k
        record(key, a, original, h)
        if key in ("D.one", "D.free.mix", "D.multi_own"):
            b = choices["D.base"]
            record(key+".vsD", a, union(b), b)
    for key, a in pools.items():
        record("pool."+key, a, original, h)
    return stats


FIELDS = "recall_pct delta_pp hits gained lost net points changed outside_A missing_A baseline_hits".split()


def summarize(rows, all_stats, indices):
    ids, inverse = np.unique([rows[i]["group_id"] for i in indices], return_inverse=True)
    mat = np.eye(len(ids))[inverse].T
    mat /= mat.sum(axis=1, keepdims=True)
    names = list(all_stats[0])
    x = np.array([[all_stats[i][key] for key in names] for i in indices])
    totals = x.sum(axis=0)
    totals[:, :2] = (mat @ x[:, :, :2].reshape(len(indices), -1)).mean(axis=0).reshape(-1, 2)
    result, vectors = {}, {}
    for method in dict.fromkeys(k.split(":")[0] for k in names):
        cols = [j for j, key in enumerate(names) if key.split(":")[0] == method]
        v = totals[cols]
        d = dict(zip(FIELDS, v.mean(axis=0)))
        d["loss_pct"] = 100*d["lost"]/d["baseline_hits"] if d["baseline_hits"] else None
        if len(cols) > 1:
            assert len(cols) == 20
            d["seed_range"] = dict(zip(FIELDS, np.stack([v.min(axis=0), v.max(axis=0)]).T.tolist()))
            d["seeds"] = [dict(zip(FIELDS, row)) for row in v]
        result[method] = d
        for j, field in enumerate(FIELDS[:2]):
            vectors[method+"/"+field] = mat @ x[:, cols, j].mean(axis=1)
    pairs = {}
    for method in result:
        controls = []
        if method.startswith(("A1.", "A2.")):
            controls = [method[:2]+suffix for suffix in (".id", ".rand")]
        if method.startswith("pool."):
            controls = ["pool.A", "pool.U"]
        if method.endswith((".multi", ".one", ".max")):
            controls = [p+"."+method.split(".")[1] for p in ("A", "U")]
        if method.endswith(".free.mix"):
            controls = ["free.mix", "U.free.mix"]
        if not method.startswith("pool."):
            controls += ["NMS240", "greedy"]
        for c in controls:
            if method != c:
                key = method+" minus "+c
                v = vectors[method+"/recall_pct"]-vectors[c+"/recall_pct"]
                pairs[key] = {"pp": v.mean()}
                vectors[key] = v
    rng = np.random.default_rng(12122026)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=10000)/len(ids)
    ci = np.percentile(weights @ np.stack(list(vectors.values())).T, [2.5, 97.5], axis=0)
    for key, interval in zip(vectors, ci.T.tolist()):
        if key in pairs:
            pairs[key]["ci95"] = interval
        else:
            method, field = key.split("/")
            result[method][field+"_ci95"] = interval
    return dict(series=len(indices), groups=len(ids), events=sum(rows[i]["events"] for i in indices),
                D_infeasible={key: sum(rows[i][key] for i in indices)
                              for key in ("D_cannot_keep_H0", "D_one_from_D_cannot_keep_H0")},
                arms=result, paired=pairs)


if __name__ == "__main__":
    t = process_time()
    rows = json.loads(Path("plans.json").read_text())
    assert len(rows) == len({r["series"] for r in rows}) == 511
    g0 = json.loads((ROOT/"s8_vlm_g0prime_results/G0P_REPORT.json").read_text())
    ref = {r["series_id"]: r for r in g0["per_sequence"]}
    stats = [evaluate(r, ref[r["series"]]) for r in rows]
    cpu = dict(selection=float(Path("selection_cpu.txt").read_text()), evaluation=process_time()-t)
    t = process_time()
    summary = {}
    for group in ("all", "noStock", "UCR", "MULTI", "NONUCR"):
        indices = [i for i, r in enumerate(rows) if group in ("all", r["stratum"])
                   or (group == "noStock" and "Stock" not in r["series"])]
        summary[group] = summarize(rows, stats, indices)
    cpu["summary_bootstrap"] = process_time()-t
    a = summary["all"]["arms"]
    assert [a[key]["hits"] for key in ("H0", "A1.id", "A2.id", "A.one", "A.multi", "A.max")] == [
        2172, 2194, 2378, 2464, 2564, 2915]
    assert a["pool.A"]["gained"] == 3789 and a["A2.id"]["lost"] == 91
    print(cpu)
    Path("DIRA_A3_A4_REPORT.json").write_text(json.dumps(
        dict(cpu_seconds=cpu, summary=summary, per_sequence=rows), separators=(",", ":"), allow_nan=False))
