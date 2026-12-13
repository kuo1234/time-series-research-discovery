"""Evaluate saved equal-union lists. No score or proposal selection here."""
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
from time import process_time

import numpy as np
from round2_select import ROOT, width
from g0_ledger import event_spans


def evaluate(r, events, cuts):
    h = r["plans"]["H0"]
    methods = r["plans"]
    center = [(a+(b-a-1)//2) for a, b in events]
    all_starts = set().union(*r["pools"].values(), *methods.values())
    overlap = {s: {i for i, (a,b) in enumerate(events) if a < s+240 and b > s} for s in all_starts}
    middle = {s: {i for i, c in enumerate(center) if s <= c < s+240} for s in all_starts}
    def hit(plan, lookup=overlap):
        return set.union(*(lookup[s] for s in plan))
    old = hit(h)
    full = set(range(len(events)))
    short = {i for i, (a,b) in enumerate(events) if b-a <= cuts[0]}
    long = {i for i, (a,b) in enumerate(events) if b-a > cuts[1]}
    a, b = (hit(r["pools"][src]) for src in ("old", "new"))
    r["pool_change"] = dict(entered=sorted(b-a), displaced=sorted(a-b),
                            swapped=len(set(r["pools"]["new"])-set(r["pools"]["old"])))
    r["H0_hits"] = sorted(old)
    r["event_count"] = len(full)
    r["outcomes"] = {}
    for src, pairs in r["pairs"].items():
        for p in pairs:
            plan = h.copy()
            plan[p["i"]] = r["pools"][src][p["j"]]
            assert width(plan) == width(h)
            m = hit(plan)
            p.update(gain=len(m-old), loss=len(old-m))
    for key, plan in methods.items():
        m = hit(plan)
        data = dict(changed=int(set(plan) != set(h)), points=width(plan),
                    violations=int(width(plan) != width(h)), gained=sorted(m-old), lost=sorted(old-m),
                    entered_selected=sorted(m & (b-a)), displaced_selected=sorted(m & (a-b)))
        for target, ids, lookup in (("all", full, overlap), ("center", full, middle),
                                    ("short", short, overlap), ("long", long, overlap)):
            base, after = hit(h, lookup) & ids, hit(plan, lookup) & ids
            data[target] = [len(ids), len(base), len(after-base), len(base-after)]
        if key not in ("H0", "NMS240"):
            src, scope, method = key.split(".")
            pairs = [p for p in r["pairs"][src] if scope == "any" or p["i"] == len(h)-1]
            best = max([0]+[p["gain"] for p in pairs if not p["loss"]])
            data.update(pairs=len(pairs), oracle=best)
            if best and method != "agree":
                field = "multi" if method == "strict" else method
                ranked = sorted(pairs, key=lambda p: -p["scores"].get(field, -np.inf))
                ranks = [i for i,p in enumerate(ranked, 1) if p["gain"] == best and not p["loss"]
                         and field in p["scores"]]
                data["oracle_rank"] = min(ranks, default=None)
                data["oracle_taken"] = int(len(m-old) == best and not old-m)
        r["outcomes"][key] = data


@lru_cache(maxsize=6)
def weights(n):
    return np.random.default_rng(104).multinomial(n, np.full(n, 1/n), 10000).astype(float)/n


def estimate(v):
    x = np.asarray(list(v), float)
    if not len(x):
        return dict(pp=None, ci=None)
    ci = np.percentile(weights(len(x)) @ x, [2.5, 97.5]).tolist()
    return dict(pp=float(x.mean()), ci=ci)


def metrics(rows, key, target="all"):
    groups, risk = defaultdict(list), defaultdict(Counter)
    counts = Counter()
    for r in rows:
        v = r["outcomes"][key]
        n, old, gain, loss = v[target]
        if not n and target in ("short", "long"):
            continue
        g = r["group"]
        if n:
            groups[g].append(100*(gain-loss)/n)
        risk[g].update(base=old, loss=loss)
        counts.update(series=1, events=n, base=old, gained=gain, lost=loss, net=gain-loss,
                      points=v["points"], changed=v["changed"], violations=v["violations"],
                      pairs=v.get("pairs", 0), oracle=v.get("oracle", 0),
                      improvable=int(v.get("oracle", 0)>0), taken=v.get("oracle_taken", 0),
                      entered_selected=len(v["entered_selected"]), displaced_selected=len(v["displaced_selected"]))
    vector = {g: mean(groups[g]) for g in sorted(groups)}
    rates = [100*c["loss"]/c["base"] for c in risk.values() if c["base"]]
    result = dict(counts, **estimate(vector.values()), groups=len(risk), recall_groups=len(groups), risk_groups=len(rates),
                  group_loss=mean(rates) if rates else None,
                  pooled_loss=100*counts["lost"]/counts["base"] if counts["base"] else None)
    return result, vector


def summary(rows, keys, details=False):
    result, vectors = {}, {}
    for key in keys:
        result[key], vectors[key] = metrics(rows, key)
    for key in keys:
        v, d = vectors[key], result[key]
        if "." in key:
            ref = key.rsplit(".", 1)[0]+".sum"
            d["vs_sum"] = estimate(v[g]-vectors[ref][g] for g in v)
            if key.startswith("new."):
                old = vectors[key.replace("new.", "old.")]
                d["vs_old_pool"] = estimate(v[g]-old[g] for g in v)
            if key.endswith((".P4", ".agree")):
                d["vs_numeric"] = estimate(v[g]-vectors["old.last.multi"][g] for g in v)
        if not details:
            continue
        top = max(v, key=v.get)
        d["largest_group"] = top
        d["largest_series"] = [r["series"] for r in rows if r["group"] == top]
        for tag, subset in (("noStock", [r for r in rows if r["family"] != "Stock"]),
                            ("noTop", [r for r in rows if r["group"] != top]),
                            ("noBoth", [r for r in rows if r["family"] != "Stock" and r["group"] != top])):
            d[tag] = metrics(subset, key)[0]
        for target in ("short", "long", "center"):
            d[target] = metrics(rows, key, target)[0]
        ranks = [r["outcomes"][key]["oracle_rank"] for r in rows if r["outcomes"][key].get("oracle_rank")]
        if ranks:
            d["rank"] = dict(median=median(ranks), first=ranks.count(1), top3=sum(i <= 3 for i in ranks),
                             histogram=dict(Counter(ranks)))
        if "." in key:
            d["oracle_delta"] = estimate(mean(100*r["outcomes"][key]["oracle"]/r["event_count"]
                for r in rows if r["group"] == g and r["event_count"]) for g in v)
    return result


if __name__ == "__main__":
    t = process_time()
    rows = json.loads(Path("selection.json").read_text())
    assert len(rows) == 511
    events = []
    for r in rows:
        y = np.load(ROOT/"core2612/S5_P4/store/labels"/(r["series"]+".npy"))
        if r["crop"]:
            y = y[:40000]
        assert len(y) == r["T"]
        events.append(event_spans(y))
    cuts = np.quantile([b-a for spans in events for a,b in spans], [1/3, 2/3]).tolist()
    for r, spans in zip(rows, events):
        evaluate(r, spans, cuts)
    keys = list(next(r["plans"] for r in rows if not r["packet"]))
    arms = summary(rows, keys, True)
    packets = [r for r in rows if r["packet"]]
    p4 = summary(packets, ["H0", "old.last.sum", "old.last.multi", "old.last.P4", "old.last.agree"], True)
    families = {f: summary([r for r in rows if r["family"] == f], keys)
                for f in sorted({r["family"] for r in rows})}
    for key, count, n, gain in [("old.last.sum",2164,42,47), ("old.any.sum",7129,56,62)]:
        d = arms[key]
        assert (d["pairs"], d["improvable"], d["oracle"]) == (count,n,gain)
    assert [p4["old.last.P4"][k] for k in ("changed","gained","lost")] == [22,29,23]
    assert all(not d["violations"] for k,d in arms.items() if k != "NMS240")
    candidates = [k for k in arms if k.endswith((".multi",".s16",".strict"))]
    passed = [k for k in candidates if arms[k]["pp"] >= 1 and arms[k]["ci"][0] > 0
              and arms[k]["group_loss"] <= 5 and arms[k]["vs_sum"]["pp"] > 0]
    report = dict(arms=arms, packets=p4, families=families, length_cutpoints=cuts,
                  best=max(candidates, key=lambda k: arms[k]["pp"]), passed=passed,
                  cpu_seconds=[float(Path("time.txt").read_text()), process_time()-t], rows=rows)
    print(report["best"], passed, report["cpu_seconds"])
    for key, d in arms.items():
        print(key, d["pp"], d["ci"], d["group_loss"], d["changed"], d["gained"], d["lost"])
    Path("DIRA_ROUND2_REPORT.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False))
