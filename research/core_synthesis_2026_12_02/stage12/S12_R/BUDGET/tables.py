"""Python >=3.12. Rebuild all estimates directly from held-out decisions."""
import argparse
import csv
import io
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
COST = "K seats union runs normal_windows normal_points p99 p99_runs hits repeat_credits".split()
BASE = "B0"
PRIMARY = [("floor.gap480", BASE), ("floor.gap480.OM", "floor.gap480")]


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def load():
    meta = {r["id"]: r for r in read("ids.csv")}
    decisions = {m: {} for m in ("early", "late", "adverse")}
    for d in read("decisions.csv"):
        s, a = d["id"], d["arm"]
        row = meta[s] | d
        for key in COST+["events", "fallback"]:
            row[key] = int(row[key])
        row["hit"] = set(map(int, row["events_hit"].split()))
        starts = sorted(map(int, row["starts"].split()))
        gaps = [j-i for i, j in zip(starts, starts[1:])]
        assert row["hits"] == len(row["hit"]) <= row["events"]
        assert row["seats"] == len(starts) == len(row["branches"].split())
        assert row["union"] == 240+sum(min(v, 240) for v in gaps)
        assert row["runs"] == 1+sum(v > 240 for v in gaps)
        assert row["p99_runs"] <= row["p99"] <= row["normal_points"] <= row["union"]
        assert (s, a) not in decisions[d["mode"]]
        decisions[d["mode"]][s, a] = row
    arms = list(dict.fromkeys(a for _, a in decisions["early"]))
    assert len(arms) == 19 and len(decisions["early"]) == len(meta)*19
    for mode, data in decisions.items():
        if mode != "early":
            decisions[mode] = data = decisions["early"] | data
        for (s, a), r in data.items():
            orig = data[s, BASE]
            if a.startswith("floor."):
                assert r["seats"] == orig["union"]//240 and r["union"] == 240*r["seats"]
            else:
                assert r["seats"] == r["K"]
            if a.startswith("run."):
                assert (r["union"], r["runs"]) == (orig["union"], orig["runs"])
            if a.startswith("cap"):
                assert r["union"] <= orig["union"]
    return meta, arms, decisions


def units(ids, meta, mode):
    # Connect source groups transitively by family or entire label vector.
    group = {s: meta[s]["group"] for s in ids}
    if mode.endswith(("family", "linked")):
        links = {}
        for s in ids:
            key = s.split("::")[1].split("_")[1] if mode.endswith("family") else meta[s]["label_sha"]
            prior = links.setdefault(key, s)
            if group[prior] != group[s]:
                old = group[s]
                group = {i: group[prior] if g == old else g for i, g in group.items()}
    return group


def interval(values, weights):
    # Resample the same units for every paired difference. For ID/SHA this
    # resamples both weighted numerator and denominator at the source level.
    n = len(weights)
    cols = list(zip(*values))
    mean = [math.fsum(c)/sum(weights) for c in cols]
    rng = random.Random(20261218)
    boot = []
    for _ in range(10000):
        freq = [0]*n
        for i in rng.choices(range(n), k=n):
            freq[i] += 1
        den = math.sumprod(weights, freq)
        boot.append([math.sumprod(c, freq)/den for c in cols])
    samples = list(zip(*boot))
    sd = [statistics.pstdev(x) for x in samples]
    peaks = [max(abs(x-m)/max(d, 1e-10) for x, m, d in zip(row, mean, sd)) for row in boot]
    q = statistics.quantiles(peaks, n=100, method="inclusive")[94]
    for m, sample, d in zip(mean, samples, sd):
        pct = statistics.quantiles(sample, n=40, method="inclusive")
        yield m, pct[0], pct[-1], m-q*d, m+q*d


def summarize(meta, arms, decisions, mode, ids, pairs):
    eligible = [s for s in ids if int(meta[s]["events"])]
    group = units(eligible, meta, mode)
    counts = Counter(group.values())
    shas = Counter(meta[s]["sha"] for s in eligible)
    all_shas = Counter(meta[s]["sha"] for s in ids)
    if mode == "SHA":
        assert len(set((meta[s]["sha"], group[s]) for s in eligible)) == len(shas)
    weights = {s: 1. if mode == "ID" else 1/shas[meta[s]["sha"]] if mode == "SHA"
               else 1/counts[group[s]] for s in eligible}
    total = math.fsum(weights.values())
    costs = {s: 1/all_shas[meta[s]["sha"]] if mode == "SHA" else 1 for s in ids}
    def recall(data, s, a):
        return 100*data[s, a]["hits"]/int(meta[s]["events"])
    data = decisions["early"]
    grouped = defaultdict(list)
    for s in eligible:
        grouped[group[s]].append(s)
    numerators, denominators = [], []
    for members in grouped.values():
        denominators.append(math.fsum(weights[s] for s in members))
        numerators.append([math.fsum(weights[s]*(recall(data, s, a)-recall(data, s, b))
                                     for s in members) for a, b in pairs])
    stats = list(interval(numerators, denominators))
    for tie, table in decisions.items():
        totals = {a: {k: math.fsum(costs[s]*table[s, a][k] for s in ids) for k in COST}
                  for a in arms}
        rates = {a: math.fsum(weights[s]*recall(table, s, a) for s in eligible)/total for a in arms}
        for j, (a, b) in enumerate(pairs):
            def saved(l, r):
                return math.fsum(costs[s]*len(table[s, l]["hit"]-table[s, r]["hit"]) for s in ids)
            result = dict(view=mode, tie=tie, arm=a, ref=b, ids=len(ids), units=len(grouped),
                          recall=rates[a], ref_recall=rates[b], pp=rates[a]-rates[b],
                          gained=saved(a, b), lost=saved(b, a), **totals[a],
                          **{"ref_"+k: v for k, v in totals[b].items()})
            if tie == "early":
                assert abs(result["pp"]-stats[j][0]) < 1e-9
                result.update(zip(("lo", "hi", "joint_lo", "joint_hi"), stats[j][1:]))
            yield result


def build():
    meta, arms, decisions = load()
    e0 = [s for s in meta if meta[s]["pool"] == "E0"]
    assert len(e0) == 450
    views = {"E0": e0, "E0.linked": e0, "E0.family": e0}
    if len(meta) == 559:
        g2, = [g for g, n in Counter(r["group"] for r in meta.values() if r["pool"] == "E1").items() if n == 25]
        views.update(group=list(meta), **{"no-g2": [s for s in meta if meta[s]["group"] != g2]},
                     linked=list(meta), family=list(meta))
    else:
        assert len(meta) == 450
    views.update(ID=list(meta), SHA=list(meta))
    for st in sorted(set(r["stratum"] for r in meta.values())):
        views[st] = [s for s in meta if meta[s]["stratum"] == st]
    for small in (True, False):
        views["K1" if small else "K2+"] = [s for s in meta if (meta[s]["K"] == "1") == small]
    pairs = [(a, BASE) for a in arms if a != BASE]
    for base in ("gap480", "floor.gap480"):
        pairs.extend((base+"."+b, base) for b in ("OM", "W6"))
    pairs.append(("run.OM", "run.B0"))
    rows = [r for view, ids in views.items() for r in summarize(meta, arms, decisions, view, ids, pairs)]
    out = io.StringIO()
    writer = csv.DictWriter(out, rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return {"estimates.csv": out.getvalue(), "TABLES.md": render(rows, len(meta))}


def render(rows, n):
    lines = ["# BUDGET｜已曝光資料上的探索", "",
             "每個成本欄為策略／對照。SHA 列按輸入內平均加總。區間按版本跨 23 對同時校正，"
             "個別區間與取晚、同分先碰最少事件的成本見 [estimates.csv](estimates.csv)。",
             "K 為原名額，席為實用數，段合併相接窗；高點與高段限出窗支超前綴 p99 的正常部分。", ""]
    early = [r for r in rows if r["tie"] == "early"]
    for view in (["group", "E0"] if n == 559 else ["E0"])+["Q1", "Q2"]:
        lines.extend([f"## {view}", "",
                      "|版本或策略 − 對照|組或塊|召回差 pp [同時 95%]|新增／流失|命中|K|席|聯集|段|正常窗|正常點|高點|高段|",
                      "|---|"+"---:|"*12])
        for r in early:
            pair = r["arm"], r["ref"]
            if view.startswith("Q"):
                if pair != PRIMARY[int(view[1])-1]:
                    continue
                name = r["view"]
            else:
                if r["view"] != view:
                    continue
                name = " − ".join(pair)
            def fmt(v):
                return f"{v:,.2f}".rstrip("0").rstrip(".")
            costs = [fmt(r[k])+"/"+fmt(r["ref_"+k]) for k in ["hits"]+COST[:8]]
            lines.append(f"|{name}|{r['units']}|{r['pp']:+.3f} "
                         f"[{r['joint_lo']:+.3f}, {r['joint_hi']:+.3f}]|"
                         f"{fmt(r['gained'])}/{fmt(r['lost'])}|"+"|".join(costs)+"|")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, result in build().items():
        path = HERE/name
        if args.check:
            if path.read_text() != result:
                raise SystemExit(name+" mismatch")
            print(name, "MATCH")
        else:
            path.write_text(result)
