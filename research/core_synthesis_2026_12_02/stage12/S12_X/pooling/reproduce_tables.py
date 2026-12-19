"""CPU only: reconstruct series.csv, results.json and print Markdown tables."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "stage7/agents/S7_P1"))
from s7_p1 import paired_group_bootstrap

SEED, N = 202712162200, 10_000
METHODS = ("mean", "max", "top8", "top16", "top48", "q90", "q99")


def read(path):
    with (HERE / path).open() as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def evaluate(r, events, alerts):
    out = {k: r[k] for k in ("id", "group_id", "stratum", "train_end", "test_events")}
    n = int(r["test_points"])
    out["budget"] = math.ceil(.01 * ((n - 240) // 60 + 1))
    assert len(events) == int(r["test_events"]) and tuple(alerts) == METHODS
    a, b = np.array(events, dtype=int).reshape(-1, 2).T
    hits = {}
    for m, starts in alerts.items():
        s = np.sort(starts)
        assert len(s) == out["budget"] and np.all(np.diff(s) >= 120)
        assert s[0] >= 0 and s[-1] + 240 <= n and not (s % 60).any()
        overlap = (s[:, None] < b) & (s[:, None] + 240 > a)
        hit = hits[m] = overlap.any(axis=0)
        out[m+"_recall"] = float(hit.mean()) if len(hit) else None
        out[m+"_hits"] = int(hit.sum())
        out[m+"_rescued"] = int((hit & ~hits["mean"]).sum())
        out[m+"_lost"] = int((~hit & hits["mean"]).sum())
        out[m+"_normal"] = int((~overlap.any(axis=1)).sum())
    if events:
        assert r["FIX240_status"] == "ok" and out["mean_recall"] == float(r["FIX240_recall"]), r["id"]
    else:
        assert r["FIX240_status"] == "no_event" and not r["FIX240_recall"]
    return out, hits


def summarize(rows):
    groups = {r["id"]: r["group_id"] for r in rows if r["mean_recall"] is not None}

    def bootstrap(values):
        return paired_group_bootstrap(values, groups, replicates=N, seed=SEED)[:3]

    budget = sum(r["budget"] for r in rows)
    table = dict(series=len(rows), eligible=len(groups), groups=len(set(groups.values())),
                 events=sum(int(r["test_events"]) for r in rows), alerts=budget)
    print(f'{len(rows)} 條，召回納入 {len(groups)} 條／{table["groups"]} 組，'
          f'{table["events"]} 件事件，每法 {budget} 窗。\n')
    print("|匯總|命中|救回|新增漏報|召回 % [95% CI]|Δ 百分點 [95% CI]|純正常窗（占比）|")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        values = {r["id"]: r[m+"_recall"] for r in rows if r["id"] in groups}
        rec = bootstrap(values)
        delta = bootstrap({k: v - baseline[k] for k, v in values.items()}) if m != "mean" else (0.,)*3
        if m == "mean":
            baseline = values
        counts = {k: sum(r[m+"_"+k] for r in rows) for k in ("hits", "rescued", "lost", "normal")}
        burden = counts["normal"] / budget
        table[m] = dict(**counts, recall=rec, delta=delta, normal_fraction=burden)
        print(f'|{m}|{counts["hits"]}|{counts["rescued"]}|{counts["lost"]}|'
              f'{100*rec[0]:.3f} [{100*rec[1]:.3f}, {100*rec[2]:.3f}]|'
              f'{100*delta[0]:+.3f} [{100*delta[1]:+.3f}, {100*delta[2]:+.3f}]|'
              f'{counts["normal"]}（{burden:.2%}）|')
    return table


ref = read("../../S12_PERIOD/series.csv")
pilot = read("../../S12_TAXONOMY/pilot/selected.csv")
rows, details = [], {}
for line in (HERE / "alerts.jsonl").read_text().splitlines():
    sid, events, alerts = json.loads(line)
    row, hits = evaluate(ref[sid], events, alerts)
    rows.append(row)
    if sid in pilot:
        assert len(events) == 1 and row["mean_hits"] == int(pilot[sid]["hit"])
        details[sid] = dict(event=[int(row["train_end"])+v for v in events[0]],
                            budget=row["budget"], hit={m: int(h[0]) for m, h in hits.items()})
assert len(rows) == len(ref) == 559 and {r["id"] for r in rows} == ref.keys()
assert len(details) == len(pilot) == 11
with (HERE / "series.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
results = dict(seed=SEED, replicates=N, pilot=details)
for scope in ("all", "UCR", "TSB-MULTI", "TSB-SINGLE"):
    print(f"\n### {scope}\n")
    results[scope] = summarize([r for r in rows if scope == "all" or r["stratum"] == scope])
print("\n### 小試驗（原序列零起算 [起, 迄)，1＝命中）\n")
print("|ID|事件|額度|" + "|".join(METHODS) + "|")
print("|---|---|---:|" + "---:|" * len(METHODS))
for sid in pilot:
    d = details[sid]
    a, b = d["event"]
    print(f'|{sid.split("_")[0]}|[{a}, {b})|{d["budget"]}|' +
          "|".join(map(str, d["hit"].values())) + "|")
(HERE / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
