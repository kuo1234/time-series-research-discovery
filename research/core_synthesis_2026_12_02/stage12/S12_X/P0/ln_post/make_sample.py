#!/usr/bin/env python3
"""Mechanical ln_post sample (PLAN §6) from out/events.csv + out/verify.csv. Stdlib only."""
import csv, hashlib
from pathlib import Path
H = Path(__file__).resolve().parents[1]
v = {r["id"]: r for r in csv.DictReader(open(H / "out/verify.csv"))}
hit = {}
for r in csv.DictReader(open(H / "out/events.csv")):
    hit[r["system"], r["id"]] = int(r["hit"])
ids = sorted(v)
why = {}
for i in ids:
    tags = []
    if hit["L6", i] != hit["B0", i]: tags.append("L6!=B0")
    if hit["L6", i] != hit["B0max", i]: tags.append("L6!=B0max")
    if any(hit[a, i] for a in ("L4", "L6", "L8", "L10", "M5")) and not hit["B0", i] and not hit["B0max", i]:
        tags.append("797type")
    if tags: why[i] = tags
groups = sorted({v[i]["group_id"] for i in ids})
for g in groups:
    if not any(v[i]["group_id"] == g for i in why):
        ctrl = sorted((hashlib.sha256(i.encode()).hexdigest(), i) for i in ids
                      if v[i]["group_id"] == g and hit["B0", i] and hit["L6", i])
        if ctrl: why[ctrl[0][1]] = ["control"]
views = lambda i: int(v[i]["n_views"])
CAP = 30000
sel = sorted(why, key=lambda i: ("797type" not in why[i], views(i), i))
out, tot = [], 0
for i in sel:
    if tot + views(i) > CAP and "797type" not in why[i]:
        continue
    out.append(i); tot += views(i)
with open(H / "ln_post/sample.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "group_id", "T", "train_end", "n_views", "why"])
    for i in sorted(out):
        w.writerow([i, v[i]["group_id"], v[i]["T"], v[i]["train_end"], v[i]["n_views"], "+".join(why[i])])
print(len(out), "series", tot, "views; dropped", sorted(set(why) - set(out)))
