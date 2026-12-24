"""DEV diagnosis: where wrong raises come from, budget overruns, both-peak hits of short pairs."""
import csv, sys
from collections import Counter, defaultdict
import numpy as np
import judge as J, flow as F, core as C1, cells6 as K, design1 as D1
st = "p1dev"; rd = lambda n: list(csv.DictReader(open(K.C.WORK / f"private/synth/{st}/{n}"))); var = {r["key"]: r["variant"] for r in rd("map.csv")}; ev = defaultdict(list)
for r in rd("events_T.csv"): ev[r["key"]].append((int(r["start"]), int(r["end"])))
T1 = F.route(st); by = defaultdict(list)
for t in T1.values(): by[t["key"]].append(t)
c, v, how = Counter(), Counter(), Counter()
for t in T1.values():
    if F.sign(t) != 1: continue
    a, b = t["W"] * t["j"], t["W"] * t["j"] + t["W"]; E = ev[t["key"]]
    if any(s < b and a < e for s, e in E): continue
    g = min((max(s - b, a - e) for s, e in E), default=10**6); rf = any(s < r + 2 * t["W"] and r + t["W"] < e for r in t["ref"] for s, e in E); k = "gap<=60" if g <= 60 else "event-free file" if g == 10**6 else "far"
    c[k, "reference holds an event" if rf else "references clean"] += 1; v[var[t["key"]], k] += 1; how[t["via"], t["how"]] += 1
print("wrong raises", dict(c)); print(sorted(v.items(), key=lambda x: -x[1])[:16]); print(how)
u = Counter()
for s in ("q1", "retry", "center", "first", "micro"):
    for x in F.load(st, s)[0]: u[x["key"]] += len(x["views"])
print("files over 160:", sum(n > 160 for n in u.values()), "over 150:", sum(n > 150 for n in u.values()))
P2 = Counter()
src = {s[0]: s for s in K.source(st)}; pr = defaultdict(list)
for r in rd("pairs.csv"):
    if r["variant"] in ("T4", "D0"): pr[r["key"]].append(tuple(int(r[k]) for k in ("s1", "e1", "s2", "e2", "gap")))
for k, L in pr.items():
    z, d, P = K.load(src[k]); G = C1.curve(d, {(t["W"], t["j"]): F.sign(t) for t in by[k]})
    for t in by[k]: t["sgn"] = F.sign(t)
    for n, B in (("P0", P.tolist()), ("FULL", J.boxes_of(G, d, by[k], "micro_first"))):
        for s1, e1, s2, e2, g in L:
            q = "gap<60" if g < 60 else "gap>=60"; P2[n, q, "pairs"] += 1; x = any(s1 <= p < e1 for *_, p in B); y = any(s2 <= p < e2 for *_, p in B); P2[n, q, "both"] += x and y; P2[n, q, "one"] += x != y; P2[n, q, "same box"] += any(a < e1 and s2 < b for a, b, _ in B)
print({" ".join(k): int(n) for k, n in sorted(P2.items())})
