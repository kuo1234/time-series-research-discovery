"""Post hoc description of the sealed PILOT answers. Changes no decision and asks no model.

    python3 diagnose_probes.py PROBES_DIR      reads PILOT_*.csv, writes PILOT_diagnosis.csv
"""
import csv, sys
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1]); rows = lambda t: list(csv.DictReader(open(d / f"PILOT_{t}.csv"))); pairs = list(csv.DictReader(open(d / "PILOT_pairs.csv"))); out = []


def put(task, item, level, value, n, total): out.append(dict(stage="PILOT", task=task, item=item, level=level, value=value, n=n, total=total))


# L3: physical slot named in each single view, before the two views are combined
slot = Counter(); agree = Counter(); tot = Counter()
for r in rows("L3"):
    if r["case"] == "blank": continue
    got = [("NONE" if a in ("NONE", "UNSURE") else str(o.index(a))) for a, o in ((r["first"], r["order"]), (r["second"], r["order"][2:] + r["order"][:2]))]
    for g in got: slot[r["case"], g] += 1
    agree[r["case"]] += got[0] == got[1]; tot[r["case"]] += 1
for (c, g), n in sorted(slot.items()): put("L3", "slot named per view", c, g, n, 2 * tot[c])
for c in tot: put("L3", "both views name the same place", c, "", agree[c], tot[c])
one = Counter()
for r in rows("L3"):
    if r["case"][0] == "s" and r["case"][1:].isdigit():
        i = int(r["case"][1:])
        for k, (a, o) in enumerate(((r["first"], r["order"]), (r["second"], r["order"][2:] + r["order"][:2]))): one[k] += a in o and o.index(a) == i
for k, n in one.items(): put("L3", "exact in one view", k + 1, "", n, 80)
# G3: the same picture pair, does the answer react to the gap at all
g3 = {(r["family"], r["base"], r["case"]): r for r in rows("G3")}
for g in ("1", "4", "12", "32"):
    k = [x for x in g3 if x[2] == "two" + g]; put("G3", "same answers with and without recovery", g, "", sum((g3[x]["first"], g3[x]["second"]) == (g3[x[0], x[1], "joined" + g]["first"], g3[x[0], x[1], "joined" + g]["second"]) for x in k), len(k))
# R3: which physical relation was named, and by peak width
rel = Counter((r["case"], r["relation"]) for r in pairs if r["task"] == "R3"); n = Counter(r["case"] for r in pairs if r["task"] == "R3")
for (c, x), v in sorted(rel.items()): put("R3", "relation after both views", c, x, v, n[c])
w = Counter(); wn = Counter()
for r in pairs:
    if r["task"] == "R3" and r["case"] in ("100", "011"): wn[r["case"], r["width"]] += 1; w[r["case"], r["width"]] += r["relation"] == "12"
for k in sorted(wn, key=lambda k: (k[0], int(k[1]))): put("R3", "odd row found, by peak width", k[0], k[1], w[k], wn[k])
for t, c0 in (("L3", "s"), ("R3", "100")):
    for h in ("1", "-1"):
        s = [r for r in pairs if r["task"] == t and r["polarity"] == h and (r["case"] in ("s0", "s1", "s2", "s3", "s4") if t == "L3" else r["case"] == c0)]
        put(t, "correct by polarity", h, "", sum(r["relation"] == "slot" and r["action"] == r["case"][1] if t == "L3" else r["relation"] == "12" for r in s), len(s))
with open(d / "PILOT_diagnosis.csv", "w", newline="") as f:
    x = csv.DictWriter(f, list(out[0]), lineterminator="\n"); x.writeheader(); x.writerows(out)
for r in out: print(*[r[k] for k in ("task", "item", "level", "value", "n", "total")], sep=" | ")
