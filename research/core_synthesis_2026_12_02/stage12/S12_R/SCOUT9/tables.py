"""Offline arithmetic only: public summaries and R01 length metadata."""
import csv
import math
import sys
from pathlib import Path
from statistics import NormalDist

root = Path(__file__).resolve().parent
with (root.parent / "R01/index.csv").open() as f:
    lengths = [int(r["T"]) for r in csv.DictReader(f) if r["E"] == "0"]
assert (len(lengths), min(lengths), max(lengths)) == (450, 1000, 900000)
views = sum(t // 60 - 3 for t in lengths)
assert views == 489018
sd = (3.291 - .557) * math.sqrt(225) / 3.92
z = NormalDist().inv_cdf
needs = [math.ceil(((z(.975) + z(.8)) * sd / d) ** 2) for d in (1.86, 1)]
print(sd, needs)
points = [994*7.5*3600*200, 112*3600*256, 89*365*144,
          98*24*3600*200, 84*24.5*3600*128]
with (root / "candidates.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(points)
report = (root / "REPORT.md").read_text() if "--check" in sys.argv else ""
for i, (r, p) in enumerate(zip(rows, points), 1):
    assert None not in r and all(r.values()) and int(r["rank"]) == i
    assert int(r["nominal_total_points"]) == p and int(r["views"]) == p / 60
    assert r["hours"] == f"{p/60*9534/views/3600:.2f}"
    for keys in (("source", "access_license", "domain", "independent_units",
                  "one_channel_series", "channel_rule", "length_rate", "views", "hours"),
                 ("source", "label_semantics_and_author", "quality",
                  "documented_prevalence", "prefix", "lineage", "decision")):
        line = "|" + "|".join(r[k] for k in keys) + "|"
        print(line)
        if "--check" in sys.argv:
            assert line in report and r["url"] in report
if "--check" in sys.argv:
    assert all(f"**{n} 組**" in report for n in needs)
    print("TABLES_MATCH")
