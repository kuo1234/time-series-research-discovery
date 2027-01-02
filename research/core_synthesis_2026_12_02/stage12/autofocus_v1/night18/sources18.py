"""Leave-one-source-out diagnostics for the three primary contrasts, from public totals."""
import csv
import math
from pathlib import Path
import sys

PRIMARY = ("R18", "B18", "C18")


def influence(folder):
    with (folder/"cluster.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["comparison"] in PRIMARY]
    with (folder/"paired.csv").open(newline="") as f:
        paired = {r["comparison"]:r for r in csv.DictReader(f) if r["comparison"] in PRIMARY}
    for key in PRIMARY:
        subset = sorted((r for r in rows if r["comparison"] == key), key=lambda r:int(r["group"]))
        assert [int(r["group"]) for r in subset] == list(range(23))
        n = sum(int(r["n"]) for r in subset)
        assert n == 822
        total = math.fsum(float(r["total"]) for r in subset)
        ref = paired[key]
        assert abs(total/n-float(ref["estimate"])) < 1e-10
        for i, r in enumerate(subset):
            count, value = int(r["n"]), float(r["total"])
            yield dict(panel="Full822", comparison=key, arm=ref["arm"], reference=ref["reference"],
                       metric=ref["metric"], group=i, n=count, missing=0, status="DESCRIPTIVE",
                       source_delta=value/count, contribution=value/n, retained=n-count,
                       without=(total-value)/(n-count))


if __name__ == "__main__":
    assert __debug__
    folder = Path(sys.argv[1])
    rows = list(influence(folder))
    with (folder/"influence.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
