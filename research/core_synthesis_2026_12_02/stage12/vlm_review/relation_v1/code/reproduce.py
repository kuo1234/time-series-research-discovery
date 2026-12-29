"""Public table replay for the prespecified paired comparison. Needs counts.csv, NumPy.
One row per stage/panel/file_id/arm. Only DEV and CONF real panels enter inference.
"""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

from protocol import require

FIELDS = ["single", "two60", "normal", "repeat", "long"]
HEADER = ["stage", "panel", "measure", "sources", "files", "total_diff", "estimate",
          "lo", "hi", "leave_min", "leave_max", "positive", "zero", "negative"]


def replay(rows):
    panels = defaultdict(dict)
    for r in rows:
        if r["stage"] not in ("DEV", "CONF") or r["arm"] not in ("HEIGHT_GRID", "V4"):
            continue
        by_file = panels[r["stage"], r["panel"]].setdefault(r["file_id"], {})
        require(r["file_id"] and r["source_id"] and r["arm"] not in by_file, "invalid file key")
        by_file[r["arm"]] = r
    for (stage, panel), files in sorted(panels.items()):
        sources = defaultdict(list)
        for key, pair in sorted(files.items()):
            require(set(pair) == {"HEIGHT_GRID", "V4"}, "missing arm")
            a, b = pair["HEIGHT_GRID"], pair["V4"]
            require(a["source_id"] == b["source_id"] and a["k"] == b["k"], "group or K mismatch")
            for row in (a, b):
                counts = [int(row[x]) for x in FIELDS]
                require(min(counts) >= 0 and int(row["k"]) == int(row["extra"]) <= 4, "counts or K")
                require(int(row["extra"]) == int(row["new"])+int(row["normal"])+int(row["repeat"])
                        and int(row["new"]) >= 0, "accounting")
            ds = [int(b[x])-int(a[x]) for x in FIELDS]
            require(sum((ds[0], ds[1], ds[4])) == int(b["new"])-int(a["new"]), "P0 differs")
            sources[a["source_id"]].append([ds[0]+ds[1], *ds])
        groups = [np.asarray(sources[s], dtype=np.float64) for s in sorted(sources)]
        x = np.asarray([group.mean(axis=0) for group in groups])
        num = len(groups)
        total = np.concatenate(groups).sum(axis=0)
        rng = np.random.Generator(np.random.PCG64(4218430))
        if num > 1:
            draws = rng.integers(0, num, size=(10000, num))
            ci = np.quantile(x[draws].mean(axis=1), [.025, .975], axis=0, method="linear")
            leave = (x.sum(axis=0)-x)/(num-1)
        for j, name in enumerate(["short", *FIELDS]):
            bounds = [*ci[:, j], leave[:, j].min(), leave[:, j].max()] if num > 1 else ["NA"]*4
            yield [stage, panel, name, num, len(files), int(total[j]), x[:, j].mean(), *bounds,
                   (x[:, j] > 0).sum(), (x[:, j] == 0).sum(), (x[:, j] < 0).sum()]


if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf-8", newline="") as f:
        table = list(replay(csv.DictReader(f)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
