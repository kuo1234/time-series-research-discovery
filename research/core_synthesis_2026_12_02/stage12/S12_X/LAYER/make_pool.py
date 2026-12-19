#!/usr/bin/env python3
"""Build the E==1-only metadata manifest; never copy outcome columns."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE12 = HERE.parents[1]


def build():
    path = STAGE12 / "S12_FUSE/L/series.csv"
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        ix = {name: header.index(name) for name in ("id", "group", "E")}
        selected = {}
        for row in reader:
            if row[ix["E"]] == "1":
                sid, group = row[ix["id"]], row[ix["group"]]
                if sid in selected and selected[sid] != group:
                    raise ValueError(f"inconsistent group for {sid}")
                selected[sid] = group

    metadata = {}
    with (STAGE12 / "S12_PERIOD/series.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            sid = row["id"]
            if sid in selected:
                metadata[sid] = row

    if len(selected) != 109 or set(metadata) != set(selected):
        raise ValueError(f"expected 109 E==1 IDs with metadata, got {len(selected)}/{len(metadata)}")
    rows = []
    for sid in sorted(selected):
        row = metadata[sid]
        if row["group_id"] != selected[sid]:
            raise ValueError(f"group mismatch for {sid}")
        rows.append({k: row[k] for k in ("id", "group_id", "T", "train_end", "P0", "half", "stratum")})

    out = HERE / "pool.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} E==1 IDs / {len({r['group_id'] for r in rows})} groups: {out}")


if __name__ == "__main__":
    build()
