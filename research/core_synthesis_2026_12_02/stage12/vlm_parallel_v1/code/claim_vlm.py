"""Original-machine work list: only missing parts of the verified U350 trial, longest first."""
import csv


def pending(paths):
    with (paths["B"] / "settings.csv").open() as f:
        n = len(list(csv.DictReader(f)))
    with (paths["B"] / "manifest.csv").open() as f:
        files = sorted(csv.DictReader(f), key=lambda r: -int(r["T"]))
    for row in files:
        for i in range(n):
            part = paths["S"] / "parts" / f"{row['key']}__{i:02d}.csv.gz"
            if not part.exists():
                yield row["key"], i
