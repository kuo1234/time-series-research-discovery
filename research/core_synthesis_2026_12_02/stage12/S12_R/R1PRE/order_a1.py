"""Only public metadata; id in A1 means the source record, before pseudonymization."""
import csv
from hashlib import sha256
from pathlib import Path
import acquire

ROOT = Path(__file__).resolve().parent/"A1"


def ordered():
    with (ROOT/"expected.csv").open() as f:
        rows = list(csv.DictReader(f))
    if rows != acquire.roster(ROOT):
        raise ValueError("metadata mismatch")
    for r in rows:
        r["order_sha"] = sha256(f"{r['record']}|S12-R1-MGH|A1".encode()).hexdigest()
    rows.sort(key=lambda r:r["order_sha"])
    for i, r in enumerate(rows):
        r.update(rank=str(i+1), batch=f"B{i//100+1}" if i < 300 else "")
    return rows


if __name__ == "__main__":
    rows = ordered()
    with (ROOT/"order.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (ROOT/"LOCK").open("x") as f:
        for name in (*acquire.ROOT_FILES, "expected.csv", "order.csv"):
            print(acquire.sha(ROOT/name), name, sep="  ", file=f)
