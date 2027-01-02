"""Atomic (key, setting) claims for distributed U350 scoring (runs on the original machine, stdlib only).

python3 claim_u_ctx.py HOST  ->  "U350 KEY IDX" | "WAIT" | "END"
Adapted copy of the previous round's claim_u.py. Work tree = parent of this code directory.
Remote hosts need the marker private/eval/U/synced/HOST/U350. Longest series first.
"""
import csv
import os
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parent.parent
E = W / "private" / "eval" / "U"
B = E / "bundles" / "U350"
host = sys.argv[1]
if not (B / "READY").exists() or (host != "orig" and not (E / "synced" / host / "U350").exists()):
    print("WAIT")
    sys.exit(0)
claims = E / "claims" / "U350"
claims.mkdir(parents=True, exist_ok=True)
taken = set(os.listdir(claims))
with open(B / "settings.csv", newline="") as f:
    sets = list(csv.DictReader(f))
with open(B / "manifest.csv", newline="") as f:
    man = list(csv.DictReader(f))
cands = []
for r in man:
    for i, s in enumerate(sets):
        tag = f"{r['key']}__{i:02d}"
        if tag not in taken:
            cands.append((-int(r["T"]), tag))
for _, tag in sorted(cands):
    try:
        os.mkdir(claims / tag)
    except FileExistsError:
        continue
    (claims / tag / "by").write_text(f"{host} {time.time():.3f}\n")
    k, i = tag.split("__")
    print("U350", k, int(i))
    sys.exit(0)
print("END")
