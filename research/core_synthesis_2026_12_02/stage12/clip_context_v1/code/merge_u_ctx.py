"""Merge and verify U350 score parts into private/eval/U/scores/U350/<key>.csv.gz, then write DONE.

python3 merge_u_ctx.py WORK   (adapted copy of the previous round's merge_u.py)
Each key must have exactly one part per settings.csv row (8) with 33 rows, matching key/w/setting,
no ERROR, OK values finite in [0, 1] and no .err file. Per-part seconds and hosts go to score_time.csv.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

W = Path(sys.argv[1])
E = W / "private" / "eval" / "U"
B = E / "bundles" / "U350"
S = E / "scores" / "U350"
COLS = ["scope", "key", "method", "direction", "w", "mode", "alpha", "metric", "value", "status",
        "constant_curve", "n_predicted", "empty_alarm", "host"]
OKS = {"OK", "UNDEFINED", "NO_POSITIVE", "NO_NEGATIVE"}
man = list(csv.DictReader(open(B / "manifest.csv", newline="")))
sets = list(csv.DictReader(open(B / "settings.csv", newline="")))
assert len(man) == 350 and len(sets) == 8, "roster or settings size"
problems, hosts, status, timing, digests = [], Counter(), Counter(), [], []
for r in man:
    k = r["key"]
    out = io.StringIO()
    wr = csv.writer(out, lineterminator="\n")
    wr.writerow(COLS)
    for i, s in enumerate(sets):
        part = S / "parts" / f"{k}__{i:02d}.csv.gz"
        if (S / "parts" / f"{k}__{i:02d}.err").exists():
            problems.append(f"{k} {i}: .err")
        if not part.exists():
            problems.append(f"{k} {i}: missing")
            continue
        rows = list(csv.DictReader(gzip.open(part, "rt", newline="")))
        if len(rows) != 33 or {(x["key"], x["method"], x["direction"], x["w"]) for x in rows} != \
                {(k, s["method"], s["direction"], r["w"])}:
            problems.append(f"{k} {i}: rows/identity")
        timing.append(dict(key=k, method=s["method"], direction=s["direction"],
                           host=rows[0]["host"], seconds=rows[0]["seconds"]))
        hosts[rows[0]["host"]] += 1
        for x in rows:
            status[x["status"]] += 1
            if x["status"] not in OKS:
                problems.append(f"{k} {i}: status {x['status']} {x['mode']} {x['alpha']} {x['metric']}")
            elif x["status"] == "OK":
                v = float(x["value"])
                if not (math.isfinite(v) and -1e-12 <= v <= 1 + 1e-12):
                    problems.append(f"{k} {i}: value {v}")
            elif x["value"] != "":
                problems.append(f"{k} {i}: value on {x['status']}")
            wr.writerow([x[c] for c in COLS])
    data = gzip.compress(out.getvalue().encode(), mtime=0)
    tmp = S / f".{k}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, S / f"{k}.csv.gz")
    digests.append(f"{k} {hashlib.sha256(data).hexdigest()}")
with open(S / "score_time.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["key", "method", "direction", "host", "seconds"])
    w.writeheader()
    w.writerows(timing)
listing = "\n".join(digests) + "\n"
(S / "FILES.sha256").write_text(listing)
rec = dict(keys=len(man), settings=len(sets), parts=len(timing), rows=sum(status.values()), status=dict(status),
           hosts=dict(hosts), n_problems=len(problems), problems=problems[:200],
           files_sha256=hashlib.sha256(listing.encode()).hexdigest(),
           bundle_ready=(B / "READY").read_text().split(), checked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
(S / "score_checks.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
if not problems:
    (S / ".DONE.tmp").write_text(f"keys={len(man)}\nparts={len(timing)}\nfiles_sha256={rec['files_sha256']}\n"
                                 f"hosts={json.dumps(dict(hosts), sort_keys=True)}\n")
    os.replace(S / ".DONE.tmp", S / "DONE")
print("DONE" if not problems else f"INCOMPLETE {len(problems)}", dict(hosts), dict(status))
