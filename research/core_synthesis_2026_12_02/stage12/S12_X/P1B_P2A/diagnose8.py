"""Replay the original synthetic caches; no encoding or new validation."""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from score import unit


def curves(c, starts):
    # Same alignment as validate7.measure; extend left to lag 8 for inspection.
    z = np.zeros((1200, 896), np.float32)
    count = np.zeros(len(z), int)
    for start, block in zip(starts//4, c-c.mean(0)):
        z[start:start+60] += block.repeat(4, axis=0)
        count[start:start+60] += 1
    assert count.min() > 0
    z = unit(z/count[:, None].astype("f"))
    for block in (z, z[:600], z[600:]):
        g = block@block.T
        assert np.all(np.diag(g) > .5)
        yield np.array([g.diagonal(h).mean() for h in range(2, 151)])


out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["key", "sha", "part", "curve"])
with open("validation7.csv") as f:
    for row in csv.DictReader(f):
        path = Path(row["key"]+".npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha"]
        with np.load(path) as z:
            for part, curve in zip(("full", "left", "right"), curves(z["col"], z["start"])):
                assert float(curve[int(row[part])//4-2]) == float(row[part+"_sim"])
                out.writerow([row["key"], row["sha"], part, " ".join(map(str, curve.tolist()))])
