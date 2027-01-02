"""Run in lab S12_WHITEN; emit per-reference SC counts to stdout."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

expected = {r["sha"]: r["id"] for r in json.loads(Path("summary.json").read_text())}
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("target bank mode donor start event normal distance".split())
for path in sorted(Path("cache").glob("*/windows.npz")):
    with np.load(path) as z:
        if "A_PCW_SC_index" not in z:
            continue
        target = str(z["target"])
        assert expected.pop(hashlib.sha256(path.read_bytes()).hexdigest()) == target
        over = z["over"]
        for bank in ("v3", "A", "B", "C"):
            refs = list(zip(z[bank+"_id"], z[bank+"_start"]))
            assert len(set(refs)) == len(refs) == 16
            for mode in ("L2", "pos", "PCW"):
                key = f"{bank}_{mode}_SC"
                idx = z[key+"_index"]
                assert idx.shape == (len(over), 225, 5) and idx.max() < 16
                event, normal = (np.bincount(idx[m].ravel(), minlength=16)
                                 for m in (over, ~over))
                dist = np.bincount(idx.ravel(), z[key+"_distance"].ravel(), minlength=16)
                for j, (donor, start) in enumerate(refs):
                    out.writerow([target, bank, mode, donor, start, event[j], normal[j], dist[j]])
assert not expected
