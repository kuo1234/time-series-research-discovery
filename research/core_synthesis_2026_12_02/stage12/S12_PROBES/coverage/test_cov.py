"""CPU checks for the coverage layout. Run with cwd = S12_PROBES."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cov import layout  # noqa: E402


def covered(ids, w, length):
    mark = np.zeros(length, bool)
    for s in ids:
        mark[s:s+w] = True
    return mark


def old_ids(n, w, d):
    """Original views.shifted (stride 60, middle stops at a+h)."""
    starts = np.arange(0, n-w+1, 60)
    a, m, h = d["a"], d["length"], d["target"]
    left = np.flatnonzero(starts+w <= a)
    right = np.flatnonzero(starts >= a+m)
    middle = np.arange(60*len(left), min(a+h, n+h-m-w+1), 60)
    return np.r_[starts[left], middle, starts[right]+h-m]


design = [d for d in json.loads(Path("design.json").read_text()) if d["a"] is not None]
assert len(design) == 204*8
gaps = {}
for d in design:
    n, p, a, m, h = (d[k] for k in ("n", "p", "a", "length", "target"))
    for w in (p, 240):
        for s in {min(60, p), 60}:
            if s > w:
                continue
            _, ids, *_ = layout(n, w, s, d)
            end = ids[-1]+w
            assert covered(ids, w, end).all(), (d["id"], d["kind"], w, s)
            assert end > n+h-m-s, "tail shorter than one stride"
            if h == m:
                assert np.array_equal(ids, np.arange(0, n-w+1, s))
    if p < 60:
        ids = old_ids(n, p, d)
        mark = covered(ids, p, n+h-m)
        if not mark[a:a+h].any():
            gaps[d["kind"]] = gaps.get(d["kind"], 0)+1
            assert d["kind"] != "SPIKE" or a % 60 >= p
# Codex review §二-3: 24 SPIKE, 4 SHAPE, 1 PER×0.5 events had no V0-PER window at all.
assert gaps == {"SPIKE": 24, "SHAPE": 4, "PER×0.5": 1}, gaps
print("COVERAGE_LAYOUT_PASS", gaps)
