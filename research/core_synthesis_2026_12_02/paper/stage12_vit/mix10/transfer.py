"""Single-file, label-free local diagnostic entry point. No file I/O for user data.

Do not publish its output positions. Aggregate the counts on the original host.
"""
import json
from pathlib import Path
import numpy as np
from explore import swaps
from proxy import View
from rules import Pool
from portable import counts
from geometry import require, validate


def propose(m2, w60, layer4, old, p0, boxes):
    """Half-open boxes. Inputs are existing visual readouts, NOT the raw signal."""
    def integer(x):
        require(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)), "noninteger")
        return int(x)
    d = tuple(sorted(integer(x) for x in old))
    locks = tuple(sorted(integer(x) for x in p0))
    spans = tuple(sorted((integer(a), integer(b)) for a, b in boxes))
    scores = np.stack([m2, w60, layer4])
    require(scores.ndim == 2 and scores.shape[1] >= 240 and scores.dtype.kind in "fiu", "visual maps")
    require(len(d) == len(set(d)) and len(locks) == len(set(locks)) == len(spans), "duplicates")
    require(all(0 <= a < b <= scores.shape[1] and a <= x < b
                for (a, b), x in zip(spans, locks)), "P0 alignment")
    require(all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])), "overlapping frames")
    cfg = json.loads(Path(__file__).with_name("config.json").read_bytes())
    view = View(scores, d, locks, spans)
    u = Pool(view, cfg)
    proposals = {k: u.lab(k) for k in ("RAW", "GAIN", "TWO")}
    proposals["D"] = u.d
    more = swaps(view)
    for key in ("ONE", "PATCH_ONLY", "BAND", "UNION1", "UNION2", "ALIGN1", "ALIGN2"):
        proposals[key] = more[key]
    for path in proposals.values():
        validate(u.n, u.d, u.p, u.q, path)
    return {k: sorted(x) for k, x in proposals.items()}, counts(u.n, d, locks, u.q)
