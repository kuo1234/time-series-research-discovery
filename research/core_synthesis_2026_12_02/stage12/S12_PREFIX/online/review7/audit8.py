"""Read-only v3 release-score replay. Run from lab's online/review7; stdout JSON."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read(name):
    with open(name) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def pooled(streams, cap):
    normal = np.concatenate([z[mask] for z, mask, _ in streams])
    # Exclude the entire first tied batch that would exceed the budget.
    cutoff = np.sort(normal)[-cap-1]
    hits = first = 0
    for z, _, inside in streams:
        alarm = z > cutoff
        hits += int((alarm & inside).any())
        first += int(alarm.any() and inside[alarm.argmax()])
    return [int((normal > cutoff).sum()), hits, first]


events = read("test_events.csv")
aliases = read("pr123_review6_aliases.csv")
counts = Counter(r["group"] for r in aliases.values())
g2 = sorted(counts, key=lambda g: (-counts[g], g))[1]
entries = json.loads(Path("v3_manifest.json").read_text())["completed"]
paths = {r["id"]: r for r in entries.values()}
assert len(aliases) == 109
streams = {"F1": [], "ppp": [], "SC16": []}
local = {m: [0, 0, 0] for m in ("F1", "ppp")}
ranks = {}
for sid, alias in aliases.items():
    event = events[sid]
    assert event["source"] == "E1"
    path = Path("../out/full_e1_synthetic_v3") / paths[sid]["scores_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == paths[sid]["scores_sha256"]
    a, b = int(event["event_start"]), int(event["event_stop"])
    with np.load(path) as d:
        t = d["test_emitted_at"]
        np.testing.assert_array_equal(t, d["test_query_start"] + 239)
        inside = (a <= t) & (t < b)
        normal = (t < a) | (t-239 >= b)
        budget = None
        for arm, key in zip(streams, ("F1_ALL_", "ppp_ALL_", "F1_Cself_Rcross_K16_")):
            if key+"prefix" not in d:
                assert arm == "SC16" and not np.isfinite(d["F1_ALL_prefix"]).any()
                continue
            sign = -1 if arm == "SC16" else 1
            p = sign * d[key+"prefix"].astype(float)
            p = p[np.isfinite(p)]
            if not p.size:
                continue
            y = sign * d[key+"test"].astype(float)
            assert np.isfinite(y).all()
            scale = np.ptp(np.quantile(p, [.25, .75])) or np.std(p) or 1.
            z = (y - np.quantile(p, .99)) / scale
            streams[arm].append((z, normal, inside))
            if arm == "SC16" or not inside.any():
                continue
            if arm == "F1":
                budget = (z[normal] > 0).sum()
            assert budget is not None
            best = y[inside].max()
            cost = int((y[normal] >= best).sum())
            n = normal.sum()
            for j, cap in enumerate((budget, n//100, (n+99)//100)):
                local[arm][j] += int(cost <= cap)
            if alias["group"] == g2:
                ranks.setdefault(sid, {})[arm] = [int((y > best).sum())+1,
                                                   int((y >= best).sum()), cost]

assert all(len(rows) == 106 for rows in streams.values())
print(json.dumps(dict(ranks=ranks, local=local, pooled={
    cap: {m: pooled(rows, cap) for m, rows in streams.items()} for cap in (789, 370)
}), sort_keys=True, indent=2))
