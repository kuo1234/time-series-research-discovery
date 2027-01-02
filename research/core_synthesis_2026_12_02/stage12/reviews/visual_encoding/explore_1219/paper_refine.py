"""Optional CPU-only follow-up in the existing PAPER11 working directory."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from refine import propose
from replay import choose, read, sha, values


def evaluate_row(sid, dataset, matched, x, policies, ev):
    out = []
    ix, f = values(x["B0"], 0)
    a, b = ev.T
    for policy, starts in policies.items():
        selected = choose(ix, f[policy])
        np.testing.assert_array_equal(starts, selected)
        anchors = propose(x, selected)
        for arm, points in anchors.items():
            inside = (selected[:, None] < b) & (selected[:, None] + 240 > a)
            distance = np.maximum(
                0, np.maximum(a - points[:, None], points[:, None] - b + 1)
            )
            for scope, mask in [
                ("one", b - a == 1),
                ("two60", (b - a > 1) & (b - a <= 60)),
                ("short", b - a <= 60),
            ]:
                out.append(
                    {
                        "key": sha(sid.encode())[:24],
                        "dataset": dataset,
                        "overlap": int(matched),
                        "policy": policy,
                        "arm": arm,
                        "scope": scope,
                        "events": int(mask.sum()),
                        "seen": int(inside[:, mask].any(0).sum()),
                        "exact": int(((distance == 0) & inside)[:, mask].any(0).sum()),
                        "near": int(((distance <= 4) & inside)[:, mask].any(0).sum()),
                    }
                )
    return out


def main():
    from evaluate import labels
    from inventory import gp, root

    inv = read("inventory.csv")
    ref = read("series.csv").set_index(["series", "arm"])
    ranked = read("rank_series.csv").set_index(["series", "method"])
    overlap = set(read("matches.csv").series)
    assert len(inv) == inv.series.nunique() == 492 and len(overlap) == 71
    result = []
    for r in inv.itertuples():
        name = r.series
        assert Path(name).name == name
        with np.load(Path("points") / (name + ".npz"), allow_pickle=False) as data:
            x = {k: data[k] for k in ["B0", "V3", "V4"]}
        for arm, y in x.items():
            assert (
                sha(y.tobytes()) == ref.at[(name, arm), "point_sha"]
                and len(y) == r.T
                and np.isfinite(y).all()
            )
        policies = {
            k: json.loads(ranked.at[(name, "B0+" + k), "starts"])
            for k in ["mean", "excess"]
        }
        d = (root / r.raw).parent
        _, _, label = gp.labels(d, name, labels(d))
        ev = np.flatnonzero(np.diff(np.r_[False, label, False].astype(int))).reshape(
            -1, 2
        )
        assert len(ev) == r.events and len(label) == r.T
        result.extend(evaluate_row(name, r.dataset, name in overlap, x, policies, ev))
    assert len(result) == 492 * 18
    pd.DataFrame(result).to_csv("paper_refine.csv", mode="x", index=False)
    print("paper_refine.csv", len(result), sha(Path("paper_refine.csv").read_bytes()))


if __name__ == "__main__":
    assert __debug__
    main()
