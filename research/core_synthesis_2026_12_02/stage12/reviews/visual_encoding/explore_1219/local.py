"""Post hoc radius sensitivity and same-phase, event-free negative controls."""

import json

import numpy as np
import pandas as pd

from replay import args, cohort, report, sha


def measure(y, a, b, cut, r):
    lo = max(cut, a - r)
    z = y[lo : b + r]
    j = int(z.argmax())
    ties = np.flatnonzero(z == z[j]) + lo
    early = ties[0]
    distances = np.maximum(0, np.maximum(a - ties, ties - b + 1))
    return early, int(distances[0]), len(ties), int(distances.min())


def run(root, z, out):
    meta, truth = cohort()
    details = []
    for row in json.loads((z / "random40/sample.json").read_text()):
        sid = row["id"]
        ev = truth[sid]
        cut = meta.at[sid, "train_end"]
        n = meta.at[sid, "T"]
        mask = np.zeros(n, int)
        for a, b in ev:
            mask[a:b] = 1
        prefix = np.r_[0, mask.cumsum()]
        for j, (a, b) in enumerate(ev):
            w = b - a
            if w > 60:
                continue
            iso = int(((ev[:, 0] < b + 120) & (ev[:, 1] > a - 120)).sum() == 1)
            # Same width and phase, full context, nearest eligible on each side.
            grid = np.arange(cut + 120 + (a - cut - 120) % 60, n - w - 120 + 1, 60)
            valid = grid[prefix[grid + w + 120] == prefix[grid - 120]]
            pseudo = [*valid[valid < a][-1:], *valid[valid > a][:1]]
            if a < cut + 120 or b + 120 > n:
                pseudo = []
            for arm in ["B0", "V3", "V4"]:
                path = (
                    z
                    / "random40/points"
                    / (sha(sid.encode())[:24] + "_" + arm + ".npy")
                )
                y = np.load(path, mmap_mode="r", allow_pickle=False)
                for radius in [16, 60, 120]:
                    peak, d, ties, best = measure(y, a, b, cut, radius)
                    base = [measure(y, s, s + w, cut, radius)[1] for s in pseudo]
                    details.append(
                        {
                            "id": sid,
                            "j": j,
                            "a": a,
                            "b": b,
                            "w": w,
                            "isolated": iso,
                            "arm": arm,
                            "r": radius,
                            "peak": peak,
                            "dist": d,
                            "ties": ties,
                            "best": best,
                            "near": 100 * int(d <= 4),
                            "lift": np.mean(base) - d if base else np.nan,
                        }
                    )
    d = pd.DataFrame(details)
    d.to_csv(out / "radius_events.csv", index=False)
    summaries = []
    for name, q in [
        ("short", d),
        ("isolated", d[d.isolated == 1]),
        ("one", d[d.w == 1]),
        ("two60", d[d.w > 1]),
    ]:
        for r, t in q.groupby("r"):
            agg = t.groupby(["arm", "id"])[["dist", "near", "best", "lift"]].mean()
            for arm in ["B0", "V3", "V4"]:
                m = agg.loc[arm]
                record = {
                    "scope": name,
                    "r": r,
                    "arm": arm,
                    "events": len(t) // 3,
                    "ids": len(m),
                    "control_ids": m.lift.count(),
                }
                for k in m.columns:
                    delta = (m[k] - agg.loc["B0", k]).dropna()
                    record[k] = m[k].mean()
                    if len(delta):
                        record[k + "_delta"], record[k + "_lo"], record[k + "_hi"] = (
                            report(delta)
                        )
                summaries.append(record)
    table = pd.DataFrame(summaries)
    table.to_csv(out / "radius.csv", index=False)
    print(
        table[table.arm.isin(["B0", "V4"])][
            [
                "scope",
                "r",
                "arm",
                "ids",
                "dist",
                "dist_delta",
                "dist_lo",
                "dist_hi",
                "near",
                "near_delta",
                "best",
                "control_ids",
                "lift_delta",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        d[(d.id.str.startswith("TSBADU::558")) & (d.arm == "V4")].to_string(index=False)
    )


if __name__ == "__main__":
    assert __debug__
    run(*args())
