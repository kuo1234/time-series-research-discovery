"""Probe whether a V4 peak helps at a location proposed without truth."""

import json

import numpy as np
import pandas as pd

from replay import args, choose, cohort, report, sha, values


def propose(x, selected):
    # Single mark per window. No label used to select windows or propose points.
    b0 = selected + np.array([np.argmax(x["B0"][s : s + 240]) for s in selected])
    points = {"B0": b0}
    for arm in ["V3", "V4"]:
        proposals = []
        for s, p in zip(selected, b0):
            l = max(s, p - 16)
            h = min(s + 240, p + 17)
            proposals.append(l + np.argmax(x[arm][l:h]))
        points[arm] = np.array(proposals)
    return points


def run(root, z, out):
    _, truth = cohort()
    data = []
    for entry in json.loads((z / "random40/sample.json").read_text()):
        sid = entry["id"]
        key = sha(sid.encode())[:24]
        x = {
            k: np.load(z / "random40/points" / f"{key}_{k}.npy").astype(float)
            for k in ["B0", "V3", "V4"]
        }
        starts, f = values(x["B0"], entry["cut"])
        for method in ["mean", "excess"]:
            selected = choose(starts, f[method])
            points = propose(x, selected)
            for j, (a, b) in enumerate(truth[sid]):
                if b - a > 60:
                    continue
                inside = (selected < b) & (selected + 240 > a)
                for arm, p in points.items():
                    distance = np.maximum(0, np.maximum(a - p, p - b + 1))
                    d = distance[inside].min() if inside.any() else np.nan
                    data.append(
                        {
                            "id": sid,
                            "event": j,
                            "width": b - a,
                            "method": method,
                            "arm": arm,
                            "d": d,
                            "exact": 100 * int(d == 0),
                            "near": 100 * int(d <= 4),
                            "seen": int(inside.any()),
                        }
                    )
    table = pd.DataFrame(data)
    table.to_csv(out / "refinement_events.csv", index=False)
    result = []
    for method, q in table.groupby("method"):
        for name, t in [
            ("short", q),
            ("one", q[q.width == 1]),
            ("two60", q[q.width > 1]),
        ]:
            for cond in [False, True]:
                a = t[t.seen == 1] if cond else t
                means = a.groupby(["arm", "id"])[["exact", "near"]].mean()
                for arm in ["B0", "V3", "V4"]:
                    m = means.loc[arm]
                    delta = m - means.loc["B0"]
                    row = {
                        "policy": method,
                        "scope": name,
                        "restricted": cond,
                        "arm": arm,
                        "n": len(m),
                        "events": len(a) // 3,
                        "exact": m.exact.mean(),
                        "near": m.near.mean(),
                        "up": (delta.near > 0).sum(),
                        "down": (delta.near < 0).sum(),
                    }
                    row["near_delta"], row["lo"], row["hi"] = report(delta.near)
                    result.append(row)
    t = pd.DataFrame(result)
    print(t.query("arm!='V3' and not restricted").round(3).to_string(index=False))
    t.to_csv(out / "refinement.csv", index=False)


if __name__ == "__main__":
    assert __debug__
    run(*args())
