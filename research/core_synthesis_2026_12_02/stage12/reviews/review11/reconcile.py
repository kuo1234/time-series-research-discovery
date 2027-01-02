"""Follow-up counterfactuals when N6 and N12 disagree at a factor of two."""

import argparse
import json
from pathlib import Path

import numpy as np

import alternatives as alt
import portable
from independent import check
from study import hit, n, write


def run(pack, out):
    check(portable.design.digest(pack.read_bytes()) == portable.SHA, "package")
    rows = portable.corrected(portable.design.roster())
    with np.load(pack, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        x = f["curves"]
    # Recompute from curves. Pass neither row labels nor other cases to the rule.
    x6 = x[:, meta["reps"].index("N6")]
    a, b, c = [alt.decode(x[:, meta["reps"].index(r)]) for r in ("N6", "N12", "N9")]
    z = alt.odd(x6, a).min(1)
    longer = (a > 0) & (np.abs(b - 2 * a) <= 0.1 * a)
    shorter = (a > 0) & (np.abs(2 * b - a) <= 0.05 * a)
    same9 = (b > 0) & (np.abs(c - b) <= 0.05 * b)
    systems = {
        "N6": a,
        "N12": b,
        "fill": np.where(a, a, b),
        "prefer_long": np.where(longer, b, a),
        "prefer_short": np.where(shorter, b, a),
        "prefer_N12": np.where(longer | shorter, b, a),
        "N9_confirms": np.where((longer | shorter) & same9, b, a),
    }
    for threshold in (0, 2, 3, 4, 5):
        systems[f"long_supported_{threshold}"] = np.where(
            longer & (z >= threshold), b, a
        )
    # Long periods are observed over few cycles on the lag axis.
    c1, c2, c3 = alt.odd(x6, a, shape=True).T
    for cycles in [1.25, 1.5, 2, 3]:
        change = longer & (b * cycles >= 600)
        systems[f"cycles_{cycles}"] = np.where(change, b, a)
        systems[f"cycles_{cycles}_confirm"] = np.where(change & same9, b, a)
        systems[f"cycles_{cycles}_shape"] = np.where(
            change & (c2 > 0.10 * c1) & (np.abs(c3) < 0.10 * c1), b, a
        )
    task = np.array([r["task"] for r in rows])
    t = np.array([r["p"] for r in rows], dtype=float)
    alpha = np.array([r["alpha"] for r in rows])
    b0 = (task == "B") & (alpha == 0)
    t[b0] /= 2
    pos = task == "D"
    ref = hit(a, t) & pos
    recover = hit(b, t) & pos & ~ref
    check(n(recover) == 11 and n(ref) == 763, "reference")
    details = []
    for key, v in systems.items():
        good = hit(v, t)
        details.append(
            {
                "method": key,
                "D10": n(good & pos),
                "D2": n(hit(v, t, 50) & pos),
                "near": n(good & pos & (t <= 48)),
                "gain": n(good & pos & ~ref),
                "loss": n(~good & ref),
                "recovered_of11": n(good & recover),
                "neg": n((task == "negative") & (v > 0)),
                "B0": n(good & b0),
                "B015": n(good & (task == "B") & (alpha == 0.15)),
                "A": n(good & (task == "A")),
                "C": n(good & (task == "C")),
            }
        )
    write(out / "reconcile.csv", details)
    write(
        out / "misses11.csv",
        (
            {
                "index": i,
                "wave": rows[i]["wave"],
                "target": round(t[i], 4),
                "N6": a[i],
                "N9": c[i],
                "N12": b[i],
                "N6_odd": round(z[i], 4),
                "longer": int(longer[i]),
                "shorter": int(shorter[i]),
            }
            for i in np.flatnonzero(recover)
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.pack, args.out)
