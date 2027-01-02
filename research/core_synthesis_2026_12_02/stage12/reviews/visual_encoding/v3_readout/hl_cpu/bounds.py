"""Idealized deletion budgets from public PAPER11 counts, not model scores."""

import sys
from fractions import Fraction
from pathlib import Path

import pandas as pd


def f1(t, p, n):
    return Fraction(2 * t, max(1, 2 * t + p + n))


def main(dest):
    q = pd.read_csv(Path(__file__).resolve().parents[1] / "review/tables/per_alpha.csv")
    by = []
    for ds, g in q.groupby("dataset"):
        t, p, n = map(
            int, g[(g.arm == "H") & (g.alpha == 0.1)].iloc[0][["TP", "FP", "FN"]]
        )
        strict = max(
            f1(r.TP, r.FP, r.FN)
            for r in g.itertuples()
            if r.arm == "H" and r.alpha < 0.1
        )
        record = {
            "dataset": ds,
            "TP": t,
            "FP": p,
            "FN": n,
            "H_01": float(f1(t, p, n)),
            "H_stricter_best": float(strict),
            "no_FP_01": float(f1(t, 0, n)),
        }
        for arm in ["H", "ORIG", "B0"]:
            target = max(f1(r.TP, r.FP, r.FN) for r in g[g.arm == arm].itertuples())
            # Strict win; use exact integer ratios, including ties at 1.
            record["beat_" + arm] = next(
                (x for x in range(p + 1) if f1(t, p - x, n) > target), None
            )
        by.append(record)
    table = pd.DataFrame(by)
    for arm in ["H", "ORIG", "B0"]:
        table["beat_" + arm] = table["beat_" + arm].astype("Int64")

    # Continuous sensitivity path. Remove the same fraction of FP in every
    # dataset without losing TP. The stricter operating points are unchanged.
    def mean(r):
        t, p, n = table.TP, table.FP, table.FN
        loose = 2 * t / (2 * t + p * (1 - r) + n)
        return pd.concat([loose, table.H_stricter_best], axis=1).max(axis=1).mean()

    dest.mkdir(exist_ok=False)
    table.to_csv(dest / "budget.csv", index=False, float_format="%.10g")
    values = []
    for name, score in [
        ("ORIG", 0.600440006246),
        ("paper", 0.612),
        ("B0", 0.626767658601),
    ]:
        lo, hi = 0.0, 1.0
        assert mean(lo) < score < mean(hi)
        for _ in range(60):
            mid = (lo + hi) / 2
            if mean(mid) > score:
                hi = mid
            else:
                lo = mid
        values.append([name, score, hi, hi * table.FP.sum()])
    pd.DataFrame(
        values, columns=["reference", "target", "fraction", "FP_equivalent"]
    ).to_csv(dest / "uniform.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
