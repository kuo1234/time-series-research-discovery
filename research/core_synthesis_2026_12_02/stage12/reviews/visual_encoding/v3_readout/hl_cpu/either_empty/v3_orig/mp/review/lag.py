"""Estimate relative timing of score streams without using event labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from spot import selected
from verify import cohort, lab, sg, trial


def profile(a, b):
    # Compare shifted[t] with reference[t + lag] on identical support for all lags.
    x = a[32:-32]
    x = x - x.mean()
    den = x @ x
    r = []
    for k in range(-32, 33):
        y = b[32 + k : len(b) - 32 + k]
        y = y - y.mean()
        r.append((x @ y) / np.sqrt(den * (y @ y)))
    assert np.isfinite(r).all()
    return r


def main(a):
    rows = []
    cases = {
        "real": lambda: cohort.real(a.data),
        "spot": selected,
        "synthetic": lambda: lab.cases("full"),
    }
    for m, _, _ in cases[a.mode]():
        v = sg.read(a.vectors, m)
        for arm, ref in [
            ("D", "D000"),
            ("D100", "D000"),
            ("B", "B00"),
            ("B10", "B00"),
            ("B01", "B00"),
        ]:
            r = profile(v[arm], v[ref])
            rows.append(
                [
                    a.mode,
                    m["source"],
                    m["key"],
                    arm,
                    ref,
                    int(np.argmax(r)) - 32,
                    max(r),
                    r[32],
                    r[48],
                ]
            )
    t = pd.DataFrame(
        rows,
        columns=[
            "scope",
            "source",
            "key",
            "arm",
            "ref",
            "lead",
            "best_corr",
            "zero_corr",
            "lead16_corr",
        ],
    )
    trial.save(t, a.out)
    print(t.groupby("arm")[["lead", "best_corr", "zero_corr", "lead16_corr"]].median())
    print(t.groupby("arm").lead.agg(["min", "max"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["spot", "synthetic", "real"])
    for k in ["data", "vectors", "out"]:
        p.add_argument(k, type=Path)
    main(p.parse_args())
