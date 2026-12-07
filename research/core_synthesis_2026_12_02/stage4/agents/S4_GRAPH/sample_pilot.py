"""Recreate the preregistered 27/10/3 pilot draw from the DEV-A E20 metadata list."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv", type=Path)
    ap.add_argument("output_csv", type=Path)
    args = ap.parse_args()
    quota = {"MULTI": 27, "UCR": 10, "NONUCR": 3}
    rng = np.random.default_rng(202712070401)
    data = pd.read_csv(args.input_csv).sort_values(
        ["stratum", "group", "name"], kind="stable"
    )
    chosen = []
    used_groups = set()
    for stratum in ("MULTI", "UCR", "NONUCR"):
        subset = data[data.stratum == stratum]
        groups = sorted(subset.group.unique().tolist())
        order = rng.permutation(len(groups))
        selected = 0
        for index in order:
            group = groups[int(index)]
            if group in used_groups:
                continue
            options = subset[subset.group == group].sort_values("name", kind="stable")
            chosen.append(options.iloc[int(rng.integers(len(options)))])
            used_groups.add(group)
            selected += 1
            if selected == quota[stratum]:
                break
        if selected != quota[stratum]:
            raise RuntimeError(f"could not meet {stratum} quota: {selected}/{quota[stratum]}")
    sample = pd.DataFrame(chosen).reset_index(drop=True)
    if len(sample) != 40 or sample.group.nunique() != 40:
        raise AssertionError("pilot draw must contain 40 unique groups")
    if sample.groupby("stratum").size().to_dict() != quota:
        raise AssertionError("stratum quota mismatch")
    sample.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
