"""Reproduce S4_BLINDX's label-free stratified sample on kuo."""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path("/home/p76141495/core2612/S4_MAIN/lab_remote/code")
OUTPUT = Path(os.environ.get("S4BLINDX_SAMPLE_OUT", "/home/p76141495/core2612/S4_BLINDX/SAMPLE.csv"))
SEED = 20261207
COUNTS = {"UCR": 10, "MULTI": 10, "NONUCR": 10}


def n_views(T: int) -> int:
    n = max(1, max(T - 240, 0) // 60 + 1)
    last_start = max(T - 240, 0) // 60 * 60
    if last_start + 240 < T:
        n += 1
    return n


def main():
    listing = pd.read_csv(CODE / "e20_list.csv").sort_values("name")
    result_files = glob.glob(str(CODE / "e20_s*.csv"))
    metadata = (
        pd.concat(
            [pd.read_csv(path)[["series", "group", "stratum", "T"]] for path in result_files],
            ignore_index=True,
        )
        .drop_duplicates("series")
        .rename(columns={"series": "name"})
    )
    eligible = listing.merge(metadata, on=["name", "group", "stratum"], how="inner").sort_values("name")
    rng = np.random.default_rng(SEED)
    used_groups = set()
    rows = []
    for stratum, count in COUNTS.items():
        pool = eligible[eligible["stratum"] == stratum]
        order = rng.permutation(len(pool))
        selected = 0
        for index in order:
            row = pool.iloc[int(index)]
            group = str(row["group"])
            if group in used_groups:
                continue
            used_groups.add(group)
            T = int(row["T"])
            rows.append(
                {
                    "name": str(row["name"]),
                    "group": group,
                    "stratum": stratum,
                    "crop": bool(row["crop"]),
                    "T": T,
                    "n_views": n_views(T),
                }
            )
            selected += 1
            if selected == count:
                break
        if selected != count:
            raise RuntimeError(f"Could only select {selected}/{count} from {stratum}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f"wrote {len(rows)} rows to {OUTPUT}; unique groups={len(used_groups)}")


if __name__ == "__main__":
    main()
