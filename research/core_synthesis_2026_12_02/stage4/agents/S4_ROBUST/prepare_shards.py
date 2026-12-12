#!/usr/bin/env python3
"""Split DEV-A input metadata into two deterministic, group-intact shards."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("e20_list.csv"))
    p.add_argument("--prefix", default="e20_list_shard")
    args = p.parse_args()
    data = pd.read_csv(args.input)
    assignment: dict[tuple[str, str], int] = {}
    for stratum, subset in data.groupby("stratum", sort=False):
        groups = list(dict.fromkeys(subset.group.astype(str)))
        for i, group in enumerate(groups):
            assignment[(stratum, group)] = i % 2
    for shard in (0, 1):
        part = data[
            [assignment[(r.stratum, str(r.group))] == shard for r in data.itertuples()]
        ].copy()
        out = args.input.with_name(f"{args.prefix}{shard}.csv")
        part.to_csv(out, index=False)
        print(f"shard={shard} rows={len(part)} groups={part.group.nunique()} path={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
