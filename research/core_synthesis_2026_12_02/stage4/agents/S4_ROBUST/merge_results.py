#!/usr/bin/env python3
"""Merge disjoint S4_ROBUST list shards after their GPU/CPU runs."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    frames = [pd.read_csv(f) for f in args.files]
    data = pd.concat(frames, ignore_index=True)
    duplicates = data[data.series.duplicated(keep=False)].series.unique().tolist()
    if duplicates:
        raise SystemExit(f"duplicate series across shards: {duplicates[:10]}")
    data.to_csv(args.out, index=False)
    print(f"merged {len(data)} series from {len(args.files)} files -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
