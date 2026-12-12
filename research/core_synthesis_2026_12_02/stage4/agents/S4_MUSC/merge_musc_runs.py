#!/usr/bin/env python3
"""Merge disjoint S4_MUSC shards and enforce exact frozen-list coverage."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="result CSV paths, relative to this directory by default")
    ap.add_argument("--output", default="musc_ts_full.csv")
    args = ap.parse_args()

    paths = [Path(p) if Path(p).is_absolute() else HERE / p for p in args.inputs]
    chunks = [pd.read_csv(p) for p in paths]
    merged = pd.concat(chunks, ignore_index=True)
    if merged["series"].duplicated().any():
        dupes = merged.loc[merged["series"].duplicated(keep=False), "series"].astype(str).unique().tolist()
        raise RuntimeError(f"overlapping run shards: {dupes[:10]}")

    expected = set(pd.read_csv(HERE / "musc_eval_list.csv")["name"].astype(str))
    observed = set(merged["series"].astype(str))
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise RuntimeError(
            f"incomplete/mismatched shards: expected={len(expected)} observed={len(observed)} "
            f"missing={missing[:10]} extra={extra[:10]}"
        )

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    merged.to_csv(out_path, index=False)
    print(f"merged={len(merged)} output={out_path}")


if __name__ == "__main__":
    main()
