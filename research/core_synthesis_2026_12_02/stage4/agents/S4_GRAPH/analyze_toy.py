"""Join the cached-token graph toy scores to the pre-existing E21-A1 toy controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("graph_csv", type=Path)
    ap.add_argument("baseline_csv", type=Path)
    ap.add_argument("output_csv", type=Path)
    args = ap.parse_args()
    graph = pd.read_csv(args.graph_csv)
    base = pd.read_csv(args.baseline_csv)
    base = base.rename(columns={"source": "series"})
    keep = ["series", "variant", "RAW_k3|VUS_PR", "RAW_x30|VUS_PR",
            "PCW_k3|VUS_PR", "PCW_x30|VUS_PR"]
    joined = graph.merge(base[keep], on=["series", "variant"], how="left", validate="one_to_one")
    joined["RAW_PPR_minus_RAW_x30"] = joined["RAW_PPR|VUS_PR"] - joined["RAW_x30|VUS_PR"]
    joined["RAW_PPR_minus_PCW_k3"] = joined["RAW_PPR|VUS_PR"] - joined["PCW_k3|VUS_PR"]
    joined.to_csv(args.output_csv, index=False)
    cols = ["series", "variant", "RAW_PPR|VUS_PR", "RAW_COMP|VUS_PR",
            "RAW_BOTTLENECK|VUS_PR", "PCW_PPR|VUS_PR", "PCW_k3|VUS_PR",
            "RAW_PPR_minus_PCW_k3"]
    print(joined[joined.variant.isin(["single", "repeat5"])][cols].to_json(
        orient="records", indent=2))


if __name__ == "__main__":
    main()
