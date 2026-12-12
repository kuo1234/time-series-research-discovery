#!/usr/bin/env python3
"""Recompute long-mask diagnostics with D_VIEWEX's aligned NUM fallback."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
STAGE3 = ROOT / "research/core_synthesis_2026_12_02/stage3"
sys.path.insert(0, str(HERE))
import run_s3_diag as R  # noqa: E402
E = R.E


def main():
    rows = []
    methods = {
        "BASE_LMP": E.BASELINES["BASE_LMP"],
        "ZFUSE_NUM": E.BASELINES["ZFUSE_NUM"],
        **E.stage2_methods(),
    }
    for dataset, (items, labels) in R.load_datasets().items():
        print(f"recomputing {dataset}", flush=True)
        frame, taus, kept = E.outer_lobo(items, labels, methods, keep_scores=True)
        rows.append(R.long_mask_and_oracle(dataset, items, labels, kept, taus))
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(HERE / "long_mask_oracle_diagnostics.csv", index=False)
    print(f"wrote {len(result)} rows")


if __name__ == "__main__":
    main()
