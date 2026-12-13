#!/usr/bin/env python3
"""Verify the replayed BASE decomposition against the archived #103 I1 summary."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="full replay results directory")
    parser.add_argument("i1_summary", type=Path, help="archived #103 results/i1/i1_summary.csv")
    args = parser.parse_args()

    replay = pd.read_csv(args.results / "decomposition_summary.csv")
    replay = replay[
        (replay.model == "BASE") &
        (replay.seed.astype(str) == "-1") &
        (replay.scale_basis == "base_N0_IQR")
    ]
    archived = pd.read_csv(args.i1_summary)
    archived = archived[(archived.arm == "LMP_OEWK") & (archived.analysis == "I1")]
    keys = ["quantity", "region"]
    checked = replay[keys + ["mean", "n_pos", "n_neg", "n_base"]].merge(
        archived[keys + ["mean", "n_pos", "n_neg", "n_base"]],
        on=keys, suffixes=("_replay", "_archive"), validate="one_to_one")
    checked["abs_mean_diff"] = (checked.mean_replay - checked.mean_archive).abs()
    if len(checked) != 25:
        raise AssertionError(f"expected 25 BASE/I1 cells, found {len(checked)}")
    sign_mismatches = (
        (checked.n_pos_replay != checked.n_pos_archive) |
        (checked.n_neg_replay != checked.n_neg_archive) |
        (checked.n_base_replay != checked.n_base_archive)
    )
    max_diff = float(checked.abs_mean_diff.max())
    if max_diff > 1e-12 or sign_mismatches.any():
        raise AssertionError(
            f"BASE mismatch: max_abs_mean_diff={max_diff:.12g}, "
            f"sign_or_n_mismatches={int(sign_mismatches.sum())}"
        )

    out = args.results / "stratified"
    out.mkdir(parents=True, exist_ok=True)
    checked.to_csv(out / "BASE_I1_history_check.csv", index=False)
    (out / "BASE_I1_history_check.txt").write_text(
        f"cells={len(checked)}\n"
        f"max_abs_mean_diff={max_diff:.12g}\n"
        f"sign_or_n_mismatches={int(sign_mismatches.sum())}\n"
    )
    print((out / "BASE_I1_history_check.txt").read_text(), end="")


if __name__ == "__main__":
    main()
