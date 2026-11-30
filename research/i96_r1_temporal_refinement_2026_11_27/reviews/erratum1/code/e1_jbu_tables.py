"""Summarize guide-only JBU census and archived JBU1D sensitivity."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from e1_stats import dev_pair, real_pair
from e1_tables import DEV_METRICS, REAL_METRICS


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("census", "history", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    rows, affected, sensitivity = [], [], []
    for split in ("DEV", "REAL"):
        w = pd.read_csv(args.census / f"windows_{split}_cuda.csv.gz", keep_default_na=False)
        cpu = pd.read_csv(args.census / f"windows_{split}_cpu.csv.gz", keep_default_na=False)
        count_fields = ["n_cells", "n_clamp", "n_zero", "n_nonfinite", "n_sum_ne1"]
        pd.testing.assert_frame_equal(w[["unit", "cond", "arm", "win", *count_fields]],
                                      cpu[["unit", "cond", "arm", "win", *count_fields]])
        w["clamped"] = w.n_clamp > 0
        w["zero"] = w.n_zero > 0
        for (bench, arm), group in w.groupby(["bench", "arm"]):
            for kind in ["ALL", *sorted(set(group.kind_c) - {""})]:
                sample = group if kind == "ALL" else group[group.kind_c == kind]
                units = sample.groupby(["unit", "cond"])[["clamped", "zero"]].any()
                rows.append(dict(bench=bench, arm=arm, kind=kind, **sample[count_fields].sum().to_dict(),
                                 windows=len(sample), clamp_windows=int(sample.clamped.sum()),
                                 zero_windows=int(sample.zero.sum()), units=len(units),
                                 clamp_units=int(units.clamped.sum()), zero_units=int(units.zero.sum()),
                                 min_denom32=sample.min_denom32.min(),
                                 min_log10_denom64=sample.min_log10_denom64.min()))
        bad = w[w.clamped].groupby(["bench", "unit", "cond", "arm"], as_index=False).agg(
            n_clamp=("n_clamp", "sum"), n_zero=("n_zero", "sum"), clamp_windows=("win", "size"))
        affected.append(bad)
        if split == "DEV":
            data = pd.read_csv(args.history / "dev_jbu/eval_D.csv.gz")
            ids = set(zip(bad.unit, bad.cond))
            ok = pd.Series([pair not in ids for pair in zip(data.base, data.cond)], index=data.index)
            for kind, metrics in DEV_METRICS.items():
                for metric in metrics:
                    stat = dev_pair(data, "JBU1D_P", "BASE_P_D", metric, ok & (data.kind_c == kind))
                    if stat["n"]:
                        sensitivity.append(dict(bench="DEV", kind=kind, metric=metric, **stat))
        else:
            data = pd.read_csv(args.history / "real_jbu/real_eval.csv.gz")
            data = data[~data.series.isin(bad.unit)]
            for bench in ("A3", "A4", "NAB"):
                for metric in REAL_METRICS:
                    stat = real_pair(data, "JBU1D_P", "BASE_P_D", metric, bench)
                    if stat["n"]:
                        sensitivity.append(dict(bench=bench, kind="ALL", metric=metric, **stat))
    pd.DataFrame(rows).to_csv(args.out / "jbu_census.csv", index=False, float_format="%.9g")
    pd.concat(affected).to_csv(args.out / "jbu_affected_units.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(args.out / "jbu1d_without_clamped_units.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
