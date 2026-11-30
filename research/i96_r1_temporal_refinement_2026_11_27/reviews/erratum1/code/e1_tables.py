"""Pair the replayed fusion and archived ablation metrics on common rows."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from e1_stats import dev_pair, real_pair, real_macro

TILE = ["BASE_LMP", "BASE_P", "TINT_P", "TILE_P", "ZFUSE_LMP", "ZFUSE_P", "ZFUSE_TINT"]
LATE = ["LF_P_SG", "LF_TINT_SG", "LF_LMP_SG"]
NUMERIC = ["NUM_diff1", "NUM_knn1_m4"]
FUSION = (
    [("JOINT_P", ref) for ref in TILE + NUMERIC]
    + list(product(["TILE_P", "ZFUSE_LMP", "ZFUSE_P", "ZFUSE_TINT"], ["BASE_P", "BASE_LMP"]))
    + [("BASE_P", "BASE_LMP")]
    + list(product(["JSTU_GUIDE_AUG_P", "JSTU_FULL_AUG_P"], LATE + NUMERIC + ["BASE_P"]))
    + list(product(LATE, ["BASE_P", "BASE_LMP"]))
)
ABLATION = [
    (f"{prefix}_FULL{tag}_P", f"{prefix}_{ref}{tag}_P")
    for tag, prefix, ref in product(("", "_AUG"), ("STU", "JSTU"), ("GUIDE", "COARSE"))
] + [
    (f"JSTU_GUIDE{tag}_P", f"STU_GUIDE{tag}_P") for tag in ("", "_AUG")
]
JBU = [("JBU2D_P", "JBU2D_SHUF_P"), ("JBU2D_P", "SMOOTH_P")] + [
    (arm, "BASE_P_D") for arm in ("JBU1D_P", "JBU2D_P", "JBU2D_SHUF_P", "SMOOTH_P")
]
DEV_METRICS = {
    "WS": ("ap_weak_local", "ap_weak_halo", "ap_all", "vus_pr_all", "recall_weak@0.01", "cover_strong@0.01"),
    "W": ("ap_weak_local", "ap_weak_halo", "ap_all", "vus_pr_all", "recall_weak@0.01"),
    "S": ("ap_all", "vus_pr_all", "cover_strong@0.01"),
    **{kind: ("far_point@0.01",) for kind in ("N0", "N1", "BEN_LVL", "BEN_AMP")},
}
REAL_METRICS = ("ap_all", "vus_pr", "ap_short_le4", "ap_mid_5_64", "ap_long_gt64")
BENCHES = ("A3", "A4", "NAB")


def read(path, keys):
    df = pd.read_csv(path).set_index(["arm", *keys]).sort_index()
    assert df.index.is_unique, path
    return df


def merge(history, replay):
    common = replay.index.intersection(history.index)
    assert len(common) > 0
    unchanged = history.loc[common, replay.columns]
    pd.testing.assert_frame_equal(unchanged, replay.loc[common], check_exact=False, atol=1e-12, rtol=0)
    return pd.concat([history, replay.loc[~replay.index.isin(common)]]).reset_index()


def check_pairs(df, pairs, keys):
    arms = set(df.arm)
    ids = {arm: set(g[keys].itertuples(index=False, name=None)) for arm, g in df.groupby("arm")}
    for a, b in pairs:
        if a in arms and b in arms:
            assert ids[a] == ids[b], (a, b, ids[a] ^ ids[b])


def dev_table(df, pairs, study):
    check_pairs(df, pairs, ["base", "cond", "kind_c"])
    for kind, metrics in DEV_METRICS.items():
        for a, b in pairs:
            for metric in metrics:
                result = dev_pair(df, a, b, metric, df.kind_c == kind)
                if result["n"]:
                    yield dict(study=study, kind=kind, metric=metric, arm=a, ref=b, **result)


def real_table(df, pairs, study):
    check_pairs(df, pairs, ["series", "bench", "T", "Tc", "n_events"])
    arms = set(df.arm)
    for a, b in pairs:
        if a not in arms or b not in arms:
            continue
        for metric in REAL_METRICS:
            for bench in BENCHES:
                result = real_pair(df, a, b, metric, bench)
                if result["n"]:
                    yield dict(study=study, bench=bench, metric=metric, arm=a, ref=b, **result)
            result = real_macro(df, a, b, metric, BENCHES)
            if result["n"]:
                yield dict(study=study, bench="MACRO", metric=metric, arm=a, ref=b, **result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, help="study results/ directory")
    parser.add_argument("dev_replay", type=Path)
    parser.add_argument("real_replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev_keys = ["base", "cond"]
    real_keys = ["series"]
    dev = merge(read(args.history / "dev/eval_all.csv.gz", dev_keys), read(args.dev_replay, dev_keys))
    real = merge(read(args.history / "real/real_eval.csv.gz", real_keys), read(args.real_replay, real_keys))
    dev_jbu = read(args.history / "dev_jbu/eval_D.csv.gz", dev_keys).reset_index()
    real_jbu = read(args.history / "real_jbu/real_eval.csv.gz", real_keys).reset_index()
    for name, table, primary, jbu in (
        ("dev", dev_table, dev, dev_jbu),
        ("real", real_table, real, real_jbu),
    ):
        rows = [
            *table(primary, FUSION, "fusion"),
            *table(primary, ABLATION, "ablation"),
            *table(jbu, JBU, "jbu"),
        ]
        pd.DataFrame(rows).to_csv(args.out / f"{name}_paired.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
