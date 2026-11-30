"""Summarize DEV means and paired base bootstrap contrasts on a matched grid."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1/eval_fixture"))
import i94_eval as ev
import i94_fixture as fx

NUMERIC = ("num:knn_ens", "num:knn3_ens", "num:num_ens", "num:knn1_m4")
RANK_METRICS = (
    "ap_weak_local", "ap_weak_halo", "ap_weak_masked",
    "ap_strong_local", "ap_strong_masked", "ap_all", "vus_pr_all",
    "weak_local_WS_minus_W", "weak_halo_WS_minus_W", "strong_masked_WS_minus_S",
)
CUTOFFS = ("0.01", "0.02", "0.05")
EVENT_METRICS = (
    "recall_weak", "recall_strong", "joint_recall", "cover_weak", "cover_strong", "far_point_halo",
)
FAR_METRICS = ("far_point", "fa_ep_per_1k")
WS_METRICS = RANK_METRICS + tuple(f"{m}@{f}" for m in EVENT_METRICS for f in CUTOFFS)
NEG_METRICS = tuple(f"{m}@{f}" for m in FAR_METRICS for f in CUTOFFS)


def summaries(rows, compared, group, metrics, expected_bases):
    base_indices = pd.Index(sorted(expected_bases), name="base")
    result = []
    for value in metrics:
        if compared is None:
            delta = rows[value]
        else:
            delta = rows[value] - compared[value]
        # Undefined endpoints are useful to distinguish from missing rows.
        if delta.isna().all():
            continue
        if not np.isfinite(delta).all():
            raise ValueError(f"non-finite values for {group} {value}")
        mean = delta.groupby("base").mean().reindex(base_indices)
        if mean.isna().any():
            raise ValueError(f"missing bases for {group} {value}")
        estimate, lo, hi = ev.boot_mean_ci(mean.to_numpy())
        result.append({**group, "metric": value, "n_base_condition_rows": len(delta), "n_bases": len(mean),
                       "mean": estimate, "lo": lo, "hi": hi})
    return result


def add_losses(frame):
    for name, current, reference in (
        ("weak_local_WS_minus_W", "ap_weak_local", "ap_weak_local_W_paired"),
        ("weak_halo_WS_minus_W", "ap_weak_halo", "ap_weak_halo_W_paired"),
        ("strong_masked_WS_minus_S", "ap_strong_masked", "ap_strong_masked_S_paired"),
    ):
        frame[name] = frame[current] - frame[reference]


def groups(data, levels):
    yield "all", "all", data
    for level in levels:
        for key, regime in data.groupby(level.split("+"), sort=True):
            key = key if isinstance(key, tuple) else (key,)
            yield level, "+".join(str(x) for x in key), regime


def summarize(all_rows, output, *, strong, positions):
    add_losses(all_rows)
    lane = all_rows[(all_rows.ctype == "WS") & all_rows.strong.isin(strong) & all_rows.pos.isin(positions)]
    negatives = all_rows[all_rows.ctype.isin(("N0", "N1", "BEN"))]
    bases = {b.name for b in fx.bases("DEV")}
    expected_ws = {(b, f"WS|{w}|{s}|{p}") for b in bases for w in fx.WEAK_CORE
                   for s in strong for p in positions}
    for method in all_rows.method.unique():
        keys = list(lane.loc[lane.method == method, ["base", "cond"]].itertuples(index=False, name=None))
        if len(keys) != len(expected_ws) or set(keys) != expected_ws:
            raise ValueError(f"incomplete shared DEV WS grid for {method}")
    generator_bases = {g: {b for b in bases if b.startswith(f"{g}_")} for g in fx.GENERATORS}
    panels = [(lane, WS_METRICS, ("strong+pos", "weak", "gen")),
              (negatives, NEG_METRICS, ("cond", "gen"))]
    result = []
    for data, metrics, levels in panels:
        for panel, level, sub in groups(data, levels):
            base_set = generator_bases[level] if panel == "gen" else bases
            lookup = {m: d.set_index(["base", "cond"], verify_integrity=True).sort_index()
                      for m, d in sub.groupby("method")}
            for method, d in lookup.items():
                mode, arm = method.split(":")
                baseline = f"D1_SAFE:{arm.rstrip('g')}"
                own = f"OWN:{arm.rstrip('g')}"
                controls = (baseline, own)
                if mode == "RS_SOFT" and arm.endswith("g"):
                    controls += (f"RS_SOFT:{arm[:-1]}",)
                if not method.startswith(("num:", "FIX0:")):
                    controls += NUMERIC[:3]
                if method in NUMERIC[:3]:
                    controls += ("D1_SAFE:OEWK",)
                group = {"segment": "WS" if data is lane else "negative", "slice": panel, "value": level, "method": method}
                result += summaries(d, None, {**group, "reference": ""}, metrics, base_set)
                for ref in sorted(set(controls) & set(lookup) - {method}):
                    r = lookup[ref]
                    if not d.index.equals(r.index):
                        raise ValueError(f"unmatched cells: {group} vs {ref}")
                    result += summaries(d, r, {**group, "reference": ref}, metrics, base_set)
    pd.DataFrame(result).to_csv(output, index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("numeric", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--positions", nargs="+", choices=fx.POS_CORE, default=("SAME", "NEAR"))
    args = parser.parse_args()
    numeric = pd.read_csv(args.numeric)
    if args.vision:
        numeric = numeric[numeric.method.isin(NUMERIC)]
        vision = pd.read_csv(args.vision)
        rows = pd.concat([numeric, vision], ignore_index=True)
    else:
        rows = numeric
    summarize(rows, args.output, strong=("BUMP64_a3", "SHIFT128_a3"), positions=args.positions)


if __name__ == "__main__":
    main()
