#!/usr/bin/env python3
"""Audit and summarize the remote S2B follow-up2 Part B CSV outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PART_B = HERE / "part_b"
DATASET = "REPLICATION24"
PRIMARY = "STITCHED_PRESERVE_DET_TRIM_NUM"
CONTROL = "ZFUSE_NUM"
CANDIDATES = (
    PRIMARY,
    "SCALE_SAFE_ONLY",
    "SCALE_SAFE_PRESERVE_DET_TRIM_NUM",
)
CONTROLS = (
    "BASE_LMP", "ZFUSE", "ZFUSE_NUM", "TILE_P", "NUM_knn1_m4", "JOINT_P",
)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric_groups(metrics: pd.DataFrame):
    core = metrics[metrics.core144_type.astype(bool)]
    yield "CORE_ALL", core
    for name in ("N0", "N1", "BEN_LVL", "BEN_AMP", "W", "S", "WS"):
        part = core[core.group == name]
        if not part.empty:
            yield name, part
    for name in ("S", "WS"):
        subset = core[core.group == name]
        for pos in ("SAME", "NEAR", "FAR"):
            part = subset[subset.position == pos]
            if not part.empty:
                yield f"{name}|{pos}", part
    for added in (
        "ADDED_WEAK_BUMP16", "ADDED_WEAK_VAR64",
        "ADDED_STRONG_BUMP64_A3",
    ):
        for name in ("W", "S", "WS"):
            part = metrics[
                (metrics.group == name)
                & metrics.added_types.fillna("").str.split(";").apply(
                    lambda values: added in values
                )
            ]
            if not part.empty:
                yield f"{added}|{name}", part


def main() -> None:
    manifest_path = PART_B / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    prereg = HERE / "PREREG_REPLICATION24.md"
    prereg_sha = sha_file(prereg)
    assert prereg_sha == manifest["prereg_sha256"]
    assert manifest["numpy"] == "1.26.4"
    assert manifest["n_replication_bases"] == 24
    assert manifest["n_exposed_reference_bases"] == 6
    assert manifest["condition_rows"] == 30 * 53
    assert manifest["raw_reference_matches"] == manifest["raw_reference_rows"] == 144
    assert manifest["generated_labels_match_stageA_meta"]
    assert not (PART_B / "raw_num_cache.npz").exists(), (
        "raw/NUM arrays must remain on the remote host"
    )
    for name, expected in manifest["output_hashes"].items():
        if name == "raw_num_cache.npz":
            continue
        assert sha_file(PART_B / name) == expected, name

    metrics = pd.read_csv(PART_B / "condition_metrics.csv")
    summary = pd.read_csv(PART_B / "metric_summary.csv")
    paired = pd.read_csv(PART_B / "paired_deltas.csv")
    assert metrics.groupby(["dataset", "base", "cond"]).ngroups == 30 * 53

    # Preserve base-level means and paired differences, not just aggregates.
    base_rows = []
    pair_rows = []
    for group, subset in metric_groups(metrics):
        base_means = (
            subset.groupby(
                ["dataset", "base", "method", "metric"], sort=True, as_index=False
            )
            .agg(mean_value=("value", "mean"), n_condition=("cond", "nunique"))
        )
        base_means["group"] = group
        base_rows.extend(base_means.to_dict("records"))
        for (dataset, method, metric), treatment in base_means.groupby(
            ["dataset", "method", "metric"], sort=True
        ):
            if method not in CANDIDATES:
                continue
            for control in CONTROLS:
                comparator = base_means[
                    (base_means.dataset == dataset)
                    & (base_means.method == control)
                    & (base_means.metric == metric)
                ][["base", "mean_value"]].rename(
                    columns={"mean_value": "control_mean"}
                )
                joined = treatment[["base", "mean_value"]].merge(
                    comparator, on="base", how="inner"
                )
                for row in joined.itertuples(index=False):
                    pair_rows.append({
                        "dataset": dataset, "group": group, "base": row.base,
                        "method": method, "control": control, "metric": metric,
                        "method_mean": row.mean_value,
                        "control_mean": row.control_mean,
                        "mean_diff": row.mean_value - row.control_mean,
                    })
    per_base = pd.DataFrame(base_rows)
    per_base.to_csv(PART_B / "per_base_metrics.csv", index=False)
    per_base_pairs = pd.DataFrame(pair_rows)
    per_base_pairs.to_csv(PART_B / "per_base_paired_deltas.csv", index=False)

    def delta(group: str, metric: str):
        row = paired[
            (paired.dataset == DATASET) & (paired.group == group)
            & (paired.method == PRIMARY) & (paired.control == CONTROL)
            & (paired.metric == metric)
        ]
        assert len(row) == 1, (group, metric, len(row))
        return row.iloc[0]

    def absolute(group: str, metric: str):
        row = summary[
            (summary.dataset == DATASET) & (summary.group == group)
            & (summary.method == PRIMARY) & (summary.metric == metric)
        ]
        assert len(row) == 1, (group, metric, len(row))
        return row.iloc[0]

    checks: list[dict] = []

    def record(name: str, passed: bool, value, criterion: str) -> None:
        checks.append({
            "criterion": name, "passed": bool(passed), "value": str(value),
            "required": criterion,
        })

    for metric, minimum in (
        ("shift128_inner64_coverage_1pct", 0.10),
        ("strong_coverage_1pct", 0.03),
    ):
        row = delta("WS", metric)
        record(
            f"WS {metric}", row.mean_diff >= minimum and row.ci95_lo > 0,
            (row.mean_diff, row.ci95_lo, row.ci95_hi),
            f"mean difference >= {minimum}; CI lower > 0",
        )
    for metric, lower in (("weak_local_ap", -0.02), ("vus_pr", -0.02)):
        row = delta("WS", metric)
        record(
            f"WS {metric}", row.ci95_lo >= lower,
            (row.mean_diff, row.ci95_lo, row.ci95_hi),
            f"CI lower >= {lower}",
        )
    for metric, upper in (("far_point_1pct", 0.01), ("fa_ep_per_1k_1pct", 0.25)):
        row = delta("WS", metric)
        record(
            f"WS {metric}", row.ci95_hi <= upper,
            (row.mean_diff, row.ci95_lo, row.ci95_hi),
            f"CI upper <= {upper}",
        )
    for metric in ("strong_coverage_1pct", "shift128_inner64_coverage_1pct"):
        row = delta("S", metric)
        record(
            f"S {metric}", row.ci95_lo >= -0.05,
            (row.mean_diff, row.ci95_lo, row.ci95_hi),
            "CI lower >= -0.05",
        )
    for group in ("N0", "N1"):
        for metric, lower, upper in (
            ("far_point_1pct", -0.005, 0.005),
            ("fa_ep_per_1k_1pct", -0.25, 0.25),
        ):
            row = delta(group, metric)
            record(
                f"{group} {metric}", row.ci95_lo >= lower and row.ci95_hi <= upper,
                (row.mean_diff, row.ci95_lo, row.ci95_hi),
                f"full CI within [{lower}, {upper}]",
            )
        row = absolute(group, "far_point_1pct")
        record(
            f"{group} candidate mean FAR", row["mean"] <= 0.02, row["mean"],
            "mean <= 0.02",
        )
    for group in ("BEN_LVL", "BEN_AMP"):
        for metric, upper in (("far_point_1pct", 0.01), ("fa_ep_per_1k_1pct", 0.50)):
            row = delta(group, metric)
            record(
                f"{group} {metric}", row.ci95_hi <= upper,
                (row.mean_diff, row.ci95_lo, row.ci95_hi),
                f"CI upper <= {upper}",
            )
        row = absolute(group, "far_point_1pct")
        record(
            f"{group} candidate mean FAR", row["mean"] <= 0.05, row["mean"],
            "mean <= 0.05",
        )
        row = absolute(group, "fa_ep_per_1k_1pct")
        record(
            f"{group} candidate episodes", row["mean"] <= 3.5, row["mean"],
            "mean <= 3.5 episodes/1k",
        )

    decision = pd.DataFrame(checks)
    decision.to_csv(PART_B / "replication_decision.csv", index=False)
    assert len(decision) == 22

    # Part A is a cross-runtime metric-parity check; Part B itself is pinned to
    # the required remote NumPy 1.26.4 environment.
    part_a_summary = pd.read_csv(HERE / "metric_summary.csv")
    name_map = {
        "VIEWEX_0_SCALESAFE_0_PRESERVE_1": PRIMARY,
        "VIEWEX_0_SCALESAFE_1_PRESERVE_0": "SCALE_SAFE_ONLY",
        "VIEWEX_0_SCALESAFE_1_PRESERVE_1": "SCALE_SAFE_PRESERVE_DET_TRIM_NUM",
        "ZFUSE_NUM": "ZFUSE_NUM",
    }
    ref_summary = summary[summary.dataset == "EXPOSED6_REFERENCE"].copy()
    ref_summary["part_a_group"] = ref_summary.group.replace({"CORE_ALL": "ALL"})
    parity_rows = []
    for part_a_method, part_b_method in name_map.items():
        left = part_a_summary[part_a_summary.method == part_a_method][
            ["group", "metric", "mean"]
        ]
        right = ref_summary[ref_summary.method == part_b_method][
            ["part_a_group", "metric", "mean"]
        ].rename(columns={"part_a_group": "group"})
        match = left.merge(right, on=["group", "metric"], suffixes=("_a", "_b"))
        for row in match.itertuples(index=False):
            parity_rows.append({
                "part_a_method": part_a_method, "part_b_method": part_b_method,
                "group": row.group, "metric": row.metric,
                "part_a_mean": row.mean_a, "part_b_mean": row.mean_b,
                "abs_diff": abs(row.mean_a - row.mean_b),
            })
    parity = pd.DataFrame(parity_rows)

    old_hashes = pd.read_csv(HERE / "candidate_score_hashes.csv")
    old_primary = old_hashes[
        old_hashes.method == "VIEWEX_0_SCALESAFE_0_PRESERVE_1"
    ][["base", "cond", "score_sha256"]]
    new_hashes = pd.read_csv(PART_B / "score_hashes.csv")
    new_primary = new_hashes[
        (new_hashes.dataset == "EXPOSED6_REFERENCE")
        & (new_hashes.method == PRIMARY)
    ][["base", "cond", "score_sha256"]]
    keyset = set(zip(old_primary.base, old_primary.cond))
    new_primary = new_primary[
        [(base, cond) in keyset for base, cond in zip(
            new_primary.base, new_primary.cond
        )]
    ]
    hash_match = old_primary.merge(
        new_primary, on=["base", "cond"], suffixes=("_a", "_b")
    )
    parity_audit = {
        "part_a_methods_checked": name_map,
        "summary_comparison_rows": len(parity),
        "max_abs_metric_mean_difference": float(parity.abs_diff.max()),
        "metric_summary_hash": sha_file(HERE / "metric_summary.csv"),
        "part_a_primary_score_hash_rows": len(hash_match),
        "part_a_primary_score_hash_exact_matches": int(
            (hash_match.score_sha256_a == hash_match.score_sha256_b).sum()
        ),
        "interpretation": (
            "Part A used local NumPy 2.5.3; Part B is required to use remote "
            "NumPy 1.26.4. Raw hashes match for all 144 available reference "
            "conditions. Byte-level candidate score hashes are not asserted "
            "cross-runtime; aggregate metric means are compared explicitly."
        ),
    }
    (PART_B / "part_a_parity.json").write_text(
        json.dumps(parity_audit, indent=2) + "\n"
    )
    parity.to_csv(PART_B / "part_a_metric_parity.csv", index=False)

    output_files = (
        "per_base_metrics.csv", "per_base_paired_deltas.csv",
        "replication_decision.csv", "part_a_parity.json",
        "part_a_metric_parity.csv",
    )
    local_manifest = {
        "source_sha256": sha_file(Path(__file__)),
        "remote_manifest_sha256": sha_file(manifest_path),
        "prereg_sha256": prereg_sha,
        "binary_call": "REPRODUCED" if decision.passed.all() else "NOT_REPRODUCED",
        "criteria_passed": int(decision.passed.sum()),
        "criteria_total": len(decision),
        "part_a_metric_parity": parity_audit,
        "outputs": {name: sha_file(PART_B / name) for name in output_files},
    }
    (PART_B / "local_analysis_manifest.json").write_text(
        json.dumps(local_manifest, indent=2) + "\n"
    )
    print(json.dumps(local_manifest, indent=2))


if __name__ == "__main__":
    main()
