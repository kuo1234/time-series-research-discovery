#!/usr/bin/env python3
"""Summarize CPU-only B_attention outputs, keeping bootstrap units at base level."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20261202
N_BOOT = 20_000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def interval(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    clean = values[finite]
    per_base = [float(x) if np.isfinite(x) else None for x in values]
    if len(clean) == 0:
        return {
            "mean": None, "lo95": None, "hi95": None, "n_base": 0,
            "n_positive": 0, "n_negative": 0, "per_base": per_base,
        }
    rng = np.random.default_rng(SEED)
    draw = rng.choice(clean, size=(N_BOOT, len(clean)), replace=True).mean(axis=1)
    return {
        "mean": float(clean.mean()),
        "lo95": float(np.quantile(draw, 0.025)),
        "hi95": float(np.quantile(draw, 0.975)),
        "n_base": int(len(clean)),
        "n_positive": int((clean > 0).sum()),
        "n_negative": int((clean < 0).sum()),
        "per_base": per_base,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "core2612/B_attention")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.expanduser()
    output = args.out.expanduser() if args.out else root / "results_summary.json"

    manifest = json.loads((root / "run_manifest.json").read_text())
    geometry = pd.read_csv(root / "geometry_by_region.csv")
    by_view = pd.read_csv(root / "geometry_by_view.csv")
    weak = pd.read_csv(root / "weak_context_direction.csv")
    norms = pd.read_csv(root / "normal_token_norms.csv")
    by_base = pd.read_csv(root / "candidate_eval_by_base.csv")
    paired = pd.read_csv(root / "candidate_eval_paired.csv")
    pca = json.loads((root / "pca_lobo_manifest.json").read_text())

    result = {
        "run": manifest,
        "bootstrap": {
            "unit": "base sequence",
            "geometry": {"seed": SEED, "resamples": N_BOOT, "interval": "95% percentile"},
            "candidate_paired": {
                "seed": SEED, "resamples": 2_000, "interval": "95% percentile",
                "computed_by": "analyze_attention.py",
            },
        },
        "geometry": {},
        "common_mode": {},
        "weak_direction_projection": {},
        "normal_token_norms": {},
        "pca": pca,
        "candidate_raw_means": {},
        "candidate_paired": {},
        "source_output_sha256": {},
    }

    geom_metrics = [
        "delta_norm", "delta_relative_norm", "angular_shift_deg", "score_delta",
        "score_delta_pos_fraction", "nn_pair_switch",
        "q1_norm_above_n0_p99", "delta_pc8_energy",
        "delta_pc16_energy", "delta_pc32_energy",
        "delta_cos_event_direction",
    ]
    # Equal-weight views within condition, conditions within base, and bases in the CI.
    condition = geometry.groupby(
        ["base", "cond", "kind", "region"], as_index=False
    )[geom_metrics].mean()
    base_region = condition.groupby(
        ["base", "kind", "region"], as_index=False
    )[geom_metrics].mean()
    for (kind, region), group in base_region.groupby(["kind", "region"]):
        result["geometry"].setdefault(kind, {})[region] = {
            m: interval(group.sort_values("base")[m].to_numpy())
            for m in geom_metrics
        }

    view_metrics = [
        "common_energy_ratio", "mean_pair_cos", "sv1_share", "sv8_share",
        "background_delta_cos_event",
    ]
    condition_view = by_view.groupby(
        ["base", "cond"], as_index=False
    )[view_metrics].mean()
    for kind in ("S", "WS"):
        sub = condition_view[condition_view["cond"].str.startswith(kind + "|")]
        base_view = sub.groupby("base", as_index=False)[view_metrics].mean().sort_values("base")
        result["common_mode"][kind] = {
            m: interval(base_view[m].to_numpy()) for m in view_metrics
        }
        result["common_mode"][kind]["base_ids"] = base_view["base"].tolist()

    weak_base = weak.groupby("base", as_index=False)[
        ["weak_context_cos", "weak_energy_removed_by_context_projection",
         "weak_energy_retained", "weak_delta_norm"]
    ].mean().sort_values("base")
    result["weak_direction_projection"] = {
        m: interval(weak_base[m].to_numpy())
        for m in ["weak_context_cos", "weak_energy_removed_by_context_projection",
                  "weak_energy_retained", "weak_delta_norm"]
    }
    for col in ["p50", "p95", "p99", "max", "top1pct_energy_share"]:
        result["normal_token_norms"][col] = float(norms[col].mean())

    # Per-base means come from the original evaluator. Pair candidates to controls
    # only after matching the six bases; temporal points are never bootstrap units.
    chosen_metrics = [
        "vus_pr_all", "ap_all", "ap_weak_local", "ap_weak_halo",
        "ap_strong_local", "far_point@0.01", "far_point_halo@0.01",
        "recall_weak@0.01", "joint_recall@0.01", "cover_strong@0.01",
    ]
    for kind in ("WS", "W", "S"):
        subset = by_base[by_base["kind"] == kind]
        result["candidate_raw_means"][kind] = {}
        for (arm, metric), group in subset[
            subset["metric"].isin(chosen_metrics)
        ].groupby(["arm", "metric"]):
            vals = group.sort_values("base")["value"].to_numpy(float)
            result["candidate_raw_means"][kind].setdefault(arm, {})[metric] = {
                "mean": float(np.nanmean(vals)) if np.isfinite(vals).any() else None,
                "per_base": [None if not np.isfinite(v) else float(v) for v in vals],
            }

        result["candidate_paired"][kind] = {}
        selected = paired[
            (paired["kind"] == kind) &
            (paired["metric"].isin(chosen_metrics)) &
            (paired["control"].isin(["BASE_P", "ZFUSE_P", "SHARED_VIEW", "TILE_P", "OVL_MIN"]))
        ]
        for row in selected.itertuples(index=False):
            result["candidate_paired"][kind].setdefault(row.candidate, {}) \
                .setdefault(row.metric, {})[row.control] = {
                    "mean_delta": float(row.mean),
                    "lo95": float(row.lo),
                    "hi95": float(row.hi),
                    "n_base": int(row.n_base),
                    "n_positive": int(row.n_pos),
                    "n_negative": int(row.n_neg),
                }

    inputs = [
        "run_manifest.json", "candidate_parity.json", "pca_lobo_manifest.json",
        "geometry_by_region.csv", "geometry_by_view.csv",
        "weak_context_direction.csv", "normal_token_norms.csv",
        "candidate_eval_conditions.csv.gz", "candidate_eval_by_base.csv",
        "candidate_eval_paired.csv", "candidate_halo_pairs.csv",
        "candidate_weak_contrast.csv", "ovl_min_parity.json",
    ]
    result["source_output_sha256"] = {
        name: sha256(root / name) for name in inputs if (root / name).exists()
    }
    result["candidate_parity"] = json.loads((root / "candidate_parity.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "summary_path": str(output),
        "size_bytes": output.stat().st_size,
        "sha256": sha256(output),
        "inputs_hashed": len(result["source_output_sha256"]),
    }, indent=2))


if __name__ == "__main__":
    main()
