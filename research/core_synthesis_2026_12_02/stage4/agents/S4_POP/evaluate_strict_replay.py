#!/usr/bin/env python3
"""Evaluate the post-result strict-prefix replay without overwriting pilot outputs."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_pilot as common  # noqa: E402

STRICT_SCORES = HERE / "strict_scores"
STRICT_RUNS = HERE / "strict_replay_series_manifest.csv"
AS_RUN_RUNS = HERE / "series_run_manifest.csv"
OUT_PER_SERIES = HERE / "strict_replay_per_series_metrics.csv"
OUT_PAIRED = HERE / "strict_replay_paired_bootstrap.csv"
OUT_SUMMARIES = HERE / "strict_replay_score_summaries.csv"
OUT_DELTA = HERE / "strict_replay_vs_as_run.csv"
OUT_SUMMARY = HERE / "strict_replay_evaluation_summary.json"


def main() -> None:
    started = time.time()
    manifest = pd.read_csv(common.MANIFEST)
    baseline = pd.read_csv(common.BASELINE).set_index("series")
    strict_runs = pd.read_csv(STRICT_RUNS)
    as_run_rows = pd.read_csv(AS_RUN_RUNS)
    strict_ids = set(
        strict_runs.loc[strict_runs["status"].eq("ok"), "series_id"].astype(str)
    )
    expected_ids = set(
        manifest.loc[
            manifest["group_family"].eq("UCR-linked-source")
            & manifest["has_external_group"].astype(bool),
            "series_id",
        ].astype(str)
    )
    if strict_ids != expected_ids or len(strict_ids) != 11:
        raise RuntimeError(
            f"Strict replay must have 11/11 successful targets; "
            f"got {len(strict_ids)}/{len(expected_ids)}"
        )

    metric_inputs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    scores_by_sid: dict[str, dict[str, np.ndarray]] = {}
    route_by_sid: dict[str, tuple[float, float]] = {}
    for _, row in manifest.iterrows():
        sid = str(row["series_id"])
        score_dir = STRICT_SCORES if sid in strict_ids else common.SCORES
        score_path = score_dir / (
            re.sub(r"[^A-Za-z0-9_.-]", "_", sid) + ".npz"
        )
        if not score_path.exists():
            raise FileNotFoundError(score_path)
        labels = common.get_labels(str(row["name"]), bool(row["crop"]))
        with np.load(score_path, allow_pickle=False) as data:
            scores = {
                key: np.asarray(data[key], dtype=np.float64)
                for key in (
                    "POP_RAW_k3",
                    "POP_PCW_k3",
                    "SELF_RAW_k3",
                    "POP_SELF_RANK_MEAN",
                )
            }
            route_by_sid[sid] = (
                float(data["route_gap"]),
                float(data["route_signed"]),
            )
        if any(len(values) != len(labels) for values in scores.values()):
            raise ValueError(
                f"Label/score length mismatch for {sid}: labels={len(labels)}"
            )
        scores_by_sid[sid] = scores
        for arm, values in scores.items():
            metric_inputs.append((sid, arm, values, labels))

    workers = min(3, max(1, int(os.environ.get("S4_METRIC_WORKERS", "3"))))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        metric_values = list(
            pool.map(
                common.metric_task,
                [(values, labels) for _, _, values, labels in metric_inputs],
            )
        )
    metric_lookup = {
        (sid, arm): values
        for (sid, arm, _, _), values in zip(metric_inputs, metric_values)
    }

    rows: list[dict[str, object]] = []
    for _, row in manifest.iterrows():
        sid = str(row["series_id"])
        base = baseline.loc[str(row["name"])]
        out: dict[str, object] = {
            "series_id": sid,
            "name": str(row["name"]),
            "group_id": str(row["group_id"]),
            "group_family": str(row["group_family"]),
            "stratum": str(row["stratum"]),
            "pilot_bucket": str(row["pilot_bucket"]),
            "fallback": not bool(row["has_external_group"]),
            "strict_pool_replayed": sid in strict_ids,
        }
        for arm in (
            "POP_RAW_k3",
            "POP_PCW_k3",
            "SELF_RAW_k3",
            "POP_SELF_RANK_MEAN",
        ):
            for metric, value in metric_lookup[(sid, arm)].items():
                out[f"{arm}|{metric}"] = float(value)
        for arm in ("RAW_x30", "RAW_k3", "PCW_k3"):
            for metric in ("VUS_PR", "AUC_PR"):
                out[f"{arm}|{metric}"] = float(base[f"{arm}|{metric}"])
        out["route_gap"], out["route_signed"] = route_by_sid[sid]
        rows.append(out)

    per_series = pd.DataFrame(rows)
    per_series.to_csv(OUT_PER_SERIES, index=False)

    rng = np.random.default_rng(common.BOOTSTRAP_SEED)
    multi = per_series[per_series["stratum"].eq("MULTI")]
    multi_external = multi[~multi["fallback"]]
    ucr = per_series[per_series["stratum"].eq("UCR")]
    requested = [
        (multi, "POP_RAW_k3", "RAW_x30", "MULTI_all", "VUS_PR"),
        (
            multi_external,
            "POP_RAW_k3",
            "RAW_x30",
            "MULTI_external_only",
            "VUS_PR",
        ),
        (ucr, "POP_PCW_k3", "PCW_k3", "UCR", "VUS_PR"),
        (per_series, "POP_RAW_k3", "RAW_k3", "ALL_pilot", "VUS_PR"),
        (multi, "POP_RAW_k3", "RAW_x30", "MULTI_all", "AUC_PR"),
        (
            multi_external,
            "POP_RAW_k3",
            "RAW_x30",
            "MULTI_external_only",
            "AUC_PR",
        ),
        (ucr, "POP_PCW_k3", "PCW_k3", "UCR", "AUC_PR"),
        (per_series, "POP_RAW_k3", "RAW_k3", "ALL_pilot", "AUC_PR"),
    ]
    contrasts = []
    for frame, left, right, cohort, metric in requested:
        result = common.bootstrap_mean(frame, left, right, metric, rng)
        result["cohort"] = cohort
        contrasts.append(result)
    pd.DataFrame(contrasts).to_csv(OUT_PAIRED, index=False)

    summaries = []
    for cohort, frame in (
        ("MULTI", multi),
        ("UCR", ucr),
        ("NONUCR", per_series[per_series["stratum"].eq("NONUCR")]),
        ("ALL_pilot", per_series),
    ):
        for arm in (
            "POP_RAW_k3",
            "POP_PCW_k3",
            "SELF_RAW_k3",
            "POP_SELF_RANK_MEAN",
        ):
            for metric in ("VUS_PR", "AUC_PR"):
                result = common.bootstrap_mean(frame, arm, None, metric, rng)
                result["cohort"] = cohort
                summaries.append(result)
    pd.DataFrame(summaries).to_csv(OUT_SUMMARIES, index=False)

    as_run_metrics = pd.read_csv(HERE / "pilot_per_series_metrics.csv")
    arms = (
        "POP_RAW_k3",
        "POP_PCW_k3",
        "SELF_RAW_k3",
        "POP_SELF_RANK_MEAN",
    )
    merge_cols = ["series_id"]
    for arm in arms:
        merge_cols.extend(
            f"{arm}|{metric}" for metric in ("VUS_PR", "AUC_PR")
        )
    deltas = per_series.loc[per_series["strict_pool_replayed"], merge_cols].merge(
        as_run_metrics[merge_cols],
        on="series_id",
        suffixes=("_strict", "_as_run"),
        validate="one_to_one",
    )
    for arm in arms:
        for metric in ("VUS_PR", "AUC_PR"):
            deltas[f"{arm}|{metric}|delta_strict_minus_as_run"] = (
                deltas[f"{arm}|{metric}_strict"]
                - deltas[f"{arm}|{metric}_as_run"]
            )
    deltas.to_csv(OUT_DELTA, index=False)

    paired = pd.DataFrame(contrasts)
    primary = paired[
        paired["cohort"].eq("MULTI_external_only")
        & paired["metric"].eq("VUS_PR")
    ].iloc[0]
    summary = {
        "analysis": "post-result, non-confirmatory strict _tr_-only correction replay",
        "posthoc_nonconfirmatory": True,
        "targets_scored": int(len(per_series)),
        "strict_pool_targets": int(len(strict_ids)),
        "strict_pool_targets_by_stratum": {
            stratum: int(
                per_series.loc[
                    per_series["strict_pool_replayed"]
                    & per_series["stratum"].eq(stratum)
                ].shape[0]
            )
            for stratum in sorted(per_series["stratum"].unique())
        },
        "bootstrap_seed": common.BOOTSTRAP_SEED,
        "n_bootstrap": common.N_BOOT,
        "primary_gate_as_sensitivity": {
            "n_groups": int(primary["n_groups"]),
            "mean_difference": float(primary["mean_difference"]),
            "ci95_low": float(primary["ci95_low"]),
            "ci95_high": float(primary["ci95_high"]),
            "gate_point_threshold_met": bool(primary["mean_difference"] >= 0.020),
            "gate_ci_lower_threshold_met": bool(primary["ci95_low"] > 0),
        },
        "new_full_universe_scoring": False,
        "labels_used_only_for_metrics_after_scores_completed": True,
        "wall_seconds": round(time.time() - started, 3),
        "input_sha256": {
            str(common.MANIFEST): common.sha_file(common.MANIFEST),
            str(common.BASELINE): common.sha_file(common.BASELINE),
            str(STRICT_RUNS): common.sha_file(STRICT_RUNS),
            str(AS_RUN_RUNS): common.sha_file(AS_RUN_RUNS),
            str(HERE / "pilot_per_series_metrics.csv"): common.sha_file(
                HERE / "pilot_per_series_metrics.csv"
            ),
            str(HERE / "strict_prefix_replay.py"): common.sha_file(
                HERE / "strict_prefix_replay.py"
            ),
            str(HERE / "evaluate_strict_replay.py"): common.sha_file(
                HERE / "evaluate_strict_replay.py"
            ),
            str(HERE / "strict_replay_note.md"): common.sha_file(
                HERE / "strict_replay_note.md"
            ),
        },
    }
    OUT_SUMMARY.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
