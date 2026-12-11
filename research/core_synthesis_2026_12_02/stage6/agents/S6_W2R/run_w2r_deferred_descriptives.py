#!/usr/bin/env python3
"""Compute post-W2-A1 descriptive OOF summaries for the deferred W2-R arms."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_w2r_analysis import (
    _contrast,
    _group_means,
    _load_metric_lab,
    _metric,
    _read_prediction,
    _score_path,
)
from w2r_analysis import DEFERRED_ARMS, group_bootstrap, nms_event_recall
from w2r_data import DiskBackedW2RStore
from w2r_inference import average_seed_probabilities
from w2r_model import CORE_ANALYSIS_ARMS
from w2r_preflight import event_intervals, load_label_array
from w2r_training import SEEDS


def _validate_fold_receipts(root: Path, arms: tuple[str, ...], phase: str) -> list[dict]:
    receipts = []
    expected_fits = {(arm, int(seed)) for arm in arms for seed in SEEDS}
    for fold in range(1, 6):
        path = root / f"fold_{fold}" / "fold_receipt.json"
        receipt = json.loads(path.read_text())
        actual_fits = {
            (str(row.get("arm")), int(row.get("seed", -1)))
            for row in receipt.get("fits", [])
            if isinstance(row, dict)
        }
        if (
            receipt.get("status") != "PASS_FOLD_TRAINING_AND_OOF"
            or receipt.get("run_phase", phase) != phase
            or int(receipt.get("fold", -1)) != fold
            or int(receipt.get("fit_count", -1)) != len(expected_fits)
            or receipt.get("executed_arms") != list(arms)
            or actual_fits != expected_fits
            or any(
                row.get("training_receipt", {}).get("status") != "PASS_TRAINED"
                for row in receipt.get("fits", [])
            )
        ):
            raise ValueError(f"{path}: incomplete {phase} fit receipt inventory")
        receipts.append(receipt)
    return receipts


def summarize_deferred(
    *,
    pool_manifest: Path,
    feature_store: Path,
    primary_training_root: Path,
    deferred_training_root: Path,
    primary_analysis: Path,
    lab_path: Path,
    metric_vendor: Path | None,
    output: Path,
) -> dict:
    started = time.perf_counter()
    frozen_analysis = json.loads(primary_analysis.read_text())
    if frozen_analysis.get("status") != "PASS_W2R_PREREGISTERED_R1_R4_ANALYSIS":
        raise ValueError("primary R1–R4 analysis has not passed")
    primary_receipts = _validate_fold_receipts(
        primary_training_root, tuple(CORE_ANALYSIS_ARMS[2:]), "primary"
    )
    deferred_receipts = _validate_fold_receipts(
        deferred_training_root, tuple(DEFERRED_ARMS), "deferred"
    )

    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    if (
        len(pool) != 511
        or pool.series.astype(str).nunique() != 511
        or pool.group.astype(str).nunique() != 381
    ):
        raise ValueError("descriptive scoring requires the frozen 511/381 pool")
    store = DiskBackedW2RStore(feature_store)
    if store.index.get("token_dtype") != "float16":
        raise ValueError("descriptive scoring requires the validated float16 store")
    lab = _load_metric_lab(lab_path, metric_vendor)

    arms = (*CORE_ANALYSIS_ARMS, *DEFERRED_ARMS)
    vus_by_arm: dict[str, dict[str, list[float]]] = {arm: {} for arm in arms}
    ap_by_arm: dict[str, dict[str, list[float]]] = {arm: {} for arm in arms}
    vus_seed: dict[int, dict[str, dict[str, list[float]]]] = {
        seed: {arm: {} for arm in arms} for seed in SEEDS
    }
    ap_seed: dict[int, dict[str, dict[str, list[float]]]] = {
        seed: {arm: {} for arm in arms} for seed in SEEDS
    }
    recall_group_events: dict[str, dict[str, list[float]]] = {
        arm: {} for arm in arms
    }
    event_lengths: list[int] = []
    labels_by_sequence: dict[str, np.ndarray] = {}
    for row in pool.itertuples(index=False):
        labels = np.asarray(load_label_array(str(row.label_path)), dtype=np.uint8)
        if labels.shape != (int(row.T),) or not np.isin(labels, (0, 1)).all():
            raise ValueError(f"{row.series}: malformed frozen labels")
        labels_by_sequence[str(row.series)] = labels
        event_lengths.extend(end - begin for begin, end in event_intervals(labels))
    cut_low, cut_high = (
        np.quantile(np.asarray(event_lengths, dtype=np.float64), [1 / 3, 2 / 3])
        if event_lengths
        else (None, None)
    )
    long_event_counts: dict[str, dict[str, dict[str, list[int]]]] = {
        arm: {
            bin_name: {}
            for bin_name in ("short", "middle", "long")
        }
        for arm in arms
    }
    attention: dict[str, dict[str, list[float]]] = {
        arm: {
            key: []
            for key in (
                "attention_rank_mass",
                "attention_entropy_mean",
                "attention_nonzero_fraction",
            )
        }
        for arm in arms
    }

    for row in pool.itertuples(index=False):
        sequence = str(row.series)
        group = str(row.group)
        fold = int(row.fold)
        labels = labels_by_sequence[sequence]
        feature = store.load_sequence(sequence, load_pcw_state=False)
        starts = np.asarray(feature.starts, dtype=np.int64)
        if len(starts) != int(row.n_windows):
            raise ValueError(f"{sequence}: window inventory differs from pool")
        ensemble_scores: dict[str, np.ndarray] = {}
        for arm in arms:
            seed_scores: dict[int, np.ndarray] = {}
            for seed in SEEDS:
                root = (
                    deferred_training_root
                    if arm in DEFERRED_ARMS
                    else primary_training_root
                )
                score, attention_row = _read_prediction(
                    _score_path(root, fold, arm, seed, sequence),
                    sequence=sequence,
                    fold=fold,
                    seed=seed,
                    starts=starts,
                    valid_windows=feature.valid_windows,
                    length=int(row.T),
                )
                seed_scores[seed] = score
                for key, values in attention_row.items():
                    attention[arm][key].extend(
                        np.asarray(values, dtype=np.float64).reshape(-1).tolist()
                    )
                metrics = _metric(score, labels, lab)
                vus_seed[seed][arm].setdefault(group, []).append(
                    metrics["vus_pr"]
                )
                if metrics["average_precision"] is not None:
                    ap_seed[seed][arm].setdefault(group, []).append(
                        metrics["average_precision"]
                    )
            ensemble = average_seed_probabilities(
                [
                    {"point_probabilities": seed_scores[seed]}
                    for seed in SEEDS
                ]
            )["point_probabilities"]
            ensemble_scores[arm] = ensemble
            metrics = _metric(ensemble, labels, lab)
            vus_by_arm[arm].setdefault(group, []).append(metrics["vus_pr"])
            if metrics["average_precision"] is not None:
                ap_by_arm[arm].setdefault(group, []).append(
                    metrics["average_precision"]
                )

            recall = nms_event_recall(
                ensemble,
                labels,
                starts,
                budget_fraction=0.01,
            )
            if recall["event_recall"] is not None:
                recall_group_events[arm].setdefault(group, []).append(
                    float(recall["event_recall"])
                )
            if cut_low is not None and cut_high is not None:
                for begin, end in event_intervals(labels):
                    event_length = end - begin
                    bin_name = (
                        "short"
                        if event_length <= cut_low
                        else "middle"
                        if event_length <= cut_high
                        else "long"
                    )
                    hit = int(
                        any(
                            max(start, begin) < min(start + 240, end)
                            for start in recall["selected_starts"]
                        )
                    )
                    pair = long_event_counts[arm][bin_name].setdefault(
                        group, [0, 0]
                    )
                    pair[0] += hit
                    pair[1] += 1

    vus_group = {arm: _group_means(values) for arm, values in vus_by_arm.items()}
    ap_group = {arm: _group_means(values) for arm, values in ap_by_arm.items()}
    recall_group = {
        arm: _group_means(values) for arm, values in recall_group_events.items()
    }
    contrasts = {}
    for left, right in (
        ("C", "C-xshuffle"),
        ("C", "C-scalar"),
        ("C-shuffle", "B"),
        ("C", "B"),
    ):
        contrasts[f"{left}_minus_{right}"] = {
            "VUS-PR": _contrast(
                vus_group[left], vus_group[right], f"{left}-{right} VUS-PR"
            ),
            "average_precision": _contrast(
                ap_group[left], ap_group[right], f"{left}-{right} AP"
            ),
            "p01_fixed_budget_event_recall": _contrast(
                recall_group[left],
                recall_group[right],
                f"{left}-{right} p=1% event recall",
            ),
            "interpretation": "descriptive only; not an R1–R4 decision test",
        }

    per_seed_vus = {}
    for seed in SEEDS:
        seed_groups = {
            arm: _group_means(vus_seed[seed][arm]) for arm in arms
        }
        per_seed_vus[str(seed)] = {
            f"{left}_minus_{right}": _contrast(
                seed_groups[left],
                seed_groups[right],
                f"seed {seed} {left}-{right} VUS-PR",
            )
            for left, right in (
                ("C", "C-xshuffle"),
                ("C", "C-scalar"),
            )
        }

    long_event_summary = {}
    if cut_low is not None and cut_high is not None:
        for arm in arms:
            long_event_summary[arm] = {}
            for bin_name in ("short", "middle", "long"):
                grouped = {
                    group: hits / count
                    for group, (hits, count) in long_event_counts[arm][
                        bin_name
                    ].items()
                    if count
                }
                long_event_summary[arm][bin_name] = {
                    "n_groups": len(grouped),
                    "event_recall": (
                        float(np.mean(list(grouped.values()))) if grouped else None
                    ),
                    "group_means": grouped,
                }
        for left, right in (
            ("C", "C-xshuffle"),
            ("C", "C-scalar"),
        ):
            for bin_name in ("short", "middle", "long"):
                left_groups = long_event_summary[left][bin_name]["group_means"]
                right_groups = long_event_summary[right][bin_name]["group_means"]
                common = sorted(set(left_groups) & set(right_groups))
                long_event_summary.setdefault("contrasts", {}).setdefault(
                    f"{left}_minus_{right}", {}
                )[bin_name] = (
                    {
                        "n_common_groups": len(common),
                        **group_bootstrap(
                            {
                                group: left_groups[group] - right_groups[group]
                                for group in common
                            }
                        ),
                    }
                    if common
                    else {"status": "NO_COMMON_EVENT_GROUPS", "n_common_groups": 0}
                )

    attention_summary = {
        arm: {
            key: (
                {
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "count": len(values),
                }
                if values
                else {"status": "NOT_RECORDED", "count": 0}
            )
            for key, values in features.items()
        }
        for arm, features in attention.items()
    }
    result = {
        "status": "PASS_W2R_DEFERRED_DESCRIPTIVES",
        "protocol": "PREREG_W2.md §6, Appendix W2-I, W2-A1",
        "scope": "descriptive only; no changes to R1-R4 or the primary analysis",
        "primary_analysis_sha256": __import__("hashlib").sha256(
            primary_analysis.read_bytes()
        ).hexdigest(),
        "primary_fit_receipts": [
            str(primary_training_root / f"fold_{i}" / "fold_receipt.json")
            for i in range(1, 6)
        ],
        "deferred_fit_receipts": [
            str(deferred_training_root / f"fold_{i}" / "fold_receipt.json")
            for i in range(1, 6)
        ],
        "pool": {"sequences": len(pool), "groups": int(pool.group.nunique())},
        "deferred_arms": list(DEFERRED_ARMS),
        "natural_group_mean_vus_pr": vus_group,
        "natural_group_mean_average_precision": ap_group,
        "natural_descriptive_contrasts": contrasts,
        "per_seed_natural_vus_pr_contrasts": per_seed_vus,
        "p01_fixed_budget_event_recall_group_means": recall_group,
        "long_event_recall_by_length_tercile_at_p01": {
            "length_cutoffs": (
                [float(cut_low), float(cut_high)]
                if cut_low is not None
                else None
            ),
            "bins": long_event_summary,
        },
        "attention_summary": attention_summary,
        "p_ref_deferred_arms": "未執行；不據此作自然任務與 probe 同向的向量內容解讀。",
        "c_scalar_vector_content_interpretation": (
            "僅報告自然任務描述性對比；由於延後臂未計分 P-REF，不宣稱 "
            "C−C-scalar 在自然任務與 probe 同向。"
        ),
        "other_secondary_checks_pending": [
            "W1a halo ΔQ scoring",
            "W2-R INCART D-B scoring",
            "LEFT-k3 score comparison",
        ],
        "elapsed_wall_seconds": float(time.perf_counter() - started),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--primary-training-root", type=Path, required=True)
    parser.add_argument("--deferred-training-root", type=Path, required=True)
    parser.add_argument("--primary-analysis", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--metric-vendor", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize_deferred(
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        primary_training_root=args.primary_training_root,
        deferred_training_root=args.deferred_training_root,
        primary_analysis=args.primary_analysis,
        lab_path=args.lab,
        metric_vendor=args.metric_vendor,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "natural_descriptive_contrasts": result[
                    "natural_descriptive_contrasts"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
