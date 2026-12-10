#!/usr/bin/env python3
"""Score frozen W2-R OOF artifacts and apply preregistered R1–R4 analyses."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from w2r_analysis import (
    PREF_ARMS,
    PREF_CONDITIONS,
    calculate_pref_z,
    decide_w2r,
    evaluate_r1,
    evaluate_r2,
    evaluate_r3,
    evaluate_r4,
    group_bootstrap,
    nms_event_recall,
)
from w2r_data import DiskBackedW2RStore, assert_rss_limit, current_rss_bytes
from w2r_inference import average_seed_probabilities
from w2r_model import ARM_NAMES
from w2r_preflight import event_intervals, load_label_array
from w2r_training import SEEDS
from w2r_resources import (
    MIN_FREE_GIB_TO_LAUNCH,
    free_available_gib,
    pause_if_critical,
    wait_for_launch_memory,
)

NMS_BUDGETS = (0.005, 0.01, 0.02, 0.05, 0.10)
P5_REFERENCE_R1 = {
    "difference": 0.0044,
    "ci_low_2_5": -0.003,
    "ci_high_97_5": 0.011,
    "contrast": "P5 RR - RR-shuffle VUS-PR",
}
MIN_AVAILABLE_GIB = MIN_FREE_GIB_TO_LAUNCH
MAX_RSS_GIB = None


def _available_gib() -> float:
    return float(free_available_gib())


def _sequence_key(name: str) -> str:
    return hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:24]


def _score_path(root: Path, fold: int, arm: str, seed: int, sequence: str) -> Path:
    return (
        root
        / "oof"
        / f"fold_{fold}"
        / arm
        / f"seed_{seed}"
        / f"{_sequence_key(sequence)}.npz"
    )


def _load_metric_lab(path: Path, vendor: Path | None):
    if vendor is not None:
        vendor = vendor.resolve()
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
    spec = importlib.util.spec_from_file_location("s6_w2r_metric_lab", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import frozen lab metric wrapper from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.DEVICE = "cpu"
    if not callable(getattr(module, "vus_pr", None)):
        raise AttributeError("frozen lab module lacks vus_pr")
    return module


def _group_means(values: dict[str, list[float]]) -> dict[str, float]:
    return {
        str(group): float(np.mean(group_values))
        for group, group_values in sorted(values.items())
        if group_values
    }


def _contrast(left: dict[str, float], right: dict[str, float], label: str) -> dict:
    if set(left) != set(right):
        raise ValueError(f"{label}: group coverage differs")
    delta = {group: float(left[group] - right[group]) for group in sorted(left)}
    return group_bootstrap(delta)


def _read_prediction(
    path: Path,
    *,
    sequence: str,
    fold: int,
    seed: int,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    length: int,
) -> tuple[np.ndarray, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing W2-R OOF prediction: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if (
            str(archive["sequence"].item()) != sequence
            or int(archive["fold"].item()) != fold
            or int(archive["seed"].item()) != seed
            or not np.array_equal(archive["starts"], np.asarray(starts, dtype=np.int32))
            or not np.array_equal(
                archive["valid_windows"], np.asarray(valid_windows, dtype=np.uint8)
            )
        ):
            raise ValueError(f"{path}: OOF prediction identity/starts mismatch")
        scores = np.asarray(archive["point_probabilities"], dtype=np.float32)
        if (
            scores.shape != (length,)
            or not np.isfinite(scores).all()
            or np.any(scores < 0)
            or np.any(scores > 1)
        ):
            raise ValueError(f"{path}: OOF points must be fully covered probabilities")
        attention = {
            key: np.asarray(archive[key], dtype=np.float64)
            for key in (
                "attention_rank_mass",
                "attention_entropy_mean",
                "attention_nonzero_fraction",
            )
            if key in archive
        }
    return scores, attention


def _metric(score: np.ndarray, labels: np.ndarray, lab) -> dict:
    if score.shape != labels.shape or not np.isfinite(score).all():
        raise ValueError("natural metric requires complete finite point-score coverage")
    vus = float(lab.vus_pr(score, labels, sw=100))
    ap = (
        float(average_precision_score(labels, score))
        if np.any(labels == 1)
        else None
    )
    if not np.isfinite(vus) or (ap is not None and not np.isfinite(ap)):
        raise FloatingPointError("natural VUS-PR/AP metric is nonfinite")
    return {"vus_pr": vus, "average_precision": ap}


def _read_pcw_x30_score(
    path: Path,
    *,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    length: int,
    lab,
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen PCW_x30 grid: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "PCW_x30" not in archive:
            raise KeyError(f"{path}: frozen grid lacks PCW_x30")
        grid = np.asarray(archive["PCW_x30"], dtype=np.float32)
    valid = np.asarray(valid_windows, dtype=bool)
    if (
        grid.shape != (len(starts), 225)
        or valid.shape != (len(starts),)
        or not np.isfinite(grid[valid]).all()
    ):
        raise ValueError(f"{path}: PCW_x30 grid shape/finiteness mismatch")
    scores = np.asarray(
        lab.readout(grid, starts, int(length), 240), dtype=np.float64
    )
    if scores.shape != (int(length),) or not np.isfinite(scores).all():
        raise ValueError(f"{path}: PCW_x30 readout is not full finite point coverage")
    return scores


def _event_hits(
    labels: np.ndarray, selected_starts: list[int], *, window: int = 240
) -> list[dict]:
    return [
        {
            "span": [int(begin), int(end)],
            "length": int(end - begin),
            "hit": any(
                max(int(start), begin) < min(int(start) + window, end)
                for start in selected_starts
            ),
        }
        for begin, end in event_intervals(labels)
    ]


def _summarize_event_rows(rows: list[dict], *, value_key: str) -> dict:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["group"]), []).append(float(row[value_key]))
    values = _group_means(grouped)
    if not values:
        return {"status": "NO_APPLICABLE_EVENTS", "n_groups": 0}
    return {
        "status": "PASS",
        **group_bootstrap(values),
        "group_means": values,
    }


def _analyze_pref(pref_receipt: dict) -> dict:
    if (
        pref_receipt.get("status") != "PASS_W2R_PREF_CACHE_ONLY_SCORES"
        or pref_receipt.get("encoder_invocations") != 0
        or pref_receipt.get("metric_or_natural_score_reads") != 0
    ):
        raise ValueError("W2-R P-REF scoring receipt failed closed validation")
    condition_scores = pref_receipt["query_scores_shape_averaged_per_seed"]
    anchors_by_seed = pref_receipt["common_anchor_scores_per_seed"]
    ensemble_scores = pref_receipt["ensemble_condition_scores"]
    ensemble_anchors = pref_receipt["ensemble_anchor_scores"]
    if set(ensemble_scores) != set(PREF_ARMS) or set(condition_scores) != set(SEEDS):
        raise ValueError("W2-R P-REF arm/seed inventory mismatch")
    z_ensemble = calculate_pref_z(ensemble_scores, ensemble_anchors)
    seed_z = {
        seed: calculate_pref_z(
            condition_scores[seed], anchors_by_seed[seed]
        )
        for seed in SEEDS
    }
    return {
        "ensemble_z": z_ensemble,
        "per_seed_z": {seed: result["primary"] for seed, result in seed_z.items()},
        "R2": evaluate_r2(
            z_ensemble["primary"],
            z_ensemble["fixed_B_denominator"],
            per_seed_primary_z={
                seed: result["primary"] for seed, result in seed_z.items()
            },
        ),
        "exact_copy_scores": pref_receipt.get(
            "ensemble_exact_condition_scores", {}
        ),
        "exact_copy_scores_per_seed": pref_receipt.get(
            "exact_condition_scores_per_seed", {}
        ),
    }


def run_analysis(
    *,
    pool_manifest: Path,
    feature_store: Path,
    training_root: Path,
    pref_scores: Path,
    n1_scores: Path,
    grid_root: Path,
    lab_path: Path,
    vendor: Path | None,
    output: Path,
) -> dict:
    wait_for_launch_memory()
    assert_rss_limit(MAX_RSS_GIB)
    pool = pd.read_csv(
        pool_manifest, dtype={"series": str, "group": str, "stratum": str}
    )
    required = {"series", "group", "fold", "stratum", "label_path", "T"}
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 pool lacks {sorted(required - set(pool.columns))}")
    if (
        len(pool) != 511
        or pool.series.astype(str).nunique() != 511
        or pool.group.astype(str).nunique() != 381
    ):
        raise ValueError("W2-R analysis requires the frozen 511-sequence/381-group pool")
    if set(pool.fold.astype(int)) != {1, 2, 3, 4, 5}:
        raise ValueError("W2-R analysis fold inventory differs from preregistration")
    store = DiskBackedW2RStore(feature_store)
    if (
        store.index.get("sequence_count") != 511
        or store.index.get("token_dtype") not in ("float32", "float16")
    ):
        raise ValueError("analysis feature-store inventory is not the frozen W2-R pool")
    lab = _load_metric_lab(lab_path, vendor)
    pref_receipt = json.loads(pref_scores.read_text())
    pref = _analyze_pref(pref_receipt)
    n1_receipt = json.loads(n1_scores.read_text())
    if (
        n1_receipt.get("status") != "PASS_W2R_N1_REPLAY"
        or int(n1_receipt.get("replay_counts", {}).get("events", -1))
        != int(n1_receipt.get("preflight_counts", {}).get("events", -2))
        or int(n1_receipt.get("replay_counts", {}).get("groups", -1))
        != int(n1_receipt.get("preflight_counts", {}).get("groups", -2))
    ):
        raise ValueError("W2-R N1 replay receipt failed frozen count validation")

    group_meta = {}
    for row in pool.itertuples(index=False):
        group = str(row.group)
        stratum = str(row.stratum)
        if group in group_meta and group_meta[group] != stratum:
            raise ValueError(f"{group}: P5 group has inconsistent strata")
        group_meta[group] = stratum

    vus_ensemble_rows = {arm: {} for arm in ARM_NAMES}
    vus_seed_rows = {seed: {arm: {} for arm in ARM_NAMES} for seed in SEEDS}
    ap_ensemble_rows = {arm: {} for arm in ARM_NAMES}
    nms_group_rows = {
        fraction: {arm: {} for arm in ARM_NAMES} for fraction in NMS_BUDGETS
    }
    nms_event_rows = {
        fraction: {arm: [] for arm in ARM_NAMES} for fraction in NMS_BUDGETS
    }
    attention_rows = {arm: [] for arm in ARM_NAMES}
    pcw_x30_vus_rows: dict[str, list[float]] = {}
    pcw_x30_ap_rows: dict[str, list[float]] = {}
    pcw_x30_nms_group_rows = {fraction: {} for fraction in NMS_BUDGETS}
    pcw_x30_nms_event_rows = {fraction: [] for fraction in NMS_BUDGETS}
    sequence_receipts = []
    event_lengths = []
    started = time.perf_counter()

    for row in pool.sort_values("series", kind="stable").itertuples(index=False):
        sequence = str(row.series)
        group = str(row.group)
        fold = int(row.fold)
        length = int(row.T)
        labels = load_label_array(str(row.label_path))
        if len(labels) != length:
            raise ValueError(f"{sequence}: label length differs from frozen P5 metadata")
        feature = store.load_sequence(sequence, load_pcw_state=False)
        starts = np.asarray(feature.starts, dtype=np.int64)
        if len(starts) != int(row.n_windows):
            raise ValueError(f"{sequence}: W2-R store window count differs from pool")
        pcw_x30_score = _read_pcw_x30_score(
            grid_root / f"{sequence}.npz",
            starts=starts,
            valid_windows=feature.valid_windows,
            length=length,
            lab=lab,
        )
        pcw_x30_metrics = _metric(pcw_x30_score, labels, lab)
        pcw_x30_vus_rows.setdefault(group, []).append(
            float(pcw_x30_metrics["vus_pr"])
        )
        if pcw_x30_metrics["average_precision"] is not None:
            pcw_x30_ap_rows.setdefault(group, []).append(
                float(pcw_x30_metrics["average_precision"])
            )
        for fraction in NMS_BUDGETS:
            x30_event_result = nms_event_recall(
                pcw_x30_score,
                labels,
                starts,
                budget_fraction=fraction,
            )
            if x30_event_result["event_recall"] is not None:
                pcw_x30_nms_group_rows[fraction].setdefault(group, []).append(
                    float(x30_event_result["event_recall"])
                )
            for event in _event_hits(labels, x30_event_result["selected_starts"]):
                pcw_x30_nms_event_rows[fraction].append(
                    {
                        "group": group,
                        "length": event["length"],
                        "hit": float(event["hit"]),
                    }
                )
        sequence_scores = {arm: {} for arm in ARM_NAMES}
        sequence_attention = {arm: [] for arm in ARM_NAMES}
        for arm in ARM_NAMES:
            for seed in SEEDS:
                score, attention = _read_prediction(
                    _score_path(training_root, fold, arm, seed, sequence),
                    sequence=sequence,
                    fold=fold,
                    seed=seed,
                    starts=starts,
                    valid_windows=feature.valid_windows,
                    length=length,
                )
                sequence_scores[arm][seed] = score
                if attention:
                    sequence_attention[arm].append(attention)
        intervals = event_intervals(labels)
        event_lengths.extend(end - begin for begin, end in intervals)
        for arm in ARM_NAMES:
            per_seed_metrics = {
                seed: _metric(sequence_scores[arm][seed], labels, lab)
                for seed in SEEDS
            }
            ensemble = average_seed_probabilities(
                [
                    {"point_probabilities": sequence_scores[arm][seed]}
                    for seed in SEEDS
                ]
            )["point_probabilities"]
            ensemble_metrics = _metric(ensemble, labels, lab)
            vus_ensemble_rows[arm].setdefault(group, []).append(
                ensemble_metrics["vus_pr"]
            )
            if ensemble_metrics["average_precision"] is not None:
                ap_ensemble_rows[arm].setdefault(group, []).append(
                    float(ensemble_metrics["average_precision"])
                )
            for seed in SEEDS:
                vus_seed_rows[seed][arm].setdefault(group, []).append(
                    per_seed_metrics[seed]["vus_pr"]
                )
            for fraction in NMS_BUDGETS:
                event_result = nms_event_recall(
                    ensemble,
                    labels,
                    starts,
                    budget_fraction=fraction,
                )
                if event_result["event_recall"] is not None:
                    nms_group_rows[fraction][arm].setdefault(group, []).append(
                        float(event_result["event_recall"])
                    )
                for event in _event_hits(labels, event_result["selected_starts"]):
                    nms_event_rows[fraction][arm].append(
                        {
                            "group": group,
                            "length": event["length"],
                            "hit": float(event["hit"]),
                        }
                    )
            for summary in sequence_attention[arm]:
                if "attention_rank_mass" in summary:
                    attention_rows[arm].append(summary)
        sequence_receipts.append(
            {
                "sequence": sequence,
                "group": group,
                "stratum": str(row.stratum),
                "fold": fold,
                "length": length,
                "window_count": len(starts),
                "event_count": len(intervals),
                "finite_points_per_arm_seed": True,
            }
        )
        pause_if_critical()
        assert_rss_limit(MAX_RSS_GIB)

    vus_ensemble = {
        arm: _group_means(values) for arm, values in vus_ensemble_rows.items()
    }
    vus_by_seed = {
        seed: {
            arm: _group_means(values)
            for arm, values in arms.items()
        }
        for seed, arms in vus_seed_rows.items()
    }
    ap_ensemble = {
        arm: _group_means(values) for arm, values in ap_ensemble_rows.items()
    }
    pcw_x30_vus = _group_means(pcw_x30_vus_rows)
    pcw_x30_ap = _group_means(pcw_x30_ap_rows)
    r1 = evaluate_r1(
        vus_ensemble["C"],
        vus_ensemble["C-shuffle"],
        {seed: vus_by_seed[seed]["C"] for seed in SEEDS},
        {seed: vus_by_seed[seed]["C-shuffle"] for seed in SEEDS},
    )
    primary_z = pref["ensemble_z"]["primary"]
    fixed_z = pref["ensemble_z"]["fixed_B_denominator"]
    r3 = evaluate_r3(
        vus_ensemble["C"],
        vus_ensemble["B"],
        primary_z,
        fixed_z,
    )
    r4 = evaluate_r4(primary_z, fixed_z)
    decision = decide_w2r(r1, pref["R2"], r3, r4)

    natural_contrasts = {}
    for left, right in (
        ("B", "A"),
        ("C", "C-shuffle"),
        ("C", "C-xshuffle"),
        ("C", "C-scalar"),
        ("C-shuffle", "B"),
        ("C", "B"),
    ):
        natural_contrasts[f"{left}_minus_{right}"] = _contrast(
            vus_ensemble[left], vus_ensemble[right], f"VUS {left}-{right}"
        )
    strata = {}
    for stratum in ("UCR", "MULTI", "NONUCR"):
        groups = {
            group for group, value in group_meta.items() if value == stratum
        }
        strata[stratum] = {
            arm: {
                "n_groups": len(groups & set(vus_ensemble[arm])),
                "mean_vus_pr": (
                    float(
                        np.mean(
                            [
                                vus_ensemble[arm][group]
                                for group in sorted(groups & set(vus_ensemble[arm]))
                            ]
                        )
                    )
                    if groups & set(vus_ensemble[arm])
                    else None
                ),
                "group_values": {
                    group: vus_ensemble[arm][group]
                    for group in sorted(groups & set(vus_ensemble[arm]))
                },
            }
            for arm in ARM_NAMES
        }

    nms_summary = {}
    for fraction in NMS_BUDGETS:
        nms_summary[str(fraction)] = {}
        for arm in ARM_NAMES:
            group_recall = _group_means(nms_group_rows[fraction][arm])
            nms_summary[str(fraction)][arm] = {
                "mean_group_event_recall": (
                    float(np.mean(list(group_recall.values())))
                    if group_recall
                    else None
                ),
                "n_groups": len(group_recall),
                "group_event_recall": group_recall,
                "event_group_bootstrap": _summarize_event_rows(
                    nms_event_rows[fraction][arm], value_key="hit"
                ),
                "mean_candidate_budget": float(
                    np.mean(
                        [
                            max(1, int(np.ceil(fraction * int(row["window_count"]))))
                            for row in sequence_receipts
                        ]
                    )
                ),
            }
        x30_group_recall = _group_means(pcw_x30_nms_group_rows[fraction])
        nms_summary[str(fraction)]["PCW_x30"] = {
            "mean_group_event_recall": (
                float(np.mean(list(x30_group_recall.values())))
                if x30_group_recall
                else None
            ),
            "n_groups": len(x30_group_recall),
            "group_event_recall": x30_group_recall,
            "event_group_bootstrap": _summarize_event_rows(
                pcw_x30_nms_event_rows[fraction], value_key="hit"
            ),
            "mean_candidate_budget": float(
                np.mean(
                    [
                        max(1, int(np.ceil(fraction * int(row["window_count"]))))
                        for row in sequence_receipts
                    ]
                )
            ),
        }

    long_event_terciles = None
    if event_lengths:
        cut_low, cut_high = np.quantile(
            np.asarray(event_lengths, dtype=np.float64), [1 / 3, 2 / 3]
        )
        long_event_terciles = {
            "length_cutoffs": [float(cut_low), float(cut_high)],
            "bins": {},
        }
        for arm in ARM_NAMES:
            rows = nms_event_rows[0.01][arm]
            bin_receipts = {}
            for name, predicate in (
                ("short", lambda length: length <= cut_low),
                ("middle", lambda length: cut_low < length <= cut_high),
                ("long", lambda length: length > cut_high),
            ):
                selected = [
                    row for row in rows if predicate(float(row["length"]))
                ]
                bin_receipts[name] = _summarize_event_rows(
                    selected, value_key="hit"
                )
            long_event_terciles["bins"][arm] = bin_receipts
        x30_bins = {}
        for name, predicate in (
            ("short", lambda length: length <= cut_low),
            ("middle", lambda length: cut_low < length <= cut_high),
            ("long", lambda length: length > cut_high),
        ):
            selected = [
                row
                for row in pcw_x30_nms_event_rows[0.01]
                if predicate(float(row["length"]))
            ]
            x30_bins[name] = _summarize_event_rows(selected, value_key="hit")
        long_event_terciles["bins"]["PCW_x30"] = x30_bins

    attention_summary = {}
    for arm, rows in attention_rows.items():
        if not rows:
            attention_summary[arm] = {"status": "NOT_APPLICABLE"}
            continue
        rank_mass = np.mean(
            np.stack([row["attention_rank_mass"] for row in rows]), axis=0
        )
        attention_summary[arm] = {
            "status": "PASS",
            "n_sequence_seed_receipts": len(rows),
            "mean_attention_mass_by_rank": rank_mass.tolist(),
            "mean_entropy": float(
                np.mean(
                    [float(row["attention_entropy_mean"]) for row in rows]
                )
            ),
            "mean_nonzero_fraction": float(
                np.mean(
                    [float(row["attention_nonzero_fraction"]) for row in rows]
                )
            ),
        }

    raw_pref = pref_receipt["ensemble_condition_scores"]
    pref_raw_contrasts = {}
    for left, right in (
        ("C", "C-shuffle"),
        ("C", "B"),
        ("C-shuffle", "B"),
    ):
        pref_raw_contrasts[f"{left}_minus_{right}"] = {
            condition: group_bootstrap(
                {
                    group: float(
                        raw_pref[left][condition][group]
                        - raw_pref[right][condition][group]
                    )
                    for group in raw_pref[left][condition]
                }
            )
            for condition in PREF_CONDITIONS
        }
    exact_copy_summary = {}
    exact_scores = pref["exact_copy_scores"]
    for arm in ARM_NAMES:
        exact_copy_summary[arm] = {
            condition: group_bootstrap(
                {
                    group: float(
                        exact_scores[arm][condition][group]
                        - raw_pref[arm][condition][group]
                    )
                    for group in exact_scores.get(arm, {}).get(condition, {})
                }
            )
            for condition in exact_scores.get(arm, {})
        }
    pcw_x30_contrasts = {
        "vus_pr": {
            arm: _contrast(
                vus_ensemble[arm],
                pcw_x30_vus,
                f"VUS {arm}-PCW_x30",
            )
            for arm in ARM_NAMES
        },
        "average_precision": {},
    }
    for arm in ARM_NAMES:
        common_ap_groups = sorted(set(ap_ensemble[arm]) & set(pcw_x30_ap))
        pcw_x30_contrasts["average_precision"][arm] = (
            {
                "n_groups": len(common_ap_groups),
                **_contrast(
                    {
                        group: ap_ensemble[arm][group]
                        for group in common_ap_groups
                    },
                    {
                        group: pcw_x30_ap[group]
                        for group in common_ap_groups
                    },
                    f"AP {arm}-PCW_x30",
                ),
            }
            if common_ap_groups
            else {"status": "NO_COMMON_GROUPS", "n_groups": 0}
        )
    fit_receipts = []
    for fold in range(1, 6):
        path = training_root / f"fold_{fold}" / "fold_receipt.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing completed fold receipt: {path}")
        fold_receipt = json.loads(path.read_text())
        if fold_receipt.get("status") != "PASS_FOLD_TRAINING_AND_OOF":
            raise ValueError(f"{path}: fold training receipt is not successful")
        if (
            int(fold_receipt.get("fit_count", -1)) != len(ARM_NAMES) * len(SEEDS)
            or int(fold_receipt.get("seed_count", -1)) != len(SEEDS)
            or int(fold_receipt.get("arm_count", -1)) != len(ARM_NAMES)
        ):
            raise ValueError(f"{path}: fold receipt fit inventory is incomplete")
        fit_receipts.append(fold_receipt)

    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    result = {
        "status": "PASS_W2R_PREREGISTERED_R1_R4_ANALYSIS",
        "protocol": "PREREG_W2.md v3; frozen commit 639d44b",
        "sonnet_review_gate_deviation": (
            "Formal training proceeded after passing synthetic smoke and CUDA/CPU "
            "parity without waiting for READY_TO_RUN; disclosed per owner instruction."
        ),
        "training_started": True,
        "pool": {
            "sequences": len(pool),
            "groups": int(pool.group.astype(str).nunique()),
            "folds": sorted(int(value) for value in pool.fold.unique()),
        },
        "R1": r1,
        "R2": pref["R2"],
        "PREF_SHUFFLE_DIAGNOSTIC": {
            "status": (
                "PREF_SHUFFLE_UNRELIABLE"
                if pref["R2"]["shuffle_unreliable"]
                else "PREF_SHUFFLE_RELIABLE"
            ),
            "threshold_z": pref["R2"]["shuffle_unreliable_threshold"],
            "c_shuffle_selection_marginals": pref_receipt.get(
                "c_shuffle_selection_marginals", {}
            ),
        },
        "R3": r3,
        "R4": r4,
        "decision": decision,
        "P5_R1_reference": P5_REFERENCE_R1,
        "natural_group_mean_vus_pr": vus_ensemble,
        "natural_group_mean_ap": ap_ensemble,
        "natural_per_seed_group_mean_vus_pr": vus_by_seed,
        "natural_secondary_vus_contrasts": natural_contrasts,
        "PCW_x30_baseline": {
            "grid_root": str(grid_root.resolve()),
            "group_mean_vus_pr": pcw_x30_vus,
            "group_mean_average_precision": pcw_x30_ap,
            "arm_minus_pcw_x30": pcw_x30_contrasts,
        },
        "natural_vus_by_stratum": strata,
        "fixed_budget_event_recall_curves": nms_summary,
        "long_event_recall_by_length_tercile_at_p01": long_event_terciles,
        "attention_weight_descriptions": attention_summary,
        "p_ref_raw_scale_contrasts": pref_raw_contrasts,
        "p_ref_raw_condition_scores": raw_pref,
        "p_ref_exact_copy_minus_perturbed": exact_copy_summary,
        "p_ref_exact_copy_scores": exact_scores,
        "p_ref_primary_z": pref["ensemble_z"],
        "p_ref_seed_z": pref["per_seed_z"],
        "optimizer_and_io_costs": {
            "fold_receipts": fit_receipts,
            "training_wall_seconds_sum": float(
                sum(row["elapsed_wall_seconds"] for row in fit_receipts)
            ),
            "fit_wall_seconds_sum": float(
                sum(
                    float(fit["training_receipt"].get("fit_wall_seconds", 0.0))
                    for row in fit_receipts
                    for fit in row["fits"]
                )
            ),
            "mean_optimizer_step_seconds": float(
                np.mean(
                    [
                        float(
                            fit["training_receipt"].get(
                                "mean_optimizer_step_seconds", 0.0
                            )
                        )
                        for row in fit_receipts
                        for fit in row["fits"]
                    ]
                )
            ),
            "mean_batch_materialization_seconds_per_fit": float(
                np.mean(
                    [
                        float(
                            fit["training_receipt"].get(
                                "batch_materialization_seconds", 0.0
                            )
                        )
                        for row in fit_receipts
                        for fit in row["fits"]
                    ]
                )
            ),
        },
        "sequence_metric_receipts": sequence_receipts,
        "N1": n1_receipt,
        "secondary_sections_not_included": [
            "W1a halo ΔQ",
            "INCART D-B evaluation",
            "LEFT-k3 comparison",
        ],
        "analysis_wall_seconds": float(time.perf_counter() - started),
        "analysis_process_peak_rss_bytes": peak_rss_bytes,
        "analysis_process_current_rss_bytes": current_rss_bytes(),
        "minimum_free_gib_to_launch": MIN_AVAILABLE_GIB,
        "pause_running_work_below_free_gib": 4,
        "single_process_rss_limit_gib": None,
        "available_free_gib_at_end": _available_gib(),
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
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--pref-scores", type=Path, required=True)
    parser.add_argument("--n1-scores", type=Path, required=True)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--metric-vendor", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_analysis(
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        training_root=args.training_root,
        pref_scores=args.pref_scores,
        n1_scores=args.n1_scores,
        grid_root=args.grid_root,
        lab_path=args.lab,
        vendor=args.metric_vendor,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "R1": result["R1"],
                "R2": result["R2"],
                "R3": result["R3"],
                "R4": result["R4"],
                "decision": result["decision"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
