#!/usr/bin/env python3
"""Apply the frozen S6_ALIGN natural-task, P-REF, and secondary analyses."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
for path in (HERE, W2R_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from align_contract import ALIGNMENT_ARMS, NEW_ALIGNMENT_ARMS, W2R_REUSED_ARM_MAP
from align_binding import verify_w2r_reuse_binding
from align_analysis_utils import PREF_CONDITIONS, calculate_pref_z
from run_w2r_train import _manifest_index, _sequence_key, _verify_store
from w2r_analysis import nms_event_recall
from w2r_data import DiskBackedW2RStore
from w2r_preflight import load_label_array
from w2r_resources import pause_if_critical, pause_if_gpu_budget_exceeded
from w2r_training import SEEDS

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 202712111001
STRATA = ("UCR", "MULTI", "NONUCR")
WINDOW = 240


def _analysis_resource_guard(central_ledger: Path) -> dict:
    """Pause analysis until the shared W2-R GPU and memory limits are safe."""
    snapshot = pause_if_gpu_budget_exceeded(central_ledger)
    available_gib = pause_if_critical()
    return {
        "active_gpu_pids": list(snapshot["active_pids"]),
        "gpu_fraction_sum": float(snapshot["total_fraction"]),
        "maximum_gpu_fraction_sum": float(snapshot["maximum_fraction"]),
        "available_memory_gib_after_guard": int(available_gib),
    }


def _group_bootstrap(
    values: dict[str, float], *, seed: int = BOOTSTRAP_SEED
) -> dict:
    groups = sorted(str(group) for group in values)
    numbers = np.asarray([float(values[group]) for group in groups], dtype=np.float64)
    if not groups or not np.isfinite(numbers).all():
        raise ValueError("group bootstrap requires nonempty finite group values")
    rng = np.random.default_rng(seed)
    draws = numbers[
        rng.integers(0, len(numbers), size=(BOOTSTRAPS, len(numbers)))
    ].mean(axis=1)
    return {
        "n_groups": int(len(groups)),
        "difference": float(numbers.mean()),
        "ci_low_2_5": float(np.percentile(draws, 2.5)),
        "ci_high_97_5": float(np.percentile(draws, 97.5)),
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": seed,
        "group_differences": {
            group: float(value) for group, value in zip(groups, numbers)
        },
    }


def _metric_lab(path: Path, vendor: Path | None):
    if vendor is not None and str(vendor.resolve()) not in sys.path:
        sys.path.insert(0, str(vendor.resolve()))
    spec = importlib.util.spec_from_file_location("s6_align_metric_lab", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import registered lab metric wrapper {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.DEVICE = "cpu"
    if not callable(getattr(module, "vus_pr", None)):
        raise AttributeError("registered lab wrapper has no vus_pr")
    return module


def _prediction_path(
    root: Path, fold: int, arm: str, seed: int, sequence: str
) -> Path:
    return (
        root
        / "oof"
        / f"fold_{fold}"
        / arm
        / f"seed_{seed}"
        / f"{_sequence_key(sequence)}.npz"
    )


def _prediction_source(
    align_training_root: Path,
    w2r_training_root: Path,
    arm: str,
) -> tuple[Path, str | None]:
    source_arm = W2R_REUSED_ARM_MAP.get(arm)
    if source_arm is not None:
        return w2r_training_root, source_arm
    if arm not in NEW_ALIGNMENT_ARMS:
        raise ValueError(f"unknown S6_ALIGN prediction arm: {arm}")
    return align_training_root, None


def _read_prediction(
    path: Path,
    *,
    sequence: str,
    fold: int,
    arm: str,
    source_arm: str | None,
    seed: int,
    starts: np.ndarray,
    valid: np.ndarray,
    length: int,
) -> tuple[np.ndarray, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing S6_ALIGN OOF file: {path}")
    with np.load(path, allow_pickle=False) as saved:
        saved_arm = str(saved["arm"].item()) if "arm" in saved else None
        expected_saved_arm = source_arm if source_arm is not None else arm
        if (
            str(saved["sequence"].item()) != sequence
            or int(saved["fold"].item()) != fold
            or (
                saved_arm is not None
                and saved_arm != expected_saved_arm
            )
            or (source_arm is None and saved_arm != arm)
            or int(saved["seed"].item()) != seed
            or not np.array_equal(saved["starts"], np.asarray(starts, np.int32))
            or not np.array_equal(saved["valid_windows"], np.asarray(valid, np.uint8))
        ):
            raise ValueError(f"{path}: OOF identity/geometry mismatch")
        scores = np.asarray(saved["point_probabilities"], dtype=np.float32)
        if (
            scores.shape != (length,)
            or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))
        ):
            raise ValueError(f"{path}: OOF scores must cover every point")
        diagnostics = {}
        count_keys = (
            "alignment_fallback_entries",
            "alignment_valid_entries",
            "alignment_no_control_candidate_entries",
            "selected_patch_same_as_global_entries",
            "alignment_estimated_entries",
            "alignment_valid_lag_entries",
            "alignment_clipped_entries",
            "alignment_band_overlap_comparable_entries",
            "alignment_band_overlap_entries",
            "alignment_band_overlap_intersection_candidates",
            "alignment_band_overlap_union_candidates",
            "alignment_band_overlap_no_control_entries",
        )
        fraction_keys = (
            "selected_patch_same_as_global_fraction",
            "alignment_fallback_fraction",
            "alignment_clipping_fraction",
            "alignment_candidate_band_overlap_fraction",
            "alignment_candidate_band_mean_jaccard",
            "alignment_candidate_band_pooled_jaccard",
            "alignment_candidate_band_intersection_fraction",
        )
        for key in count_keys:
            if key in saved:
                diagnostics[key] = int(saved[key].item())
        for key in fraction_keys:
            if key in saved:
                diagnostics[key] = float(saved[key].item())
        for json_key, output_key in (
            ("alignment_shift_column_counts_json", "alignment_shift_column_counts"),
            (
                "alignment_all_lag_column_counts_json",
                "alignment_all_lag_column_counts",
            ),
            (
                "alignment_valid_lag_column_counts_json",
                "alignment_valid_lag_column_counts",
            ),
        ):
            diagnostics[output_key] = (
                json.loads(str(saved[json_key].item())) if json_key in saved else {}
            )

        if source_arm is None and arm in NEW_ALIGNMENT_ARMS:
            required = set(count_keys) | set(fraction_keys)
            if required - diagnostics.keys():
                raise ValueError(
                    f"{path}: current ALIGN OOF lacks A2 diagnostic fields: "
                    f"{sorted(required - diagnostics.keys())}"
                )
            if (
                sum(diagnostics["alignment_all_lag_column_counts"].values())
                != diagnostics["alignment_estimated_entries"]
                or sum(diagnostics["alignment_valid_lag_column_counts"].values())
                != diagnostics["alignment_valid_lag_entries"]
                or diagnostics["alignment_valid_lag_entries"]
                > diagnostics["alignment_estimated_entries"]
                or diagnostics["alignment_fallback_entries"]
                > diagnostics["alignment_valid_entries"]
                or diagnostics["alignment_clipped_entries"]
                > diagnostics["alignment_valid_lag_entries"]
                or diagnostics["alignment_band_overlap_entries"]
                > diagnostics["alignment_band_overlap_comparable_entries"]
            ):
                raise ValueError(f"{path}: A2 alignment diagnostics are inconsistent")
    return scores, diagnostics


def _event_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    changes = np.diff(np.r_[False, labels.astype(bool), False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _event_rows(
    scores: np.ndarray,
    labels: np.ndarray,
    starts: np.ndarray,
    *,
    sequence: str,
    group: str,
    arm: str,
    seed: str,
) -> list[dict]:
    result = nms_event_recall(
        scores,
        labels,
        starts,
        budget_fraction=0.01,
        window=WINDOW,
        nms_distance=120,
    )
    intervals = _event_intervals(labels)
    rows = []
    for index, (begin, end) in enumerate(intervals):
        hit = any(
            max(int(candidate), begin) < min(int(candidate) + WINDOW, end)
            for candidate in result["selected_starts"]
        )
        rows.append(
            {
                "sequence": sequence,
                "group": group,
                "arm": arm,
                "seed": seed,
                "event_index": index,
                "start": begin,
                "end": end,
                "length": end - begin,
                "hit": int(hit),
                "selected_candidate_count": int(result["candidate_budget"]),
            }
        )
    return rows


def _group_means(rows: list[dict], value_key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        value = row.get(value_key)
        if value is not None and np.isfinite(float(value)):
            grouped.setdefault(str(row["group"]), []).append(float(value))
    return {
        group: float(np.mean(values))
        for group, values in sorted(grouped.items())
        if values
    }


def _analyze_pref(
    receipt_path: Path, *, expected_binding_sha256: str | None = None
) -> dict:
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt.get("status") != "PASS_ALIGN_PREF_CACHE_ONLY_SCORES"
        or receipt.get("encoder_invocations") != 0
        or receipt.get("metric_or_natural_score_reads") != 0
        or receipt.get("labels_used_only_for_registered_purity_check") is not True
    ):
        raise ValueError("S6_ALIGN P-REF score receipt failed closed validation")
    if (
        expected_binding_sha256 is not None
        and receipt.get("w2r_reuse_binding_sha256") != expected_binding_sha256
    ):
        raise ValueError("P-REF scores were produced from a different W2-R binding")
    scores_by_seed_raw = receipt["query_scores_shape_averaged_per_seed"]
    anchors_by_seed_raw = receipt["common_anchor_scores_per_seed"]
    if set(map(int, scores_by_seed_raw)) != set(SEEDS):
        raise ValueError("P-REF score receipt lacks the three frozen seeds")
    ensemble_scores = receipt["ensemble_condition_scores"]
    ensemble_anchors = receipt["ensemble_anchor_scores"]
    ensemble_z = calculate_pref_z(ensemble_scores, ensemble_anchors)
    seed_z = {}
    for seed in SEEDS:
        seed_scores = scores_by_seed_raw[str(seed)]
        seed_anchors = anchors_by_seed_raw[str(seed)]
        seed_z[seed] = calculate_pref_z(seed_scores, seed_anchors)

    contrasts = {}
    for denominator in ("primary", "fixed_B_denominator"):
        z = ensemble_z[denominator]
        masking = {
            group: float(
                (z["C-align"]["A"][group] - z["C-align"]["F5"][group])
                - (z["C-full"]["A"][group] - z["C-full"]["F5"][group])
            )
            for group in z["C-align"]["A"]
        }
        normal_repeat = {
            group: float(
                (z["C-align"]["E5"][group] - z["C-align"]["A0"][group])
                - (z["C-full"]["E5"][group] - z["C-full"]["A0"][group])
            )
            for group in z["C-align"]["A0"]
        }
        contrasts[denominator] = {
            "masking_C_align_minus_C_full": _group_bootstrap(masking),
            "normal_repeat_C_align_minus_C_full": _group_bootstrap(normal_repeat),
        }
    seed_contrasts = {}
    for seed, result in seed_z.items():
        seed_contrasts[str(seed)] = {}
        for denominator in ("primary", "fixed_B_denominator"):
            z = result[denominator]
            masking = np.mean(
                [
                    (z["C-align"]["A"][group] - z["C-align"]["F5"][group])
                    - (z["C-full"]["A"][group] - z["C-full"]["F5"][group])
                    for group in z["C-align"]["A"]
                ]
            )
            normal = np.mean(
                [
                    (z["C-align"]["E5"][group] - z["C-align"]["A0"][group])
                    - (z["C-full"]["E5"][group] - z["C-full"]["A0"][group])
                    for group in z["C-align"]["A0"]
                ]
            )
            seed_contrasts[str(seed)][denominator] = {
                "masking_C_align_minus_C_full": float(masking),
                "normal_repeat_C_align_minus_C_full": float(normal),
            }
    return {
        "status": "PASS_ALIGN_PREF_ANALYSIS",
        "score_receipt": str(receipt_path.resolve()),
        "ensemble_z": ensemble_z,
        "AL4_contrasts": contrasts,
        "per_seed_contrasts": seed_contrasts,
        "exact_copy_scores": receipt.get("ensemble_exact_condition_scores", {}),
        "exact_copy_scores_per_seed": receipt.get(
            "exact_condition_scores_per_seed", {}
        ),
        "scoring_contract": receipt.get("selection_contract"),
    }


def run_analysis(
    *,
    pool_manifest: Path,
    feature_store: Path,
    training_root: Path,
    w2r_training_root: Path,
    preflight_receipt: Path,
    pref_scores: Path,
    metric_lab_path: Path,
    vendor: Path | None,
    output: Path,
    central_ledger: Path,
) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite S6_ALIGN analysis {output}")
    if not central_ledger.is_file():
        raise FileNotFoundError(f"shared GPU ledger is missing: {central_ledger}")
    approved_w2r_training = (
        Path.home() / "HDD" / "S6_W2R_RUN_20261210" / "training"
    ).resolve()
    if w2r_training_root.resolve() != approved_w2r_training:
        raise ValueError(
            "ALIGN analysis may read W2-R OOF only from the approved Kuo root"
        )
    preflight = json.loads(preflight_receipt.read_text())
    binding = preflight.get("w2r_reuse_binding")
    if (
        preflight.get("status") != "PASS_S6_ALIGN_PILOT_PREFLIGHT"
        or not isinstance(binding, dict)
        or preflight.get("w2r_reuse_binding_sha256")
        != binding.get("binding_sha256")
        or Path(binding.get("w2r_training_root", "")).resolve()
        != w2r_training_root.resolve()
        or Path(binding.get("store", {}).get("root", "")).resolve()
        != feature_store.resolve()
        or Path(binding.get("evaluator", {}).get("lab_path", "")).resolve()
        != metric_lab_path.resolve()
        or vendor is None
        or Path(binding.get("evaluator", {}).get("vendor_root", "")).resolve()
        != vendor.resolve()
        or preflight.get("inputs", {}).get("pool_manifest")
        != str(pool_manifest.resolve())
        or preflight.get("inputs", {}).get("w2r_training_root")
        != str(w2r_training_root.resolve())
        or preflight_receipt.resolve().parent != training_root.resolve()
        or preflight.get("inputs", {}).get("metric_lab")
        != str(metric_lab_path.resolve())
        or preflight.get("inputs", {}).get("metric_vendor")
        != str(vendor.resolve())
    ):
        raise ValueError("S6_ALIGN analysis inputs differ from the A2 reuse binding")
    binding_verification = verify_w2r_reuse_binding(binding)
    resource_guard_checks = [
        {
            "sequence_index": 0,
            **_analysis_resource_guard(central_ledger),
        }
    ]
    started = time.perf_counter()
    pool, metadata = _manifest_index(pool_manifest)
    required = {"series", "group", "stratum", "fold", "label_path", "T"}
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 manifest lacks {sorted(required - set(pool.columns))}")
    if set(pool.stratum.astype(str)) != set(STRATA):
        raise ValueError("P5 manifest contains an unregistered source stratum")
    store = DiskBackedW2RStore(feature_store, max_rss_gib=None)
    _verify_store(store, pool)
    if str(store.index.get("token_dtype")) != "float16":
        raise ValueError("S6_ALIGN analysis requires the staged fp16 token store")
    lab = _metric_lab(metric_lab_path, vendor)
    pref = _analyze_pref(
        pref_scores, expected_binding_sha256=binding["binding_sha256"]
    )

    training_receipts = {}
    for fold in range(1, 6):
        receipt_path = training_root / f"fold_{fold}" / "fold_receipt.json"
        if not receipt_path.is_file():
            raise FileNotFoundError(f"missing completed fold receipt: {receipt_path}")
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt.get("status") != "PASS_FOLD_TRAINING_AND_OOF"
            or int(receipt.get("fold", -1)) != fold
            or receipt.get("executed_arms") != list(NEW_ALIGNMENT_ARMS)
            or set(map(int, receipt.get("seeds", []))) != set(SEEDS)
            or int(receipt.get("fit_count", -1))
            != len(NEW_ALIGNMENT_ARMS) * len(SEEDS)
            or receipt.get("reused_w2r_arms") != W2R_REUSED_ARM_MAP
            or int(receipt.get("reused_w2r_fit_count", -1))
            != len(W2R_REUSED_ARM_MAP) * len(SEEDS)
            or int(receipt.get("reused_w2r_oof_prediction_count", -1))
            != len(W2R_REUSED_ARM_MAP)
            * len(SEEDS)
            * int((pool.fold.astype(int) == fold).sum())
        ):
            raise ValueError(f"fold {fold}: completed fit receipt failed validation")
        if receipt.get("w2r_reuse_binding_sha256") != binding["binding_sha256"]:
            raise ValueError(f"fold {fold}: W2-R binding fingerprint differs")
        expected_fits = {
            (arm, seed) for arm in NEW_ALIGNMENT_ARMS for seed in SEEDS
        }
        observed_fits = {
            (str(row.get("arm")), int(row.get("seed", -1)))
            for row in receipt.get("fits", [])
        }
        if observed_fits != expected_fits:
            raise ValueError(f"fold {fold}: fit receipt inventory is incomplete")
        expected_reused = {
            (source_arm, seed)
            for source_arm in W2R_REUSED_ARM_MAP.values()
            for seed in SEEDS
        }
        observed_reused = {
            (str(row.get("arm")), int(row.get("seed", -1)))
            for row in receipt.get("reused_w2r_fits", [])
        }
        if observed_reused != expected_reused:
            raise ValueError(f"fold {fold}: W2-R reused fit inventory is incomplete")
        expected_binding_fits = {
            (
                row["source_arm"],
                int(row["seed"]),
                row["checkpoint_sha256"],
                row["fit_receipt_sha256"],
            )
            for row in binding["reused_fits"]
            if int(row["fold"]) == fold
        }
        observed_binding_fits = {
            (
                row.get("arm"),
                int(row.get("seed", -1)),
                row.get("checkpoint_sha256"),
                row.get("receipt_sha256"),
            )
            for row in receipt.get("reused_w2r_fits", [])
        }
        if observed_binding_fits != expected_binding_fits:
            raise ValueError(f"fold {fold}: reused W2-R fit SHA binding differs")
        expected_binding_oof = {
            (
                row["source_arm"],
                int(row["seed"]),
                row["sequence"],
                row["sha256"],
            )
            for row in binding["reused_oof_predictions"]
            if int(row["fold"]) == fold
        }
        observed_binding_oof = {
            (
                row.get("source_arm"),
                int(row.get("seed", -1)),
                row.get("sequence"),
                row.get("sha256"),
            )
            for row in receipt.get("reused_w2r_oof_predictions", [])
        }
        if observed_binding_oof != expected_binding_oof:
            raise ValueError(f"fold {fold}: reused W2-R OOF SHA binding differs")
        training_receipts[str(fold)] = receipt

    per_sequence_rows = []
    diagnostic_rows = []
    event_rows: list[dict] = []
    ensemble_group_vus = {arm: {} for arm in ALIGNMENT_ARMS}
    seed_group_vus = {
        seed: {arm: {} for arm in ALIGNMENT_ARMS} for seed in SEEDS
    }
    ensemble_group_ap = {arm: {} for arm in ALIGNMENT_ARMS}
    seed_group_ap = {seed: {arm: {} for arm in ALIGNMENT_ARMS} for seed in SEEDS}
    stratum_group_vus = {
        stratum: {arm: {} for arm in ALIGNMENT_ARMS} for stratum in STRATA
    }
    ensemble_group_nms = {arm: {} for arm in ALIGNMENT_ARMS}
    seed_group_nms = {
        seed: {arm: {} for arm in ALIGNMENT_ARMS} for seed in SEEDS
    }
    total = len(pool)

    for sequence_index, row in enumerate(pool.itertuples(index=False), start=1):
        if (sequence_index - 1) % 10 == 0 and sequence_index > 1:
            resource_guard_checks.append(
                {
                    "sequence_index": sequence_index,
                    **_analysis_resource_guard(central_ledger),
                }
            )
        name = str(row.series)
        group = str(row.group)
        stratum = str(row.stratum)
        fold = int(row.fold)
        length = int(row.T)
        labels = np.asarray(load_label_array(str(row.label_path)), dtype=np.uint8)
        if labels.shape != (length,):
            raise ValueError(f"{name}: point-label length differs from manifest")
        feature = store.load_sequence(name, load_pcw_state=False)
        by_arm: dict[str, dict[str, np.ndarray]] = {}
        for arm in ALIGNMENT_ARMS:
            by_arm[arm] = {}
            for seed in SEEDS:
                prediction_root, source_arm = _prediction_source(
                    training_root, w2r_training_root, arm
                )
                path = _prediction_path(
                    prediction_root,
                    fold,
                    source_arm if source_arm is not None else arm,
                    seed,
                    name,
                )
                scores, diagnostics = _read_prediction(
                    path,
                    sequence=name,
                    fold=fold,
                    arm=arm,
                    source_arm=source_arm,
                    seed=seed,
                    starts=feature.starts,
                    valid=feature.valid_windows,
                    length=length,
                )
                by_arm[arm][str(seed)] = scores
                metric_vus = float(lab.vus_pr(scores, labels, sw=100))
                metric_ap = (
                    float(average_precision_score(labels, scores))
                    if labels.any()
                    else None
                )
                event_result = nms_event_recall(
                    scores, labels, feature.starts, budget_fraction=0.01
                )
                seed_group_vus[seed][arm].setdefault(group, []).append(metric_vus)
                if metric_ap is not None:
                    seed_group_ap[seed][arm].setdefault(group, []).append(metric_ap)
                seed_group_nms[seed][arm].setdefault(group, []).append(
                    float(event_result["event_recall"])
                    if event_result["event_recall"] is not None
                    else np.nan
                )
                event_rows.extend(
                    _event_rows(
                        scores,
                        labels,
                        feature.starts,
                        sequence=name,
                        group=group,
                        arm=arm,
                        seed=str(seed),
                    )
                )
                diagnostic_rows.append(
                    {
                        "sequence": name,
                        "group": group,
                        "stratum": stratum,
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        **diagnostics,
                    }
                )
                per_sequence_rows.append(
                    {
                        "sequence": name,
                        "group": group,
                        "stratum": stratum,
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        "vus_pr": metric_vus,
                        "average_precision": metric_ap,
                        "p01_event_recall": event_result["event_recall"],
                        "event_count": event_result["events"],
                        "p01_candidate_budget": event_result["candidate_budget"],
                    }
                )
            mean_scores = np.mean(
                np.stack([by_arm[arm][str(seed)] for seed in SEEDS]), axis=0
            ).astype(np.float32)
            vus = float(lab.vus_pr(mean_scores, labels, sw=100))
            ap = (
                float(average_precision_score(labels, mean_scores))
                if labels.any()
                else None
            )
            event_result = nms_event_recall(
                mean_scores, labels, feature.starts, budget_fraction=0.01
            )
            ensemble_group_vus[arm].setdefault(group, []).append(vus)
            if ap is not None:
                ensemble_group_ap[arm].setdefault(group, []).append(ap)
            ensemble_group_nms[arm].setdefault(group, []).append(
                float(event_result["event_recall"])
                if event_result["event_recall"] is not None
                else np.nan
            )
            stratum_group_vus[stratum][arm].setdefault(group, []).append(vus)
            per_sequence_rows.append(
                {
                    "sequence": name,
                    "group": group,
                    "stratum": stratum,
                    "fold": fold,
                    "arm": arm,
                    "seed": "ensemble",
                    "vus_pr": vus,
                    "average_precision": ap,
                    "p01_event_recall": event_result["event_recall"],
                    "event_count": event_result["events"],
                    "p01_candidate_budget": event_result["candidate_budget"],
                }
            )
            event_rows.extend(
                _event_rows(
                    mean_scores,
                    labels,
                    feature.starts,
                    sequence=name,
                    group=group,
                    arm=arm,
                    seed="ensemble",
                )
            )
        if sequence_index % 25 == 0 or sequence_index == total:
            print(
                json.dumps(
                    {
                        "event": "analysis_sequence_progress",
                        "completed": sequence_index,
                        "total": total,
                        "sequence": name,
                        "time_unix": time.time(),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    def collapse(table: dict[str, dict[str, list[float]]]):
        return {
            arm: {
                group: float(np.nanmean(values))
                for group, values in sorted(groups.items())
                if values and np.isfinite(values).any()
            }
            for arm, groups in table.items()
        }

    ensemble_vus = collapse(ensemble_group_vus)
    ensemble_ap = collapse(ensemble_group_ap)
    ensemble_nms = collapse(ensemble_group_nms)
    per_seed_vus = {
        str(seed): collapse(seed_group_vus[seed]) for seed in SEEDS
    }
    per_seed_ap = {
        str(seed): collapse(seed_group_ap[seed]) for seed in SEEDS
    }
    per_seed_nms = {
        str(seed): collapse(seed_group_nms[seed]) for seed in SEEDS
    }
    stratum_vus = {
        stratum: collapse(arms) for stratum, arms in stratum_group_vus.items()
    }

    def contrast(left: str, right: str, table: dict[str, dict[str, float]]) -> dict:
        if set(table[left]) != set(table[right]):
            raise ValueError(f"{left}-{right}: group coverage differs")
        differences = {
            group: float(table[left][group] - table[right][group])
            for group in sorted(table[left])
        }
        return _group_bootstrap(differences)

    natural_contrasts = {
        "C-align_minus_C-full": contrast("C-align", "C-full", ensemble_vus),
        "C-align_minus_C-misalign": contrast(
            "C-align", "C-misalign", ensemble_vus
        ),
        "C-align_minus_B": contrast("C-align", "B", ensemble_vus),
        "C-full_minus_B": contrast("C-full", "B", ensemble_vus),
        "C-misalign_minus_C-full": contrast(
            "C-misalign", "C-full", ensemble_vus
        ),
    }
    seed_align_full = {
        seed: float(
            np.mean(
                [
                    per_seed_vus[seed]["C-align"][group]
                    - per_seed_vus[seed]["C-full"][group]
                    for group in per_seed_vus[seed]["C-align"]
                ]
            )
        )
        for seed in map(str, SEEDS)
    }
    stratum_contrasts = {
        stratum: contrast("C-align", "C-full", arms)
        for stratum, arms in stratum_vus.items()
    }
    training_cost = {
        "fold_receipts": {
            fold: {
                "elapsed_wall_seconds": float(receipt["elapsed_wall_seconds"]),
                "gpu_memory_fraction": float(receipt["gpu_memory_fraction"]),
                "new_oof_predictions_written": int(
                    receipt["new_oof_predictions_written"]
                ),
            }
            for fold, receipt in training_receipts.items()
        },
        "new_fit_wall_seconds_by_arm": {
            arm: float(
                sum(
                    float(fit["fit_wall_seconds"])
                    for receipt in training_receipts.values()
                    for fit in receipt["fits"]
                    if fit["arm"] == arm
                )
            )
            for arm in NEW_ALIGNMENT_ARMS
        },
        "new_fit_count_by_arm": {
            arm: int(
                sum(
                    fit["arm"] == arm
                    for receipt in training_receipts.values()
                    for fit in receipt["fits"]
                )
            )
            for arm in NEW_ALIGNMENT_ARMS
        },
        "reused_w2r_fit_count_by_align_arm": {
            arm: int(len(SEEDS) * 5) for arm in W2R_REUSED_ARM_MAP
        },
        "parameter_count_by_arm": training_receipts["1"][
            "parameter_count_by_arm"
        ],
    }

    if not event_rows:
        raise ValueError("natural pool has no annotated events for secondary coverage")
    lengths = np.asarray(
        [
            int(row["length"])
            for row in event_rows
            if row["seed"] == "ensemble" and row["arm"] == ALIGNMENT_ARMS[0]
        ],
        dtype=np.float64,
    )
    lower_cut, upper_cut = np.quantile(lengths, [1 / 3, 2 / 3])
    event_bins = {}
    for seed in (*map(str, SEEDS), "ensemble"):
        event_bins[seed] = {}
        for arm in ALIGNMENT_ARMS:
            event_bins[seed][arm] = {}
            selected_arm_seed = [
                row
                for row in event_rows
                if row["seed"] == seed and row["arm"] == arm
            ]
            for bin_name, predicate in (
                ("short", lambda length: length <= lower_cut),
                ("middle", lambda length: lower_cut < length <= upper_cut),
                ("long", lambda length: length > upper_cut),
            ):
                selected = [
                    row
                    for row in selected_arm_seed
                    if predicate(float(row["length"]))
                ]
                group_values = _group_means(selected, "hit")
                event_bins[seed][arm][bin_name] = {
                    "event_rows": len(selected),
                    "group_means": group_values,
                    "group_equal_mean_hit_rate": (
                        float(np.mean(list(group_values.values())))
                        if group_values
                        else None
                    ),
                }

    diagnostic_count_keys = (
        "alignment_estimated_entries",
        "alignment_valid_lag_entries",
        "alignment_clipped_entries",
        "alignment_band_overlap_comparable_entries",
        "alignment_band_overlap_entries",
        "alignment_band_overlap_intersection_candidates",
        "alignment_band_overlap_union_candidates",
        "alignment_band_overlap_no_control_entries",
        "alignment_valid_entries",
        "alignment_fallback_entries",
        "alignment_no_control_candidate_entries",
        "selected_patch_same_as_global_entries",
    )

    def summarize_alignment_diagnostics(rows: list[dict], arm: str) -> dict:
        if not rows:
            return {"status": "not_applicable"}
        counts = {
            key: sum(int(row.get(key, 0)) for row in rows)
            for key in diagnostic_count_keys
        }
        all_lags: dict[str, int] = {}
        valid_lags: dict[str, int] = {}
        for row in rows:
            for key, target in (
                ("alignment_all_lag_column_counts", all_lags),
                ("alignment_valid_lag_column_counts", valid_lags),
            ):
                for lag, count in row.get(key, {}).items():
                    target[lag] = target.get(lag, 0) + int(count)
        valid = counts["alignment_valid_entries"]
        valid_lag = counts["alignment_valid_lag_entries"]
        comparable = counts["alignment_band_overlap_comparable_entries"]
        intersection = counts["alignment_band_overlap_intersection_candidates"]
        union = counts["alignment_band_overlap_union_candidates"]
        width = 3  # Frozen b=1, hence three candidates in each band.
        return {
            "status": "PASS_A2_OOF_DIAGNOSTICS",
            **counts,
            "all_estimated_lag_column_counts": all_lags,
            "valid_lag_column_counts": valid_lags,
            "valid_lag_points_counts": {
                str(int(lag) * 16): count
                for lag, count in sorted(
                    valid_lags.items(), key=lambda item: int(item[0])
                )
            },
            "valid_lag_definition": (
                "per selected query-patch/reference pair and model seed with raw-signal "
                "correlation confidence >= frozen 0.05 threshold"
            ),
            "diagnostic_entry_unit": (
                "one selected query-patch/reference pair for one model seed; "
                "overall and stratum counts pool all three seeds"
            ),
            "fallback_fraction": (
                counts["alignment_fallback_entries"] / valid
                if valid
                else 0.0
            ),
            "boundary_clipping_fraction": (
                counts["alignment_clipped_entries"] / valid_lag
                if valid_lag
                else 0.0
            ),
            "candidate_band_overlap_fraction": (
                counts["alignment_band_overlap_entries"] / comparable
                if comparable
                else 0.0
            ),
            "candidate_band_intersection_fraction": (
                intersection / (width * comparable) if comparable else 0.0
            ),
            "candidate_band_mean_jaccard": (
                float(
                    sum(
                        float(row.get("alignment_candidate_band_mean_jaccard", 0.0))
                        * int(row.get("alignment_band_overlap_comparable_entries", 0))
                        for row in rows
                    )
                    / comparable
                )
                if comparable
                else 0.0
            ),
            "candidate_band_pooled_jaccard": (
                intersection / union if union else 0.0
            ),
            "same_top_patch_fraction": (
                counts["selected_patch_same_as_global_entries"] / valid
                if valid
                else 0.0
            ),
            "overlap_definition": (
                "fraction of comparable pair entries whose estimated C-align "
                "band and deterministic C-misalign band share >=1 patch column; "
                "also report pooled and mean Jaccard"
            ),
            "same_top_patch_comparison": (
                "C-full vs C-align"
                if arm == "C-align"
                else "C-full vs C-misalign"
            ),
            "same_patch_definition": (
                "top-cosine candidate within this arm's soft band equals the "
                "frozen C-full argmax patch; exact C-full fallback counts as same"
            ),
        }

    alignment_diagnostics = {}
    alignment_diagnostics_by_stratum = {}
    alignment_diagnostics_by_seed = {}
    for arm in ALIGNMENT_ARMS:
        records = [
            row
            for row in diagnostic_rows
            if row["arm"] == arm and row.get("alignment_estimated_entries", 0) > 0
        ]
        alignment_diagnostics[arm] = summarize_alignment_diagnostics(records, arm)
        alignment_diagnostics_by_stratum[arm] = {
            stratum: summarize_alignment_diagnostics(
                [row for row in records if row["stratum"] == stratum], arm
            )
            for stratum in STRATA
        }
        alignment_diagnostics_by_seed[arm] = {
            str(seed): summarize_alignment_diagnostics(
                [row for row in records if int(row["seed"]) == seed], arm
            )
            for seed in SEEDS
        }

    al1 = (
        natural_contrasts["C-align_minus_C-full"]["ci_low_2_5"] > 0
        and all(value > 0 for value in seed_align_full.values())
    )
    al2 = natural_contrasts["C-align_minus_C-misalign"]["ci_low_2_5"] > 0
    al3 = natural_contrasts["C-align_minus_B"]["difference"] >= 0
    masking_primary = pref["AL4_contrasts"]["primary"][
        "masking_C_align_minus_C_full"
    ]["difference"]
    masking_fixed = pref["AL4_contrasts"]["fixed_B_denominator"][
        "masking_C_align_minus_C_full"
    ]["difference"]
    repeat_primary = pref["AL4_contrasts"]["primary"][
        "normal_repeat_C_align_minus_C_full"
    ]["difference"]
    repeat_fixed = pref["AL4_contrasts"]["fixed_B_denominator"][
        "normal_repeat_C_align_minus_C_full"
    ]["difference"]
    al4 = (
        masking_primary <= 0
        and masking_fixed <= 0
        and repeat_primary <= 0.25
        and repeat_fixed <= 0.25
        and all(
            result["difference"] >= -0.02
            for result in stratum_contrasts.values()
        )
    )
    ci_full = natural_contrasts["C-align_minus_C-full"]
    if al1 and al2 and al3 and al4:
        outcome = "ALIGN_SUPPORTED"
    elif al1 and al3 and al4 and not al2:
        outcome = "ALIGN_GAIN_NONSPECIFIC"
    elif ci_full["ci_low_2_5"] > 0:
        failed = [
            name
            for name, passed in (
                ("AL1", al1),
                ("AL2", al2),
                ("AL3", al3),
                ("AL4", al4),
            )
            if not passed
        ]
        outcome = "ALIGN_POSITIVE_PARTIAL"
    elif ci_full["ci_high_97_5"] < 0:
        outcome = "ALIGN_HARMFUL"
    else:
        outcome = "ALIGN_NO_GAIN"
        failed = []

    resource_guard_checks.append(
        {
            "sequence_index": total,
            **_analysis_resource_guard(central_ledger),
        }
    )
    summary = {
        "status": "PASS_S6_ALIGN_ANALYSIS",
        "preregistration": "PREREG_ALIGN.md v1 + ALIGN-A1/A2",
        "execution_provenance": {
            "new_fit_root": str(training_root.resolve()),
            "reused_w2r_fit_and_oof_root": str(w2r_training_root.resolve()),
            "newly_trained_arms": list(NEW_ALIGNMENT_ARMS),
            "reused_w2r_arms": W2R_REUSED_ARM_MAP,
            "w2r_reuse_binding_sha256": binding["binding_sha256"],
            "w2r_reuse_binding_verification": binding_verification,
            "evaluator_sha256": binding["evaluator"]["lab_sha256"],
        },
        "shared_resource_guard": {
            "implementation": (
                "S6_W2R.w2r_resources.pause_if_gpu_budget_exceeded + "
                "pause_if_critical"
            ),
            "maximum_checked_gpu_fraction_sum": max(
                check["gpu_fraction_sum"] for check in resource_guard_checks
            ),
            "checks": resource_guard_checks,
        },
        "claim_scope": {
            "AL1": (
                "not a single-factor alignment effect: C-align changes search "
                "range, row constraint, and hard-versus-soft aggregation "
                "relative to C-full"
            ),
            "AL2": (
                "same finite-band/soft-pooling comparison tests whether the "
                "estimated center is useful relative to the misaligned center"
            ),
            "AL3": (
                "point-estimate guard only; does not establish positive "
                "increment over B"
            ),
            "C_misalign": (
                "not a strict no-signal negative control; centers two columns "
                "apart can share one candidate column when bandwidth is one"
            ),
            "maximum_permitted_claim": (
                "under this frozen pairing and supervision contract, estimated "
                "temporal alignment is more useful than the misaligned control"
            ),
        },
        "outcome": outcome,
        "AL1": {
            "passed": bool(al1),
            "contrast": ci_full,
            "per_seed_C_align_minus_C_full": seed_align_full,
            "single_factor_alignment_effect": False,
        },
        "AL2": {
            "passed": bool(al2),
            "contrast": natural_contrasts["C-align_minus_C-misalign"],
        },
        "AL3": {
            "passed": bool(al3),
            "contrast": natural_contrasts["C-align_minus_B"],
            "point_estimate_only": True,
            "guard_only_not_positive_increment_evidence": True,
        },
        "AL4": {
            "passed": bool(al4),
            "P_REF_masking_C_align_minus_C_full": {
                "primary_z": pref["AL4_contrasts"]["primary"][
                    "masking_C_align_minus_C_full"
                ],
                "fixed_B_denominator_z": pref["AL4_contrasts"][
                    "fixed_B_denominator"
                ]["masking_C_align_minus_C_full"],
            },
            "P_REF_normal_repeat_C_align_minus_C_full": {
                "primary_z": pref["AL4_contrasts"]["primary"][
                    "normal_repeat_C_align_minus_C_full"
                ],
                "fixed_B_denominator_z": pref["AL4_contrasts"][
                    "fixed_B_denominator"
                ]["normal_repeat_C_align_minus_C_full"],
            },
            "stratum_C_align_minus_C_full": stratum_contrasts,
            "point_estimate_guard_not_noninferiority": True,
        },
        "natural_group_mean_vus_pr": ensemble_vus,
        "natural_per_seed_group_mean_vus_pr": per_seed_vus,
        "natural_group_mean_average_precision": ensemble_ap,
        "natural_per_seed_group_mean_average_precision": per_seed_ap,
        "natural_group_mean_p01_event_recall": ensemble_nms,
        "natural_per_seed_group_mean_p01_event_recall": per_seed_nms,
        "natural_VUS_PR_contrasts": natural_contrasts,
        "stratum_group_mean_vus_pr": stratum_vus,
        "long_event_coverage_p01": {
            "length_cutoffs": [float(lower_cut), float(upper_cut)],
            "by_seed_and_arm": event_bins,
        },
        "alignment_diagnostics": alignment_diagnostics,
        "alignment_diagnostics_by_stratum": alignment_diagnostics_by_stratum,
        "alignment_diagnostics_by_seed": alignment_diagnostics_by_seed,
        "training_cost_and_wall_clock": training_cost,
        "P_REF": pref,
        "bootstrap": {
            "replicates": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "ci": "percentile two-sided 95%",
            "resampling_unit": "source group",
        },
        "groups": int(pool.group.astype(str).nunique()),
        "sequences": int(len(pool)),
        "elapsed_wall_seconds": float(time.perf_counter() - started),
    }
    if outcome == "ALIGN_POSITIVE_PARTIAL":
        summary["failed_checks"] = failed

    verify_w2r_reuse_binding(binding)
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = output.parent / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    for path in (
        artifacts / "s6_align_per_sequence_metrics.csv",
        artifacts / "s6_align_oof_diagnostics.csv",
        artifacts / "s6_align_event_coverage.csv",
    ):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite analysis artifact {path}")
    pd.DataFrame(per_sequence_rows).to_csv(
        artifacts / "s6_align_per_sequence_metrics.csv", index=False
    )
    pd.DataFrame(diagnostic_rows).to_csv(
        artifacts / "s6_align_oof_diagnostics.csv", index=False
    )
    pd.DataFrame(event_rows).to_csv(
        artifacts / "s6_align_event_coverage.csv", index=False
    )
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--w2r-training-root", type=Path, required=True)
    parser.add_argument("--preflight-receipt", type=Path, required=True)
    parser.add_argument("--pref-scores", type=Path, required=True)
    parser.add_argument("--metric-lab", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--central-ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_analysis(
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        training_root=args.training_root,
        w2r_training_root=args.w2r_training_root,
        preflight_receipt=args.preflight_receipt,
        pref_scores=args.pref_scores,
        metric_lab_path=args.metric_lab,
        vendor=args.vendor,
        output=args.output,
        central_ledger=args.central_ledger,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
