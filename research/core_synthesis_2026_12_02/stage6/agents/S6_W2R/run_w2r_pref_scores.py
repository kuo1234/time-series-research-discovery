#!/usr/bin/env python3
"""Cache-only W2-R P-REF query and common-anchor scoring."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp

from w2r_data import assemble_e_features, assert_rss_limit, current_rss_bytes
from w2r_inference import predict_selected_windows
from w2r_model import ARM_NAMES, create_w2r_model
from w2r_selection import (
    PREF_COMMON_ANCHOR_SLOTS,
    PairSelection,
    build_pref_shuffle_interventions,
    l2_normalize,
    select_reference_pairs,
)
from w2r_training import SEEDS, W2RFoldStandardizer
from w2r_resources import (
    acquire_shared_gpu_slot,
    free_available_gib,
    pause_if_critical,
    pause_if_gpu_budget_exceeded,
    release_shared_gpu_slot,
)

WINDOW = 240
PREF_LENGTH = 1740
QUERY_START = 1500
ZONE = slice(90, 150)
PREF_CONDITIONS = ("A", "B1", "C5", "D5", "F5", "DF5", "F8", "E5", "A0")
PREF_EXACT_CONDITIONS = ("C5", "D5", "F5", "DF5", "F8")
MIN_AVAILABLE_GIB = 6
MEMORY_FRACTION = 0.08
MAX_RSS_GIB = None


def _available_gib() -> float:
    return float(free_available_gib())


def _gpu_pids() -> list[int]:
    output = __import__("subprocess").check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return sorted({int(value.strip()) for value in output.splitlines() if value.strip()})


def _image_key(image: np.ndarray) -> str:
    return __import__("hashlib").sha256(
        np.ascontiguousarray(image).view(np.uint8)
    ).hexdigest()


def _concat(rows: list[PairSelection]) -> PairSelection:
    if not rows:
        raise ValueError("cannot concatenate an empty P-REF selection list")
    return PairSelection(
        *(
            np.concatenate([getattr(row, name) for row in rows], axis=0)
            for name in (
                "reference_indices",
                "reference_starts",
                "patch_indices",
                "distances",
                "delta_t",
                "mask",
            )
        )
    )


def _selection_marginals(correct: PairSelection, altered: PairSelection) -> dict:
    correct.validate(allow_empty_patch=True, allow_empty_query=True)
    altered.validate(allow_empty_patch=True, allow_empty_query=True)
    if correct.mask.shape != altered.mask.shape:
        raise ValueError("P-REF selection marginal shapes differ")
    result = {}
    for name in ("distances", "delta_t"):
        left = np.asarray(getattr(correct, name))[correct.mask].astype(np.float64)
        right = np.asarray(getattr(altered, name))[altered.mask].astype(np.float64)
        if not len(left) or not len(right) or not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"P-REF {name} marginal is empty or nonfinite")
        test = ks_2samp(left, right, alternative="two-sided", method="auto")
        result[name] = {
            "n_correct": int(len(left)),
            "n_altered": int(len(right)),
            "mean_correct": float(left.mean()),
            "mean_altered": float(right.mean()),
            "median_correct": float(np.median(left)),
            "median_altered": float(np.median(right)),
            "ks_statistic": float(test.statistic),
            "ks_pvalue": float(test.pvalue),
        }
    left_mask = correct.mask.reshape(-1).astype(np.float64)
    right_mask = altered.mask.reshape(-1).astype(np.float64)
    test = ks_2samp(left_mask, right_mask, alternative="two-sided", method="auto")
    result["mask"] = {
        "n_slots": int(len(left_mask)),
        "valid_fraction_correct": float(left_mask.mean()),
        "valid_fraction_altered": float(right_mask.mean()),
        "masked_fraction_correct": float(1.0 - left_mask.mean()),
        "masked_fraction_altered": float(1.0 - right_mask.mean()),
        "ks_statistic": float(test.statistic),
        "ks_pvalue": float(test.pvalue),
    }
    return result


def _cache_only_tokens(lab, batch, *, layers=(12,), tag=None):
    if tuple(layers) != (12,):
        raise ValueError("W2-R P-REF may read only frozen L12 cache entries")
    path = lab.CACHE / f"tok_{lab._sha(np.ascontiguousarray(batch))[:24]}_12.npz"
    if not path.is_file():
        raise FileNotFoundError(f"P-REF cache-only scoring found missing tokens: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "L12" not in archive:
            raise ValueError(f"{path}: missing L12 layer")
        values = np.asarray(archive["L12"])
    if (
        values.dtype != np.float16
        or values.shape != (len(batch), 225, 896)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{path}: frozen L12 cache is malformed")
    return {12: values}


def _load_scaler(state: dict) -> W2RFoldStandardizer:
    scaler = W2RFoldStandardizer(float(state["minimum_std"]))
    scaler.mean_ = np.asarray(state["mean"], dtype=np.float32)
    scaler.scale_ = np.asarray(state["scale"], dtype=np.float32)
    scaler.constant_ = np.asarray(state["constant"], dtype=bool)
    if (
        scaler.mean_.shape != (42,)
        or scaler.scale_.shape != (42,)
        or scaler.constant_.shape != (42,)
        or not np.isfinite(scaler.mean_).all()
        or not np.isfinite(scaler.scale_).all()
        or np.any(scaler.scale_ <= 0)
    ):
        raise ValueError("W2-R P-REF checkpoint scaler is malformed")
    return scaler


def _load_fold_models(training_root: Path, fold: int):
    models = {}
    scalers = {}
    for arm in ARM_NAMES:
        for seed in SEEDS:
            checkpoint = (
                training_root
                / "models"
                / f"fold_{fold}"
                / arm
                / f"seed_{seed}.pt"
            )
            receipt_path = checkpoint.with_suffix(".receipt.json")
            if not checkpoint.is_file() or not receipt_path.is_file():
                raise FileNotFoundError(f"missing W2-R OOF fit: {checkpoint}")
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt.get("status") != "PASS_TRAINED"
                or receipt.get("arm") != arm
                or int(receipt.get("fold", -1)) != fold
                or int(receipt.get("seed", -1)) != seed
            ):
                raise ValueError(f"W2-R training receipt failed validation: {receipt_path}")
            payload = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
            if (
                payload.get("arm") != arm
                or int(payload.get("fold", -1)) != fold
                or int(payload.get("seed", -1)) != seed
            ):
                raise ValueError(f"W2-R checkpoint identity mismatch: {checkpoint}")
            model = create_w2r_model(arm)
            model.load_state_dict(payload["state_dict"], strict=True)
            models[(arm, seed)] = model.cuda().eval()
            scalers[(arm, seed)] = _load_scaler(payload["standardizer"])
    return models, scalers


def _condition_feature_bundle(p5_probe, condition, encoded, pcw_state, device):
    references_raw = np.stack(
        [encoded[p5_probe._unique_image_key(image)] for image in condition.reference_images]
    ).astype(np.float32)
    query_raw = np.asarray(
        encoded[p5_probe._unique_image_key(condition.query_image)], dtype=np.float32
    )
    raw = np.concatenate((references_raw, query_raw[None]), axis=0)
    starts = np.r_[p5_probe.REFERENCE_STARTS, QUERY_START].astype(np.int64)
    pcw = p5_probe.apply_pcw_transform(raw, pcw_state).astype(np.float32)
    rr = p5_probe.compute_rr_features(
        {"RAW": raw, "PCW": pcw},
        starts,
        PREF_LENGTH,
        device=device,
        batch_windows=2,
    )
    grids = p5_probe.e21_k3_x30_grids(
        pcw, starts, device=device, batch_windows=2
    )
    e_features = assemble_e_features(rr.features, grids["k3"], grids["x30"])
    valid = np.asarray(rr.valid, dtype=bool)
    if valid.shape != (23,) or not valid[-1] or not np.isfinite(e_features[valid]).all():
        raise ValueError(f"{condition.arm}: P-REF RR/PCW feature bundle is invalid")
    references = l2_normalize(pcw[:22])
    query = l2_normalize(pcw[22:23])
    query_selection = select_reference_pairs(
        query,
        references,
        p5_probe.REFERENCE_STARTS,
        [QUERY_START],
        device=device,
    )
    return {
        "references": references,
        "reference_starts": np.asarray(
            p5_probe.REFERENCE_STARTS, dtype=np.int64
        ),
        "query": query,
        "query_e": e_features[22:23],
        "query_selection": query_selection,
        "anchor_tokens": references[np.asarray(PREF_COMMON_ANCHOR_SLOTS)],
        "anchor_starts": np.asarray(
            p5_probe.REFERENCE_STARTS[
                np.asarray(PREF_COMMON_ANCHOR_SLOTS, dtype=np.int64)
            ],
            dtype=np.int64,
        ),
        "anchor_e": e_features[
            np.asarray(PREF_COMMON_ANCHOR_SLOTS, dtype=np.int64)
        ],
        "pcw_state": pcw_state,
        "valid_windows": valid,
    }


def _score(
    model,
    scaler: W2RFoldStandardizer,
    query_tokens: np.ndarray,
    e_features: np.ndarray,
    selection: PairSelection,
    reference_tokens: np.ndarray,
) -> np.ndarray:
    valid = np.ones(len(e_features), dtype=bool)
    scaled = scaler.transform(e_features, valid)
    result = predict_selected_windows(
        model,
        query_tokens,
        scaled,
        selection,
        reference_tokens,
        device="cuda",
    )["window_probabilities"]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise FloatingPointError("W2-R P-REF probabilities are invalid")
    return result


def score_pref(
    *,
    p5_code: Path,
    training_root: Path,
    output: Path,
    lab_data: Path | None = None,
    cache_dir: Path | None = None,
) -> dict:
    pause_if_critical()
    pids_before = _gpu_pids()
    if not torch.cuda.is_available():
        raise RuntimeError("Kuo CUDA gate blocks W2-R P-REF scoring")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
    torch.set_num_threads(2)

    p5_code = p5_code.resolve()
    if str(p5_code) not in sys.path:
        sys.path.insert(0, str(p5_code))
    p5_probe = importlib.import_module("p5_probe")
    if lab_data is not None:
        p5_probe.lab.DATA = lab_data.resolve()
    if cache_dir is not None:
        p5_probe.lab.CACHE = cache_dir.resolve()
    p5_probe.lab.DEVICE = "cuda"
    p5_probe.lab.tokens = lambda batch, layers=(12,), tag=None: _cache_only_tokens(
        p5_probe.lab, batch, layers=layers, tag=tag
    )
    selected, inventory = p5_probe._load_probe_groups()
    primary = selected[
        selected.lineage_status.eq("PRIMARY_LINEAGE_CLEAN")
    ].sort_values("group", kind="stable")
    if len(primary) != 16 or primary.group.astype(str).nunique() != 16:
        raise ValueError("W2-R P-REF requires its frozen 16 primary UCR groups")
    pool = pd.read_csv(
        Path.home() / "core2612/S5_P5/inputs/p5_d_a_pool_manifest.csv",
        dtype={"series": str, "group": str},
    )
    pool_by_series = pool.set_index(pool.series.astype(str))
    for row in primary.itertuples(index=False):
        name = str(row.name)
        if name not in pool_by_series.index:
            raise ValueError(f"{name}: P-REF group is not in the frozen P5 pool")
        pool_row = pool_by_series.loc[name]
        if (
            str(pool_row["group"]) != str(row.group)
            or int(pool_row["fold"]) != int(row.fold)
        ):
            raise ValueError(f"{name}: P-REF group/fold differs from frozen P5 map")

    refs_by_fold = {
        int(row.fold) for row in primary.itertuples(index=False)
    }
    models_by_fold = {
        fold: _load_fold_models(training_root, fold) for fold in sorted(refs_by_fold)
    }
    query_by_seed: dict[int, dict[str, dict[str, dict[str, float]]]] = {
        seed: {arm: {condition: {} for condition in PREF_CONDITIONS} for arm in ARM_NAMES}
        for seed in SEEDS
    }
    anchors_by_seed: dict[int, dict[str, dict[str, list[float]]]] = {
        seed: {arm: {} for arm in ARM_NAMES} for seed in SEEDS
    }
    exact_query_by_seed: dict[int, dict[str, dict[str, dict[str, dict[str, float]]]]] = {
        seed: {
            arm: {condition: {} for condition in PREF_EXACT_CONDITIONS}
            for arm in ARM_NAMES
        }
        for seed in SEEDS
    }
    per_shape: dict[str, dict] = {}
    shuffle_marginals: dict[str, dict] = {}
    cache_images = 0
    group_receipts = []
    started = time.perf_counter()

    for row in primary.itertuples(index=False):
        pause_if_critical()
        pause_if_gpu_budget_exceeded(
            os.environ.get(
                "S4LAB_LEDGER",
                str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
            )
        )
        group = str(row.group)
        name = str(row.name)
        fold = int(row.fold)
        if not p5_probe._purity_check(name):
            raise ValueError(f"{name}: P-REF [0,1740) is not label-pure")
        signal = p5_probe._data_only(name)
        rendered, encoded, clean_images, _clean_starts, forward_count = (
            p5_probe._render_probe_conditions(signal, group_index=int(row.group_index))
        )
        if forward_count != 0:
            raise AssertionError("cache-only P-REF path unexpectedly counted encoder calls")
        cache_images += len(encoded)
        clean_tokens = np.stack(
            [encoded[p5_probe._unique_image_key(image)] for image in clean_images]
        ).astype(np.float32)
        pcw_state = p5_probe.clean_pcw_state(clean_tokens)
        models, scalers = models_by_fold[fold]
        shape_receipts = {}

        for shape in ("spike", "level", "frequency"):
            condition_features = {}
            for condition_name in PREF_CONDITIONS:
                condition = rendered[(shape, condition_name, "perturbed")]
                condition_features[condition_name] = _condition_feature_bundle(
                    p5_probe,
                    condition,
                    encoded,
                    pcw_state,
                    "cuda",
                )

            for condition_name in PREF_CONDITIONS:
                feature = condition_features[condition_name]
                anchor_selection = select_reference_pairs(
                    feature["anchor_tokens"],
                    feature["references"],
                    feature["reference_starts"],
                    feature["anchor_starts"],
                    device="cuda",
                )
                pref_shuffle = build_pref_shuffle_interventions(
                    anchor_selection, feature["anchor_starts"]
                )
                shuffled_query = _concat(
                    [
                        pref_shuffle["query_selection_by_anchor"][int(slot)]
                        for slot in PREF_COMMON_ANCHOR_SLOTS
                    ]
                )
                correct_query = _concat(
                    [feature["query_selection"]]
                    * len(PREF_COMMON_ANCHOR_SLOTS)
                )
                shuffle_marginals.setdefault(group, {}).setdefault(shape, {})[
                    condition_name
                ] = _selection_marginals(correct_query, shuffled_query)
                if condition_name == "A":
                    shuffled_anchor = _concat(
                        [
                            pref_shuffle["anchor_selection_by_anchor"][int(slot)]
                            for slot in PREF_COMMON_ANCHOR_SLOTS
                        ]
                    )
                    shuffle_marginals[group][shape]["A_anchor_sigma"] = (
                        _selection_marginals(anchor_selection, shuffled_anchor)
                    )
                query_arm_values = {}
                for arm in ARM_NAMES:
                    for seed in SEEDS:
                        model = models[(arm, seed)]
                        scaler = scalers[(arm, seed)]
                        if arm == "C-shuffle":
                            query_tokens = np.repeat(
                                feature["query"], len(PREF_COMMON_ANCHOR_SLOTS), axis=0
                            )
                            e_values = np.repeat(
                                feature["query_e"], len(PREF_COMMON_ANCHOR_SLOTS), axis=0
                            )
                            selection = shuffled_query
                        else:
                            query_tokens = feature["query"]
                            e_values = feature["query_e"]
                            selection = feature["query_selection"]
                        probabilities = _score(
                            model,
                            scaler,
                            query_tokens,
                            e_values,
                            selection,
                            feature["references"],
                        )
                        score = float(probabilities[:, ZONE].mean())
                        query_by_seed[seed][arm][condition_name].setdefault(group, {})[
                            shape
                        ] = score
                        query_arm_values.setdefault(arm, {})[str(seed)] = score

                        if condition_name == "A" and shape == "spike":
                            if arm == "C-shuffle":
                                anchor_sel = _concat(
                                    [
                                        pref_shuffle["anchor_selection_by_anchor"][
                                            int(slot)
                                        ]
                                        for slot in PREF_COMMON_ANCHOR_SLOTS
                                    ]
                                )
                            else:
                                anchor_sel = anchor_selection
                            anchor_scaled = scaler.transform(
                                feature["anchor_e"],
                                np.ones(len(feature["anchor_e"]), dtype=bool),
                            )
                            anchor_probs = predict_selected_windows(
                                model,
                                feature["anchor_tokens"],
                                anchor_scaled,
                                anchor_sel,
                                feature["references"],
                                device="cuda",
                            )["window_probabilities"]
                            anchor_values = anchor_probs[:, ZONE].mean(axis=1).astype(
                                np.float64
                            )
                            if anchor_values.shape != (11,) or not np.isfinite(
                                anchor_values
                            ).all():
                                raise FloatingPointError("P-REF anchor scores are malformed")
                            anchors_by_seed[seed][arm][group] = anchor_values.tolist()

                shape_receipts.setdefault(condition_name, {})["seed_scores"] = (
                    query_arm_values
                )

                if condition_name in PREF_EXACT_CONDITIONS:
                    exact_condition = rendered[(shape, condition_name, "exact")]
                    exact_feature = _condition_feature_bundle(
                        p5_probe,
                        exact_condition,
                        encoded,
                        pcw_state,
                        "cuda",
                    )
                    exact_anchor_selection = select_reference_pairs(
                        exact_feature["anchor_tokens"],
                        exact_feature["references"],
                        exact_feature["reference_starts"],
                        exact_feature["anchor_starts"],
                        device="cuda",
                    )
                    exact_shuffle = build_pref_shuffle_interventions(
                        exact_anchor_selection, exact_feature["anchor_starts"]
                    )
                    exact_shuffled_query = _concat(
                        [
                            exact_shuffle["query_selection_by_anchor"][int(slot)]
                            for slot in PREF_COMMON_ANCHOR_SLOTS
                        ]
                    )
                    for arm in ARM_NAMES:
                        for seed in SEEDS:
                            model = models[(arm, seed)]
                            scaler = scalers[(arm, seed)]
                            if arm == "C-shuffle":
                                query_tokens = np.repeat(
                                    exact_feature["query"],
                                    len(PREF_COMMON_ANCHOR_SLOTS),
                                    axis=0,
                                )
                                e_values = np.repeat(
                                    exact_feature["query_e"],
                                    len(PREF_COMMON_ANCHOR_SLOTS),
                                    axis=0,
                                )
                                selection = exact_shuffled_query
                            else:
                                query_tokens = exact_feature["query"]
                                e_values = exact_feature["query_e"]
                                selection = exact_feature["query_selection"]
                            probabilities = _score(
                                model,
                                scaler,
                                query_tokens,
                                e_values,
                                selection,
                                exact_feature["references"],
                            )
                            exact_query_by_seed[seed][arm][condition_name].setdefault(
                                group, {}
                            )[shape] = float(probabilities[:, ZONE].mean())
            per_shape.setdefault(group, {})[shape] = shape_receipts
        group_receipts.append(
            {
                "group": group,
                "series": name,
                "fold": fold,
                "group_index": int(row.group_index),
                "cached_unique_images": int(len(encoded)),
                "clean_fit_windows": int(len(clean_images)),
            }
        )
        assert_rss_limit(MAX_RSS_GIB)
        del rendered, encoded, clean_tokens

    # Mean over the three registered shapes only after the point-level seed
    # scores have been formed; retain seed-specific tables for R2.
    condition_scores_by_seed = {}
    for seed in SEEDS:
        condition_scores_by_seed[seed] = {
            arm: {
                condition: {
                    group: float(np.mean(list(shape_scores.values())))
                    for group, shape_scores in groups.items()
                }
                for condition, groups in arm_conditions.items()
            }
            for arm, arm_conditions in query_by_seed[seed].items()
        }
    ensemble_condition_scores = {
        arm: {
            condition: {
                group: float(
                    np.mean(
                        [
                            condition_scores_by_seed[seed][arm][condition][group]
                            for seed in SEEDS
                        ]
                    )
                )
                for group in condition_scores_by_seed[SEEDS[0]][arm][condition]
            }
            for condition in PREF_CONDITIONS
        }
        for arm in ARM_NAMES
    }
    ensemble_anchors = {
        arm: {
            group: np.mean(
                np.stack(
                    [
                        np.asarray(anchors_by_seed[seed][arm][group], dtype=np.float64)
                        for seed in SEEDS
                    ]
                ),
                axis=0,
            ).tolist()
            for group in anchors_by_seed[SEEDS[0]][arm]
        }
        for arm in ARM_NAMES
    }
    exact_condition_scores_by_seed = {
        seed: {
            arm: {
                condition: {
                    group: float(np.mean(list(shape_scores.values())))
                    for group, shape_scores in groups.items()
                }
                for condition, groups in arm_conditions.items()
            }
            for arm, arm_conditions in arms.items()
        }
        for seed, arms in exact_query_by_seed.items()
    }
    ensemble_exact_condition_scores = {
        arm: {
            condition: {
                group: float(
                    np.mean(
                        [
                            exact_condition_scores_by_seed[seed][arm][condition][group]
                            for seed in SEEDS
                        ]
                    )
                )
                for group in exact_condition_scores_by_seed[SEEDS[0]][arm][condition]
            }
            for condition in PREF_EXACT_CONDITIONS
        }
        for arm in ARM_NAMES
    }
    for fold_models, _fold_scalers in models_by_fold.values():
        for model in fold_models.values():
            model.cpu()
    torch.cuda.empty_cache()

    result = {
        "status": "PASS_W2R_PREF_CACHE_ONLY_SCORES",
        "protocol": "PREREG_W2.md v3; frozen commit 639d44b",
        "training_started": False,
        "encoder_invocations": 0,
        "real_labels_used_only_for_registered_purity_check": True,
        "metric_or_natural_score_reads": 0,
        "device": "cuda",
        "memory_fraction": MEMORY_FRACTION,
        "active_gpu_pids_before": pids_before,
        "active_gpu_pids_after": _gpu_pids(),
        "minimum_free_gib_to_launch": MIN_AVAILABLE_GIB,
        "pause_running_work_below_free_gib": 4,
        "single_process_rss_limit_gib": None,
        "available_free_gib_at_end": _available_gib(),
        "process_peak_rss_bytes": int(
            __import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss
            * 1024
        ),
        "process_current_rss_bytes": current_rss_bytes(),
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "p5_probe_inventory": inventory,
        "primary_group_receipts": group_receipts,
        "group_shape_query_scores_per_seed": query_by_seed,
        "common_anchor_scores_per_seed": anchors_by_seed,
        "query_scores_shape_averaged_per_seed": condition_scores_by_seed,
        "ensemble_condition_scores": ensemble_condition_scores,
        "ensemble_anchor_scores": ensemble_anchors,
        "exact_condition_scores_per_seed": exact_condition_scores_by_seed,
        "ensemble_exact_condition_scores": ensemble_exact_condition_scores,
        "unique_cache_images_read": cache_images,
        "group_shape_intermediate_receipts": per_shape,
        "c_shuffle_selection_marginals": shuffle_marginals,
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
    parser.add_argument("--p5-code", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lab-data", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--central-ledger",
        type=Path,
        default=Path(
            os.environ.get(
                "S4LAB_LEDGER",
                str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
            )
        ),
    )
    args = parser.parse_args()
    central_ledger = args.central_ledger.resolve()
    os.environ["S4LAB_LEDGER"] = str(central_ledger)
    run_id = f"w2r-pref-pid-{os.getpid()}-{time.time_ns()}"
    lock_dir, reservation = acquire_shared_gpu_slot(
        central_ledger,
        run_id=run_id,
        requested_fraction=MEMORY_FRACTION,
        wait=True,
    )
    try:
        receipt = score_pref(
            p5_code=args.p5_code,
            training_root=args.training_root,
            output=args.output,
            lab_data=args.lab_data,
            cache_dir=args.cache_dir,
        )
        receipt["gpu_slot_reservation"] = {
            "slot": reservation["reservation_slot"],
            "fraction": reservation["reservation_fraction"],
            "resource_snapshot_at_acquire": reservation,
        }
    finally:
        release_shared_gpu_slot(lock_dir, run_id=run_id)
    print(json.dumps({key: value for key, value in receipt.items() if key not in {
        "group_shape_query_scores_per_seed",
        "common_anchor_scores_per_seed",
        "query_scores_shape_averaged_per_seed",
        "group_shape_intermediate_receipts",
    }}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
