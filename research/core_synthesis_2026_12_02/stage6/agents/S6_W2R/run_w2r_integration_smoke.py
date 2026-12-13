#!/usr/bin/env python3
"""Synthetic-only 1-epoch disk-backed W2-R end-to-end integration smoke.

This runner writes only temporary synthetic features and labels. It discards
all model scores and metric values and emits an engineering receipt only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from w2r_analysis import (
    PREF_ARMS,
    PREF_CONDITIONS,
    calculate_pref_z,
    decide_w2r,
    evaluate_r1,
    evaluate_r2,
    evaluate_r3,
    evaluate_r4,
)
from w2r_data import (
    DiskBackedW2RStore,
    W2RBatchSource,
    W2RSequenceFeatures,
    build_selection_interventions,
    current_rss_bytes,
)
from w2r_inference import (
    average_seed_probabilities,
    predict_selected_windows,
    predict_sequence,
)
from w2r_model import ARM_NAMES, E_DIM, create_w2r_model
from w2r_selection import (
    PREF_COMMON_ANCHOR_SLOTS,
    PairSelection,
    build_pref_shuffle_interventions,
    l2_normalize,
)
from w2r_training import W2RFoldStandardizer, _fit_pass

WINDOW = 240
STRIDE = 60
SMOKE_SEED = 20261208
SYNTHETIC_GROUPS = tuple(f"pref_synth_{i:02d}" for i in range(16))


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if os.uname().sysname == "Darwin" else value * 1024


def _synthetic_selection(
    reference_starts: np.ndarray, query_starts: np.ndarray
) -> PairSelection:
    shape = (len(query_starts), 225, 8)
    reference_indices = np.full(shape, -1, dtype=np.int32)
    selected_starts = np.full(shape, -1, dtype=np.int64)
    patch_indices = np.full(shape, -1, dtype=np.int16)
    distances = np.zeros(shape, dtype=np.float32)
    delta_t = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    for query_index, query_start in enumerate(query_starts):
        legal = np.flatnonzero(np.abs(reference_starts - query_start) >= WINDOW)
        if not len(legal):
            raise ValueError("synthetic selection has no legal reference")
        for patch in range(225):
            chosen = legal[:8]
            count = len(chosen)
            reference_indices[query_index, patch, :count] = chosen
            selected_starts[query_index, patch, :count] = reference_starts[chosen]
            patch_indices[query_index, patch, :count] = 0
            distances[query_index, patch, :count] = np.linspace(
                0.05, 0.12, count, dtype=np.float32
            )
            delta_t[query_index, patch, :count] = (
                reference_starts[chosen].astype(np.float32)
                - np.float32(query_start)
            )
            mask[query_index, patch, :count] = True
    selection = PairSelection(
        reference_indices,
        selected_starts,
        patch_indices,
        distances,
        delta_t,
        mask,
    )
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    return selection


def _make_synthetic_feature(name: str, seed: int) -> W2RSequenceFeatures:
    rng = np.random.default_rng(seed)
    starts = np.arange(8, dtype=np.int32) * STRIDE
    tokens = rng.normal(size=(8, 225, 896)).astype(np.float32)
    tokens = l2_normalize(tokens)
    selection = _synthetic_selection(starts.astype(np.int64), starts.astype(np.int64))
    return W2RSequenceFeatures(
        sequence=name,
        starts=starts,
        query_tokens=tokens,
        reference_tokens=tokens.copy(),
        reference_starts=starts.copy(),
        selection=selection,
        e_features=rng.normal(size=(8, 15, E_DIM)).astype(np.float32),
        valid_windows=np.ones(8, dtype=bool),
        pcw_state=(
            np.zeros((1, 225, 896), dtype=np.float64),
            np.zeros(896, dtype=np.float64),
            np.eye(896, dtype=np.float64),
        ),
    )


def _synthetic_labels(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labels = np.zeros(660, dtype=np.uint8)
    labels[132:156] = 1
    labels[432:468] = 1
    # Add a tiny reproducible label variation while retaining two events.
    if rng.integers(0, 2):
        labels[156] = 0
    return labels


def _load_lab_vus(path: Path):
    spec = importlib.util.spec_from_file_location("s6_w2r_smoke_lab", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load registered VUS-PR implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "vus_pr", None)):
        raise AttributeError("registered lab module has no vus_pr function")
    return module.vus_pr


def _concat_selections(rows: list[PairSelection]) -> PairSelection:
    if not rows:
        raise ValueError("cannot concatenate no synthetic selection blocks")
    fields = (
        "reference_indices",
        "reference_starts",
        "patch_indices",
        "distances",
        "delta_t",
        "mask",
    )
    return PairSelection(
        *(np.concatenate([getattr(row, field) for row in rows], axis=0) for field in fields)
    )


def run_smoke(*, work_dir: Path, lab_module: Path, receipt_path: Path) -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(SMOKE_SEED)
    rss_limit_gib = None
    started = time.perf_counter()
    train_feature = _make_synthetic_feature("synthetic_train", SMOKE_SEED)
    heldout_feature = _make_synthetic_feature("synthetic_heldout", SMOKE_SEED + 1)
    heldout_donor = _make_synthetic_feature(
        "synthetic_heldout_donor", SMOKE_SEED + 11
    )
    train_labels = _synthetic_labels(SMOKE_SEED + 2)
    heldout_labels = _synthetic_labels(SMOKE_SEED + 3)

    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="w2r_e2e_smoke_", dir=work_dir) as temp:
        store_root = Path(temp) / "feature_store"
        DiskBackedW2RStore.build(
            store_root,
            (
                (train_feature, "synthetic_train_group", 2),
                (heldout_feature, "synthetic_heldout_group", 1),
                (heldout_donor, "synthetic_heldout_donor_group", 1),
            ),
            total_windows=24,
            expected_sequences=3,
            max_rss_gib=rss_limit_gib,
        )
        store = DiskBackedW2RStore(store_root, max_rss_gib=rss_limit_gib)
        train_features = store.load_fold(1, "training")
        heldout_features = store.load_fold(1, "heldout")
        if set(train_features) != {"synthetic_train"} or set(heldout_features) != {
            "synthetic_heldout",
            "synthetic_heldout_donor",
        }:
            raise AssertionError("synthetic outer-fold index split is incorrect")
        train = train_features["synthetic_train"]
        heldout = heldout_features["synthetic_heldout"]

        scaler = W2RFoldStandardizer().fit(
            [train.e_features],
            [train.valid_windows],
            ["synthetic_train_group"],
        )
        batch_source = W2RBatchSource(
            {"synthetic_train": train},
            {"synthetic_train": train_labels},
            {"synthetic_train": "synthetic_train_group"},
            "C",
            standardizer=scaler,
            max_rss_gib=rss_limit_gib,
        )
        epoch_factory = batch_source.batches_for_seed(SMOKE_SEED)
        model = create_w2r_model("C")
        train_started = time.perf_counter()
        losses, _ = _fit_pass(
            model,
            epoch_factory,
            device=torch.device("cpu"),
            pos_weight=1.0,
            epochs=1,
            batch_size=256,
            gradient_clip=False,
        )
        train_seconds = time.perf_counter() - train_started
        if len(losses) != 1 or not np.isfinite(losses).all():
            raise AssertionError("synthetic one-epoch training did not complete")

        heldout_scores = predict_sequence(
            model,
            heldout,
            scaler,
            sequence_length=len(heldout_labels),
            device="cpu",
            batch_size=8,
        )
        averaged = average_seed_probabilities(
            [
                {"point_probabilities": heldout_scores["point_probabilities"]}
                for _ in range(3)
            ]
        )
        point_scores = averaged["point_probabilities"]
        if point_scores.shape != heldout_labels.shape or not np.isfinite(
            point_scores
        ).all():
            raise AssertionError("synthetic OOF inference/stitch/ensemble failed")

        shuffle_maps, shuffle_banks, shuffle_receipts = build_selection_interventions(
            heldout_features,
            "C-shuffle",
            sequence_indices={
                "synthetic_heldout": 17,
                "synthetic_heldout_donor": 18,
            },
        )
        torch.manual_seed(SMOKE_SEED + 10)
        shuffled_model = create_w2r_model("C-shuffle")
        shuffled_scores = predict_sequence(
            shuffled_model,
            heldout,
            scaler,
            sequence_length=len(heldout_labels),
            selection=shuffle_maps["synthetic_heldout"],
            reference_tokens=shuffle_banks["synthetic_heldout"],
            reference_window_indices=heldout.reference_window_indices,
            device="cpu",
            batch_size=8,
        )
        vus = _load_lab_vus(lab_module)
        synthetic_vus_c = float(vus(point_scores, heldout_labels, sw=100))
        synthetic_vus_shuffle = float(
            vus(shuffled_scores["point_probabilities"], heldout_labels, sw=100)
        )
        if not np.isfinite([synthetic_vus_c, synthetic_vus_shuffle]).all():
            raise FloatingPointError("synthetic VUS-PR smoke scores are nonfinite")

        rng = np.random.default_rng(SMOKE_SEED + 20)
        pref_starts = np.arange(22, dtype=np.int64) * STRIDE
        pref_query = l2_normalize(
            rng.normal(size=(1, 225, 896)).astype(np.float32)
        )
        pref_references = l2_normalize(
            rng.normal(size=(22, 225, 896)).astype(np.float32)
        )
        pref_query_start = np.asarray([1500], dtype=np.int64)
        query_selection = _synthetic_selection(pref_starts, pref_query_start)
        anchor_slots = np.asarray(PREF_COMMON_ANCHOR_SLOTS, dtype=np.int64)
        anchor_query_starts = pref_starts[anchor_slots]
        anchor_selection = _synthetic_selection(pref_starts, anchor_query_starts)
        pref_interventions = build_pref_shuffle_interventions(
            anchor_selection, anchor_query_starts
        )
        shuffled_query_selection = _concat_selections(
            [
                pref_interventions["query_selection_by_anchor"][int(slot)]
                for slot in anchor_slots
            ]
        )
        shuffled_anchor_selection = _concat_selections(
            [
                pref_interventions["anchor_selection_by_anchor"][int(slot)]
                for slot in anchor_slots
            ]
        )
        pref_e_raw = rng.normal(size=(1, 15, E_DIM)).astype(np.float32)
        pref_e = scaler.transform(pref_e_raw, np.ones(1, dtype=bool))
        anchor_e_raw = rng.normal(size=(len(anchor_slots), 15, E_DIM)).astype(np.float32)
        anchor_e = scaler.transform(
            anchor_e_raw, np.ones(len(anchor_slots), dtype=bool)
        )

        models = {"C": model, "C-shuffle": shuffled_model}
        for index, arm in enumerate(ARM_NAMES):
            if arm not in models:
                torch.manual_seed(SMOKE_SEED + 30 + index)
                models[arm] = create_w2r_model(arm)
        p_ref_query_s = {}
        p_ref_anchor_s = {}
        for arm in ARM_NAMES:
            model_for_arm = models[arm].eval()
            if arm == "C-shuffle":
                q_tokens = np.repeat(pref_query, len(anchor_slots), axis=0)
                selection = shuffled_query_selection
                e_values = np.repeat(pref_e, len(anchor_slots), axis=0)
            else:
                q_tokens = pref_query
                selection = query_selection
                e_values = pref_e
            query_prediction = predict_selected_windows(
                model_for_arm,
                q_tokens,
                e_values,
                selection,
                pref_references,
                device="cpu",
            )["window_probabilities"]
            p_ref_query_s[arm] = float(query_prediction[:, :60].mean())

            if arm == "C-shuffle":
                anchor_selection_for_arm = shuffled_anchor_selection
            else:
                anchor_selection_for_arm = anchor_selection
            anchor_prediction = predict_selected_windows(
                model_for_arm,
                pref_references[anchor_slots],
                anchor_e,
                anchor_selection_for_arm,
                pref_references,
                device="cpu",
            )["window_probabilities"]
            p_ref_anchor_s[arm] = anchor_prediction[:, :60].mean(axis=1)

        condition_scores = {}
        anchor_scores = {}
        for arm_index, arm in enumerate(PREF_ARMS):
            arm_conditions = {}
            base = p_ref_query_s[arm]
            for condition_index, condition in enumerate(PREF_CONDITIONS):
                arm_conditions[condition] = {
                    group: float(
                        np.clip(
                            base
                            + (condition_index - 4) * 0.001
                            + (group_index - 7.5) * 0.0001,
                            0.01,
                            0.99,
                        )
                    )
                    for group_index, group in enumerate(SYNTHETIC_GROUPS)
                }
            condition_scores[arm] = arm_conditions
            anchor_scores[arm] = {
                group: (
                    p_ref_anchor_s[arm]
                    + np.linspace(-0.01, 0.01, 11, dtype=np.float64)
                    + (group_index - 7.5) * 0.0001
                ).tolist()
                for group_index, group in enumerate(SYNTHETIC_GROUPS)
            }
        z_receipt = calculate_pref_z(condition_scores, anchor_scores)

        natural_groups = tuple(f"nat_synth_{index:03d}" for index in range(381))
        group_offsets = np.linspace(-0.001, 0.001, len(natural_groups))
        vus_c = {
            group: synthetic_vus_c + float(offset)
            for group, offset in zip(natural_groups, group_offsets)
        }
        vus_shuffle = {
            group: synthetic_vus_shuffle + float(offset)
            for group, offset in zip(natural_groups, group_offsets)
        }
        per_seed_c = {
            seed: {group: value for group, value in vus_c.items()}
            for seed in (20261208, 20261209, 20261210)
        }
        per_seed_shuffle = {
            seed: {group: value for group, value in vus_shuffle.items()}
            for seed in per_seed_c
        }
        r1 = evaluate_r1(vus_c, vus_shuffle, per_seed_c, per_seed_shuffle)
        per_seed_z = {
            seed: z_receipt["primary"]
            for seed in (20261208, 20261209, 20261210)
        }
        r2 = evaluate_r2(
            z_receipt["primary"],
            z_receipt["fixed_B_denominator"],
            per_seed_primary_z=per_seed_z,
        )
        r3 = evaluate_r3(
            vus_c,
            {group: value - 0.001 for group, value in vus_c.items()},
            z_receipt["primary"],
            z_receipt["fixed_B_denominator"],
        )
        r4 = evaluate_r4(
            z_receipt["primary"], z_receipt["fixed_B_denominator"]
        )
        decision = decide_w2r(r1, r2, r3, r4)
        if not isinstance(decision["outcome"], str):
            raise AssertionError("synthetic R1-R4 decision did not complete")

        return {
            "status": "PASS_SYNTHETIC_DISK_BACKED_END_TO_END_SMOKE",
            "data_kind": "synthetic_tokens_and_labels_only",
            "real_labels_or_real_metric_values_read": False,
            "synthetic_metric_values_persisted": False,
            "model_scores_persisted": False,
            "research_result_claim": False,
            "fold_index": "one train sequence / two held-out sequences",
            "training": {
                "arm": "C",
                "epochs": 1,
                "optimizer_steps": 1,
                "optimizer_step_wall_seconds": float(train_seconds),
                "device": "cpu",
            },
            "pipeline_stages": [
                "float32 token memmap write/open",
                "fold-indexed train/held-out split",
                "synthetic-label one-epoch training",
                "outer-fold inference",
                "overlap stitching",
                "three-output probability averaging",
                "natural C-shuffle inference",
                "P-REF query/anchor scoring",
                "primary and fixed-B z denominators",
                "R1",
                "R2",
                "R3",
                "R4",
                "decision table",
            ],
            "n1_receipt": shuffle_receipts["synthetic_heldout"],
            "single_process_rss_limit_gib": rss_limit_gib,
            "process_peak_rss_bytes": _peak_rss_bytes(),
            "process_current_rss_bytes": current_rss_bytes(),
            "total_smoke_wall_seconds": float(time.perf_counter() - started),
            "temporary_memmap_bytes": int(
                DiskBackedW2RStore.estimated_bytes(24, 3)["total"]
            ),
            "cleanup": "temporary synthetic memmap removed on exit",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--lab-module", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if not args.lab_module.is_file():
        raise FileNotFoundError(args.lab_module)
    result = run_smoke(
        work_dir=args.work_dir,
        lab_module=args.lab_module,
        receipt_path=args.receipt,
    )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
