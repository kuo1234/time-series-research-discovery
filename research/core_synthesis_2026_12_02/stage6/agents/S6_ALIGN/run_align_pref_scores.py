#!/usr/bin/env python3
"""Cache-only P-REF scoring for the four preregistered S6_ALIGN arms."""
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

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
for path in (HERE, W2R_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from align_contract import (
    ALIGNMENT_ARMS,
    NEW_ALIGNMENT_ARMS,
    W2R_REUSED_ARM_MAP,
)
from align_binding import sha256_file, verify_w2r_reuse_binding
from align_inference import predict_alignment_windows
from align_model import create_alignment_model
from alignment import AlignmentCache, AlignmentConfig
from w2r_data import assemble_e_features, assert_rss_limit, current_rss_bytes
from w2r_selection import (
    PREF_COMMON_ANCHOR_SLOTS,
    l2_normalize,
    select_reference_pairs,
)
from w2r_training import SEEDS, W2RFoldStandardizer
from w2r_resources import (
    acquire_shared_gpu_slot,
    free_available_gib,
    wait_for_launch_memory,
    pause_if_gpu_budget_exceeded,
    release_shared_gpu_slot,
)

WINDOW = 240
PREF_LENGTH = 1740
QUERY_START = 1500
ZONE = slice(90, 150)
PREF_CONDITIONS = ("A", "B1", "C5", "D5", "F5", "DF5", "F8", "E5", "A0")
PREF_EXACT_CONDITIONS = ("C5", "D5", "F5", "DF5", "F8")
MEMORY_FRACTION = 0.08
ALIGNMENT_CONFIG = AlignmentConfig()
MAX_RSS_GIB = None


def _registered_probe(p5_code: Path):
    # Stage 5 S5_P5/code_executed/SOURCE_SHA256SUMS (P5-7).
    hashes = {
        "p5_probe": "5591b428a815489572a53b730e3d20fc00484cf662c8a1d68797dd5889069dba",
        "rr_features": "10fb3c366c1dafdf093d4fc44506200fdcfa9d3d197a461357f6be93f779f68a",
    }
    probe = importlib.import_module("p5_probe")
    rr = importlib.import_module("rr_features")
    for module in (probe, rr):
        path = Path(module.__file__).resolve()
        if path != (p5_code / path.name).resolve() or sha256_file(path) != hashes[module.__name__]:
            raise RuntimeError(f"not the registered P5 source: {path}")
    if probe.e21_k3_x30_grids is not rr.e21_k3_x30_grids:
        raise RuntimeError("P5 grid function does not match the registered RR implementation")
    return probe, hashes


def _atomic_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite P-REF score receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _cache_only_tokens(lab, batch, *, layers=(12,), tag=None):
    if tuple(layers) != (12,):
        raise ValueError("S6_ALIGN P-REF may read only frozen L12 cache entries")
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
        raise ValueError("S6_ALIGN P-REF checkpoint scaler is malformed")
    return scaler


def _load_fold_models(
    training_root: Path,
    w2r_training_root: Path,
    fold: int,
    device: str,
):
    models = {}
    scalers = {}
    for arm in ALIGNMENT_ARMS:
        source_arm = W2R_REUSED_ARM_MAP.get(arm)
        source_root = (
            w2r_training_root if source_arm is not None else training_root
        )
        checkpoint_arm = source_arm if source_arm is not None else arm
        for seed in SEEDS:
            checkpoint = (
                source_root
                / "models"
                / f"fold_{fold}"
                / checkpoint_arm
                / f"seed_{seed}.pt"
            )
            receipt_path = checkpoint.with_suffix(".receipt.json")
            if not checkpoint.is_file() or not receipt_path.is_file():
                raise FileNotFoundError(f"missing frozen fit for {arm}: {checkpoint}")
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt.get("status") != "PASS_TRAINED"
                or receipt.get("arm") != checkpoint_arm
                or int(receipt.get("fold", -1)) != fold
                or int(receipt.get("seed", -1)) != seed
            ):
                raise ValueError(f"fit receipt failed for {arm}: {receipt_path}")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (
                payload.get("arm") != checkpoint_arm
                or int(payload.get("fold", -1)) != fold
                or int(payload.get("seed", -1)) != seed
            ):
                raise ValueError(f"fit identity mismatch for {arm}: {checkpoint}")
            model = create_alignment_model(arm)
            model.load_state_dict(payload["state_dict"], strict=True)
            models[(arm, seed)] = model.to(device).eval()
            scalers[(arm, seed)] = _load_scaler(payload["standardizer"])
    return models, scalers


def _condition_feature_bundle(p5_probe, condition, encoded, pcw_state, device):
    references_raw = np.stack(
        [
            encoded[p5_probe._unique_image_key(image)]
            for image in condition.reference_images
        ]
    ).astype(np.float32)
    query_raw = np.asarray(
        encoded[p5_probe._unique_image_key(condition.query_image)],
        dtype=np.float32,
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
    grids = p5_probe.e21_k3_x30_grids(pcw, starts, device=device, batch_windows=2)
    e_features = assemble_e_features(rr.features, grids["k3"], grids["x30"])
    valid = np.asarray(rr.valid, dtype=bool)
    if (
        valid.shape != (23,)
        or not valid[-1]
        or not np.isfinite(e_features[valid]).all()
    ):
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
    anchor_slots = np.asarray(PREF_COMMON_ANCHOR_SLOTS, dtype=np.int64)
    anchor_starts = np.asarray(
        p5_probe.REFERENCE_STARTS[anchor_slots], dtype=np.int64
    )
    return {
        "references": references,
        "reference_starts": np.asarray(p5_probe.REFERENCE_STARTS, dtype=np.int64),
        "query": query,
        "query_e": e_features[22:23],
        "query_start": np.asarray([QUERY_START], dtype=np.int64),
        "query_selection": query_selection,
        "anchor_tokens": references[anchor_slots],
        "anchor_starts": anchor_starts,
        "anchor_e": e_features[anchor_slots],
        "pcw_state": pcw_state,
        "valid_windows": valid,
    }


def _score(
    *,
    model,
    scaler: W2RFoldStandardizer,
    query_tokens: np.ndarray,
    e_features: np.ndarray,
    selection: PairSelection,
    reference_tokens: np.ndarray,
    query_starts: np.ndarray,
    raw_signal: np.ndarray,
    alignment_cache: AlignmentCache,
    device: str,
) -> dict:
    scaled = scaler.transform(e_features, np.ones(len(e_features), dtype=bool))
    return predict_alignment_windows(
        model,
        query_tokens,
        scaled,
        selection,
        reference_tokens,
        query_starts,
        raw_signal if model.arm in ("C-align", "C-misalign") else None,
        config=ALIGNMENT_CONFIG,
        alignment_cache=alignment_cache,
        device=device,
    )


def score_pref(
    *,
    p5_code: Path,
    p4_code: Path,
    s4_code: Path,
    p2_code: Path,
    p3_code: Path,
    p5_root: Path,
    pool_manifest: Path,
    p4_index: Path,
    p1_index: Path,
    p1_store: Path,
    e21_csv: Path,
    lineage_manifest: Path,
    data_dir: Path,
    cache_dir: Path,
    training_root: Path,
    w2r_training_root: Path,
    preflight_receipt: Path,
    output: Path,
    central_ledger: Path,
    device: str = "cuda",
    memory_fraction: float = MEMORY_FRACTION,
) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite P-REF score receipt {output}")
    approved_w2r_training = (
        Path.home() / "HDD" / "S6_W2R_RUN_20261210" / "training"
    ).resolve()
    if w2r_training_root.resolve() != approved_w2r_training:
        raise ValueError(
            "P-REF may read W2-R fits only from the approved Kuo training root"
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
        or preflight_receipt.resolve().parent != training_root.resolve()
        or preflight.get("inputs", {}).get("pool_manifest")
        != str(pool_manifest.resolve())
    ):
        raise ValueError("P-REF inputs differ from the frozen A2 reuse binding")
    binding_verification = verify_w2r_reuse_binding(binding)
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("formal S6_ALIGN P-REF scoring requires CUDA")
    wait_for_launch_memory(minimum_gib=6)
    torch.cuda.set_per_process_memory_fraction(float(memory_fraction), 0)
    torch.set_num_threads(2)

    code_paths = [
        p5_code.resolve(),
        p4_code.resolve(),
        s4_code.resolve(),
        p2_code.resolve(),
        p3_code.resolve(),
    ]
    # p5_probe inserts its default P4/S4/P2/P3 paths at sys.path[0] while
    # importing. Pre-register those defaults at the tail so the explicit,
    # approved CLI paths retain precedence during that import.
    default_paths = [
        (Path.home() / "core2612/S5_P4/code").resolve(),
        (Path.home() / "core2612/S4_MAIN/lab_remote/code").resolve(),
        (Path.home() / "core2612/S5_P2/code").resolve(),
        (Path.home() / "core2612/S5_P3/code").resolve(),
    ]
    for code_path in default_paths:
        if str(code_path) not in sys.path:
            sys.path.append(str(code_path))
    for code_path in code_paths:
        if str(code_path) in sys.path:
            sys.path.remove(str(code_path))
    for code_path in reversed(code_paths):
        sys.path.insert(0, str(code_path))
    p5_probe, source_hashes = _registered_probe(p5_code)
    p5_probe.P5_ROOT = p5_root.resolve()
    p5_probe.P4_ROOT = p5_root.parent / "S5_P4"
    p5_probe.P1_ROOT = p5_root.parent / "S5_P1"
    p5_probe.P4_CODE = p4_code.resolve()
    p5_probe.S4_CODE = s4_code.resolve()
    p5_probe.P1_STORE = p1_store.resolve()
    p5_probe.P4_INDEX = p4_index.resolve()
    p5_probe.P1_INDEX = p1_index.resolve()
    p5_probe.E21_CSV = e21_csv.resolve()
    p5_probe.LINEAGE = lineage_manifest.resolve()
    p5_probe.POOL_MANIFEST = pool_manifest.resolve()
    p5_probe.lab.DATA = data_dir.resolve()
    p5_probe.lab.CACHE = cache_dir.resolve()
    p5_probe.lab.DEVICE = device
    p5_probe.lab.tokens = lambda batch, layers=(12,), tag=None: _cache_only_tokens(
        p5_probe.lab, batch, layers=layers, tag=tag
    )

    selected, inventory = p5_probe._load_probe_groups()
    primary = selected[
        selected.lineage_status.eq("PRIMARY_LINEAGE_CLEAN")
    ].sort_values("group", kind="stable")
    if len(primary) != 16 or primary.group.astype(str).nunique() != 16:
        raise ValueError("S6_ALIGN P-REF requires the frozen 16 primary UCR groups")
    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    pool_by_series = pool.set_index(pool.series.astype(str))
    for row in primary.itertuples(index=False):
        name = str(row.name)
        if name not in pool_by_series.index:
            raise ValueError(f"{name}: P-REF group is outside the frozen P5 pool")
        pool_row = pool_by_series.loc[name]
        if (
            str(pool_row["group"]) != str(row.group)
            or int(pool_row["fold"]) != int(row.fold)
        ):
            raise ValueError(f"{name}: P-REF group/fold differs from P5 manifest")

    fold_set = {int(row.fold) for row in primary.itertuples(index=False)}
    models_by_fold = {
        fold: _load_fold_models(
            training_root, w2r_training_root, fold, device
        )
        for fold in sorted(fold_set)
    }
    query_by_seed = {
        seed: {
            arm: {condition: {} for condition in PREF_CONDITIONS}
            for arm in ALIGNMENT_ARMS
        }
        for seed in SEEDS
    }
    anchors_by_seed = {
        seed: {arm: {} for arm in ALIGNMENT_ARMS} for seed in SEEDS
    }
    exact_query_by_seed = {
        seed: {
            arm: {condition: {} for condition in PREF_EXACT_CONDITIONS}
            for arm in ALIGNMENT_ARMS
        }
        for seed in SEEDS
    }
    per_shape: dict[str, dict] = {}
    cache_images = 0
    group_receipts = []
    started = time.perf_counter()

    for group_index0, row in enumerate(primary.itertuples(index=False), start=1):
        wait_for_launch_memory(minimum_gib=6)
        pause_if_gpu_budget_exceeded(central_ledger)
        group = str(row.group)
        name = str(row.name)
        fold = int(row.fold)
        if not p5_probe._purity_check(name):
            raise ValueError(f"{name}: P-REF [0,1740) is not label-pure")
        raw_signal = p5_probe._data_only(name)
        rendered, encoded, clean_images, _clean_starts, forward_count = (
            p5_probe._render_probe_conditions(
                raw_signal, group_index=int(row.group_index)
            )
        )
        if forward_count != 0:
            raise AssertionError("cache-only P-REF unexpectedly invoked encoder")
        cache_images += len(encoded)
        clean_tokens = np.stack(
            [
                encoded[p5_probe._unique_image_key(image)]
                for image in clean_images
            ]
        ).astype(np.float32)
        pcw_state = p5_probe.clean_pcw_state(clean_tokens)
        models, scalers = models_by_fold[fold]
        alignment_cache = AlignmentCache()

        for shape in ("spike", "level", "frequency"):
            shape_receipts = {}
            condition_features = {
                condition_name: _condition_feature_bundle(
                    p5_probe,
                    rendered[(shape, condition_name, "perturbed")],
                    encoded,
                    pcw_state,
                    device,
                )
                for condition_name in PREF_CONDITIONS
            }
            for condition_name in PREF_CONDITIONS:
                feature = condition_features[condition_name]
                anchor_selection = select_reference_pairs(
                    feature["anchor_tokens"],
                    feature["references"],
                    feature["reference_starts"],
                    feature["anchor_starts"],
                    device=device,
                )
                query_arm_values = {}
                for arm in ALIGNMENT_ARMS:
                    for seed in SEEDS:
                        model = models[(arm, seed)]
                        scaler = scalers[(arm, seed)]
                        query_tokens = feature["query"]
                        e_values = feature["query_e"]
                        starts = feature["query_start"]
                        selection = feature["query_selection"]
                        scored = _score(
                            model=model,
                            scaler=scaler,
                            query_tokens=query_tokens,
                            e_features=e_values,
                            selection=selection,
                            reference_tokens=feature["references"],
                            query_starts=starts,
                            raw_signal=raw_signal,
                            alignment_cache=alignment_cache,
                            device=device,
                        )
                        score = float(
                            scored["window_probabilities"][:, ZONE].mean()
                        )
                        query_by_seed[seed][arm][condition_name].setdefault(
                            group, {}
                        )[shape] = score
                        query_arm_values.setdefault(arm, {})[str(seed)] = score

                        if condition_name == "A" and shape == "spike":
                            anchor_sel = anchor_selection
                            anchor_queries = feature["anchor_tokens"]
                            anchor_e = feature["anchor_e"]
                            anchor_starts = feature["anchor_starts"]
                            anchor_scored = _score(
                                model=model,
                                scaler=scaler,
                                query_tokens=anchor_queries,
                                e_features=anchor_e,
                                selection=anchor_sel,
                                reference_tokens=feature["references"],
                                query_starts=anchor_starts,
                                raw_signal=raw_signal,
                                alignment_cache=alignment_cache,
                                device=device,
                            )
                            anchor_values = (
                                anchor_scored["window_probabilities"][:, ZONE]
                                .mean(axis=1)
                                .astype(np.float64)
                            )
                            if anchor_values.shape != (11,) or not np.isfinite(
                                anchor_values
                            ).all():
                                raise FloatingPointError(
                                    "S6_ALIGN P-REF anchor scores are malformed"
                                )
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
                        device,
                    )
                    for arm in ALIGNMENT_ARMS:
                        for seed in SEEDS:
                            model = models[(arm, seed)]
                            scaler = scalers[(arm, seed)]
                            query_tokens = exact_feature["query"]
                            e_values = exact_feature["query_e"]
                            starts = exact_feature["query_start"]
                            selection = exact_feature["query_selection"]
                            scored = _score(
                                model=model,
                                scaler=scaler,
                                query_tokens=query_tokens,
                                e_features=e_values,
                                selection=selection,
                                reference_tokens=exact_feature["references"],
                                query_starts=starts,
                                raw_signal=raw_signal,
                                alignment_cache=alignment_cache,
                                device=device,
                            )
                            exact_query_by_seed[seed][arm][condition_name].setdefault(
                                group, {}
                            )[shape] = float(
                                scored["window_probabilities"][:, ZONE].mean()
                            )
            per_shape.setdefault(group, {})[shape] = shape_receipts

        group_receipts.append(
            {
                "group": group,
                "series": name,
                "fold": fold,
                "group_index": int(row.group_index),
                "cached_unique_images": int(len(encoded)),
                "clean_fit_windows": int(len(clean_images)),
                "alignment_estimates_cached": int(alignment_cache.hits),
            }
        )
        print(
            json.dumps(
                {
                    "event": "pref_group_complete",
                    "groups_complete": group_index0,
                    "groups_total": len(primary),
                    "group": group,
                    "time_unix": time.time(),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        assert_rss_limit(MAX_RSS_GIB)
        del rendered, encoded, clean_tokens

    # Average three query shapes within group, then retain seed-specific tables.
    condition_scores_by_seed = {
        seed: {
            arm: {
                condition: {
                    group: float(np.mean(list(shape_scores.values())))
                    for group, shape_scores in groups.items()
                }
                for condition, groups in arm_conditions.items()
            }
            for arm, arm_conditions in query_by_seed[seed].items()
        }
        for seed in SEEDS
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
        for arm in ALIGNMENT_ARMS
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
        for arm in ALIGNMENT_ARMS
    }
    exact_scores_by_seed = {
        seed: {
            arm: {
                condition: {
                    group: float(np.mean(list(shape_scores.values())))
                    for group, shape_scores in groups.items()
                }
                for condition, groups in arm_conditions.items()
            }
            for arm, arm_conditions in exact_query_by_seed[seed].items()
        }
        for seed in SEEDS
    }
    ensemble_exact_scores = {
        arm: {
            condition: {
                group: float(
                    np.mean(
                        [
                            exact_scores_by_seed[seed][arm][condition][group]
                            for seed in SEEDS
                        ]
                    )
                )
                for group in exact_scores_by_seed[SEEDS[0]][arm][condition]
            }
            for condition in PREF_EXACT_CONDITIONS
        }
        for arm in ALIGNMENT_ARMS
    }

    for fold_models, _fold_scalers in models_by_fold.values():
        for model in fold_models.values():
            model.cpu()
    torch.cuda.empty_cache()
    result = {
        "status": "PASS_ALIGN_PREF_CACHE_ONLY_SCORES",
        "preregistration": "PREREG_ALIGN.md v1; P-REF scoring follows PREREG_W2.md §6",
        "training_started": False,
        "scored_arms": list(ALIGNMENT_ARMS),
        "newly_trained_arms": list(NEW_ALIGNMENT_ARMS),
        "reused_w2r_arms": W2R_REUSED_ARM_MAP,
        "w2r_reuse_binding_sha256": binding["binding_sha256"],
        "w2r_reuse_binding_verification": binding_verification,
        "model_roots": {
            "new_alignment_fits": str(training_root.resolve()),
            "reused_w2r_fits": str(w2r_training_root.resolve()),
        },
        "encoder_invocations": 0,
        "labels_used_only_for_registered_purity_check": True,
        "natural_metrics_or_scores_read": False,
        "metric_or_natural_score_reads": 0,
        "alignment_raw_waveform_source": (
            "original unmodified P5 series Data windows at registered starts"
        ),
        "device": device,
        "memory_fraction": float(memory_fraction),
        "minimum_free_gib_to_launch": 6,
        "available_free_gib_at_end": float(free_available_gib()),
        "process_current_rss_bytes": current_rss_bytes(),
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "p5_probe_inventory": inventory,
        "p5_code": str(p5_code.resolve()),
        "p5_source_sha256": source_hashes,
        "primary_group_receipts": group_receipts,
        "group_shape_query_scores_per_seed": query_by_seed,
        "common_anchor_scores_per_seed": anchors_by_seed,
        "query_scores_shape_averaged_per_seed": condition_scores_by_seed,
        "ensemble_condition_scores": ensemble_condition_scores,
        "ensemble_anchor_scores": ensemble_anchors,
        "exact_condition_scores_per_seed": exact_scores_by_seed,
        "ensemble_exact_condition_scores": ensemble_exact_scores,
        "unique_cache_images_read": cache_images,
        "group_shape_intermediate_receipts": per_shape,
        "selection_contract": (
            "all four arms share the exact same P-REF references, K, mask, "
            "deduplication, query and anchor windows"
        ),
    }
    verify_w2r_reuse_binding(binding)
    _atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p5-code", type=Path, required=True)
    parser.add_argument("--p4-code", type=Path, required=True)
    parser.add_argument("--s4-code", type=Path, required=True)
    parser.add_argument("--p2-code", type=Path, required=True)
    parser.add_argument("--p3-code", type=Path, required=True)
    parser.add_argument("--p5-root", type=Path, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--p4-index", type=Path, required=True)
    parser.add_argument("--p1-index", type=Path, required=True)
    parser.add_argument("--p1-store", type=Path, required=True)
    parser.add_argument("--e21-csv", type=Path, required=True)
    parser.add_argument("--lineage-manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--w2r-training-root", type=Path, required=True)
    parser.add_argument("--preflight-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--central-ledger", type=Path, required=True)
    parser.add_argument("--memory-fraction", type=float, default=MEMORY_FRACTION)
    args = parser.parse_args()
    if not args.central_ledger.is_file():
        raise FileNotFoundError(
            f"shared GPU ledger is required: {args.central_ledger}"
        )
    run_id = f"s6-align-pref-pid-{os.getpid()}-{time.time_ns()}"
    lock_dir, _reservation = acquire_shared_gpu_slot(
        args.central_ledger,
        run_id=run_id,
        requested_fraction=float(args.memory_fraction),
        wait=True,
    )
    try:
        result = score_pref(
            p5_code=args.p5_code,
            p4_code=args.p4_code,
            s4_code=args.s4_code,
            p2_code=args.p2_code,
            p3_code=args.p3_code,
            p5_root=args.p5_root,
            pool_manifest=args.pool_manifest,
            p4_index=args.p4_index,
            p1_index=args.p1_index,
            p1_store=args.p1_store,
            e21_csv=args.e21_csv,
            lineage_manifest=args.lineage_manifest,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            training_root=args.training_root,
            w2r_training_root=args.w2r_training_root,
            preflight_receipt=args.preflight_receipt,
            output=args.output,
            central_ledger=args.central_ledger,
            memory_fraction=args.memory_fraction,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        release_shared_gpu_slot(lock_dir, run_id=run_id)


if __name__ == "__main__":
    main()
