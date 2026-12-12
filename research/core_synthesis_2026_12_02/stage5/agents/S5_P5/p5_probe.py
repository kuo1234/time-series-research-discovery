#!/usr/bin/env python3
"""P-REF-A real-data probe, P-REAL proxy audit, and MP4b probes.

P-REF-A uses the frozen 16-group lineage-clean primary set, with the excluded
UCR group kept in a separate descriptive stratum.  Its primary z scale is
calibrated once from the 11 common anchors under arm A.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
P5_CHECKPOINTS = P5_ROOT / "checkpoints/development"
P5_EVAL_ROOT = P5_RESULTS / "development_evaluation"
PREF_RUNS_ROOT = P5_RESULTS / "probes/p_ref_runs"
PREF_ROOT = PREF_RUNS_ROOT
PREF_TIMING_EVIDENCE = HERE / "p_ref_timing_evidence.json"
P4_ROOT = HOME / "core2612/S5_P4"
P1_ROOT = HOME / "core2612/S5_P1"
P4_CODE = P4_ROOT / "code"
P1_STORE = P1_ROOT / "store"
S4_CODE = HOME / "core2612/S4_MAIN/lab_remote/code"
E21_CSV = S4_CODE / "e21_list.csv"
P4_INDEX = P4_ROOT / "store/sequence_index.csv"
P1_INDEX = P1_STORE / "sequence_index.csv"
LINEAGE = P5_ROOT / "inputs/p5_training_lineage_exclusion_v1.csv"
POOL_MANIFEST = P5_ROOT / "inputs/p5_d_a_pool_manifest.csv"
LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
PREF_WEIGHTS = HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
SENTINEL = "/nonexistent/p5_development_encoder_forbidden.pt"
SEEDS = (20261208, 20261209, 20261210)
LEARNED_ARMS = ("EGR-old", "RR-gate-only", "RR-shuffle", "EGR-RR", "APP")
PREF_ARMS = ("A", "B1", "C5", "D5", "F5", "DF5", "F8", "E5", "A0")
COPY_MODES = {
    "perturbed": ("B1", "C5", "D5", "F5", "DF5", "F8"),
    "exact": ("C5", "D5", "F5", "DF5", "F8"),
}
BOOTSTRAPS = 10_000
PREF_BOOTSTRAP_SEED = 202712100503
WINDOW = 240
ZONE = slice(90, 150)
COL_POINTS = 16
N_COLS = 15

for path in (
    HERE,
    P4_CODE,
    S4_CODE,
    HOME / "core2612/S5_P2/code",
    HOME / "core2612/S5_P3/code",
):
    if str(path) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(path))

import lab  # noqa: E402
import s5_p4 as p4  # noqa: E402
import s5_p4_a1_dev as p4dev  # noqa: E402
import s5_p2 as p2  # noqa: E402
from p5_development import (  # noqa: E402
    S1_AFFECTED_ARMS,
    _egr_old_details,
    _load_trained_model,
    _model_paths,
    append_gpu_ledger,
    load_pool,
    sha256_file,
    write_json,
)
from p5_models import APPPointModel, create_model, shuffle_rr_windows  # noqa: E402
from p5_nonlearning import fuse2, readout_nonlearning_grid  # noqa: E402
from p5_pref import (  # noqa: E402
    ARM_SLOTS,
    COMMON_ANCHOR_SLOTS,
    PREF_LENGTH,
    QUERY_START,
    REFERENCE_STARTS,
    clean_pcw_state,
    render_clean_pcw_fit_windows,
    render_pref_arm,
    select_pref_ucr_groups,
)
from p5_pref_analysis import (  # noqa: E402
    apply_fixed_a_scales,
    contrast_table,
    fixed_a_scales,
    group_bootstrap,
    summarize_pref_outputs,
)
from rr_features import (  # noqa: E402
    RRFoldStandardizer,
    apply_pcw_transform,
    compute_rr_features,
    e21_k3_x30_grids,
    feature_names,
    pairwise_best_patch_distances,
)


def _host_available_gib() -> int:
    output = subprocess.check_output(["free", "-g"], text=True)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            return int(fields[6])
    raise RuntimeError("Cannot parse free -g host available memory")


def _pref_code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        HERE / "p5_pref.py",
        HERE / "p5_pref_analysis.py",
        HERE / "p5_development.py",
        HERE / "p5_models.py",
        HERE / "p5_nonlearning.py",
        HERE / "rr_features.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _recover_completed_pref(summary_path: Path, requested_run_id: str) -> dict:
    report = json.loads(summary_path.read_text())
    output_paths = report.get("raw_output_paths", {})
    percentile_path = Path(str(output_paths.get("percentile", "")))
    run_root = percentile_path.parent
    manifest_path = run_root / "run_manifest.json"
    code_sha256 = _pref_code_fingerprint()
    if (
        report.get("status") != "PASS_P_REF_A_REAL"
        or report.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or report.get("s1_expert_input_fix") is not True
        or not percentile_path.is_file()
        or run_root.name != requested_run_id
        or not manifest_path.is_file()
    ):
        raise RuntimeError("Existing P-REF summary cannot be safely resumed")
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("status")
        not in ("PREF_RUN_IN_PROGRESS", "PASS_PREF_RUN_COMPLETED")
        or manifest.get("run_id") != requested_run_id
        or manifest.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or manifest.get("probe_code_sha256") != code_sha256
    ):
        raise RuntimeError("Existing P-REF run manifest cannot be safely resumed")
    output_hashes = report.get("raw_output_sha256", {})
    if set(output_hashes) != set(output_paths):
        raise RuntimeError("Existing P-REF summary lacks its output hash inventory")
    for name, value in output_hashes.items():
        path = Path(output_paths[name])
        if not path.is_file() or sha256_file(path) != value:
            raise RuntimeError(f"Existing P-REF output changed: {path}")
    summary_sha256 = sha256_file(summary_path)
    if (
        manifest.get("status") == "PASS_PREF_RUN_COMPLETED"
        and manifest.get("summary_sha256") != summary_sha256
    ):
        raise RuntimeError("P-REF completed manifest has a stale summary hash")
    manifest.update(
        {
            "status": "PASS_PREF_RUN_COMPLETED",
            "group_artifact_count": int(
                report.get("purity", {}).get("pure_groups_scored", 0)
            ),
            "summary_path": str(summary_path),
            "summary_sha256": summary_sha256,
            "finished_utc": manifest.get("finished_utc")
            or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_json(manifest_path, manifest)
    return report


def _require_probe_gpu() -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Real P-REF encoding/scoring requires the shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") != str(PREF_WEIGHTS):
        raise RuntimeError("P-REF must use the pinned frozen Stage-4 encoder weights")
    if not PREF_WEIGHTS.is_file():
        raise RuntimeError(f"Pinned Stage-4 encoder weights are unavailable: {PREF_WEIGHTS}")
    lock_dir = os.environ.get("S5P5_GPU_LOCK_DIR")
    if not lock_dir or not Path(lock_dir).is_dir():
        raise RuntimeError("P-REF GPU work requires a shared slot lock")
    available = _host_available_gib()
    if available < 20:
        raise RuntimeError(f"Host available memory must be >=20 GiB; found {available}")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.08, device=0)
    return {
        "device": torch.cuda.get_device_name(0),
        "slot_lock_dir": lock_dir,
        "host_available_gib": available,
        "per_process_memory_fraction": 0.08,
        "weights_path": str(PREF_WEIGHTS),
        "weights_sha256": sha256_file(PREF_WEIGHTS),
    }


def _rank01(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    flat = array.reshape(-1)
    if flat.size <= 1:
        return np.zeros_like(array, dtype=np.float32)
    ranks = rankdata(flat, method="average")
    return ((ranks - 1.0) / (flat.size - 1.0)).reshape(array.shape).astype(
        np.float32
    )


def _midrank_percentile(value: float, reference: np.ndarray) -> float:
    values = np.asarray(reference, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all() or not np.isfinite(value):
        raise ValueError("Percentile scale requires nonempty finite values")
    return float((np.count_nonzero(values < value) + 0.5 * np.count_nonzero(values == value)) / len(values))


def _iqr(values: np.ndarray) -> float:
    items = np.asarray(values, dtype=np.float64)
    if not len(items) or not np.isfinite(items).all():
        raise ValueError("A-arm calibration anchors must be nonempty and finite")
    result = float(np.quantile(items, 0.75) - np.quantile(items, 0.25))
    if not result > 0:
        raise RuntimeError("A-arm common-anchor IQR is zero; fixed z scale is undefined")
    return result


def _load_probe_groups() -> tuple[pd.DataFrame, dict]:
    if sha256_file(LINEAGE) != LINEAGE_SHA256:
        raise RuntimeError("P-REF lineage exclusion manifest changed")
    e21 = pd.read_csv(E21_CSV, dtype={"name": str, "group": str, "split": str})
    prefix = pd.read_csv(
        P1_INDEX, usecols=["series", "train_end"], dtype={"series": str}
    ).rename(columns={"series": "series_id", "train_end": "train_prefix_length"})
    selected = select_pref_ucr_groups(e21, prefix)
    pool_names = set(pd.read_csv(POOL_MANIFEST, usecols=["series"]).series.astype(str))
    selected["lineage_status"] = np.where(
        selected.name.astype(str).isin(pool_names),
        "PRIMARY_LINEAGE_CLEAN",
        "SEPARATE_LINEAGE_EXCLUDED",
    )
    primary = selected[selected.lineage_status.eq("PRIMARY_LINEAGE_CLEAN")]
    excluded = selected[selected.lineage_status.eq("SEPARATE_LINEAGE_EXCLUDED")]
    if len(primary) != 16 or len(excluded) != 1:
        raise RuntimeError("P-REF-A requires 16 primary lineage-clean groups and one separate group")
    # Copy perturbation RNG group indices remain tied to the original sorted 17-group roster.
    original_group_index = {
        str(row.group): int(index)
        for index, row in enumerate(selected.sort_values("group", kind="stable").itertuples())
    }
    selected["group_index"] = selected.group.astype(str).map(original_group_index)
    selected["fold"] = selected.name.astype(str).map(
        pd.read_csv(P4_INDEX, usecols=["series", "fold"], dtype={"series": str})
        .set_index("series")
        .fold.astype(int)
        .to_dict()
    )
    if selected.fold.isna().any():
        raise RuntimeError("P-REF selected UCR group lacks its frozen P4 fold")
    return selected, {
        "selected_groups": int(selected.group.nunique()),
        "primary_groups": int(primary.group.nunique()),
        "lineage_excluded_groups": int(excluded.group.nunique()),
        "primary_series": sorted(primary.name.astype(str)),
        "excluded_series": sorted(excluded.name.astype(str)),
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "fold_source_sha256": sha256_file(P4_INDEX),
    }


def _data_only(name: str) -> np.ndarray:
    path = lab.DATA / f"{name}.csv"
    values = pd.read_csv(path, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
    if values.ndim != 1 or len(values) < 1830 or not np.isfinite(values).all():
        raise RuntimeError(f"{name}: invalid data-only UCR train prefix")
    return values


def _purity_check(name: str) -> bool:
    path = P1_STORE / f"{name}.labels.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing registered DEV-A label vector: {path}")
    labels = np.asarray(np.load(path, mmap_mode="r"), dtype=np.uint8)
    if labels.ndim != 1 or len(labels) < PREF_LENGTH or not np.isin(labels, (0, 1)).all():
        raise RuntimeError(f"{name}: malformed DEV-A labels for P-REF purity check")
    return not bool(labels[:PREF_LENGTH].any())


def _unique_image_key(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).view(np.uint8)).hexdigest()


def _encode_unique_images(images: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    ordered = sorted(images)
    encoded: dict[str, np.ndarray] = {}
    new_forward_count = 0
    for begin in range(0, len(ordered), 64):
        keys = ordered[begin : begin + 64]
        batch = np.ascontiguousarray(np.stack([images[key] for key in keys]))
        cache_file = lab.CACHE / f"tok_{lab._sha(batch)[:24]}_12.npz"
        cache_miss = not cache_file.is_file()
        tokens = np.asarray(lab.tokens(batch, layers=(12,), tag="S5_P5_PREF_REAL_ENCODE")[12])
        if tokens.shape != (len(keys), 225, 896) or not np.isfinite(tokens).all():
            raise RuntimeError("P-REF encoder returned malformed layer-12 token tensors")
        if cache_miss:
            new_forward_count += len(keys)
        for key, value in zip(keys, tokens):
            encoded[key] = np.asarray(value, dtype=np.float32)
    return encoded, new_forward_count


def _render_probe_conditions(
    signal: np.ndarray, *, group_index: int
) -> tuple[
    dict[tuple[str, str, str], Any],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    int,
]:
    draw = lab.draw
    clean_images, clean_starts = render_clean_pcw_fit_windows(signal, draw)
    rendered = {}
    unique_images: dict[str, np.ndarray] = {}

    def add_image(image: np.ndarray) -> None:
        unique_images.setdefault(_unique_image_key(image), np.asarray(image))

    for image in clean_images:
        add_image(image)
    for shape in ("spike", "level", "frequency"):
        for arm in PREF_ARMS:
            modes = (
                ("perturbed",)
                if arm not in COPY_MODES["exact"]
                else ("perturbed", "exact")
            )
            for mode in modes:
                item = render_pref_arm(
                    signal,
                    arm=arm,
                    query_shape=shape,
                    group_index=group_index,
                    draw=draw,
                    copy_mode=mode,
                )
                rendered[(shape, arm, mode)] = item
                add_image(item.query_image)
                for image in item.reference_images:
                    add_image(image)
    encoded, forward_count = _encode_unique_images(unique_images)
    return rendered, encoded, clean_images, clean_starts, forward_count


def _model_receipt(arm: str, fold: int, seed: int) -> dict:
    checkpoint, receipt_path = _model_paths("oof", arm, fold, seed)
    if not checkpoint.is_file() or not receipt_path.is_file():
        raise RuntimeError(f"Missing OOF model for P-REF: {checkpoint}")
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt.get("status") != "PASS_TRAINED"
        or receipt.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or receipt.get("checkpoint_sha256") != sha256_file(checkpoint)
        or int(receipt.get("fold", -1)) != int(fold)
        or int(receipt.get("seed", -1)) != int(seed)
        or (
            arm in S1_AFFECTED_ARMS
            and receipt.get("s1_expert_input_fix") is not True
        )
    ):
        raise RuntimeError(f"P-REF OOF checkpoint receipt failed validation: {receipt_path}")
    return receipt


def _scaler_from_receipt(receipt: dict) -> RRFoldStandardizer | None:
    state = receipt.get("rr_standardizer")
    if state is None:
        return None
    scaler = RRFoldStandardizer(float(state.get("minimum_std", 1e-8)))
    for key, attribute in (
        ("mean", "mean_"),
        ("scale", "scale_"),
        ("constant", "constant_"),
        ("context_mean", "context_mean_"),
        ("context_scale", "context_scale_"),
        ("context_constant", "context_constant_"),
    ):
        values = np.asarray(
            state[key], dtype=bool if "constant" in key else np.float32
        )
        setattr(scaler, attribute, values)
    return scaler


def _load_oof_models(fold: int):
    models = {}
    receipts = {}
    for arm in LEARNED_ARMS:
        for seed in SEEDS:
            checkpoint, _ = _model_paths("oof", arm, fold, seed)
            receipt = _model_receipt(arm, fold, seed)
            model, training = _load_trained_model(
                checkpoint, arm=arm, seed=seed, fold=fold, device="cuda"
            )
            models[(arm, seed)] = model
            receipts[(arm, seed)] = {
                **receipt,
                "training_payload": training,
                "scaler": _scaler_from_receipt(receipt),
            }
    return models, receipts


def _hidden_mean(model: torch.nn.Module, means: np.ndarray) -> np.ndarray:
    if isinstance(model, APPPointModel):
        # APP has no sequence-hidden input; the shared feature bundle still
        # carries a fixed-width placeholder that its forward path ignores.
        return np.zeros(128, dtype=np.float32)
    if not hasattr(model, "encode_features"):
        raise RuntimeError(
            f"P-REF model {type(model).__name__} lacks encode_features"
        )
    total = torch.zeros(128, dtype=torch.float64, device="cuda")
    count = 0
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(means), 64):
            xb = torch.from_numpy(np.asarray(means[begin : begin + 64], dtype=np.float32)).cuda()
            hidden = model.encode_features(xb)
            total += hidden.double().sum(dim=(0, 1))
            count += int(hidden.shape[0] * hidden.shape[1])
    if not count:
        raise RuntimeError("P-REF clean tokens yield no hidden mean")
    return (total / count).float().cpu().numpy()


def _point_scores_from_grid(grid: np.ndarray) -> np.ndarray:
    values = np.asarray(grid, dtype=np.float32).reshape(1, 225)
    score = np.asarray(lab.readout(values, np.asarray([0]), WINDOW, WINDOW), dtype=np.float32)
    if score.shape != (WINDOW,) or not np.isfinite(score).all():
        raise RuntimeError("P-REF lab readout produced a malformed window score")
    return score


def _cross_e21_grids(
    query_tokens: np.ndarray,
    query_starts: np.ndarray,
    reference_tokens: np.ndarray,
    reference_starts: np.ndarray,
    *,
    device: str,
) -> dict[str, np.ndarray]:
    """E21 k3/x30 grids with an explicit reference set (no query leakage)."""
    q_starts = np.asarray(query_starts, dtype=np.int64)
    r_starts = np.asarray(reference_starts, dtype=np.int64)
    if len(q_starts) != len(query_tokens) or len(r_starts) != len(reference_tokens):
        raise ValueError("P-REF cross-grid tokens/starts differ in length")
    distances = pairwise_best_patch_distances(
        query_tokens,
        reference_tokens,
        device=device,
        batch_windows=2,
        clip=False,
    )
    allowed = np.abs(q_starts[:, None] - r_starts[None, :]) >= WINDOW
    k3 = np.full((len(q_starts), 225), np.inf, dtype=np.float32)
    x30 = np.zeros((len(q_starts), 225), dtype=np.float32)
    for index, mask in enumerate(allowed):
        count = int(mask.sum())
        if count == 0:
            continue
        ordered = np.sort(distances[index][:, mask], axis=-1, kind="stable")
        k3[index] = ordered[:, min(3, count) - 1]
        count30 = max(1, (3 * count + 9) // 10)
        x30[index] = np.mean(ordered[:, :count30], axis=-1, dtype=np.float32)
    return {"k3": k3, "x30": x30}


def _query_distance_diagnostics(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    *,
    query_start: int,
    reference_starts: np.ndarray,
    injected_slots: tuple[int, ...],
    device: str,
) -> dict:
    distances = pairwise_best_patch_distances(
        np.asarray(query_tokens, dtype=np.float32)[None, ...],
        np.asarray(reference_tokens, dtype=np.float32),
        device=device,
        batch_windows=1,
        clip=True,
    )[0]
    starts = np.asarray(reference_starts, dtype=np.int64)
    allowed = np.abs(starts - int(query_start)) >= WINDOW
    slots = np.flatnonzero(allowed)
    if len(slots) < 1:
        raise RuntimeError("P-REF query has no legal reference for distance diagnostics")
    values = distances[:, allowed]
    local_starts = starts[allowed]
    mean_by_slot = values.mean(axis=0, dtype=np.float64)
    nearest_local = int(np.lexsort((local_starts, mean_by_slot))[0])
    sorted_values = np.sort(values, axis=1, kind="stable")
    k3 = sorted_values[:, min(3, len(slots)) - 1]
    x30_count = max(1, (3 * len(slots) + 9) // 10)
    x30 = sorted_values[:, :x30_count].mean(axis=1, dtype=np.float64)
    td3_values = []
    for patch_index in range(values.shape[0]):
        order = np.lexsort((local_starts, values[patch_index]))
        chosen_starts = []
        chosen_distances = []
        for candidate in order:
            candidate_start = int(local_starts[candidate])
            if all(abs(candidate_start - start) >= WINDOW for start in chosen_starts):
                chosen_starts.append(candidate_start)
                chosen_distances.append(float(values[patch_index, candidate]))
                if len(chosen_distances) == 3:
                    break
        if not chosen_distances:
            raise RuntimeError("P-REF temporal de-duplication found no legal reference")
        td3_values.append(chosen_distances[-1])
    nearest_slot = int(slots[nearest_local])
    return {
        "nearest_reference_slot": nearest_slot,
        "nearest_reference_is_injected_copy": bool(nearest_slot in injected_slots),
        "raw_d3_mean": float(k3.mean()),
        "raw_d3_median": float(np.median(k3)),
        "raw_x30_mean": float(x30.mean()),
        "raw_x30_median": float(np.median(x30)),
        "td3_mean": float(np.mean(td3_values)),
        "td3_median": float(np.median(td3_values)),
        "reference_count": int(len(slots)),
    }


def _faithful_expert_population(
    grid: np.ndarray, population: list[int], query_index: int
) -> np.ndarray:
    score_rows = [_point_scores_from_grid(grid[index]) for index in population]
    stacked = np.stack(score_rows)
    low, high = float(stacked.min()), float(stacked.max())
    if not high > low:
        raise RuntimeError("P-REF faithful expert min-max scale is degenerate")
    scaled = np.clip((stacked - low) / (high - low), 1e-4, 1.0 - 1e-4)
    logits = np.log(scaled) - np.log1p(-scaled)
    return logits[population.index(query_index)].astype(np.float32)


def _features_for_condition(
    condition,
    encoded: dict[str, np.ndarray],
    clean_state,
    clean_rr_context: np.ndarray,
    clean_context: np.ndarray,
    clean_hidden_mean: np.ndarray,
    *,
    device: str = "cuda",
    anchor_only: bool = False,
) -> dict:
    reference_tokens = np.stack(
        [encoded[_unique_image_key(image)] for image in condition.reference_images]
    )
    if anchor_only:
        all_raw = reference_tokens.astype(np.float32)
        starts = REFERENCE_STARTS.copy()
    else:
        query_token = encoded[_unique_image_key(condition.query_image)]
        all_raw = np.concatenate((reference_tokens, query_token[None]), axis=0).astype(
            np.float32
        )
        starts = np.r_[REFERENCE_STARTS, QUERY_START].astype(np.int64)
    all_pcw = apply_pcw_transform(all_raw, clean_state)
    geometry = {"RAW": all_raw, "PCW": all_pcw}
    reference_geometry = {
        "RAW": reference_tokens,
        "PCW": apply_pcw_transform(reference_tokens, clean_state),
    }
    grid_by_geometry = {
        name: _cross_e21_grids(
            tokens,
            starts,
            reference_geometry[name],
            REFERENCE_STARTS,
            device=device,
        )
        for name, tokens in geometry.items()
    }
    n_windows = len(starts)
    rr = compute_rr_features(
        geometry
        if anchor_only
        else {
            "RAW": np.concatenate((reference_tokens, all_raw[-1:]), axis=0),
            "PCW": np.concatenate(
                (reference_geometry["PCW"], all_pcw[-1:]), axis=0
            ),
        },
        starts,
        PREF_LENGTH,
        device=device,
        batch_windows=2,
    )
    if not rr.valid[-1]:
        raise RuntimeError(f"{condition.arm}: P-REF query lacks legal RR references")
    anchor_slots = [
        index
        for index in range(22)
        if index not in ARM_SLOTS[condition.arm]
    ]
    if condition.arm == "E5":
        anchor_slots = list(range(22))
    if condition.arm == "A0":
        anchor_slots = list(range(22))
    q_candidates = sorted(
        anchor_slots if anchor_only else set(anchor_slots + [22])
    )
    feature_rows = {}
    raw_grids = {}
    for method in p4.ARMS:
        geometry_name = "RAW" if method.startswith("RAW") else "PCW"
        statistic = "k3" if method.endswith("k3") else "x30"
        raw_grids[method] = grid_by_geometry[geometry_name][statistic]

    for query_index in q_candidates:
        population = [query_index] + [
            slot for slot in anchor_slots if slot != query_index
        ]
        novelty_channels = []
        old_columns = []
        faithful_columns = []
        for method in p4.ARMS:
            grid = raw_grids[method]
            selected = np.asarray(grid[population], dtype=np.float32).reshape(
                len(population), 15, 15
            )
            novelty_channels.extend(
                (
                    _rank01(selected.mean(axis=1)),
                    _rank01(selected.max(axis=1)),
                )
            )
            maxima = selected.max(axis=1)
            old_rank_logits = p2.rank_logits_per_column(maxima)
            old_columns.append(old_rank_logits[0])
            faithful_columns.append(
                _faithful_expert_population(grid, population, query_index)
            )
        novelty = np.stack([channel[0] for channel in novelty_channels], axis=-1)
        old_expert = np.stack(old_columns, axis=-1)
        point_expert = np.stack(faithful_columns, axis=-1)
        feature_rows[query_index] = {
            "token": all_raw[query_index].reshape(15, 15, 896)
            .mean(axis=1)
            .astype(np.float32),
            "novelty": novelty.astype(np.float32),
            "point_expert": point_expert.astype(np.float32),
            "old_expert": old_expert.astype(np.float32),
            "rr": rr.features[query_index].astype(np.float32),
            "rr_valid": bool(rr.valid[query_index]),
            "td_k3_grid": rr.td_k3_grid[query_index].astype(np.float32),
            "lbo_k3_grid": rr.lbo_k3_grid[query_index].astype(np.float32),
            "query_grid": {
                method: np.asarray(raw_grids[method][query_index], dtype=np.float32)
                for method in p4.ARMS
            },
        }
    query_diagnostics = None
    if not anchor_only:
        query_diagnostics = _query_distance_diagnostics(
            geometry["PCW"][-1],
            reference_geometry["PCW"],
            query_start=QUERY_START,
            reference_starts=REFERENCE_STARTS,
            injected_slots=tuple(ARM_SLOTS[condition.arm]),
            device=device,
        )
    return {
        "feature_rows": feature_rows,
        "anchor_slots": anchor_slots,
        "common_anchor_slots": list(COMMON_ANCHOR_SLOTS),
        "rr_context": np.asarray(clean_rr_context, dtype=np.float32),
        "sequence_context": np.asarray(clean_context, dtype=np.float32),
        "clean_hidden_mean": np.asarray(clean_hidden_mean, dtype=np.float32),
        "rr_valid": rr.valid.copy(),
        "rr_reference_counts": rr.reference_counts.copy(),
        "rr_features": rr.features.copy(),
        "rr_feature_names": rr.feature_names,
        "n_windows": n_windows,
        "anchor_only": bool(anchor_only),
        "query_distance_diagnostics": query_diagnostics,
    }


def _score_candidate_batch(
    model: torch.nn.Module,
    arm: str,
    seed: int,
    fold: int,
    condition_features: dict,
    *,
    scaler: RRFoldStandardizer | None,
    sequence_index: int,
    candidate_indices: list[int],
    rr_override: np.ndarray | None = None,
) -> dict[int, dict]:
    rows = condition_features["feature_rows"]
    tokens = np.stack([rows[index]["token"] for index in candidate_indices])
    novelty = np.stack([rows[index]["novelty"] for index in candidate_indices])
    point_experts = np.stack([rows[index]["point_expert"] for index in candidate_indices])
    old_experts = np.stack([rows[index]["old_expert"] for index in candidate_indices])
    seq_stats = np.repeat(
        condition_features["sequence_context"][None, :], len(candidate_indices), axis=0
    )
    hidden = np.repeat(
        condition_features["clean_hidden_mean"][None, :],
        len(candidate_indices),
        axis=0,
    )
    if scaler is None:
        rr_input = np.stack([rows[index]["rr"] for index in candidate_indices])
        rr_context = np.repeat(
            condition_features["rr_context"][None, :],
            len(candidate_indices),
            axis=0,
        )
    else:
        scaler_input = (
            condition_features["rr_features"]
            if rr_override is None
            else np.asarray(rr_override, dtype=np.float32)
        )
        transformed, rr_context_one = scaler.transform(
            scaler_input,
            condition_features["rr_valid"],
            condition_features["rr_context"],
        )
        if arm == "RR-shuffle":
            shuffled, _ = shuffle_rr_windows(
                transformed,
                condition_features["rr_valid"],
                sequence_index,
            )
            transformed = shuffled.numpy()
        rr_input = np.stack([transformed[index] for index in candidate_indices])
        rr_context = np.repeat(
            np.asarray(rr_context_one, dtype=np.float32)[None, :],
            len(candidate_indices),
            axis=0,
        )
    with torch.no_grad():
        xb = torch.from_numpy(tokens.astype(np.float32)).cuda()
        if arm == "APP":
            logits = model(xb)
            details = None
        elif arm == "EGR-old":
            eb = np.repeat(old_experts, COL_POINTS, axis=1)
            nb = torch.from_numpy(novelty.astype(np.float32)).cuda()
            eb_t = torch.from_numpy(eb.astype(np.float32)).cuda()
            sb = torch.from_numpy(seq_stats.astype(np.float32)).cuda()
            hb = torch.from_numpy(hidden.astype(np.float32)).cuda()
            logits, gates = model(xb, nb, eb_t, sb, hb, return_gate=True)
            details = _egr_old_details(model, xb, nb, eb_t, sb, hb, gates)
        else:
            if point_experts.shape != (len(tokens), WINDOW, 4):
                raise RuntimeError(
                    f"{arm}: query point experts must be [batch,240,4], got "
                    f"{point_experts.shape}"
                )
            eb = np.repeat(old_experts, COL_POINTS, axis=1)
            if eb.shape != (len(tokens), WINDOW, 4):
                raise RuntimeError(
                    f"{arm}: P2 old expert inputs must expand to [batch,240,4]"
                )
            nb = torch.from_numpy(novelty.astype(np.float32)).cuda()
            eb_t = torch.from_numpy(eb.astype(np.float32)).cuda()
            sb = torch.from_numpy(seq_stats.astype(np.float32)).cuda()
            hb = torch.from_numpy(hidden.astype(np.float32)).cuda()
            rr_t = torch.from_numpy(rr_input.astype(np.float32)).cuda()
            rc_t = torch.from_numpy(rr_context.astype(np.float32)).cuda()
            details = model(
                xb,
                nb,
                eb_t,
                sb,
                hb,
                rr_t,
                rc_t,
                return_details=True,
            )
            logits = details["point_logits"]
        probabilities = torch.sigmoid(logits).float().cpu().numpy()
        output = {}
        for batch_index, query_index in enumerate(candidate_indices):
            item = {
                "point_score": probabilities[batch_index].astype(np.float32),
                "zone_mean": float(probabilities[batch_index, ZONE].mean()),
            }
            if details is not None:
                item.update(
                    {
                        "gate_weights": details["gate_weights"][
                            batch_index
                        ].float().cpu().numpy(),
                        "gate_entropy": details["gate_entropy_by_column"][
                            batch_index
                        ].float().cpu().numpy(),
                        "expert_logits": details["expert_logits_by_column"][
                            batch_index
                        ].float().cpu().numpy(),
                        "weighted_logit_contributions": details[
                            "weighted_logit_contributions"
                        ][batch_index].float().cpu().numpy(),
                    }
                )
            output[query_index] = item
    return output


def _score_p4_baselines(condition_features: dict, candidate_indices: list[int]) -> dict:
    result = {}
    for method in p4.ARMS:
        for query_index in candidate_indices:
            points = _point_scores_from_grid(
                condition_features["feature_rows"][query_index]["query_grid"][method]
            )
            result.setdefault(method, {})[query_index] = {
                "point_score": points,
                "zone_mean": float(points[ZONE].mean()),
            }
    for query_index in candidate_indices:
        feature = condition_features["feature_rows"][query_index]
        for method, key in (("TD-k3", "td_k3_grid"), ("LBO-k3", "lbo_k3_grid")):
            points = readout_nonlearning_grid(
                np.asarray(feature[key], dtype=np.float32).reshape(1, 225),
                [0],
                WINDOW,
                lab,
            )
            result.setdefault(method, {})[query_index] = {
                "point_score": points,
                "zone_mean": float(points[ZONE].mean()),
            }
    for query_index in candidate_indices:
        raw = result["RAW_x30"][query_index]["point_score"]
        pcw = result["PCW_x30"][query_index]["point_score"]
        points = fuse2(raw, pcw)
        result.setdefault("FUSE2", {})[query_index] = {
            "point_score": points,
            "zone_mean": float(points[ZONE].mean()),
        }
    return result


def _score_learned_bundle(
    feature_bundle: dict,
    *,
    models: dict,
    receipts: dict,
    hidden_means: dict,
    fold: int,
    sequence_index: int,
    candidate_indices: list[int],
) -> tuple[dict[str, dict[int, dict]], list[dict]]:
    model_outputs: dict[str, dict[int, dict]] = {}
    gate_rows = []
    for arm_name in LEARNED_ARMS:
        seed_outputs = []
        for seed in SEEDS:
            model_key = (arm_name, seed)
            feature_bundle["clean_hidden_mean"] = hidden_means[model_key]
            scored = _score_candidate_batch(
                models[model_key],
                arm_name,
                seed,
                fold,
                feature_bundle,
                scaler=(
                    receipts[model_key]["scaler"]
                    if arm_name not in ("EGR-old", "APP")
                    else None
                ),
                sequence_index=sequence_index,
                candidate_indices=candidate_indices,
            )
            seed_outputs.append(scored)
        combined = {}
        for candidate in candidate_indices:
            score = np.mean(
                np.stack(
                    [output[candidate]["point_score"] for output in seed_outputs]
                ),
                axis=0,
                dtype=np.float64,
            ).astype(np.float32)
            combined[candidate] = {
                "point_score": score,
                "zone_mean": float(score[ZONE].mean()),
            }
            if arm_name != "APP":
                for key_name in (
                    "gate_weights",
                    "gate_entropy",
                    "expert_logits",
                    "weighted_logit_contributions",
                ):
                    combined[candidate][key_name] = np.mean(
                        np.stack(
                            [out[candidate][key_name] for out in seed_outputs]
                        ),
                        axis=0,
                        dtype=np.float64,
                    ).astype(np.float32)
                if candidate == 22:
                    gate_rows.append(
                        {
                            "learned_arm": arm_name,
                            "gate_weights_by_column": combined[candidate][
                                "gate_weights"
                            ].tolist(),
                            "gate_entropy_by_column": combined[candidate][
                                "gate_entropy"
                            ].tolist(),
                            "expert_logits_by_column": combined[candidate][
                                "expert_logits"
                            ].tolist(),
                            "weighted_logit_contributions_by_column": combined[
                                candidate
                            ]["weighted_logit_contributions"].tolist(),
                        }
                    )
        model_outputs[arm_name] = combined
    return model_outputs, gate_rows


def _pct_rows(
    condition_features: dict,
    candidate_outputs: dict[str, dict[int, dict]],
    p4_outputs: dict[str, dict[int, dict]],
    *,
    arm: str,
    shape: str,
    copy_mode: str,
    group: str,
    group_status: str,
) -> tuple[list[dict], dict[str, dict]]:
    anchor_slots = condition_features["anchor_slots"]
    common = list(COMMON_ANCHOR_SLOTS)
    method_outputs = {**p4_outputs, **candidate_outputs}
    rows = []
    iqr_calibration = {}
    for method, queries in method_outputs.items():
        query_value = float(queries[22]["zone_mean"])
        arm_anchor_scores = np.asarray(
            [queries[index]["zone_mean"] for index in anchor_slots],
            dtype=np.float64,
        )
        common_scores = np.asarray(
            [queries[index]["zone_mean"] for index in common],
            dtype=np.float64,
        )
        rows.append(
            {
                "group": group,
                "group_status": group_status,
                "shape": shape,
                "arm": arm,
                "copy_mode": copy_mode,
                "method": method,
                "query_zone_mean": query_value,
                "anchor_count_arm": int(len(arm_anchor_scores)),
                "anchor_count_common": int(len(common_scores)),
                "pct_arm_anchors_secondary": _midrank_percentile(
                    query_value, arm_anchor_scores
                ),
                "pct_common_anchors_secondary": _midrank_percentile(
                    query_value, common_scores
                ),
            }
        )
        iqr_calibration[method] = {
            "arm_anchor_scores": arm_anchor_scores.tolist(),
            "common_anchor_scores": common_scores.tolist(),
        }
    return rows, iqr_calibration


def _prepare_clean_context(
    clean_images: np.ndarray,
    clean_starts: np.ndarray,
    encoded: dict[str, np.ndarray],
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    clean_tokens = np.stack(
        [encoded[_unique_image_key(image)] for image in clean_images]
    ).astype(np.float32)
    state = clean_pcw_state(clean_tokens)
    geometry = {
        "RAW": clean_tokens,
        "PCW": apply_pcw_transform(clean_tokens, state),
    }
    clean_grids = {
        key: e21_k3_x30_grids(values, clean_starts, device="cuda", batch_windows=2)
        for key, values in geometry.items()
    }
    grid_maxima = []
    for arm in p4.ARMS:
        g = clean_grids["RAW" if arm.startswith("RAW") else "PCW"]
        grid_maxima.append(g["k3" if arm.endswith("k3") else "x30"].max(axis=1))
    context = p2.grid_context_stats(grid_maxima)
    rr_clean = compute_rr_features(
        geometry, clean_starts, PREF_LENGTH, device="cuda", batch_windows=2
    )
    means = (
        clean_tokens.reshape(len(clean_tokens), 15, 15, 896)
        .mean(axis=2)
        .astype(np.float32)
    )
    return state, context, rr_clean.sequence_context, clean_tokens, means


def _calibration_and_z(
    records: list[dict], *, primary_groups: set[str]
) -> tuple[pd.DataFrame, dict]:
    frame = pd.DataFrame(records)
    primary = frame[frame.group_status.eq("PRIMARY_LINEAGE_CLEAN")].copy()
    excluded = frame[frame.group_status.eq("SEPARATE_LINEAGE_EXCLUDED")].copy()
    key = ["group", "shape", "copy_mode", "method"]
    a_queries = primary[primary.arm.eq("A")].set_index(key)["query_zone_mean"]
    # A-arm common anchors are calibrated once for each group/method, then reused
    # for all three injected query shapes and all intervention arms.
    calibration = {}
    for group in sorted(primary_groups):
        for method in (*p4.ARMS, *LEARNED_ARMS):
            group_rows = primary[
                primary.group.eq(group)
                & primary.arm.eq("A")
                & primary.method.eq(method)
                & primary.copy_mode.eq("perturbed")
            ]
            # The A condition is shape-invariant in its reference/query content
            # only for anchor queries; retain the three shape-specific query baselines.
            anchor_scores = np.asarray(
                group_rows.iloc[0].get(f"_anchor_common_{method}", []),
                dtype=np.float64,
            )
            if not len(anchor_scores):
                continue
            calibration[(group, method)] = {
                "anchor_scores": anchor_scores.tolist(),
                "iqr": _iqr(anchor_scores),
            }

    z_rows = []
    for _, row in primary.iterrows():
        method = str(row["method"])
        group = str(row["group"])
        a_row = primary[
            primary.group.eq(group)
            & primary.shape.eq(row["shape"])
            & primary.arm.eq("A")
            & primary.copy_mode.eq("perturbed")
            & primary.method.eq(method)
        ]
        if len(a_row) != 1:
            raise RuntimeError("P-REF A query calibration row is missing or duplicated")
        # The fixed A-anchor calibration comes from a separate anchor pass and is
        # merged into each row before z conversion.
        iqr_value = float(row["a_anchor_iqr"])
        z = (float(row["query_zone_mean"]) - float(a_row.iloc[0]["query_zone_mean"])) / iqr_value
        z_rows.append(
            {
                **row.to_dict(),
                "z": float(z),
                "a_query_zone_mean": float(a_row.iloc[0]["query_zone_mean"]),
            }
        )
    for _, row in excluded.iterrows():
        method = str(row["method"])
        a_row = excluded[
            excluded.group.eq(row["group"])
            & excluded.shape.eq(row["shape"])
            & excluded.arm.eq("A")
            & excluded.copy_mode.eq("perturbed")
            & excluded.method.eq(method)
        ]
        if len(a_row) != 1:
            continue
        z_rows.append(
            {
                **row.to_dict(),
                "z": (
                    float(row["query_zone_mean"])
                    - float(a_row.iloc[0]["query_zone_mean"])
                )
                / float(row["a_anchor_iqr"]),
                "a_query_zone_mean": float(a_row.iloc[0]["query_zone_mean"]),
            }
        )
    return pd.DataFrame(z_rows), calibration


def _bootstrap_group(frame: pd.DataFrame, value: str) -> dict:
    grouped = frame.groupby("group", sort=True)[value].mean()
    values = grouped.to_numpy(dtype=np.float64)
    if len(values) != 16 or not np.isfinite(values).all():
        raise RuntimeError("P-REF primary bootstrap must use exactly 16 finite groups")
    rng = np.random.default_rng(PREF_BOOTSTRAP_SEED)
    draws = values[
        rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    ].mean(axis=1)
    return {
        "n_groups": int(len(values)),
        "difference": float(values.mean()),
        "ci_low_2_5": float(np.percentile(draws, 2.5)),
        "ci_high_97_5": float(np.percentile(draws, 97.5)),
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": PREF_BOOTSTRAP_SEED,
        "group_values": grouped.to_dict(),
    }


def _contrast_z(
    zframe: pd.DataFrame,
    *,
    method: str,
    arm_left: str,
    arm_right: str,
    copy_mode: str = "perturbed",
) -> dict:
    subset = zframe[
        zframe.group_status.eq("PRIMARY_LINEAGE_CLEAN")
        & zframe.method.eq(method)
        & zframe.copy_mode.eq(copy_mode)
        & zframe.arm.isin([arm_left, arm_right])
    ]
    pivot = subset.pivot_table(
        index=["group", "shape"], columns="arm", values="z", aggfunc="first"
    )
    if arm_left not in pivot or arm_right not in pivot:
        raise RuntimeError(f"P-REF z contrast lacks {arm_left}/{arm_right}/{method}")
    differences = (pivot[arm_left] - pivot[arm_right]).rename("difference").reset_index()
    group_means = differences.groupby("group", sort=True).difference.mean().reset_index()
    return {
        "method": method,
        "contrast": f"z({arm_left})-z({arm_right})",
        **_bootstrap_group(group_means, "difference"),
    }


def _build_probe_for_group(
    row: pd.Series,
    *,
    group_status: str,
    models: dict,
    receipts: dict,
    sequence_index: int,
) -> tuple[list[dict], list[dict], list[dict], int]:
    name = str(row["name"])
    pure = _purity_check(name)
    if not pure:
        return [], [], [], 0
    signal = _data_only(name)
    rendered, encoded, clean_images, clean_starts, forward_count = _render_probe_conditions(
        signal, group_index=int(row["group_index"])
    )
    state, context, rr_context, clean_tokens, clean_means = _prepare_clean_context(
        clean_images, clean_starts, encoded
    )

    # Compute clean-segment hidden context once for each fitted fold/seed/arm.
    hidden_means = {
        key: _hidden_mean(model, clean_means)
        for key, model in models.items()
    }
    condition_features = {}
    outputs = []
    gate_rows = []
    raw_rows = []
    a_anchor_cache: dict[str, dict[int, dict]] | None = None
    for key, condition in sorted(rendered.items()):
        shape, arm, mode = key
        feature_bundle = _features_for_condition(
            condition,
            encoded,
            state,
            rr_context,
            context,
            hidden_means[(LEARNED_ARMS[0], SEEDS[0])],
        )
        condition_features[key] = feature_bundle
        anchors = feature_bundle["anchor_slots"]
        candidates = [22]
        p4_outputs = _score_p4_baselines(feature_bundle, candidates)
        model_outputs, query_gate_rows = _score_learned_bundle(
            feature_bundle,
            models=models,
            receipts=receipts,
            hidden_means=hidden_means,
            fold=int(row["fold"]),
            sequence_index=sequence_index,
            candidate_indices=candidates,
        )
        for gate in query_gate_rows:
            gate_rows.append(
                {
                    "group": str(row["group"]),
                    "group_status": group_status,
                    "series": name,
                    "shape": shape,
                    "arm": arm,
                    "copy_mode": mode,
                    **gate,
                }
            )

        # Score each arm's clean reference anchors with that arm's fixed
        # reference set.  A-arm calibration is computed once and then reused
        # for every query shape; it never sees an intervention query.
        if arm == "A" and mode == "perturbed" and a_anchor_cache is not None:
            anchor_outputs = a_anchor_cache
        else:
            anchor_bundle = _features_for_condition(
                condition,
                encoded,
                state,
                rr_context,
                context,
                hidden_means[(LEARNED_ARMS[0], SEEDS[0])],
                anchor_only=True,
            )
            anchor_indices = list(anchor_bundle["anchor_slots"])
            anchor_outputs = _score_p4_baselines(anchor_bundle, anchor_indices)
            learned_anchor_outputs, _ = _score_learned_bundle(
                anchor_bundle,
                models=models,
                receipts=receipts,
                hidden_means=hidden_means,
                fold=int(row["fold"]),
                sequence_index=sequence_index,
                candidate_indices=anchor_indices,
            )
            anchor_outputs.update(learned_anchor_outputs)
            if arm == "A" and mode == "perturbed":
                a_anchor_cache = anchor_outputs

        point_methods = {**p4_outputs, **model_outputs}
        proxy_scaler = receipts[("EGR-RR", SEEDS[0])]["scaler"]
        standardized_rr, _standardized_rr_context = proxy_scaler.transform(
            feature_bundle["rr_features"],
            feature_bundle["rr_valid"],
            feature_bundle["rr_context"],
        )
        standardized_query = np.asarray(standardized_rr[22], dtype=np.float32)
        if standardized_query.shape != (N_COLS, 40) or not np.isfinite(
            standardized_query
        ).all():
            raise RuntimeError("P-REF standardized query RR features must be [15,40]")
        for method, per_candidate in point_methods.items():
            query_score = float(per_candidate[22]["zone_mean"])
            anchor_scores = np.asarray(
                [anchor_outputs[method][slot]["zone_mean"] for slot in anchors],
                dtype=np.float64,
            )
            common_scores = np.asarray(
                [
                    anchor_outputs[method][slot]["zone_mean"]
                    for slot in COMMON_ANCHOR_SLOTS
                ],
                dtype=np.float64,
            )
            raw_k3 = np.asarray(
                feature_bundle["feature_rows"][22]["query_grid"]["PCW_k3"],
                dtype=np.float32,
            )
            raw_x30 = np.asarray(
                feature_bundle["feature_rows"][22]["query_grid"]["PCW_x30"],
                dtype=np.float32,
            )
            raw_raw_k3 = np.asarray(
                feature_bundle["feature_rows"][22]["query_grid"]["RAW_k3"],
                dtype=np.float32,
            )
            raw_raw_x30 = np.asarray(
                feature_bundle["feature_rows"][22]["query_grid"]["RAW_x30"],
                dtype=np.float32,
            )
            raw_rows.append(
                {
                    "group": str(row["group"]),
                    "group_status": group_status,
                    "series": name,
                    "shape": shape,
                    "arm": arm,
                    "copy_mode": mode,
                    "method": method,
                    "query_zone_mean": query_score,
                    "pcw_d3_mean": float(raw_k3.mean()),
                    "pcw_d3_median": float(np.median(raw_k3)),
                    "pcw_d3_p90": float(np.quantile(raw_k3, 0.90)),
                    "pcw_x30_mean": float(raw_x30.mean()),
                    "pcw_x30_median": float(np.median(raw_x30)),
                    "pcw_x30_p90": float(np.quantile(raw_x30, 0.90)),
                    "raw_d3_mean": float(raw_raw_k3.mean()),
                    "raw_d3_median": float(np.median(raw_raw_k3)),
                    "raw_d3_p90": float(np.quantile(raw_raw_k3, 0.90)),
                    "raw_x30_mean": float(raw_raw_x30.mean()),
                    "raw_x30_median": float(np.median(raw_raw_x30)),
                    "raw_x30_p90": float(np.quantile(raw_raw_x30, 0.90)),
                    "rr_query_features": feature_bundle["feature_rows"][22]["rr"].tolist(),
                    "rr_query_features_standardized": standardized_query.reshape(-1).tolist(),
                    "rr_reference_count": int(
                        feature_bundle["rr_reference_counts"][22]
                    ),
                    "nearest_reference_slot": int(
                        feature_bundle["query_distance_diagnostics"][
                            "nearest_reference_slot"
                        ]
                    ),
                    "nearest_reference_is_injected_copy": bool(
                        feature_bundle["query_distance_diagnostics"][
                            "nearest_reference_is_injected_copy"
                        ]
                    ),
                    "pcw_td3_mean": float(
                        feature_bundle["query_distance_diagnostics"]["td3_mean"]
                    ),
                    "pcw_td3_median": float(
                        feature_bundle["query_distance_diagnostics"]["td3_median"]
                    ),
                    "pct_arm_anchors_secondary": _midrank_percentile(
                        query_score, anchor_scores
                    ),
                    "pct_common_anchors_secondary": _midrank_percentile(
                        query_score, common_scores
                    ),
                    "a_common_anchor_scores": (
                        common_scores.tolist() if arm == "A" else []
                    ),
                }
            )
            outputs.append(
                {
                    "group": str(row["group"]),
                    "group_status": group_status,
                    "series": name,
                    "shape": shape,
                    "arm": arm,
                    "copy_mode": mode,
                    "method": method,
                    "query_zone_mean": query_score,
                    "pct_arm_anchors_secondary": _midrank_percentile(
                        query_score, anchor_scores
                    ),
                    "pct_common_anchors_secondary": _midrank_percentile(
                        query_score, common_scores
                    ),
                    "a_common_anchor_scores": (
                        common_scores.tolist() if arm == "A" else []
                    ),
                }
            )

        # Fixed-input RR gate counterfactual: preserve the A-query token,
        # novelty, expert logits and clean sequence contexts; replace only RR.
        if arm in ("F5", "C5") and mode == "perturbed":
            a_key = (shape, "A", "perturbed")
            a_bundle = condition_features.get(a_key)
            if a_bundle is None:
                continue
            a_candidate = a_bundle["feature_rows"][22]
            replacement = feature_bundle["rr_features"].copy()
            replacement[22] = feature_bundle["feature_rows"][22]["rr"]
            for seed in SEEDS:
                model = models[("EGR-RR", seed)]
                receipt = receipts[("EGR-RR", seed)]
                scaler = receipt["scaler"]
                base_bundle = {
                    **a_bundle,
                    "feature_rows": {**a_bundle["feature_rows"]},
                    "rr_features": a_bundle["rr_features"].copy(),
                }
                base_bundle["clean_hidden_mean"] = hidden_means[("EGR-RR", seed)]
                baseline_rr = base_bundle["rr_features"].copy()
                baseline_rr[22] = a_candidate["rr"]
                changed_rr = baseline_rr.copy()
                changed_rr[22] = feature_bundle["feature_rows"][22]["rr"]
                base_output = _score_candidate_batch(
                    model,
                    "EGR-RR",
                    seed,
                    int(row["fold"]),
                    base_bundle,
                    scaler=scaler,
                    sequence_index=sequence_index,
                    candidate_indices=[22],
                    rr_override=baseline_rr,
                )[22]
                swapped_output = _score_candidate_batch(
                    model,
                    "EGR-RR",
                    seed,
                    int(row["fold"]),
                    base_bundle,
                    scaler=scaler,
                    sequence_index=sequence_index,
                    candidate_indices=[22],
                    rr_override=changed_rr,
                )[22]
                gate_rows.append(
                    {
                        "group": str(row["group"]),
                        "group_status": group_status,
                        "series": name,
                        "shape": shape,
                        "arm": f"COUNTERFACTUAL_RR_{arm}",
                        "copy_mode": mode,
                        "learned_arm": "EGR-RR",
                        "seed": int(seed),
                        "A_query_zone_mean": float(base_output["zone_mean"]),
                        "swapped_query_zone_mean": float(swapped_output["zone_mean"]),
                        "zone_mean_change": float(
                            swapped_output["zone_mean"] - base_output["zone_mean"]
                        ),
                        "A_gate_weights_by_column": base_output["gate_weights"].tolist(),
                        "swapped_gate_weights_by_column": swapped_output["gate_weights"].tolist(),
                        "gate_weights_change_by_column": (
                            swapped_output["gate_weights"] - base_output["gate_weights"]
                        ).tolist(),
                    }
                )
    del clean_tokens, clean_means, encoded, rendered
    gc.collect()
    torch.cuda.empty_cache()
    return outputs, gate_rows, raw_rows, forward_count


def run_pref_real(run_id: str | None = None) -> dict:
    global PREF_ROOT
    summary_path = P5_RESULTS / "p_ref_a_evaluation.json"
    run_id = run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in run_id):
        raise ValueError("P-REF run id may contain only letters, digits, dot, dash, and underscore")
    if summary_path.exists():
        return _recover_completed_pref(summary_path, run_id)
    gpu = _require_probe_gpu()
    PREF_ROOT = PREF_RUNS_ROOT / run_id
    started = time.perf_counter()
    event_start = torch.cuda.Event(enable_timing=True)
    event_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(0)
    event_start.record()
    PREF_RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    PREF_ROOT.mkdir(parents=True, exist_ok=True)
    group_output_root = PREF_ROOT / "groups"
    group_output_root.mkdir(parents=True, exist_ok=True)
    probe_code_sha256 = _pref_code_fingerprint()
    run_manifest_path = PREF_ROOT / "run_manifest.json"
    if run_manifest_path.is_file():
        run_manifest = json.loads(run_manifest_path.read_text())
        if (
            run_manifest.get("status") != "PREF_RUN_IN_PROGRESS"
            or run_manifest.get("run_id") != run_id
            or run_manifest.get("lineage_manifest_sha256") != LINEAGE_SHA256
            or run_manifest.get("probe_code_sha256") != probe_code_sha256
        ):
            raise RuntimeError("P-REF resume manifest does not match this code/scope")
    else:
        if any(group_output_root.iterdir()):
            raise RuntimeError("P-REF group artifacts exist without a matching run manifest")
        run_manifest = {
            "status": "PREF_RUN_IN_PROGRESS",
            "run_id": run_id,
            "lineage_manifest_sha256": LINEAGE_SHA256,
            "probe_code_sha256": probe_code_sha256,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(run_manifest_path, run_manifest)
    lab.CACHE = HOME / "core2612/S4_MAIN/lab_remote/cache"
    _pool, _pool_audit = load_pool()
    groups, group_audit = _load_probe_groups()
    primary_names = set(group_audit["primary_series"])
    selected_rows = groups[groups.name.astype(str).isin(primary_names) | groups.lineage_status.eq("SEPARATE_LINEAGE_EXCLUDED")]
    pure_rows = []
    impure = []
    for _, row in selected_rows.iterrows():
        (pure_rows if _purity_check(str(row["name"])) else impure).append(row)
    if not pure_rows:
        raise RuntimeError("P-REF purity screen left no usable UCR groups")

    primary_groups = set(
        groups.loc[
            groups.lineage_status.eq("PRIMARY_LINEAGE_CLEAN")
            & groups.name.astype(str).isin({str(row["name"]) for row in pure_rows}),
            "group",
        ].astype(str)
    )
    if not primary_groups:
        raise RuntimeError("P-REF purity screen left no lineage-clean primary groups")
    output_rows = []
    gate_rows = []
    raw_rows = []
    encoded_forwards = 0
    forwards_this_invocation = 0
    group_wall_seconds_total = 0.0
    group_gpu_seconds_total = 0.0
    group_gpu_seconds_this_invocation = 0.0
    for fold in sorted({int(row["fold"]) for row in pure_rows}):
        fold_rows = [
            row for row in pure_rows if int(row["fold"]) == fold
        ]
        model_receipt_identities = {}
        for arm in LEARNED_ARMS:
            for seed in SEEDS:
                model_receipt = _model_receipt(arm, fold, seed)
                model_receipt_identities[f"{arm}/{seed}"] = {
                    "checkpoint_sha256": model_receipt["checkpoint_sha256"],
                    "receipt_sha256": sha256_file(
                        _model_paths("oof", arm, fold, seed)[1]
                    ),
                }
        model_receipts_sha256 = hashlib.sha256(
            json.dumps(
                model_receipt_identities, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        pending_rows = []
        for row in fold_rows:
            key = hashlib.sha256(str(row["group"]).encode("utf-8")).hexdigest()[:20]
            chunk_path = group_output_root / f"{key}.json"
            if not chunk_path.is_file():
                pending_rows.append((row, chunk_path))
                continue
            chunk = json.loads(chunk_path.read_text())
            if (
                chunk.get("status") != "PASS_PREF_GROUP"
                or chunk.get("group") != str(row["group"])
                or chunk.get("series") != str(row["name"])
                or chunk.get("fold") != fold
                or chunk.get("group_index") != int(row["group_index"])
                or chunk.get("group_status") != str(row["lineage_status"])
                or chunk.get("lineage_manifest_sha256") != LINEAGE_SHA256
                or chunk.get("probe_code_sha256") != probe_code_sha256
                or chunk.get("model_receipts_sha256") != model_receipts_sha256
            ):
                raise RuntimeError(f"P-REF group resume receipt mismatch: {chunk_path}")
            output_rows.extend(chunk["outputs"])
            gate_rows.extend(chunk["gates"])
            raw_rows.extend(chunk["raw"])
            encoded_forwards += int(chunk["new_encoder_forwards"])
            group_wall_seconds_total += float(chunk.get("wall_seconds", 0.0))
            group_gpu_seconds_total += float(chunk.get("gpu_seconds", 0.0))
        models, receipts = _load_oof_models(fold) if pending_rows else ({}, {})
        for row, chunk_path in pending_rows:
            name = str(row["name"])
            group_status = str(row["lineage_status"])
            # P-REF has one series per source group; its group-roster position
            # is the stable sequence index for the frozen RR-shuffle rule.
            index = int(row["group_index"])
            group_started = time.perf_counter()
            group_event_start = torch.cuda.Event(enable_timing=True)
            group_event_end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(0)
            group_event_start.record()
            outputs, gates, raw, forwards = _build_probe_for_group(
                row,
                group_status=group_status,
                models=models,
                receipts=receipts,
                sequence_index=index,
            )
            group_event_end.record()
            torch.cuda.synchronize(0)
            group_gpu_seconds = float(
                group_event_start.elapsed_time(group_event_end) / 1000.0
            )
            group_wall_seconds = float(time.perf_counter() - group_started)
            chunk = {
                "status": "PASS_PREF_GROUP",
                "group": str(row["group"]),
                "series": name,
                "fold": int(fold),
                "group_index": int(row["group_index"]),
                "group_status": group_status,
                "lineage_manifest_sha256": LINEAGE_SHA256,
                "probe_code_sha256": probe_code_sha256,
                "model_receipts_sha256": model_receipts_sha256,
                "outputs": outputs,
                "gates": gates,
                "raw": raw,
                "new_encoder_forwards": int(forwards),
                "gpu_seconds": group_gpu_seconds,
                "wall_seconds": group_wall_seconds,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            write_json(chunk_path, chunk)
            output_rows.extend(outputs)
            gate_rows.extend(gates)
            raw_rows.extend(raw)
            encoded_forwards += forwards
            forwards_this_invocation += forwards
            group_gpu_seconds_total += group_gpu_seconds
            group_gpu_seconds_this_invocation += group_gpu_seconds
            group_wall_seconds_total += group_wall_seconds
            print(
                f"P-REF real group {row['group_index']} completed; lineage={group_status}",
                flush=True,
            )
            if _host_available_gib() < 20:
                raise RuntimeError("Host available memory fell below 20 GiB during P-REF")
        for model in models.values():
            del model
        gc.collect()
        torch.cuda.empty_cache()

    output_frame = pd.DataFrame(output_rows)
    raw_frame = pd.DataFrame(raw_rows)
    if output_frame.empty or raw_frame.empty:
        raise RuntimeError("P-REF scoring produced no outputs")
    output_frame.to_csv(PREF_ROOT / "p_ref_query_anchor_scores.csv", index=False)
    raw_frame.to_csv(PREF_ROOT / "p_ref_raw_distances_and_rr.csv", index=False)
    with (PREF_ROOT / "p_ref_gate_counterfactuals.jsonl").open("w") as stream:
        for row in gate_rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    if not PREF_TIMING_EVIDENCE.is_file():
        raise RuntimeError(
            f"Historical P-REF timing evidence is required: {PREF_TIMING_EVIDENCE}"
        )
    timing_evidence = json.loads(PREF_TIMING_EVIDENCE.read_text())
    expected_timing_commits = {"E1-E": "fffcaed", "E1-F": "d843383"}
    if (
        timing_evidence.get("status") != "PASS_HISTORICAL_ARTIFACT_INVENTORY"
        or timing_evidence.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or timing_evidence.get("recorded_before_p5_evaluation") is not True
        or set(timing_evidence.get("checkpoints", {})) != set(expected_timing_commits)
    ):
        raise RuntimeError("P-REF historical timing evidence is not verified")
    timing_record = {}
    evidence_sha256 = sha256_file(PREF_TIMING_EVIDENCE)
    for checkpoint, expected_commit in expected_timing_commits.items():
        item = timing_evidence["checkpoints"][checkpoint]
        if (
            item.get("commit") != expected_commit
            or not isinstance(
                item.get("p_ref_scores_already_computed_at_receipt"), bool
            )
            or not item.get("evidence")
        ):
            raise RuntimeError(f"P-REF timing evidence is malformed: {checkpoint}")
        timing_record[checkpoint] = {
            **item,
            "evidence_path": str(PREF_TIMING_EVIDENCE),
            "evidence_sha256": evidence_sha256,
        }
    pref_report, scale_table, z_frame, proxy_frame = summarize_pref_outputs(
        output_frame,
        raw_frame,
        common_anchor_slots=COMMON_ANCHOR_SLOTS,
        feature_names=feature_names(),
        timing_record=timing_record,
    )
    scale_table.to_csv(PREF_ROOT / "p_ref_a_anchor_calibration.csv", index=False)
    z_frame.to_csv(PREF_ROOT / "p_ref_e1f_z.csv", index=False)
    z_frame.to_csv(PREF_ROOT / "p_ref_fixed_a_z.csv", index=False)
    proxy_frame.to_csv(PREF_ROOT / "p_ref_rr_proxy_query_region.csv", index=False)
    event_end.record()
    torch.cuda.synchronize(0)
    gpu_seconds = float(event_start.elapsed_time(event_end) / 1000.0)
    append_gpu_ledger(
        purpose="P-REF real UCR fixed-query probe",
        gpu_seconds=group_gpu_seconds_this_invocation,
        n_forward=forwards_this_invocation,
        inputs={
            "groups": group_audit,
            "lineage_sha256": LINEAGE_SHA256,
            "new_encoder_forwards": encoded_forwards,
            "new_encoder_forwards_this_invocation": forwards_this_invocation,
        },
        status="ok",
        code_paths=(
            Path(__file__),
            HERE / "p5_pref.py",
            HERE / "p5_pref_analysis.py",
            HERE / "rr_features.py",
            HERE / "p5_models.py",
        ),
    )
    pref_report.update(
        {
            "scope": (
                f"{len(primary_groups)} purity-screened lineage-clean primary UCR "
                "groups; lineage-excluded group reported separately"
            ),
            "lineage_manifest_sha256": LINEAGE_SHA256,
            "s1_expert_input_fix": True,
            "group_selection": group_audit,
            "purity": {
                "primary_groups_expected": int(group_audit["primary_groups"]),
                "pure_groups_scored": len(pure_rows),
                "pure_primary_groups_scored": len(primary_groups),
                "impure_series_excluded": [str(row["name"]) for row in impure],
                "impure_groups_excluded": sorted(
                    str(row["group"])
                    for row in impure
                    if str(row["lineage_status"]) == "PRIMARY_LINEAGE_CLEAN"
                ),
            },
            "common_anchor_slots": list(COMMON_ANCHOR_SLOTS),
            "copy_mode": "perturbed primary; exact-copy outputs separately retained",
            "nonlearning_descriptive_method_coverage": {
                "included": ["RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30", "FUSE2", "TD-k3", "LBO-k3"],
                "FIXED": {
                    "status": "NOT_APPLICABLE_TO_FROZEN_P_REF_INTERVENTION",
                    "reason": (
                        "The frozen P-REF defines distance/readout reference-slot "
                        "interventions, but does not define how Stage-4 FIXED memory "
                        "is rebuilt for each intervention and anchor. FIXED is "
                        "included in D-A and D-B descriptive evaluations."
                    ),
                },
                "decision_effect": "none; P-REF is post-decision descriptive analysis",
            },
            "secondary_scales": [
                "within-arm-anchor percentile",
                "within-current-arm common-anchor percentile",
            ],
            "raw_output_paths": {
                "percentile": str(PREF_ROOT / "p_ref_query_anchor_scores.csv"),
                "E1-F_z": str(PREF_ROOT / "p_ref_e1f_z.csv"),
                "A_anchor_calibration": str(
                    PREF_ROOT / "p_ref_a_anchor_calibration.csv"
                ),
                "raw_distances_and_RR": str(
                    PREF_ROOT / "p_ref_raw_distances_and_rr.csv"
                ),
                "gate_counterfactuals": str(
                    PREF_ROOT / "p_ref_gate_counterfactuals.jsonl"
                ),
            },
            "raw_output_sha256": {
                "percentile": sha256_file(
                    PREF_ROOT / "p_ref_query_anchor_scores.csv"
                ),
                "E1-F_z": sha256_file(PREF_ROOT / "p_ref_e1f_z.csv"),
                "A_anchor_calibration": sha256_file(
                    PREF_ROOT / "p_ref_a_anchor_calibration.csv"
                ),
                "raw_distances_and_RR": sha256_file(
                    PREF_ROOT / "p_ref_raw_distances_and_rr.csv"
                ),
                "gate_counterfactuals": sha256_file(
                    PREF_ROOT / "p_ref_gate_counterfactuals.jsonl"
                ),
            },
            "new_encoder_forwards": int(encoded_forwards),
            "gpu_event_seconds": group_gpu_seconds_total,
            "gpu_event_seconds_this_invocation": gpu_seconds,
            "wall_seconds": group_wall_seconds_total,
            "wall_seconds_this_invocation": float(time.perf_counter() - started),
            "gpu": gpu,
            "external_data_or_labels_accessed": False,
            "EDB_accessed": False,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_json(P5_RESULTS / "p_ref_a_evaluation.json", pref_report)
    run_manifest.update(
        {
            "status": "PASS_PREF_RUN_COMPLETED",
            "group_artifact_count": len(pure_rows),
            "summary_path": str(P5_RESULTS / "p_ref_a_evaluation.json"),
            "summary_sha256": sha256_file(P5_RESULTS / "p_ref_a_evaluation.json"),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_json(run_manifest_path, run_manifest)
    return pref_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pref-real",))
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.command == "pref-real":
        print(
            json.dumps(run_pref_real(run_id=args.run_id), indent=2, sort_keys=True),
            flush=True,
        )


if __name__ == "__main__":
    main()
