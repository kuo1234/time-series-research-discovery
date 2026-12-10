#!/usr/bin/env python3
"""Cache-only D-B external inference for the frozen all-511 DEV models.

This module scores INCART/MCM only.  It never opens external labels and refuses
encoder cache misses.  EDB is intentionally outside this development stage.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
DB_SCORE_ROOT = P5_RESULTS / "scores/db"
P4_ROOT = HOME / "core2612/S5_P4"
P4_CODE = P4_ROOT / "code"
P4_EXTERNAL = P4_ROOT / "external"
TOKEN_CACHE = P4_EXTERNAL / "token_cache"
LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
SENTINEL = "/nonexistent/p5_development_encoder_forbidden.pt"
PARTIAL_RECOVERY_RECEIPT = (
    P5_RESULTS / "db_incart_partial_attempt_recovery.json"
)
FAILED_PARTIAL_PRODUCER_SHA256 = (
    "e69a219b6fa0872bd4998b5e6fda248d4f1e48ba5162a3539493c827e3892d16"
)
SEEDS = (20261208, 20261209, 20261210)
ARMS = ("EGR-old", "RR-gate-only", "RR-shuffle", "EGR-RR", "APP")

for path in (
    HERE,
    P4_CODE,
    HOME / "core2612/S4_MAIN/lab_remote/code",
    HOME / "core2612/S5_P2/code",
    HOME / "core2612/S5_P3/code",
):
    if str(path) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(path))

import lab  # noqa: E402
import s5_p4 as p4  # noqa: E402
import s5_p4_a1_dev as p4dev  # noqa: E402
import s5_p4_a1_external as p4external  # noqa: E402
import s5_p4_a1_fixed as p4fixed  # noqa: E402
from p5_development import (  # noqa: E402
    _egr_old_details,
    _load_trained_model,
    _model_paths,
    append_gpu_ledger,
    artifact_phase_for_arm,
    host_available_gib,
    require_gpu,
    sha256_file,
    write_json,
)
from p5_models import create_model, shuffle_rr_windows  # noqa: E402
from p5_nonlearning import fuse2  # noqa: E402
from rr_features import RRFoldStandardizer, compute_rr_features, geometry_tokens  # noqa: E402


def _record_key(series: str) -> str:
    return hashlib.sha256(series.encode("utf-8")).hexdigest()[:24]


def _external_scaler(state: dict | None) -> RRFoldStandardizer | None:
    if state is None:
        return None
    scaler = RRFoldStandardizer(float(state.get("minimum_std", 1e-8)))
    for name, attribute in (
        ("mean", "mean_"),
        ("scale", "scale_"),
        ("constant", "constant_"),
        ("context_mean", "context_mean_"),
        ("context_scale", "context_scale_"),
        ("context_constant", "context_constant_"),
    ):
        if name not in state:
            raise RuntimeError(f"Full-model scaler receipt is missing {name}")
        value = np.asarray(state[name], dtype=bool if "constant" in name else np.float32)
        setattr(scaler, attribute, value)
    return scaler


def _load_full_model(arm: str, seed: int):
    checkpoint, receipt = _model_paths("full", arm, None, seed)
    if not checkpoint.is_file() or not receipt.is_file():
        raise RuntimeError(f"Missing frozen DEV-only model: {checkpoint}")
    info = json.loads(receipt.read_text())
    if (
        info.get("status") != "PASS_TRAINED"
        or info.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or info.get("checkpoint_sha256") != sha256_file(checkpoint)
        or info.get("phase") != "full"
        or info.get("fold") is not None
        or (
            arm in ("RR-gate-only", "RR-shuffle", "EGR-RR")
            and info.get("s1_expert_input_fix") is not True
        )
    ):
        raise RuntimeError(f"Full-model checkpoint receipt failed validation: {receipt}")
    model, training = _load_trained_model(
        checkpoint, arm=arm, seed=seed, fold=None, device="cuda"
    )
    training["checkpoint_sha256"] = info["checkpoint_sha256"]
    training["lineage_manifest_sha256"] = info["lineage_manifest_sha256"]
    model.eval()
    return model, training


def _old_transform_external(
    grid_path: Path,
    query_indices: np.ndarray,
    *,
    grid_contains_valid_queries_only: bool,
) -> np.ndarray:
    with np.load(grid_path, allow_pickle=False) as grids:
        columns = []
        for expert_arm in p4.ARMS:
            grid = np.asarray(grids[expert_arm], dtype=np.float32)
            if grid.size % 225:
                raise RuntimeError(f"{grid_path}: malformed P4 expert grid")
            grid = grid.reshape(-1, 15, 15)
            if grid_contains_valid_queries_only:
                if len(grid) != len(query_indices):
                    raise RuntimeError(
                        f"{grid_path}: valid-query grid length differs from query index list"
                    )
                selected = grid
            else:
                if len(grid) <= int(query_indices.max(initial=-1)):
                    raise RuntimeError(
                        f"{grid_path}: cannot align P4 grids to query indices"
                    )
                selected = grid[query_indices]
            maxima = selected.max(axis=1)
            columns.append(p4.p2.rank_logits_per_column(maxima))
    result = np.stack(columns, axis=-1).astype(np.float32)
    if result.shape != (len(query_indices), 15, 4) or not np.isfinite(result).all():
        raise RuntimeError(f"{grid_path}: invalid P4-old expert transform")
    return result


def _sequence_hidden_mean(model: torch.nn.Module, means: np.ndarray) -> np.ndarray:
    total = torch.zeros(128, dtype=torch.float64, device="cuda")
    count = 0
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(means), 256):
            xb = torch.from_numpy(
                np.asarray(means[begin : begin + 256], dtype=np.float32)
            ).cuda()
            hidden = model.encode_features(xb)
            total += hidden.double().sum(dim=(0, 1))
            count += int(hidden.shape[0] * hidden.shape[1])
    if count == 0:
        raise RuntimeError("External sequence has no token rows for context encoding")
    return (total / count).float().cpu().numpy()


def _stitch(
    length: int,
    starts: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, int]:
    total = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int32)
    for start, values in zip(starts, probabilities):
        start = int(start)
        stop = min(length, start + 240)
        total[start:stop] += np.asarray(values[: stop - start], dtype=np.float64)
        count[start:stop] += 1
    covered = count > 0
    if not covered.any():
        raise RuntimeError("D-B model produced no covered external points")
    total[covered] /= count[covered]
    uncovered = int((~covered).sum())
    if uncovered:
        raise RuntimeError(
            f"D-B score has {uncovered} uncovered points; c=0 points must not be imputed"
        )
    result = total.astype(np.float32)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise RuntimeError("D-B stitched point score is malformed")
    return result, uncovered


def _validate_partial_score(
    path: Path,
    *,
    arm: str,
    length: int,
    valid_windows: np.ndarray,
    selected: np.ndarray,
    selected_starts: np.ndarray,
) -> int:
    common_keys = {"probabilities", "valid_windows", "uncovered_points"}
    detail_keys = {
        "gate_weights_by_query",
        "gate_entropy_by_query",
        "expert_logits_by_query",
        "weighted_logit_contributions_by_query",
        "query_indices",
        "query_starts",
    }
    expected_keys = common_keys if arm == "APP" else common_keys | detail_keys
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != expected_keys:
            raise RuntimeError(f"{path}: partial D-B score keys do not match {arm}")
        probabilities = np.asarray(saved["probabilities"], dtype=np.float32)
        saved_valid = np.asarray(saved["valid_windows"], dtype=bool)
        uncovered_values = np.asarray(saved["uncovered_points"], dtype=np.int64)
        if (
            probabilities.shape != (length,)
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
            or not np.array_equal(saved_valid, valid_windows)
            or uncovered_values.shape != ()
            or int(uncovered_values) != 0
        ):
            raise RuntimeError(f"{path}: partial D-B score values are malformed")
        if arm != "APP":
            if not np.array_equal(
                np.asarray(saved["query_indices"], dtype=np.int64), selected
            ) or not np.array_equal(
                np.asarray(saved["query_starts"], dtype=np.int64), selected_starts
            ):
                raise RuntimeError(f"{path}: partial D-B query geometry differs")
            gates = np.asarray(saved["gate_weights_by_query"], dtype=np.float32)
            entropy = np.asarray(saved["gate_entropy_by_query"], dtype=np.float32)
            experts = np.asarray(saved["expert_logits_by_query"], dtype=np.float32)
            contributions = np.asarray(
                saved["weighted_logit_contributions_by_query"], dtype=np.float32
            )
            if (
                gates.ndim != 3
                or gates.shape[:2] != (len(selected), 15)
                or gates.shape[2] < 2
                or entropy.shape != (len(selected), 15)
                or experts.shape != gates.shape
                or contributions.shape != gates.shape
                or not np.isfinite(gates).all()
                or not np.isfinite(entropy).all()
                or not np.isfinite(experts).all()
                or not np.isfinite(contributions).all()
                or not np.allclose(gates.sum(axis=-1), 1.0, rtol=1e-5, atol=1e-6)
            ):
                raise RuntimeError(f"{path}: partial D-B gate diagnostics are malformed")
        return int(uncovered_values)


def _readout_nonlearning_grid(
    grid: np.ndarray, starts: np.ndarray, length: int
) -> np.ndarray:
    values = np.asarray(grid, dtype=np.float32)
    start_values = np.asarray(starts, dtype=np.int64)
    if values.shape != (len(start_values), 225) or not len(start_values):
        raise RuntimeError("Non-learning D-B grid/start geometry is malformed")
    score = np.asarray(
        lab.readout(values, start_values, int(length), 240), dtype=np.float32
    )
    covered = np.zeros(int(length), dtype=bool)
    for start in start_values:
        covered[int(start) : min(int(length), int(start) + 240)] = True
    score[~covered] = np.nan
    if score.shape != (int(length),) or not np.isfinite(score).all():
        raise RuntimeError(
            f"Non-learning D-B readout has uncovered points ({int((~covered).sum())})"
        )
    return score


def _score_one_model(
    model: torch.nn.Module,
    arm: str,
    *,
    series: str,
    length: int,
    means: np.ndarray,
    novelty: np.ndarray,
    point_experts: np.ndarray,
    all_starts: np.ndarray,
    query_indices: np.ndarray,
    query_starts: np.ndarray,
    context: np.ndarray,
    old_experts: np.ndarray,
    rr_features: np.ndarray,
    rr_valid: np.ndarray,
    rr_context: np.ndarray,
    rr_scaler: RRFoldStandardizer | None,
    sequence_index: int,
) -> tuple[dict[str, np.ndarray], int]:
    query_indices = np.asarray(query_indices, dtype=np.int64)
    query_starts = np.asarray(query_starts, dtype=np.int64)
    rr_valid = np.asarray(rr_valid, dtype=bool)
    if len(query_indices) != len(query_starts):
        raise RuntimeError(f"{series}: external query geometry mismatch")
    valid_by_index = np.zeros(len(all_starts), dtype=bool)
    valid_by_index[query_indices] = True
    valid_by_index &= rr_valid
    selected = np.flatnonzero(valid_by_index)
    if not len(selected):
        raise RuntimeError(f"{series}: no common P4/RR valid external queries")
    selected_starts = all_starts[selected]
    q_positions = {int(index): i for i, index in enumerate(query_indices)}
    novelty_rows = np.stack([novelty[q_positions[int(index)]] for index in selected])
    old_rows = np.stack([old_experts[q_positions[int(index)]] for index in selected])
    all_rr = np.asarray(rr_features, dtype=np.float32)
    selected_rr_context = np.asarray(rr_context, dtype=np.float32)
    if rr_scaler is not None:
        all_rr, selected_rr_context = rr_scaler.transform(
            all_rr, rr_valid, rr_context
        )
    all_rr = np.asarray(all_rr, dtype=np.float32)
    if arm == "RR-shuffle":
        shuffled, _ = shuffle_rr_windows(
            all_rr, rr_valid, sequence_index
        )
        all_rr = shuffled.numpy()
    selected_rr = np.asarray(all_rr[selected], dtype=np.float32)
    sequence_mean = _sequence_hidden_mean(model, means) if arm != "APP" else None
    probabilities_all = []
    gate_rows: list[np.ndarray] = []
    entropy_rows: list[np.ndarray] = []
    expert_rows: list[np.ndarray] = []
    contribution_rows: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(selected), 64):
            end = min(len(selected), begin + 64)
            idx = selected[begin:end]
            xb = torch.from_numpy(
                np.asarray(means[idx], dtype=np.float32)
            ).cuda()
            if arm == "APP":
                logits = model(xb)
                details = None
            else:
                assert sequence_mean is not None
                sb = torch.from_numpy(
                    np.repeat(
                        np.asarray(context, dtype=np.float32)[None, :],
                        end - begin,
                        axis=0,
                    )
                ).cuda()
                hb = torch.from_numpy(
                    np.repeat(sequence_mean[None, :], end - begin, axis=0)
                ).cuda()
                nb = torch.from_numpy(novelty_rows[begin:end].astype(np.float32)).cuda()
                start_values = selected_starts[begin:end]
                eb_rows = []
                for start in start_values:
                    start = int(start)
                    columns = old_rows[begin + len(eb_rows)]
                    if columns.shape != (15, 4):
                        raise RuntimeError(
                            f"{series}/{arm}: P2 old expert columns have invalid shape"
                        )
                    eb_rows.append(np.repeat(columns, 16, axis=0))
                eb = torch.from_numpy(np.stack(eb_rows).astype(np.float32)).cuda()
                if arm == "EGR-old":
                    logits, gates = model(xb, nb, eb, sb, hb, return_gate=True)
                    details = _egr_old_details(model, xb, nb, eb, sb, hb, gates)
                else:
                    rr = torch.from_numpy(selected_rr[begin:end]).cuda()
                    rc = torch.from_numpy(
                        np.repeat(selected_rr_context[None, :], end - begin, axis=0)
                    ).cuda()
                    details = model(
                        xb,
                        nb,
                        eb,
                        sb,
                        hb,
                        rr,
                        rc,
                        return_details=True,
                    )
                    logits = details["point_logits"]
            probabilities_all.append(torch.sigmoid(logits).float().cpu().numpy())
            if details is not None:
                gate_rows.append(details["gate_weights"].float().cpu().numpy())
                entropy_rows.append(
                    details["gate_entropy_by_column"].float().cpu().numpy()
                )
                expert_rows.append(
                    details["expert_logits_by_column"].float().cpu().numpy()
                )
                contribution_rows.append(
                    details["weighted_logit_contributions"].float().cpu().numpy()
                )
    window_probabilities = np.concatenate(probabilities_all, axis=0)
    point_scores, uncovered = _stitch(length, selected_starts, window_probabilities)
    arrays = {
        "probabilities": point_scores,
        "valid_windows": valid_by_index,
        "uncovered_points": np.asarray(uncovered, dtype=np.int32),
    }
    if gate_rows:
        arrays.update(
            {
                "gate_weights_by_query": np.concatenate(gate_rows).astype(np.float32),
                "gate_entropy_by_query": np.concatenate(entropy_rows).astype(np.float32),
                "expert_logits_by_query": np.concatenate(expert_rows).astype(np.float32),
                "weighted_logit_contributions_by_query": np.concatenate(
                    contribution_rows
                ).astype(np.float32),
                "query_indices": selected,
                "query_starts": selected_starts,
            }
        )
    return arrays, uncovered


def score_external_dataset(dataset: str) -> dict:
    if dataset not in ("INCART", "MCM"):
        raise ValueError("D-B external scoring is limited to INCART or MCM; EDB is forbidden")
    gpu = require_gpu()
    if os.environ.get("S4LAB_WEIGHTS") != SENTINEL:
        raise RuntimeError("D-B external inference must forbid encoder cache misses")
    lab.CACHE = TOKEN_CACHE
    p4.lab.CACHE = TOKEN_CACHE
    incart_map, mcm_map, fixed_map = p4external.load_external_maps()
    rows = [
        row for row in p4fixed.load_external_rows() if str(row["dataset"]) == dataset
    ]
    if not rows:
        raise RuntimeError(f"No frozen {dataset} D-B rows are available")
    rows = sorted(rows, key=lambda row: str(row["record_id"]))
    manifest_map = incart_map if dataset == "INCART" else mcm_map
    sequence_order = {str(row["record_id"]): i for i, row in enumerate(rows)}
    recovery_plan = None
    recovery_by_path = {}
    if dataset == "INCART" and PARTIAL_RECOVERY_RECEIPT.is_file():
        recovery_plan = json.loads(PARTIAL_RECOVERY_RECEIPT.read_text())
        if (
            recovery_plan.get("status") != "PASS_VALIDATED_PARTIAL_SCORE_RECOVERY_PLAN"
            or recovery_plan.get("dataset") != "INCART"
            or recovery_plan.get("lineage_manifest_sha256") != LINEAGE_SHA256
            or recovery_plan.get("producer_code_sha256")
            != FAILED_PARTIAL_PRODUCER_SHA256
            or recovery_plan.get("external_labels_read") is not False
            or recovery_plan.get("metrics_computed") is not False
        ):
            raise RuntimeError("INCART partial-score recovery plan failed validation")
        first_record = str(rows[0]["record_id"])
        expected_paths = {
            str(
                DB_SCORE_ROOT
                / "INCART"
                / _record_key(first_record)
                / arm.replace("-", "_")
                / f"seed{seed}.npz"
            )
            for arm in ARMS
            if arm != "APP"
            for seed in SEEDS
        }
        recovery_items = recovery_plan.get("artifacts", [])
        if (
            recovery_plan.get("record_id") != first_record
            or len(recovery_items) != 12
            or {str(item.get("path")) for item in recovery_items} != expected_paths
            or len({str(item.get("path")) for item in recovery_items}) != 12
        ):
            raise RuntimeError("INCART partial-score recovery inventory is not exact")
        recovery_by_path = {
            str(item["path"]): item
            for item in recovery_items
        }
    checkpoint_identities = {}
    models: dict[tuple[str, int], tuple[torch.nn.Module, dict]] = {}
    for seed in SEEDS:
        for arm in ARMS:
            model, training = _load_full_model(arm, seed)
            models[(arm, seed)] = (model, training)
            checkpoint_identities[f"{arm}/{seed}"] = {
                "checkpoint_sha256": training.get("checkpoint_sha256"),
                "lineage_manifest_sha256": training.get("lineage_manifest_sha256"),
            }
    if recovery_plan is not None and recovery_plan.get(
        "checkpoint_identities"
    ) != checkpoint_identities:
        raise RuntimeError("INCART partial recovery checkpoints differ from the plan")

    mcm_parser = p4fixed.load_mcm_parser() if dataset == "MCM" else None
    completed = []
    resumed_partial_artifacts = []
    started = time.perf_counter()
    event_start = torch.cuda.Event(enable_timing=True)
    event_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(0)
    event_start.record()
    for row_number, row in enumerate(rows, 1):
        record_id = str(row["record_id"])
        manifest = manifest_map.get(record_id)
        if manifest is None:
            raise RuntimeError(f"{dataset}/{record_id}: missing label-free manifest row")
        means, novelty, point_experts, starts, query_indices, query_starts, details = (
            p4external.feature_tensors(row, manifest, dataset, mcm_parser)
        )
        cache_path = Path(details["token_cache_path"])
        with np.load(cache_path, allow_pickle=False) as cache:
            if "L12" not in cache.files:
                raise RuntimeError(f"{dataset}/{record_id}: token cache lacks L12")
            tokens = np.asarray(cache["L12"], dtype=np.float32)
        if tokens.shape != (len(starts), 225, 896) or not np.isfinite(tokens).all():
            raise RuntimeError(f"{dataset}/{record_id}: malformed cached layer-12 tokens")
        geometries = geometry_tokens(tokens)
        rr = compute_rr_features(
            geometries,
            starts,
            int(row["length"]),
            device="cuda",
            batch_windows=2,
        )
        old_experts = _old_transform_external(
            Path(str(manifest["grid_path"])),
            np.asarray(query_indices, dtype=np.int64),
            grid_contains_valid_queries_only=bool(
                manifest.get("grid_contains_valid_queries_only", False)
            ),
        )
        outputs_by_seed: dict[int, dict[str, dict[str, np.ndarray]]] = {}
        score_hashes = {}
        for arm in ARMS:
            for seed in SEEDS:
                model, training = models[(arm, seed)]
                output_dir = DB_SCORE_ROOT / dataset / _record_key(record_id)
                output_path = output_dir / arm.replace("-", "_") / f"seed{seed}.npz"
                expected_valid = np.zeros(len(starts), dtype=bool)
                expected_valid[np.asarray(query_indices, dtype=np.int64)] = True
                expected_valid &= rr.valid
                expected_selected = np.flatnonzero(expected_valid)
                expected_selected_starts = np.asarray(starts, dtype=np.int64)[
                    expected_selected
                ]
                if output_path.exists():
                    recovery_item = recovery_by_path.get(str(output_path))
                    if recovery_item is None or sha256_file(output_path) != recovery_item.get(
                        "sha256"
                    ):
                        raise FileExistsError(
                            f"Unregistered/stale partial D-B artifact: {output_path}"
                        )
                    uncovered = _validate_partial_score(
                        output_path,
                        arm=arm,
                        length=int(row["length"]),
                        valid_windows=expected_valid,
                        selected=expected_selected,
                        selected_starts=expected_selected_starts,
                    )
                    digest = sha256_file(output_path)
                    score_hashes[f"{arm}/{seed}"] = {
                        "path": str(output_path),
                        "sha256": digest,
                        "uncovered_points": uncovered,
                        "resumed_from_partial_attempt": True,
                    }
                    resumed_partial_artifacts.append(
                        {
                            "record_id": record_id,
                            "arm": arm,
                            "seed": seed,
                            "path": str(output_path),
                            "sha256": digest,
                        }
                    )
                    continue
                scaler = (
                    _external_scaler(training.get("rr_standardizer"))
                    if arm not in ("EGR-old", "APP")
                    else None
                )
                output, uncovered = _score_one_model(
                    model,
                    arm,
                    series=record_id,
                    length=int(row["length"]),
                    means=means,
                    novelty=novelty,
                    point_experts=point_experts,
                    all_starts=np.asarray(starts, dtype=np.int64),
                    query_indices=np.asarray(query_indices, dtype=np.int64),
                    query_starts=np.asarray(query_starts, dtype=np.int64),
                    context=np.asarray(details["context"], dtype=np.float32),
                    old_experts=old_experts,
                    rr_features=rr.features,
                    rr_valid=rr.valid,
                    rr_context=rr.sequence_context,
                    rr_scaler=scaler,
                    sequence_index=sequence_order[record_id],
                )
                outputs_by_seed.setdefault(seed, {})[arm] = output
                output_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = output_path.with_name(output_path.name + ".tmp.npz")
                np.savez(tmp, **output)
                os.replace(tmp, output_path)
                score_hashes[f"{arm}/{seed}"] = {
                    "path": str(output_path),
                    "sha256": sha256_file(output_path),
                    "uncovered_points": uncovered,
                    "resumed_from_partial_attempt": False,
                }
        # Fixed P4 A1-3 scores are label-free and already frozen.
        baseline_path = Path(str(manifest["zero_shot_score_path"]))
        if not baseline_path.is_file() or sha256_file(baseline_path) != str(
            manifest["zero_shot_score_sha256"]
        ):
            raise RuntimeError(f"{dataset}/{record_id}: P4 baseline score hash mismatch")
        baseline_output = DB_SCORE_ROOT / dataset / _record_key(record_id) / "p4_baselines.npz"
        if baseline_output.exists():
            raise FileExistsError(f"Refusing to overwrite P4 baseline receipt: {baseline_output}")
        with np.load(baseline_path, allow_pickle=False) as source:
            baseline_arrays = {
                arm: np.asarray(source[arm], dtype=np.float32) for arm in p4.ARMS
            }
        fixed_meta = fixed_map[(dataset, record_id)]
        fixed_path = Path(str(fixed_meta["score_path"]))
        if (
            not fixed_path.is_file()
            or sha256_file(fixed_path) != str(fixed_meta["score_sha256"])
        ):
            raise RuntimeError(f"{dataset}/{record_id}: frozen FIXED checksum mismatch")
        fixed_score = np.asarray(np.load(fixed_path, mmap_mode="r"), dtype=np.float32)
        if fixed_score.shape != (int(row["length"]),) or not np.isfinite(fixed_score).all():
            raise RuntimeError(f"{dataset}/{record_id}: malformed frozen FIXED score")
        baseline_arrays["FIXED"] = fixed_score
        baseline_arrays["FUSE2"] = fuse2(
            baseline_arrays["RAW_x30"], baseline_arrays["PCW_x30"]
        )
        nonlearning_valid = np.zeros(len(starts), dtype=bool)
        nonlearning_valid[np.asarray(query_indices, dtype=np.int64)] = True
        nonlearning_valid &= rr.valid
        if not nonlearning_valid.any():
            raise RuntimeError(f"{dataset}/{record_id}: no valid non-learning queries")
        baseline_arrays["TD-k3"] = _readout_nonlearning_grid(
            rr.td_k3_grid[nonlearning_valid],
            np.asarray(starts, dtype=np.int64)[nonlearning_valid],
            int(row["length"]),
        )
        baseline_arrays["LBO-k3"] = _readout_nonlearning_grid(
            rr.lbo_k3_grid[nonlearning_valid],
            np.asarray(starts, dtype=np.int64)[nonlearning_valid],
            int(row["length"]),
        )
        expected_baselines = {
            *p4.ARMS,
            "FIXED",
            "FUSE2",
            "TD-k3",
            "LBO-k3",
        }
        if set(baseline_arrays) != expected_baselines:
            raise RuntimeError(f"{dataset}/{record_id}: descriptive method inventory mismatch")
        if any(
            value.shape != (int(row["length"]),) or not np.isfinite(value).all()
            for value in baseline_arrays.values()
        ):
            raise RuntimeError(f"{dataset}/{record_id}: malformed fixed P4 baseline score")
        baseline_output.parent.mkdir(parents=True, exist_ok=True)
        tmp = baseline_output.with_name(baseline_output.name + ".tmp.npz")
        np.savez(tmp, **baseline_arrays)
        os.replace(tmp, baseline_output)
        completed.append(
            {
                "dataset": dataset,
                "record_id": record_id,
                "length": int(row["length"]),
                "n_windows": int(len(starts)),
                "n_external_query_windows": int(len(query_indices)),
                "rr_valid_windows": int(rr.valid.sum()),
                "token_cache_sha256": details["token_cache_sha256"],
                "grid_sha256": details["grid_sha256"],
                "score_artifacts": score_hashes,
                "baseline_path": str(baseline_output),
                "baseline_sha256": sha256_file(baseline_output),
            }
        )
        print(
            f"D-B cache-only inference {dataset} {row_number}/{len(rows)}",
            flush=True,
        )
        del means, novelty, point_experts, tokens, geometries, rr, outputs_by_seed
        gc.collect()
        torch.cuda.empty_cache()
        if host_available_gib() < 20:
            raise RuntimeError("Host available memory fell below 20 GiB during D-B scoring")

    event_end.record()
    torch.cuda.synchronize(0)
    gpu_seconds = event_start.elapsed_time(event_end) / 1000.0
    append_gpu_ledger(
        purpose=f"D-B DEV-only external inference ({dataset})",
        gpu_seconds=gpu_seconds,
        n_forward=0,
        inputs={
            "dataset": dataset,
            "records": [row["record_id"] for row in rows],
            "lineage_sha256": LINEAGE_SHA256,
            "token_caches": [row["token_cache_sha256"] for row in completed],
        },
        status="ok",
    )
    for model, _training in models.values():
        del model
    gc.collect()
    torch.cuda.empty_cache()
    summary = {
        "status": "PASS_DB_EXTERNAL_SCORES",
        "dataset": dataset,
        "n_records": len(completed),
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "baseline_arms": [
            *p4.ARMS,
            "FIXED",
            "FUSE2",
            "TD-k3",
            "LBO-k3",
        ],
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "s1_expert_input_fix": True,
        "checkpoint_identities": checkpoint_identities,
        "records": completed,
        "partial_attempt_recovery": (
            {
                "manifest_path": str(PARTIAL_RECOVERY_RECEIPT),
                "manifest_sha256": sha256_file(PARTIAL_RECOVERY_RECEIPT),
                "n_artifacts_reused": len(resumed_partial_artifacts),
                "artifacts": resumed_partial_artifacts,
            }
            if resumed_partial_artifacts
            else None
        ),
        "new_encoder_forwards": 0,
        "external_labels_read": False,
        "metrics_computed": False,
        "gpu": gpu,
        "wall_seconds": float(time.perf_counter() - started),
        "cuda_event_seconds": float(gpu_seconds),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = P5_RESULTS / f"db_{dataset.lower()}_scores_summary.json"
    write_json(path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("INCART", "MCM"))
    args = parser.parse_args()
    print(json.dumps(score_external_dataset(args.dataset), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
