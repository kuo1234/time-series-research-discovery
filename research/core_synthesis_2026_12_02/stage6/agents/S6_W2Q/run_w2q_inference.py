#!/usr/bin/env python3
"""Create held-out OOF probabilities and fold-held-out W1 probe scores."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from w2q_data import p5_reference_valid_mask
from w2q_model import ARMS, create_w2q_model
from w2q_store import (
    EXPECTED_LINEAGE_SHA256,
    sha256_file,
    token_store_lineage_sha256,
    verify_frozen_pool,
    verify_token_records,
)
from w2q_training import SEEDS

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
GPU_FRACTION = 0.08
INFERENCE_BATCH_SIZE = 256


def _write_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q inference receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _sequence_key(series: str) -> str:
    return hashlib.sha256(str(series).encode("utf-8")).hexdigest()[:24]


def _load_checkpoint(
    path: Path,
    receipt_path: Path,
    *,
    arm: str,
    fold: int,
    seed: int,
    mode: str,
    grid_task: dict,
    expected_provenance: dict[str, str],
    teacher_task: dict | None = None,
):
    if not path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError(f"missing W2-Q checkpoint/receipt: {path}")
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt.get("status") not in {"PASS_TRAINED", "SMOKE_ONLY_NOT_RESULT"}
        or receipt.get("arm") != arm
        or int(receipt.get("fold", -1)) != fold
        or int(receipt.get("seed", -1)) != seed
        or receipt.get("mode") != mode
        or Path(str(grid_task.get("receipt", ""))).resolve() != receipt_path.resolve()
        or Path(str(receipt.get("checkpoint", ""))).resolve() != path.resolve()
        or receipt.get("checkpoint_sha256") != sha256_file(path)
        or receipt.get("checkpoint_sha256") != grid_task.get("checkpoint_sha256")
        or sha256_file(receipt_path) != grid_task.get("receipt_sha256")
        or receipt.get("status") != grid_task.get("status")
        or receipt.get("training", {}).get("lineage_sha256")
        != EXPECTED_LINEAGE_SHA256
        or int(receipt.get("training", {}).get("epochs", -1))
        != (10 if mode == "full" else 1)
        or receipt.get("token_store_receipt_sha256")
        != expected_provenance["token_store_receipt_sha256"]
        or receipt.get("asset_receipt_sha256")
        != expected_provenance["assets_receipt_sha256"]
        or any(
            receipt.get("training", {}).get("provenance", {}).get(key) != value
            for key, value in expected_provenance.items()
        )
        or any(
            receipt.get("input_sha256", {}).get(key) != value
            for key, value in expected_provenance.items()
        )
    ):
        raise ValueError(f"W2-Q checkpoint receipt failed validation: {receipt_path}")
    if arm in ("Q2", "Q3"):
        teacher_path = path.with_name("Q1.pt")
        teacher_receipt_path = receipt_path.with_name("Q1.receipt.json")
        teacher = receipt.get("training", {}).get("teacher") or {}
        if (
            teacher_task is None
            or not teacher_path.is_file()
            or not teacher_receipt_path.is_file()
            or Path(str(teacher.get("path", ""))).resolve() != teacher_path.resolve()
            or Path(str(teacher.get("receipt_path", ""))).resolve()
            != teacher_receipt_path.resolve()
            or teacher.get("sha256") != teacher_task.get("checkpoint_sha256")
            or teacher.get("receipt_sha256") != teacher_task.get("receipt_sha256")
            or sha256_file(teacher_path) != teacher_task.get("checkpoint_sha256")
            or sha256_file(teacher_receipt_path) != teacher_task.get("receipt_sha256")
        ):
            raise ValueError(f"{arm}/{fold}/{seed}: Q1 preserve teacher identity mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        payload.get("arm") != arm
        or int(payload.get("fold", -1)) != fold
        or int(payload.get("seed", -1)) != seed
        or payload.get("training", {}).get("status") != receipt.get("status")
        or payload.get("training", {}).get("lineage_sha256")
        != EXPECTED_LINEAGE_SHA256
        or payload.get("input_sha256") != receipt.get("input_sha256")
    ):
        raise ValueError(f"W2-Q checkpoint identity/status mismatch: {path}")
    model = create_w2q_model(arm)
    model.load_state_dict(payload["state_dict"], strict=True)
    model = model.cuda().eval()
    return model, receipt


def _predict(model, token_values: np.ndarray) -> np.ndarray:
    values = np.asarray(token_values, dtype=np.float32)
    if values.ndim != 4 or values.shape[1:] != (3, 15, 896):
        raise ValueError(f"W2-Q inference tokens have malformed shape {values.shape}")
    result = []
    with torch.inference_mode():
        for begin in range(0, len(values), INFERENCE_BATCH_SIZE):
            batch = torch.as_tensor(
                np.ascontiguousarray(values[begin : begin + INFERENCE_BATCH_SIZE]),
                dtype=torch.float32,
                device="cuda",
            )
            result.append(torch.sigmoid(model(batch)).float().cpu().numpy())
    probabilities = np.concatenate(result, axis=0) if result else np.empty((0, 240), np.float32)
    if (
        probabilities.shape != (len(values), 240)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise FloatingPointError("W2-Q inferred probabilities failed shape/finiteness checks")
    return probabilities.astype(np.float32, copy=False)


def _stitch(
    window_probabilities: np.ndarray,
    starts: np.ndarray,
    valid_windows: np.ndarray,
    length: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(window_probabilities, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    valid = np.asarray(valid_windows, dtype=bool)
    if (
        points.shape != (len(starts), 240)
        or valid.shape != starts.shape
        or not np.isfinite(points[valid]).all()
    ):
        raise ValueError("W2-Q point stitching inputs are malformed")
    total = np.zeros(int(length), dtype=np.float64)
    count = np.zeros(int(length), dtype=np.int32)
    for row, start in zip(points[valid], starts[valid]):
        end = min(int(length), int(start) + 240)
        if start < 0 or end <= start:
            raise ValueError("W2-Q valid window lies outside its sequence")
        total[int(start) : end] += row[: end - int(start)]
        count[int(start) : end] += 1
    covered = count > 0
    output = np.full(int(length), np.nan, dtype=np.float32)
    output[covered] = (total[covered] / count[covered]).astype(np.float32)
    return output, covered


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q prediction: {path}")
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _asset_arrays(record: dict) -> dict[str, np.ndarray]:
    path = Path(record["path"])
    if not path.is_file() or sha256_file(path) != record["sha256"]:
        raise ValueError(f"{record['group']}: W2-Q probe asset hash mismatch")
    with np.load(path, allow_pickle=False) as saved:
        return {key: np.asarray(saved[key]) for key in saved.files}


def _score_probe_group(
    model,
    *,
    record: dict,
    arrays: dict[str, np.ndarray],
    output_path: Path,
    arm: str,
    fold: int,
    seed: int,
    checkpoint_sha256: str,
    training_receipt_sha256: str,
) -> dict:
    anchors = _predict(model, arrays["w1_anchor_tokens"])
    payload = {
        "series": np.asarray(str(record["series"])),
        "group": np.asarray(str(record["group"])),
        "fold": np.asarray(int(fold), dtype=np.int16),
        "seed": np.asarray(int(seed), dtype=np.int64),
        "arm": np.asarray(arm),
        "checkpoint_sha256": np.asarray(checkpoint_sha256),
        "training_receipt_sha256": np.asarray(training_receipt_sha256),
        "asset_sha256": np.asarray(str(record["sha256"])),
        "w1bp_primary": np.asarray(bool(record["w1bp_primary"])),
        "anchor_probabilities": anchors,
    }
    for target in ("normal", "weak"):
        for condition in ("A", "C"):
            key = f"w1a_probe_{target}_{condition}_tokens"
            payload[f"{target}_{condition}"] = _predict(
                model, arrays[key]
            )[0]
    if bool(record["w1bp_primary"]):
        for key in ("w1bp_q2_cells", "w1bp_q3_cells", "w1bp_masked_cells"):
            if key not in arrays:
                raise ValueError(f"{record['group']}: missing W1b' probe tokens {key}")
            payload[key] = _predict(model, arrays[key])
        payload["w1bp_period"] = np.asarray(record["w1bp"]["period"], dtype=np.int16)
        payload["w1bp_pixel_check_pass"] = np.asarray(
            bool(record["w1bp"]["pixel_check_pass"])
        )
        payload["w1bp_render_clipping_fractions"] = np.asarray(
            json.dumps(record["w1bp"]["render_clipping_fractions"], sort_keys=True)
        )
        payload["w1bp_registered_seam_quality_pass"] = np.asarray(
            bool(record["w1bp"]["registered_seam_quality_pass"])
        )
        payload["w1bp_benign_seam_quality_pass"] = np.asarray(
            bool(record["w1bp"]["benign_seam_quality_pass"])
        )
    _atomic_npz(output_path, **payload)
    return {
        "series": str(record["series"]),
        "group": str(record["group"]),
        "fold": int(fold),
        "seed": int(seed),
        "arm": arm,
        "checkpoint_sha256": checkpoint_sha256,
        "training_receipt_sha256": training_receipt_sha256,
        "asset_sha256": str(record["sha256"]),
        "path": str(output_path),
        "sha256": sha256_file(output_path),
        "w1bp_primary": bool(record["w1bp_primary"]),
    }


def run_inference(
    *,
    mode: str,
    pool_manifest: Path,
    frozen_fold_map: Path,
    token_store_receipt: Path,
    assets_receipt: Path,
    training_root: Path,
    output_root: Path,
    smoke_fold: int,
    smoke_seed: int,
) -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W2-Q inference requires S4LAB_DEVICE=cuda and CUDA")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, device=0)
    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    frozen = pd.read_csv(frozen_fold_map, dtype={"series": str, "group": str})
    pool_audit = verify_frozen_pool(pool, frozen)
    token_receipt = json.loads(token_store_receipt.read_text())
    if (
        token_receipt.get("status") != "PASS_W2Q_COLUMN_TOKEN_STORE"
        or token_receipt.get("format") != "S6_W2Q_COLUMN_MEAN_TOKENS_V1"
        or token_store_lineage_sha256(token_receipt) != EXPECTED_LINEAGE_SHA256
        or len(token_receipt.get("sequences", [])) != 511
    ):
        raise ValueError("W2-Q inference requires the complete frozen token store")
    token_records = {str(row["series"]): row for row in token_receipt["sequences"]}
    token_provenance = verify_token_records(pool, token_records)
    assets_meta = json.loads(assets_receipt.read_text())
    if (
        assets_meta.get("status") != "PASS_W2Q_INTERVENTION_ASSETS"
        or assets_meta.get("encoded_groups") != 40
        or assets_meta.get("w1bp_primary_encoded") != 13
        or assets_meta.get("label_preservation_verified") is not True
    ):
        raise ValueError("W2-Q inference requires the full verified W1 probe asset store")
    asset_records = {str(row["group"]): row for row in assets_meta["assets"]}
    if len(asset_records) != 40:
        raise ValueError("W2-Q probe assets must cover exactly 40 unique W1 groups")

    grid_path = training_root / mode / "training_grid_receipt.json"
    if not grid_path.is_file():
        raise FileNotFoundError(f"missing W2-Q training-grid receipt: {grid_path}")
    grid = json.loads(grid_path.read_text())
    full = mode == "full"
    expected_status = "PASS_W2Q_TRAINING_GRID" if full else "SMOKE_ONLY_NOT_RESULT"
    expected_count = 60 if full else 4
    expected_folds = list(range(1, 6)) if full else [int(smoke_fold)]
    expected_seeds = list(SEEDS) if full else [int(smoke_seed)]
    if (
        grid.get("status") != expected_status
        or int(grid.get("task_count", -1)) != expected_count
        or grid.get("mode") != mode
        or grid.get("folds") != expected_folds
        or grid.get("seeds") != expected_seeds
        or grid.get("arms") != list(ARMS)
        or int(grid.get("epochs", -1)) != (10 if full else 1)
        or grid.get("lineage_sha256") != EXPECTED_LINEAGE_SHA256
        or grid.get("token_store_receipt_sha256") != sha256_file(token_store_receipt)
        or grid.get("asset_receipt_sha256") != sha256_file(assets_receipt)
    ):
        raise ValueError("W2-Q training grid is incomplete or has the wrong result status")
    if full:
        folds = list(range(1, 6))
        seeds = SEEDS
    else:
        if smoke_fold not in range(1, 6) or smoke_seed not in SEEDS:
            raise ValueError("smoke fold/seed is outside the registered grid")
        folds = [int(smoke_fold)]
        seeds = (int(smoke_seed),)
    expected_tasks = {
        (int(fold), int(seed), arm)
        for fold in folds
        for seed in seeds
        for arm in ARMS
    }
    task_map = {
        (int(row["fold"]), int(row["seed"]), str(row["arm"])): row
        for row in grid.get("tasks", [])
    }
    if (
        len(task_map) != len(grid.get("tasks", []))
        or set(task_map) != expected_tasks
        or any(
            task_map[key].get("status")
            != ("PASS_TRAINED" if full else "SMOKE_ONLY_NOT_RESULT")
            for key in expected_tasks
        )
    ):
        raise ValueError("W2-Q training grid task inventory/status is malformed")
    expected_provenance = {
        "pool_manifest_sha256": sha256_file(pool_manifest),
        "frozen_fold_map_sha256": sha256_file(frozen_fold_map),
        "token_store_receipt_sha256": sha256_file(token_store_receipt),
        "assets_receipt_sha256": sha256_file(assets_receipt),
    }
    for key in expected_tasks:
        canonical_receipt = (
            training_root
            / mode
            / f"fold{key[0]}"
            / f"seed{key[1]}"
            / f"{key[2]}.receipt.json"
        )
        if Path(str(task_map[key].get("receipt", ""))).resolve() != canonical_receipt.resolve():
            raise ValueError(f"{key}: training-grid receipt path is not canonical")
    output_root.mkdir(parents=True, exist_ok=True)
    oof_rows = []
    probe_rows = []
    started = time.perf_counter()
    pool_by_fold = {
        int(fold): frame.sort_values("series", kind="stable")
        for fold, frame in pool.groupby(pool.fold.astype(int), sort=True)
    }
    assets_by_fold: dict[int, list[dict]] = {}
    for record in assets_meta["assets"]:
        group = str(record["group"])
        candidates = pool.loc[pool.group.astype(str).eq(group)]
        if len(candidates) != 1:
            raise ValueError(f"{group}: W1 material group does not map to one frozen P5 row")
        pool_row = candidates.iloc[0]
        if (
            str(record["series"]) != str(pool_row.series)
            or int(record["fold"]) != int(pool_row.fold)
        ):
            raise ValueError(f"{group}: W1 material source/fold differs from P5")
        assets_by_fold.setdefault(int(record["fold"]), []).append(record)

    for fold in folds:
        test_rows = pool_by_fold[int(fold)]
        if test_rows.empty:
            raise ValueError(f"fold {fold}: held-out P5 partition is empty")
        for seed in seeds:
            for arm in ARMS:
                model_dir = training_root / mode / f"fold{fold}" / f"seed{seed}"
                checkpoint = model_dir / f"{arm}.pt"
                model, training_receipt = _load_checkpoint(
                    checkpoint,
                    model_dir / f"{arm}.receipt.json",
                    arm=arm,
                    fold=int(fold),
                    seed=int(seed),
                    mode=mode,
                    grid_task=task_map[(int(fold), int(seed), arm)],
                    expected_provenance=expected_provenance,
                    teacher_task=(
                        task_map[(int(fold), int(seed), "Q1")]
                        if arm in ("Q2", "Q3")
                        else None
                    ),
                )
                for row in test_rows.itertuples(index=False):
                    series = str(row.series)
                    token_record = token_records[series]
                    starts = np.asarray(
                        np.load(str(row.starts_path), mmap_mode="r", allow_pickle=False),
                        dtype=np.int64,
                    )
                    tokens = np.load(
                        str(token_record["path"]), mmap_mode="r", allow_pickle=False
                    )
                    valid = p5_reference_valid_mask(starts)
                    window_scores = np.zeros((len(starts), 240), dtype=np.float32)
                    window_scores[valid] = _predict(model, tokens[valid])
                    points, covered = _stitch(
                        window_scores,
                        starts,
                        valid,
                        int(row.T),
                    )
                    prediction_path = (
                        output_root
                        / "oof"
                        / f"fold{fold}"
                        / f"seed{seed}"
                        / arm
                        / f"{_sequence_key(series)}.npz"
                    )
                    _atomic_npz(
                        prediction_path,
                        series=np.asarray(series),
                        group=np.asarray(str(row.group)),
                        fold=np.asarray(int(fold), dtype=np.int16),
                        seed=np.asarray(int(seed), dtype=np.int64),
                        arm=np.asarray(arm),
                        checkpoint_sha256=np.asarray(
                            training_receipt["checkpoint_sha256"]
                        ),
                        training_receipt_sha256=np.asarray(
                            sha256_file(model_dir / f"{arm}.receipt.json")
                        ),
                        starts=starts.astype(np.int32),
                        valid_windows=valid.astype(np.uint8),
                        point_probabilities=points,
                        covered_points=covered.astype(np.uint8),
                    )
                    oof_rows.append(
                        {
                            "series": series,
                            "group": str(row.group),
                            "fold": int(fold),
                            "seed": int(seed),
                            "arm": arm,
                            "checkpoint_sha256": training_receipt[
                                "checkpoint_sha256"
                            ],
                            "training_receipt_sha256": sha256_file(
                                model_dir / f"{arm}.receipt.json"
                            ),
                            "path": str(prediction_path),
                            "sha256": sha256_file(prediction_path),
                            "valid_windows": int(valid.sum()),
                            "covered_points": int(covered.sum()),
                            "sequence_length": int(row.T),
                        }
                    )
                for record in assets_by_fold.get(int(fold), []):
                    arrays = _asset_arrays(record)
                    probe_path = (
                        output_root
                        / "probes"
                        / f"fold{fold}"
                        / f"seed{seed}"
                        / arm
                        / f"{_sequence_key(str(record['group']))}.npz"
                    )
                    probe_rows.append(
                        _score_probe_group(
                            model,
                            record=record,
                            arrays=arrays,
                            output_path=probe_path,
                            arm=arm,
                            fold=int(fold),
                            seed=int(seed),
                            checkpoint_sha256=training_receipt["checkpoint_sha256"],
                            training_receipt_sha256=sha256_file(
                                model_dir / f"{arm}.receipt.json"
                            ),
                        )
                    )
                model.cpu()
                del model
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"W2-Q inference complete fold={fold} seed={seed} arm={arm}",
                    flush=True,
                )
    full_status = full
    result = {
        "status": "PASS_W2Q_OOF_AND_PROBE_SCORES"
        if full_status
        else "SMOKE_ONLY_NOT_RESULT",
        "mode": mode,
        "pool_audit": pool_audit,
        "token_provenance": token_provenance,
        "folds": folds,
        "seeds": list(seeds),
        "arms": list(ARMS),
        "pool_manifest_sha256": sha256_file(pool_manifest),
        "frozen_fold_map_sha256": sha256_file(frozen_fold_map),
        "oof_prediction_count": len(oof_rows),
        "probe_score_count": len(probe_rows),
        "w1bp_primary_score_count": sum(row["w1bp_primary"] for row in probe_rows),
        "oof_predictions": oof_rows,
        "probe_scores": probe_rows,
        "training_grid_sha256": sha256_file(grid_path),
        "training_grid_path": str(grid_path.resolve()),
        "token_store_receipt_sha256": sha256_file(token_store_receipt),
        "assets_receipt_sha256": sha256_file(assets_receipt),
        "inference_runner_sha256": sha256_file(Path(__file__)),
        "lineage_sha256": EXPECTED_LINEAGE_SHA256,
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    expected_oof = 6_132 if full else len(test_rows) * 4
    if len(oof_rows) != expected_oof:
        raise RuntimeError(f"W2-Q wrote {len(oof_rows)} OOF predictions, expected {expected_oof}")
    expected_probes = 40 * len(ARMS) * len(seeds) if full else (
        len(assets_by_fold.get(int(folds[0]), [])) * len(ARMS)
    )
    if len(probe_rows) != expected_probes:
        raise RuntimeError(
            f"W2-Q wrote {len(probe_rows)} probe scores, expected {expected_probes}"
        )
    _write_json(output_root / "inference_receipt.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--frozen-fold-map", type=Path, required=True)
    parser.add_argument("--token-store-receipt", type=Path, required=True)
    parser.add_argument("--assets-receipt", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--smoke-fold", type=int, default=1)
    parser.add_argument("--smoke-seed", type=int, default=SEEDS[0])
    parser.add_argument("--wait-for-gpu-slot", action="store_true")
    args = parser.parse_args()

    if str(W2R_DIR) not in sys.path:
        sys.path.insert(0, str(W2R_DIR))
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    run_id = f"S6_W2Q_infer_pid-{os.getpid()}_{time.time_ns()}"
    lock_dir = None
    try:
        from w2r_resources import acquire_shared_gpu_slot, release_shared_gpu_slot

        lock_dir, reservation = acquire_shared_gpu_slot(
            ledger,
            run_id=run_id,
            requested_fraction=GPU_FRACTION,
            wait=args.wait_for_gpu_slot,
        )
        print("W2Q_GPU_RESERVATION=" + json.dumps(reservation, sort_keys=True), flush=True)
        result = run_inference(
            mode=args.mode,
            pool_manifest=args.pool_manifest,
            frozen_fold_map=args.frozen_fold_map,
            token_store_receipt=args.token_store_receipt,
            assets_receipt=args.assets_receipt,
            training_root=args.training_root,
            output_root=args.output_root,
            smoke_fold=args.smoke_fold,
            smoke_seed=args.smoke_seed,
        )
        print(
            json.dumps(
                {key: value for key, value in result.items() if key not in {"oof_predictions", "probe_scores"}},
                indent=2,
            )
        )
    finally:
        if lock_dir is not None:
            release_shared_gpu_slot(lock_dir, run_id=run_id)


if __name__ == "__main__":
    main()
