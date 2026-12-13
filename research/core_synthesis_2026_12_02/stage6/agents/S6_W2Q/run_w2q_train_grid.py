#!/usr/bin/env python3
"""Run either the one-fold smoke or the frozen 5-fold × 4-arm × 3-seed grid."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from w2q_store import (
    EXPECTED_LINEAGE_SHA256,
    sha256_file,
    token_store_lineage_sha256,
    verify_frozen_pool,
    verify_token_records,
)
from w2q_training import EPOCHS, SEEDS, train_one_model
from w2q_model import ARMS

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
GPU_FRACTION = 0.08


def _write_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _load_verified_assets(receipt_path: Path, *, train_groups: set[str]) -> dict:
    receipt = _load_json(receipt_path)
    if (
        receipt.get("status") != "PASS_W2Q_INTERVENTION_ASSETS"
        or receipt.get("encoded_groups") != 40
        or receipt.get("w1bp_primary_encoded") != 13
        or receipt.get("label_preservation_verified") is not True
    ):
        raise ValueError("W2-Q training requires the complete verified intervention asset store")
    result = {}
    for record in receipt["assets"]:
        group = str(record["group"])
        if group not in train_groups:
            continue
        path = Path(record["path"])
        if not path.is_file() or sha256_file(path) != record["sha256"]:
            raise ValueError(f"{group}: W2-Q intervention asset hash mismatch")
        with np.load(path, allow_pickle=False) as saved:
            arrays = {key: np.asarray(saved[key]) for key in saved.files}
        arrays["_sha256"] = str(record["sha256"])
        expected_keep = np.ones((1, 240), dtype=bool)
        expected_keep[:, 60] = False
        if (
            arrays["w1a_labels"].shape != (1, 240)
            or arrays["w1a_nuisance_labels"].shape != (1, 240)
            or arrays["w1a_benign_labels"].shape != (1, 240)
            or arrays["w1a_labels"].any()
            or np.count_nonzero(arrays["w1a_nuisance_labels"]) != 1
            or int(arrays["w1a_nuisance_labels"][0, 60]) != 1
            or not np.array_equal(
                np.asarray(arrays["w1a_valid_label_mask"], dtype=bool),
                expected_keep,
            )
            or not np.asarray(arrays["w1a_benign_valid_label_mask"], dtype=bool).all()
            or arrays["w1a_benign_labels"].any()
        ):
            raise ValueError(f"{group}: W1a pair labels were not retained")
        if (
            arrays.get("w1_anchor_tokens", np.empty(0)).shape
            != (11, 3, 15, 896)
            or any(
                arrays.get(f"w1a_probe_{target}_{arm}_tokens", np.empty(0)).shape
                != (1, 3, 15, 896)
                for target in ("normal", "weak")
                for arm in ("A", "C")
            )
        ):
            raise ValueError(f"{group}: W1a probe/anchor token inventory is malformed")
        if record["w1bp_primary"]:
            for key in (
                "w1bp_baseline",
                "w1bp_q2_cells",
                "w1bp_q3_cells",
                "w1bp_masked_cells",
                "w1bp_labels",
                "w1bp_valid_label_mask",
            ):
                if key not in arrays:
                    raise ValueError(f"{group}: primary W1b' asset lacks {key}")
            if (
                arrays["w1bp_q2_cells"].shape != (4, 3, 15, 896)
                or arrays["w1bp_q3_cells"].shape != (4, 3, 15, 896)
                or arrays["w1bp_baseline"].shape != (4, 3, 15, 896)
                or arrays["w1bp_masked_cells"].shape != (4, 3, 15, 896)
                or not np.asarray(arrays["w1bp_valid_label_mask"], dtype=bool).all()
                or arrays["w1bp_labels"].any()
                or record["w1bp"]["pixel_check_pass"] is not True
                or not all(
                    value <= 0.50
                    for value in record["w1bp"]["render_clipping_fractions"].values()
                )
                or record["w1bp"]["benign_seam_quality_pass"] is not True
            ):
                raise ValueError(f"{group}: W1b' quality/label contract failed")
        result[group] = arrays
    return result


def _supervised_intervention_views(
    assets_by_group: dict[str, dict],
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Shared labelled augmentation pool, identical for Q0/Q1/Q2/Q3."""
    result = {}
    for group, arrays in sorted(assets_by_group.items()):
        views = []

        def append_views(token_key: str, label_key: str, indices=None):
            token_values = np.asarray(arrays[token_key], dtype=np.float32)
            label_values = np.asarray(arrays[label_key], dtype=np.uint8)
            if token_values.ndim != 4 or token_values.shape[1:] != (3, 15, 896):
                raise ValueError(f"{group}/{token_key}: supervised token shape mismatch")
            if label_values.shape != (len(token_values), 240):
                raise ValueError(f"{group}/{label_key}: supervised label shape mismatch")
            selected = range(len(token_values)) if indices is None else indices
            for index in selected:
                views.append((token_values[int(index)], label_values[int(index)]))

        append_views("w1a_clean", "w1a_labels")
        append_views("w1a_nuisance", "w1a_nuisance_labels")
        append_views("w1a_benign", "w1a_benign_labels")
        if "w1bp_q2_cells" in arrays:
            append_views("w1bp_baseline", "w1bp_labels", indices=(0, 1))
            append_views("w1bp_q2_cells", "w1bp_labels")
            append_views("w1bp_q3_cells", "w1bp_labels")
        result[group] = views
    return result


def _load_fold_data(pool: pd.DataFrame, fold: int) -> tuple[list[dict], dict, dict]:
    train_rows = pool.loc[pool.fold.astype(int).ne(fold)].copy()
    index_rows = [
        {
            "series": str(row.series),
            "group": str(row.group),
            "fold": int(row.fold),
        }
        for row in train_rows.itertuples(index=False)
    ]
    labels_by_sequence = {}
    starts_by_sequence = {}
    for row in train_rows.itertuples(index=False):
        name = str(row.series)
        labels = np.load(str(row.label_path), mmap_mode="r", allow_pickle=False)
        starts = np.load(str(row.starts_path), mmap_mode="r", allow_pickle=False)
        if (
            labels.ndim != 1
            or len(labels) != int(row.T)
            or not np.isin(labels, (0, 1)).all()
            or starts.shape != (int(row.n_windows),)
        ):
            raise ValueError(f"{name}: training labels/starts differ from frozen metadata")
        labels_by_sequence[name] = labels
        starts_by_sequence[name] = starts
    return index_rows, labels_by_sequence, starts_by_sequence


def _smoke_subset(
    index_rows: list[dict],
    *,
    fold: int,
    assets_receipt: Path,
    max_groups: int,
) -> list[dict]:
    assets = _load_json(assets_receipt)
    context_groups = {
        str(record["group"])
        for record in assets["assets"]
        if bool(record["w1bp_primary"])
    }
    rows_by_group: dict[str, list[dict]] = {}
    for row in index_rows:
        rows_by_group.setdefault(str(row["group"]), []).append(row)
    eligible_context = sorted(context_groups & set(rows_by_group))
    if not eligible_context:
        raise ValueError(f"fold {fold}: smoke needs a fold-local primary W1b' group")
    chosen = set(sorted(rows_by_group)[: max(1, max_groups)])
    chosen.add(eligible_context[0])
    return [
        row
        for group in sorted(chosen)
        for row in rows_by_group[group]
    ]


def _run_grid(
    *,
    mode: str,
    pool_manifest: Path,
    frozen_fold_map: Path,
    token_store_receipt: Path,
    assets_receipt: Path,
    output_root: Path,
    smoke_fold: int,
    smoke_seed: int,
    smoke_groups: int,
    wait_for_gpu_slot: bool,
) -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W2-Q training requires S4LAB_DEVICE=cuda and CUDA")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, device=0)
    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    frozen = pd.read_csv(frozen_fold_map, dtype={"series": str, "group": str})
    pool_audit = verify_frozen_pool(pool, frozen)
    token_receipt = _load_json(token_store_receipt)
    if (
        token_receipt.get("status") != "PASS_W2Q_COLUMN_TOKEN_STORE"
        or token_receipt.get("format") != "S6_W2Q_COLUMN_MEAN_TOKENS_V1"
        or token_store_lineage_sha256(token_receipt) != EXPECTED_LINEAGE_SHA256
        or len(token_receipt.get("sequences", [])) != 511
    ):
        raise ValueError("W2-Q training requires the full frozen float32 token store")
    token_records = {
        str(record["series"]): record for record in token_receipt["sequences"]
    }
    if set(token_records) != set(pool.series.astype(str)):
        raise ValueError("W2-Q token store does not exactly cover the frozen pool")
    token_provenance = verify_token_records(pool, token_records)
    assets_meta = _load_json(assets_receipt)
    if (
        assets_meta.get("status") != "PASS_W2Q_INTERVENTION_ASSETS"
        or assets_meta.get("label_preservation_verified") is not True
    ):
        raise ValueError("W2-Q training requires complete label-checked W1 assets")
    provenance = {
        "pool_manifest_sha256": sha256_file(pool_manifest),
        "frozen_fold_map_sha256": sha256_file(frozen_fold_map),
        "token_store_receipt_sha256": sha256_file(token_store_receipt),
        "assets_receipt_sha256": sha256_file(assets_receipt),
        "training_grid_runner_sha256": sha256_file(Path(__file__)),
    }

    if mode == "full":
        folds = range(1, 6)
        seeds = SEEDS
        epochs = EPOCHS
    elif mode == "smoke":
        if smoke_fold not in range(1, 6) or smoke_seed not in SEEDS:
            raise ValueError("smoke fold/seed must be in the frozen run grid")
        folds = (smoke_fold,)
        seeds = (smoke_seed,)
        epochs = 1
    else:
        raise ValueError(mode)
    if (output_root / mode / "training_grid_receipt.json").exists():
        raise FileExistsError(
            f"refusing to overwrite prior W2-Q grid receipt: "
            f"{output_root / mode / 'training_grid_receipt.json'}"
        )

    tasks = []
    for fold in folds:
        all_rows, labels, starts = _load_fold_data(pool, fold)
        train_groups = {str(row["group"]) for row in all_rows}
        assets = _load_verified_assets(assets_receipt, train_groups=train_groups)
        index_rows = (
            all_rows
            if mode == "full"
            else _smoke_subset(
                all_rows,
                fold=fold,
                assets_receipt=assets_receipt,
                max_groups=smoke_groups,
            )
        )
        selected_names = {str(row["series"]) for row in index_rows}
        selected_groups = {str(row["group"]) for row in index_rows}
        labels = {key: value for key, value in labels.items() if key in selected_names}
        starts = {key: value for key, value in starts.items() if key in selected_names}
        token_subset = {
            str(row["series"]): token_records[str(row["series"])]
            for row in index_rows
        }
        assets = {key: value for key, value in assets.items() if key in selected_groups}
        augmented_by_group = _supervised_intervention_views(assets)
        for seed in seeds:
            fold_seed_dir = output_root / mode / f"fold{fold}" / f"seed{seed}"
            if mode == "full":
                arms = ARMS
            else:
                arms = ARMS
            for arm in arms:
                checkpoint = fold_seed_dir / f"{arm}.pt"
                history = fold_seed_dir / f"{arm}.steps.json"
                receipt_path = fold_seed_dir / f"{arm}.receipt.json"
                if any(path.exists() for path in (checkpoint, history, receipt_path)):
                    raise FileExistsError(
                        f"refusing to overwrite prior W2-Q task artifact in {fold_seed_dir}"
                    )
                teacher = (
                    fold_seed_dir / "Q1.pt" if arm in ("Q2", "Q3") else None
                )
                task_started = time.perf_counter()
                try:
                    result = train_one_model(
                        arm=arm,
                        seed=int(seed),
                        fold=int(fold),
                        index_rows=index_rows,
                        token_records=token_subset,
                        labels_by_sequence=labels,
                        starts_by_sequence=starts,
                        assets_by_group=assets,
                        augmented_by_group=augmented_by_group,
                        provenance=provenance,
                        checkpoint_path=checkpoint,
                        history_path=history,
                        teacher_checkpoint=teacher,
                        epochs=epochs,
                    )
                except FloatingPointError as error:
                    if checkpoint.exists():
                        raise RuntimeError("failed W2-Q attempt unexpectedly wrote a checkpoint")
                    failure_path = fold_seed_dir / f"{arm}.attempt1_failed.json"
                    if failure_path.exists():
                        raise FileExistsError(
                            f"refusing to overwrite prior W2-Q retry record {failure_path}"
                        )
                    _write_json(
                        failure_path,
                        {
                            "status": "FAILED_NONFINITE_RETRYING_WITH_REGISTERED_CLIP",
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "error": str(error),
                            "gradient_clip_retry": 1.0,
                        },
                    )
                    result = train_one_model(
                        arm=arm,
                        seed=int(seed),
                        fold=int(fold),
                        index_rows=index_rows,
                        token_records=token_subset,
                        labels_by_sequence=labels,
                        starts_by_sequence=starts,
                        assets_by_group=assets,
                        augmented_by_group=augmented_by_group,
                        provenance=provenance,
                        checkpoint_path=checkpoint,
                        history_path=history,
                        teacher_checkpoint=teacher,
                        clip_grad_norm=1.0,
                        epochs=epochs,
                    )
                    result["retry"] = {
                        "attempt1_failure": str(failure_path),
                        "attempt1_error": str(error),
                        "clip_grad_norm": 1.0,
                    }
                receipt = {
                    "status": result["status"],
                    "mode": mode,
                    "arm": arm,
                    "fold": int(fold),
                    "seed": int(seed),
                    "training_series": len(selected_names),
                    "training_groups": len(selected_groups),
                    "pool_audit": pool_audit,
                    "token_provenance": token_provenance,
                    "token_store_receipt_sha256": sha256_file(token_store_receipt),
                    "asset_receipt_sha256": sha256_file(assets_receipt),
                    "elapsed_wall_seconds": float(time.perf_counter() - task_started),
                    **result,
                }
                _write_json(receipt_path, receipt)
                tasks.append(
                    {
                        "arm": arm,
                        "fold": int(fold),
                        "seed": int(seed),
                        "status": receipt["status"],
                        "receipt": str(receipt_path),
                        "receipt_sha256": sha256_file(receipt_path),
                        "checkpoint_sha256": result["checkpoint_sha256"],
                        "steps": int(result["training"]["steps"]),
                    }
                )
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"W2-Q completed arm={arm} fold={fold} seed={seed} "
                    f"status={receipt['status']}",
                    flush=True,
                )

    full_grid = mode == "full"
    expected_tasks = 60 if full_grid else 4
    if len(tasks) != expected_tasks:
        raise RuntimeError(f"W2-Q produced {len(tasks)} task receipts, expected {expected_tasks}")
    payload = {
        "status": "PASS_W2Q_TRAINING_GRID" if full_grid else "SMOKE_ONLY_NOT_RESULT",
        "mode": mode,
        "folds": list(folds),
        "seeds": list(seeds),
        "arms": list(ARMS),
        "epochs": epochs,
        "task_count": len(tasks),
        "tasks": tasks,
        "token_store_receipt_sha256": sha256_file(token_store_receipt),
        "asset_receipt_sha256": sha256_file(assets_receipt),
        "lineage_sha256": EXPECTED_LINEAGE_SHA256,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(output_root / mode / "training_grid_receipt.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--frozen-fold-map", type=Path, required=True)
    parser.add_argument("--token-store-receipt", type=Path, required=True)
    parser.add_argument("--assets-receipt", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--smoke-fold", type=int, default=1)
    parser.add_argument("--smoke-seed", type=int, default=SEEDS[0])
    parser.add_argument("--smoke-groups", type=int, default=3)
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
    run_id = f"S6_W2Q_train_pid-{os.getpid()}_{time.time_ns()}"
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
        result = _run_grid(
            mode=args.mode,
            pool_manifest=args.pool_manifest,
            frozen_fold_map=args.frozen_fold_map,
            token_store_receipt=args.token_store_receipt,
            assets_receipt=args.assets_receipt,
            output_root=args.output_root,
            smoke_fold=args.smoke_fold,
            smoke_seed=args.smoke_seed,
            smoke_groups=args.smoke_groups,
            wait_for_gpu_slot=args.wait_for_gpu_slot,
        )
        print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))
    finally:
        if lock_dir is not None:
            release_shared_gpu_slot(lock_dir, run_id=run_id)


if __name__ == "__main__":
    main()
