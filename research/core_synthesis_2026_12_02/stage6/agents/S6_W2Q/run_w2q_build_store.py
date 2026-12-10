#!/usr/bin/env python3
"""Re-encode the frozen P5 pool into the W2-Q layer-4/8/12 token store."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
    LAYERS,
    MAX_ENCODER_PARITY_ABS_DIFF,
    compare_encoder_and_pcw_parity,
    encode_column_batch,
    finalize_sequence_token_memmap,
    sha256_file,
    verify_frozen_pool,
    write_store_receipt,
)

HERE = Path(__file__).resolve().parent
W0_DIR = HERE.parent / "S6_W0"
W2R_DIR = HERE.parent / "S6_W2R"
S6_CODE = HERE.parents[2]
S5_CODE = S6_CODE / "stage5" / "agents" / "S5_P5"
DEFAULT_BATCH_SIZE = 64
DEFAULT_GPU_FRACTION = 0.08
EXPECTED_POOL_ROWS = 511


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q build receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _read_labels(path: Path, expected_length: int, series: str) -> np.ndarray:
    labels = np.asarray(np.load(path, mmap_mode="r", allow_pickle=False), dtype=np.int8)
    if (
        labels.shape != (expected_length,)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError(f"{series}: prepared point labels do not match P5 sequence length")
    return labels


def _pool_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"frozen P5 pool manifest is missing: {path}")
    pool = pd.read_csv(path, dtype={"series": str, "group": str})
    required = {
        "series",
        "group",
        "fold",
        "n_windows",
        "T",
        "crop",
        "starts_path",
        "label_path",
    }
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 pool manifest lacks columns: {sorted(required-pool.columns)}")
    return pool


def _image_batch(lab, normalized: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            lab.draw(
                lab.resample(
                    normalized[int(start) : int(start) + 240],
                    240,
                )
            )
            for start in starts
        ]
    ).astype(np.uint8)


def _encoder_parity(
    *,
    lab,
    image_batch: np.ndarray,
    token_batch: np.ndarray,
    p5_rr,
    s6_scoring,
) -> dict:
    direct = lab.enc().tokens(np.ascontiguousarray(image_batch), layers=LAYERS)
    direct_numpy = {
        int(layer): direct[layer].detach().float().cpu().numpy().reshape(
            len(image_batch), 225, 896
        )
        for layer in LAYERS
    }
    cached = lab.tokens(np.ascontiguousarray(image_batch), layers=(12,), tag="S6_W2Q parity")
    cached_layer12 = np.asarray(cached[12], dtype=np.float32)
    if token_batch.shape != (len(image_batch), 3, 15, 896):
        raise ValueError("W2-Q parity token batch has unexpected shape")
    result = compare_encoder_and_pcw_parity(
        actual_layers=direct_numpy,
        cached_layer12=cached_layer12,
        p5_rr_module=p5_rr,
        s6_scoring_module=s6_scoring,
        encoder_tolerance=MAX_ENCODER_PARITY_ABS_DIFF,
    )
    return result


def _import_runtime(*, lab_path: Path, p5_code: Path, data_dir: Path, cache_dir: Path):
    if str(p5_code) not in sys.path:
        sys.path.insert(0, str(p5_code))
    lab = _load_module(lab_path.resolve(), "s6_w2q_build_lab")
    lab.DATA = data_dir.resolve()
    lab.CACHE = cache_dir.resolve()
    lab.DEVICE = "cuda"
    if not hasattr(lab, "enc") or not hasattr(lab, "draw") or not hasattr(lab, "own"):
        raise RuntimeError("S4 lab renderer/encoder API is incomplete")
    p5_parity = _load_module(p5_code / "p5_parity.py", "s6_w2q_p5_parity")
    p5_rr = _load_module(p5_code / "rr_features.py", "s6_w2q_p5_rr_features")
    if str(W0_DIR) not in sys.path:
        sys.path.insert(0, str(W0_DIR))
    s6_scoring = _load_module(W0_DIR / "s6_scoring.py", "s6_w2q_s6_scoring")
    s6_lab = _load_module(lab_path.resolve(), "s6_w2q_renderer_reference")
    return lab, p5_parity, p5_rr, s6_scoring, s6_lab


def build_store(
    *,
    pool_manifest: Path,
    frozen_fold_map: Path,
    p5_code: Path,
    lab_path: Path,
    data_dir: Path,
    cache_dir: Path,
    store_root: Path,
    receipt_path: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_sequences: int | None = None,
) -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W2-Q token extraction requires S4LAB_DEVICE=cuda and CUDA")
    weights = os.environ.get("S4LAB_WEIGHTS", "")
    if not weights or weights == "/nonexistent/p5_development_encoder_forbidden.pt":
        raise RuntimeError("W2-Q encoder extraction requires the frozen CLIP weights")
    if batch_size != DEFAULT_BATCH_SIZE:
        raise ValueError(f"W2-Q extraction fixes the batch size at {DEFAULT_BATCH_SIZE}")
    if max_sequences is not None and max_sequences < 1:
        raise ValueError("--max-sequences must be positive")
    if receipt_path.resolve() == (store_root / "store_receipt.json").resolve():
        raise ValueError(
            "--receipt must differ from store_root/store_receipt.json; the build "
            "receipt and canonical store receipt carry different inventories"
        )
    if receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q build receipt: {receipt_path}")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(DEFAULT_GPU_FRACTION, device=0)
    pool = _pool_manifest(pool_manifest)
    frozen = pd.read_csv(frozen_fold_map, dtype={"series": str, "group": str})
    pool_audit = verify_frozen_pool(pool, frozen)
    if len(pool) != EXPECTED_POOL_ROWS:
        raise AssertionError("frozen pool size changed after audit")
    if max_sequences is not None:
        pool = pool.sort_values("series", kind="stable").head(max_sequences).reset_index(drop=True)

    lab, p5_parity, p5_rr, s6_scoring, renderer_reference = _import_runtime(
        lab_path=lab_path,
        p5_code=p5_code,
        data_dir=data_dir,
        cache_dir=cache_dir,
    )
    lab.enc()  # initialize the frozen encoder before counting/encoding
    output_records = []
    parity = None
    encoder_forwards = 0
    started = time.perf_counter()
    expected_pool_lineage = EXPECTED_LINEAGE_SHA256
    lineage_path = pool_manifest.parent / "p5_training_lineage_exclusion_v1.csv"
    if lineage_path.is_file():
        observed_lineage = sha256_file(lineage_path)
        if observed_lineage != expected_pool_lineage:
            raise RuntimeError("P5 lineage exclusion manifest hash differs from frozen S5_DATA")

    for sequence_number, row in enumerate(pool.itertuples(index=False), start=1):
        series = str(row.series)
        values = p5_parity.data_only_series(series, bool(row.crop), lab)
        starts = np.asarray(lab.starts_of(len(values), 240, 60), dtype=np.int64)
        expected_starts = np.asarray(
            np.load(str(row.starts_path), mmap_mode="r", allow_pickle=False),
            dtype=np.int64,
        )
        if (
            len(values) != int(row.T)
            or len(starts) != int(row.n_windows)
            or not np.array_equal(starts, expected_starts)
        ):
            raise ValueError(f"{series}: sequence geometry differs from frozen P5 metadata")
        labels = _read_labels(Path(str(row.label_path)), len(values), series)
        del labels  # Labels are validated here; fitting reads them only in the training runner.
        normalized = lab.own(values)
        sequence_dir = store_root / "sequences"
        sequence_dir.mkdir(parents=True, exist_ok=True)
        destination = sequence_dir / f"{series}.npy"
        if destination.exists():
            raise FileExistsError(
                f"refusing to overwrite existing W2-Q token sequence: {destination}"
            )
        temporary = destination.with_name(
            destination.name + f".tmp.{os.getpid()}"
        )
        features = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float32,
            shape=(len(starts), 3, 15, 896),
        )
        try:
            for begin in range(0, len(starts), batch_size):
                chunk_starts = starts[begin : begin + batch_size]
                images = _image_batch(lab, normalized, chunk_starts)
                if sequence_number == 1 and begin == 0:
                    expected_images = np.stack(
                        [
                            renderer_reference.draw(
                                renderer_reference.resample(
                                    normalized[int(start) : int(start) + 240], 240
                                )
                            )
                            for start in chunk_starts
                        ]
                    ).astype(np.uint8)
                    if not np.array_equal(images, expected_images):
                        raise AssertionError(f"{series}: S4 renderer parity failed")
                with torch.no_grad():
                    encoded = encode_column_batch(lab.enc(), images)
                features[begin : begin + len(images)] = encoded
                encoder_forwards += len(images)
                if parity is None:
                    parity = _encoder_parity(
                        lab=lab,
                        image_batch=images[: min(2, len(images))],
                        token_batch=encoded[: min(2, len(images))],
                        p5_rr=p5_rr,
                        s6_scoring=s6_scoring,
                    )
            features.flush()
            del features
            record = finalize_sequence_token_memmap(
                store_root,
                series=series,
                group=str(row.group),
                fold=int(row.fold),
                starts=starts,
                temporary_path=temporary,
            )
        except BaseException:
            if "features" in locals():
                try:
                    features.flush()
                    features._mmap.close()
                except Exception:
                    pass
                del features
            temporary.unlink(missing_ok=True)
            raise
        output_records.append(
            {
                **record,
                "data_sha256": sha256_file(Path(data_dir) / f"{series}.csv"),
                "labels_sha256": sha256_file(Path(str(row.label_path))),
                "source_starts_path": str(row.starts_path),
            }
        )
        print(
            f"W2-Q tokens {sequence_number}/{len(pool)} {series} "
            f"windows={len(starts)} elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
        del values, normalized

    if parity is None:
        raise RuntimeError("W2-Q extraction produced no encoder parity check")
    full_pool = max_sequences is None
    total_windows = sum(int(record["n_windows"]) for record in output_records)
    if full_pool and (
        len(output_records) != 511 or total_windows != 101_998
    ):
        raise RuntimeError("full W2-Q token store does not cover the frozen pool")
    payload = {
        "status": "PASS_W2Q_COLUMN_TOKEN_STORE" if full_pool else "SMOKE_ONLY_NOT_RESULT",
        "format": "S6_W2Q_COLUMN_MEAN_TOKENS_V1",
        "pool_audit": pool_audit,
        "encoded_sequences": len(output_records),
        "encoded_windows": total_windows,
        "layers": list(LAYERS),
        "token_shape_per_window": [3, 15, 896],
        "token_dtype": "float32",
        "stored_full_patch_grids": False,
        "encoder_forwards": encoder_forwards,
        "renderer_parity": "PASS",
        "encoder_pcw_parity": parity,
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "lineage_sha256": expected_pool_lineage,
        "code_sha256": {
            "runner": sha256_file(Path(__file__)),
            "store": sha256_file(HERE / "w2q_store.py"),
        },
        "input_code_sha256": {
            "lab": sha256_file(lab_path),
            "p5_parity": sha256_file(p5_code / "p5_parity.py"),
            "p5_rr_features": sha256_file(p5_code / "rr_features.py"),
            "s6_scoring": sha256_file(W0_DIR / "s6_scoring.py"),
        },
        "sequences": output_records,
    }
    if full_pool:
        store_payload = write_store_receipt(
            store_root,
            records=output_records,
            pool_audit=pool_audit,
            code_sha256=sha256_file(Path(__file__)),
            inputs={
                "pool_manifest_sha256": sha256_file(pool_manifest),
                "frozen_fold_map_sha256": sha256_file(frozen_fold_map),
                "lineage_sha256": expected_pool_lineage,
                "renderer_encoder_pcw_parity": parity,
            },
        )
        payload["store_receipt_sha256"] = hashlib.sha256(
            json.dumps(store_payload, sort_keys=True).encode()
        ).hexdigest()
    _write_json(receipt_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--frozen-fold-map", type=Path, required=True)
    parser.add_argument("--p5-code", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--store-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--wait-for-gpu-slot",
        action="store_true",
        help="wait for the shared S4 GPU slot/resource gate before initializing CUDA",
    )
    args = parser.parse_args()

    if str(W2R_DIR) not in sys.path:
        sys.path.insert(0, str(W2R_DIR))
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    run_id = f"S6_W2Q_store_pid-{os.getpid()}_{time.time_ns()}"
    lock_dir = None
    try:
        from w2r_resources import acquire_shared_gpu_slot, release_shared_gpu_slot

        lock_dir, reservation = acquire_shared_gpu_slot(
            ledger,
            run_id=run_id,
            requested_fraction=DEFAULT_GPU_FRACTION,
            wait=args.wait_for_gpu_slot,
        )
        print("W2Q_GPU_RESERVATION=" + json.dumps(reservation, sort_keys=True), flush=True)
        result = build_store(
            pool_manifest=args.pool_manifest,
            frozen_fold_map=args.frozen_fold_map,
            p5_code=args.p5_code,
            lab_path=args.lab,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            store_root=args.store_root,
            receipt_path=args.receipt,
            batch_size=args.batch_size,
            max_sequences=args.max_sequences,
        )
        print(json.dumps({key: value for key, value in result.items() if key != "sequences"}, indent=2))
    finally:
        if lock_dir is not None:
            release_shared_gpu_slot(lock_dir, run_id=run_id)


if __name__ == "__main__":
    main()
