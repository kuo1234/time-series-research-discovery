"""Immutable identity binding for the reused W2-R baseline fits and OOF scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


APPROVED_W2R_SOURCE = "kuo:~/HDD/S6_W2R_RUN_20261210"
W2R_STORE_ARRAY_FILES = (
    "e_features.float32",
    "window_starts.int32",
    "valid_windows.uint8",
    "selection_reference_index.int16",
    "selection_argmax_patch_index.uint8",
    "selection_distance.float32",
)
ALIGN_EVALUATOR_FILES = (
    "run_align_analysis.py",
    "align_analysis_utils.py",
    "align_contract.py",
    "align_binding.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def fit_receipt_count(folds: Sequence[int], seeds: Sequence[int]) -> int:
    return len(set(map(int, folds))) * len(set(map(int, seeds)))


def _safe_store_relative(value: str) -> str:
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe W2-R store inventory path: {value!r}")
    return path.as_posix()


def _sequence_key(name: str) -> str:
    return hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:24]


def _checked_file(root: Path, path: Path, role: str, **identity) -> dict:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{role} escapes its approved root: {path}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{role} is not a regular file: {resolved}")
    before = resolved.stat()
    digest = sha256_file(resolved)
    after = resolved.stat()
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
    ):
        raise RuntimeError(f"{role} changed while its SHA-256 was calculated")
    return {
        "role": role,
        "path": str(resolved),
        "sha256": digest,
        **identity,
    }


def _metric_vendor_inventory(vendor: Path) -> list[dict]:
    root = vendor.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"metric vendor must be a directory: {root}")
    rows = []
    for path in sorted(root.rglob("*.py")):
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f"metric evaluator source escapes vendor root: {path}")
        rows.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "path": str(resolved),
                "sha256": sha256_file(resolved),
            }
        )
    if not rows:
        raise ValueError(f"metric vendor has no Python implementation files: {root}")
    return rows


def _store_inventory(
    feature_store: Path,
    copy_receipt_path: Path,
) -> dict:
    store_root = feature_store.expanduser().resolve(strict=True)
    receipt_path = copy_receipt_path.expanduser().resolve(strict=True)
    receipt = json.loads(receipt_path.read_text())
    index_path = store_root / "index.json"
    index = json.loads(index_path.read_text())
    token_file = _safe_store_relative(
        str(
            index.get(
                "token_file",
                "pcw_tokens.float16"
                if index.get("token_dtype") == "float16"
                else "pcw_tokens.float32",
            )
        )
    )
    if (
        receipt.get("status") != "PASS_S6_ALIGN_SOURCE_COPY_SHA256"
        or receipt.get("source") != APPROVED_W2R_SOURCE
        or receipt.get("source_read_only") is not True
        or receipt.get("staged_root") != str(store_root)
        or index.get("token_dtype") != "float16"
    ):
        raise ValueError("W2-R fp16 store receipt is not an approved verified source")

    rows = receipt.get("files")
    if not isinstance(rows, list) or len(rows) != int(receipt.get("file_count", -1)):
        raise ValueError("W2-R source receipt has a malformed file inventory")
    by_path = {}
    for row in rows:
        relative = _safe_store_relative(str(row.get("relative_path", "")))
        source_sha = str(row.get("source_sha256", ""))
        stored_sha = str(row.get("staged_sha256", ""))
        if (
            relative in by_path
            or len(source_sha) != 64
            or source_sha != stored_sha
            or any(char not in "0123456789abcdef" for char in source_sha)
        ):
            raise ValueError(f"invalid W2-R source receipt row: {relative}")
        by_path[relative] = row

    required = {
        "index.json",
        token_file,
        *W2R_STORE_ARRAY_FILES,
        *(f"folds/fold_{fold}.json" for fold in range(1, 6)),
    }
    required.update(
        relative
        for relative in by_path
        if relative.startswith("pcw_states/")
    )
    if not required.issubset(by_path):
        raise ValueError(
            f"W2-R source receipt omits store identity files: "
            f"{sorted(required - set(by_path))[:5]}"
        )
    if sha256_file(index_path) != by_path["index.json"]["staged_sha256"]:
        raise ValueError("W2-R index differs from its verified source receipt")

    verified_files = {}
    for relative, row in sorted(by_path.items()):
        path = (store_root / relative).resolve(strict=True)
        if not path.is_relative_to(store_root) or not path.is_file():
            raise ValueError(f"unsafe or missing W2-R store file: {relative}")
        before = path.stat()
        digest = sha256_file(path)
        after = path.stat()
        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or digest != row["staged_sha256"]
            or after.st_size != int(row["bytes"])
            or after.st_mtime_ns != int(row["staged_mtime_ns"])
        ):
            raise ValueError(
                f"W2-R store file changed after source verification: {relative}"
            )
        verified_files[relative] = {
            "sha256": digest,
            "bytes": int(after.st_size),
            "mtime_ns": int(after.st_mtime_ns),
        }

    return {
        "root": str(store_root),
        "index_sha256": by_path["index.json"]["staged_sha256"],
        "token_dtype": "float16",
        "token_file": token_file,
        "token_file_sha256": by_path[token_file]["staged_sha256"],
        "selection_and_mask_files": {
            relative: by_path[relative]["staged_sha256"]
            for relative in sorted(required)
            if relative.startswith("selection_")
            or relative in {"valid_windows.uint8", "window_starts.int32"}
            or relative.startswith("folds/")
        },
        "copy_receipt_path": str(receipt_path),
        "copy_receipt_sha256": sha256_file(receipt_path),
        "verification_mode": receipt.get(
            "verification_mode", "verified_staged_copy"
        ),
        "files": {
            relative: verified_files[relative] for relative in sorted(by_path)
        },
    }


def build_w2r_reuse_binding(
    *,
    training_root: Path,
    feature_store: Path,
    copy_receipt_path: Path,
    pool_manifest: Path,
    metric_lab_path: Path,
    metric_vendor_path: Path,
    align_evaluator_root: Path,
    folds: Sequence[int],
    seeds: Sequence[int],
    reused_arm_map: Mapping[str, str],
    heldout_by_fold: Mapping[int, Sequence[str]],
    standardizer_state_sha256_by_fold: Mapping[int, str],
) -> dict:
    """Hash every reused model, receipt, OOF file, store identity, and evaluator."""
    root = training_root.expanduser().resolve(strict=True)
    pool_path = pool_manifest.expanduser().resolve(strict=True)
    lab_path = metric_lab_path.expanduser().resolve(strict=True)
    vendor_path = metric_vendor_path.expanduser().resolve(strict=True)
    align_root = align_evaluator_root.expanduser().resolve(strict=True)
    fold_ids = tuple(sorted(int(fold) for fold in folds))
    seed_ids = tuple(sorted(int(seed) for seed in seeds))
    if (
        fold_ids != (1, 2, 3, 4, 5)
        or not seed_ids
        or not reused_arm_map
        or set(map(int, heldout_by_fold)) != set(fold_ids)
        or set(map(int, standardizer_state_sha256_by_fold)) != set(fold_ids)
    ):
        raise ValueError("W2-R reuse binding requires all five frozen folds")
    scaler_hashes = {
        str(fold): str(standardizer_state_sha256_by_fold[fold])
        for fold in fold_ids
    }
    if any(
        len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
        for value in scaler_hashes.values()
    ):
        raise ValueError("W2-R fold scaler identity must be a SHA-256")

    artifacts = [
        {
            "role": "pool_manifest",
            "path": str(pool_path),
            "sha256": sha256_file(pool_path),
        },
        _checked_file(root.parent, root.parent / "train_supervisor.json", "supervisor"),
    ]
    fold_receipts = []
    fits = []
    oof_predictions = []
    for fold in fold_ids:
        fold_receipt = root / f"fold_{fold}" / "fold_receipt.json"
        row = _checked_file(
            root,
            fold_receipt,
            "w2r_fold_receipt",
            fold=fold,
        )
        fold_receipts.append(row)
        artifacts.append(row)
        heldout_names = tuple(sorted(map(str, heldout_by_fold[fold])))
        if not heldout_names or len(set(heldout_names)) != len(heldout_names):
            raise ValueError(f"fold {fold}: invalid held-out OOF inventory")
        for align_arm, source_arm in sorted(reused_arm_map.items()):
            for seed in seed_ids:
                checkpoint = (
                    root / "models" / f"fold_{fold}" / source_arm / f"seed_{seed}.pt"
                )
                fit_receipt = checkpoint.with_suffix(".receipt.json")
                checkpoint_row = _checked_file(
                    root,
                    checkpoint,
                    "w2r_checkpoint",
                    fold=fold,
                    align_arm=align_arm,
                    source_arm=source_arm,
                    seed=seed,
                    scaler_state_sha256=scaler_hashes[str(fold)],
                )
                receipt_row = _checked_file(
                    root,
                    fit_receipt,
                    "w2r_fit_receipt",
                    fold=fold,
                    align_arm=align_arm,
                    source_arm=source_arm,
                    seed=seed,
                )
                fits.append(
                    {
                        "align_arm": align_arm,
                        "source_arm": source_arm,
                        "seed": seed,
                        "fold": fold,
                        "checkpoint_sha256": checkpoint_row["sha256"],
                        "fit_receipt_sha256": receipt_row["sha256"],
                        "scaler_state_sha256": scaler_hashes[str(fold)],
                    }
                )
                artifacts.extend((checkpoint_row, receipt_row))
                for sequence in heldout_names:
                    prediction = (
                        root
                        / "oof"
                        / f"fold_{fold}"
                        / source_arm
                        / f"seed_{seed}"
                        / f"{_sequence_key(sequence)}.npz"
                    )
                    prediction_row = _checked_file(
                        root,
                        prediction,
                        "w2r_oof",
                        fold=fold,
                        align_arm=align_arm,
                        source_arm=source_arm,
                        seed=seed,
                        sequence=sequence,
                    )
                    oof_predictions.append(
                        {
                            "align_arm": align_arm,
                            "source_arm": source_arm,
                            "seed": seed,
                            "fold": fold,
                            "sequence": sequence,
                            "sha256": prediction_row["sha256"],
                        }
                    )
                    artifacts.append(prediction_row)

    store = _store_inventory(feature_store, copy_receipt_path)
    copy_receipt = Path(store["copy_receipt_path"])
    artifacts.append(
        {
            "role": "w2r_copy_receipt",
            "path": str(copy_receipt),
            "sha256": store["copy_receipt_sha256"],
        }
    )
    store_index = Path(store["root"]) / "index.json"
    artifacts.append(
        {
            "role": "w2r_store_index",
            "path": str(store_index.resolve()),
            "sha256": store["index_sha256"],
        }
    )

    metric_lab_row = _checked_file(
        lab_path.parent, lab_path, "metric_evaluator"
    )
    align_evaluator_rows = [
        _checked_file(align_root, align_root / name, "align_metric_evaluator")
        for name in ALIGN_EVALUATOR_FILES
    ]
    vendor_sources = _metric_vendor_inventory(vendor_path)
    for source in vendor_sources:
        artifacts.append(
            {
                "role": "metric_vendor_source",
                "path": source["path"],
                "sha256": source["sha256"],
            }
        )
    artifacts.append(metric_lab_row)
    artifacts.extend(align_evaluator_rows)
    artifacts.sort(
        key=lambda row: (
            row["role"],
            int(row.get("fold", 0)),
            str(row.get("align_arm", "")),
            int(row.get("seed", 0)),
            str(row.get("sequence", "")),
            row["path"],
        )
    )

    binding = {
        "schema": "S6_ALIGN_W2R_REUSE_BINDING_A2_V1",
        "w2r_training_root": str(root),
        "folds": list(fold_ids),
        "seeds": list(seed_ids),
        "reused_arm_map": {
            str(arm): str(source)
            for arm, source in sorted(reused_arm_map.items())
        },
        "standardizer_state_sha256_by_fold": scaler_hashes,
        "store": store,
        "evaluator": {
            "function": "lab.vus_pr",
            "window_parameter": 100,
            "lab_path": metric_lab_row["path"],
            "lab_sha256": metric_lab_row["sha256"],
            "vendor_root": str(vendor_path),
            "vendor_python_sources": vendor_sources,
            "align_evaluator_sources": align_evaluator_rows,
        },
        "w2r_supervisor_sha256": next(
            row["sha256"] for row in artifacts if row["role"] == "supervisor"
        ),
        "w2r_fold_receipts": fold_receipts,
        "reused_fits": fits,
        "reused_oof_predictions": oof_predictions,
        "artifacts": artifacts,
        "fit_counts": {
            arm: len(seed_ids) * len(fold_ids)
            for arm in sorted(reused_arm_map)
        },
        "oof_prediction_counts": {
            arm: sum(
                len(heldout_by_fold[fold]) * len(seed_ids)
                for fold in fold_ids
            )
            for arm in sorted(reused_arm_map)
        },
        "selection_contract": (
            "frozen W2-R selection cache; K=8; shared reference indices, "
            "selected patch indices, validity mask, and fp16 token store"
        ),
    }
    binding["binding_sha256"] = sha256_json(binding)
    return binding


def verify_w2r_reuse_binding(binding: dict) -> dict:
    """Fail closed if any bound W2-R, store, or evaluator file has changed."""
    if (
        binding.get("schema") != "S6_ALIGN_W2R_REUSE_BINDING_A2_V1"
        or binding.get("binding_sha256") != sha256_json(
            {key: value for key, value in binding.items() if key != "binding_sha256"}
        )
    ):
        raise ValueError("W2-R reuse binding receipt is malformed or modified")

    for row in binding.get("artifacts", []):
        path = Path(str(row.get("path", "")))
        if not path.is_file() or sha256_file(path) != row.get("sha256"):
            raise ValueError(
                f"bound W2-R/evaluator artifact changed: {row.get('role')} {path}"
            )

    store = binding["store"]
    store_root = Path(store["root"]).resolve(strict=True)
    receipt_path = Path(store["copy_receipt_path"]).resolve(strict=True)
    receipt = json.loads(receipt_path.read_text())
    if (
        sha256_file(receipt_path) != store["copy_receipt_sha256"]
        or receipt.get("staged_root") != str(store_root)
        or receipt.get("source_read_only") is not True
    ):
        raise ValueError("bound W2-R store receipt changed or points elsewhere")
    receipt_rows = {
        _safe_store_relative(str(row.get("relative_path", ""))): row
        for row in receipt.get("files", [])
    }
    if set(receipt_rows) != set(store["files"]):
        raise ValueError("bound W2-R store file inventory changed")
    for relative, expected in store["files"].items():
        path = (store_root / relative).resolve(strict=True)
        if not path.is_relative_to(store_root) or not path.is_file():
            raise ValueError(f"bound W2-R store file is absent/unsafe: {relative}")
        stat = path.stat()
        receipt_row = receipt_rows[relative]
        if (
            expected["sha256"] != receipt_row.get("staged_sha256")
            or expected["sha256"] != receipt_row.get("source_sha256")
            or int(stat.st_size) != expected["bytes"]
            or int(stat.st_mtime_ns) != expected["mtime_ns"]
        ):
            raise ValueError(f"bound W2-R store file identity changed: {relative}")

    evaluator = binding["evaluator"]
    vendor_root = Path(evaluator["vendor_root"]).resolve(strict=True)
    current_vendor = _metric_vendor_inventory(vendor_root)
    if current_vendor != evaluator["vendor_python_sources"]:
        raise ValueError("bound metric evaluator vendor inventory changed")
    if (
        sha256_file(Path(evaluator["lab_path"])) != evaluator["lab_sha256"]
        or not binding.get("w2r_fold_receipts")
        or len(binding.get("reused_fits", []))
        != sum(binding["fit_counts"].values())
        or len(binding.get("reused_oof_predictions", []))
        != sum(binding["oof_prediction_counts"].values())
    ):
        raise ValueError("W2-R reuse binding inventory/count validation failed")
    return {
        "status": "PASS_S6_ALIGN_W2R_REUSE_BINDING",
        "binding_sha256": binding["binding_sha256"],
        "fit_counts": dict(binding["fit_counts"]),
        "oof_prediction_counts": dict(binding["oof_prediction_counts"]),
        "evaluator_sha256": evaluator["lab_sha256"],
    }


__all__ = [
    "APPROVED_W2R_SOURCE",
    "ALIGN_EVALUATOR_FILES",
    "build_w2r_reuse_binding",
    "fit_receipt_count",
    "sha256_file",
    "sha256_json",
    "verify_w2r_reuse_binding",
]
