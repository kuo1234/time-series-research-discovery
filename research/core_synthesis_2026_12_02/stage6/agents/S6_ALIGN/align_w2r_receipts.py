"""Fail-closed validation of the W2-R receipt schema consumed by S6_ALIGN."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence


BASE_RECIPE_FIELDS = (
    "epochs",
    "batch_size",
    "optimizer",
    "learning_rate",
    "weight_decay",
    "parameter_count",
)
PRIMARY_RECIPE_FIELDS = (
    "effective_batch_size",
    "microbatch_size",
    "gradient_accumulation_microbatches",
    "token_storage_dtype",
)
MAX_W2R_FIT_FRACTION = 0.25
DEFERRED_RECEIPT_NAME = "train_supervisor_deferred.json"


def sha256_file_stable(path: Path) -> dict:
    """Hash a read-only artifact and reject a concurrent size/mtime change."""
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(f"expected a regular file: {resolved}")
    before = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = resolved.stat()
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
    ):
        raise RuntimeError(f"file changed while hashing: {resolved}")
    return {
        "path": str(resolved),
        "sha256": digest.hexdigest(),
        "bytes": int(after.st_size),
        "mtime_ns": int(after.st_mtime_ns),
    }


def assert_sha256(path: Path, expected_sha256: str, *, role: str) -> dict:
    """Compare a file's current SHA-256 to a recorded source identity."""
    expected = str(expected_sha256)
    if (
        len(expected) != 64
        or any(character not in "0123456789abcdef" for character in expected)
    ):
        raise ValueError(f"{role}: expected SHA-256 is missing or malformed")
    identity = sha256_file_stable(path)
    if identity["sha256"] != expected:
        raise ValueError(
            f"{role}: SHA-256 mismatch for {identity['path']}: "
            f"{identity['sha256']} != {expected}"
        )
    return identity


def validate_fit_receipt_identity(
    receipt: Mapping,
    *,
    expected_arm: str,
    expected_fold: int,
    expected_seed: int,
    role: str,
) -> None:
    """Validate only identity keys actually present in W2-R fit receipts."""
    if not isinstance(receipt, Mapping):
        raise ValueError(f"{role}: fit receipt is not an object")
    try:
        identity = (
            str(receipt["arm"]),
            int(receipt["fold"]),
            int(receipt["seed"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{role}: fit receipt lacks arm/fold/seed identity") from exc
    expected = (str(expected_arm), int(expected_fold), int(expected_seed))
    if receipt.get("status") != "PASS_TRAINED" or identity != expected:
        raise ValueError(
            f"{role}: fit receipt identity/status mismatch; "
            f"observed={(receipt.get('status'), *identity)}, expected="
            f"{('PASS_TRAINED', *expected)}"
        )


def fit_recipe_settings(
    receipt: Mapping,
    *,
    arm: str,
    expected_fold: int,
    expected_seed: int,
    expected_recipe: Mapping,
    expected_parameter_count: int | None = None,
) -> dict:
    """Return a normalized settings hash using fields present in W2-R receipts.

    W2-R does not write a ``recipe_sha256`` field. The hash is therefore
    computed from the actual frozen settings in each fit receipt. B predates
    the microbatch receipt fields; the primary C/C-shuffle schema includes them.
    """
    validate_fit_receipt_identity(
        receipt,
        expected_arm=arm,
        expected_fold=expected_fold,
        expected_seed=expected_seed,
        role=f"W2-R {arm} fold {expected_fold} seed {expected_seed}",
    )
    fields = BASE_RECIPE_FIELDS + (
        PRIMARY_RECIPE_FIELDS if arm in ("C", "C-shuffle") else ()
    )
    missing = [field for field in fields if field not in receipt]
    if missing:
        raise ValueError(
            f"W2-R {arm} fold {expected_fold} seed {expected_seed}: "
            f"receipt lacks frozen recipe fields {missing}"
        )
    settings = {field: receipt[field] for field in fields}
    for field, expected in expected_recipe.items():
        if field in fields and settings[field] != expected:
            raise ValueError(
                f"W2-R {arm} fold {expected_fold} seed {expected_seed}: "
                f"recipe field {field}={settings[field]!r}, expected {expected!r}"
            )
    try:
        learning_rate = float(settings["learning_rate"])
        weight_decay = float(settings["weight_decay"])
        parameter_count = int(settings["parameter_count"])
        epochs = int(settings["epochs"])
        batch_size = int(settings["batch_size"])
        fraction = float(receipt["cuda_memory_fraction"])
        pos_weight = float(receipt["pos_weight"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"W2-R {arm} fold {expected_fold} seed {expected_seed}: "
            "recipe/resource fields have invalid types"
        ) from exc
    if (
        not math.isfinite(fraction)
        or not 0.0 < fraction <= MAX_W2R_FIT_FRACTION
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or not math.isfinite(weight_decay)
        or weight_decay < 0
        or parameter_count <= 0
        or epochs <= 0
        or batch_size <= 0
        or not math.isfinite(pos_weight)
        or pos_weight <= 0
    ):
        raise ValueError(
            f"W2-R {arm} fold {expected_fold} seed {expected_seed}: "
            "recipe settings are outside valid bounds"
        )
    if (
        expected_parameter_count is not None
        and parameter_count != int(expected_parameter_count)
    ):
        raise ValueError(
            f"W2-R {arm} fold {expected_fold} seed {expected_seed}: "
            f"parameter_count={parameter_count}, "
            f"expected {expected_parameter_count}"
        )
    if arm in ("C", "C-shuffle") and (
        int(settings["effective_batch_size"]) != batch_size
        or int(settings["microbatch_size"]) <= 0
        or int(settings["gradient_accumulation_microbatches"]) <= 0
        or settings["token_storage_dtype"] != "float16"
    ):
        raise ValueError(
            f"W2-R {arm} fold {expected_fold} seed {expected_seed}: "
            "primary C receipt has invalid batch or fp16-store settings"
        )
    encoded = json.dumps(
        settings, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return {
        "settings": settings,
        "settings_fields": list(fields),
        "settings_sha256": hashlib.sha256(encoded).hexdigest(),
        "execution_settings": {
            "cuda_memory_fraction": fraction,
            "pos_weight": pos_weight,
            "train_group_count": int(receipt.get("train_group_count", 0)),
            "train_sequence_count": int(receipt.get("train_sequence_count", 0)),
        },
    }


def validate_deferred_ordering(
    *,
    training_root: Path,
    deferred_arms: Sequence[str],
    primary_receipt_mtime_ns: Mapping[str, int],
) -> dict:
    """Ensure all primary receipts predate the delayed W2-R execution.

    The actual W2-R receipts have no timestamp JSON key. Their receipt times
    are taken from filesystem ``st_mtime_ns``. If the deferred phase has not
    started, the absence of both its supervisor and output/status artifacts is
    recorded explicitly; any partial or unreceipted deferred output fails.
    """
    run_root = training_root.resolve(strict=True).parent
    deferred_root = run_root / "training_deferred"
    deferred_state_path = run_root / DEFERRED_RECEIPT_NAME
    deferred_status_path = run_root / "deferred_phase_status.txt"

    primary_root = training_root / "models"
    for arm in deferred_arms:
        if any(primary_root.glob(f"fold_*/{arm}/seed_*.receipt.json")):
            raise ValueError(
                f"deferred W2-R arm {arm} has receipts inside the primary training root"
            )

    has_deferred_evidence = (
        deferred_root.exists()
        or deferred_state_path.exists()
        or deferred_status_path.exists()
    )
    if not has_deferred_evidence:
        return {
            "status": "DEFERRED_PHASE_NOT_STARTED",
            "timestamp_source": "no deferred supervisor, output root, or status file exists",
            "primary_receipt_mtime_ns_by_fit": dict(primary_receipt_mtime_ns),
            "deferred_receipt_count": 0,
            "ordering_verified": True,
        }

    if not deferred_state_path.is_file():
        raise ValueError(
            "deferred W2-R artifacts/status exist without a timestamped "
            f"supervisor receipt: {deferred_state_path}"
        )
    try:
        state = json.loads(deferred_state_path.read_text(encoding="utf-8"))
        started_unix = float(state["started_unix"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            "deferred W2-R supervisor lacks a valid started_unix timestamp"
        ) from exc
    if not math.isfinite(started_unix) or started_unix <= 0:
        raise ValueError("deferred W2-R supervisor started_unix is invalid")
    delayed_times = [int(started_unix * 1_000_000_000)]
    delayed_receipts = []
    if deferred_root.exists():
        for arm in deferred_arms:
            for path in sorted(
                deferred_root.glob(f"models/fold_*/{arm}/seed_*.receipt.json")
            ):
                try:
                    fold = int(path.parents[1].name.removeprefix("fold_"))
                    seed = int(path.name.removeprefix("seed_").removesuffix(".receipt.json"))
                    receipt = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(f"malformed deferred fit receipt: {path}") from exc
                validate_fit_receipt_identity(
                    receipt,
                    expected_arm=arm,
                    expected_fold=fold,
                    expected_seed=seed,
                    role=str(path),
                )
                receipt_time = int(path.stat().st_mtime_ns)
                if receipt_time < delayed_times[0]:
                    raise ValueError(
                        f"deferred fit receipt predates its supervisor start: {path}"
                    )
                delayed_times.append(receipt_time)
                delayed_receipts.append(
                    {
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "path": str(path.resolve()),
                        "mtime_ns": receipt_time,
                    }
                )

    first_delayed_time = min(delayed_times)
    after_start = [
        path
        for path, receipt_time in primary_receipt_mtime_ns.items()
        if int(receipt_time) >= first_delayed_time
    ]
    if after_start:
        raise ValueError(
            "primary W2-R receipt time is not earlier than deferred-arm start: "
            f"{after_start[0]}"
        )
    return {
        "status": "DEFERRED_PHASE_STARTED",
        "deferred_supervisor": str(deferred_state_path.resolve()),
        "deferred_started_unix": started_unix,
        "first_deferred_time_ns": first_delayed_time,
        "timestamp_source": (
            "deferred supervisor started_unix and delayed fit receipt st_mtime_ns"
        ),
        "primary_receipt_mtime_ns_by_fit": dict(primary_receipt_mtime_ns),
        "deferred_receipts": delayed_receipts,
        "deferred_receipt_count": len(delayed_receipts),
        "ordering_verified": True,
    }


__all__ = [
    "assert_sha256",
    "fit_recipe_settings",
    "sha256_file_stable",
    "validate_deferred_ordering",
    "validate_fit_receipt_identity",
]
