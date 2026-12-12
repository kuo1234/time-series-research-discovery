#!/usr/bin/env python3
"""Fail-closed P3 authorization and shared GPU/RAM slot guard.

This module deliberately does not open labels or start a fit from its CLI.
After all frozen prerequisites and the main-model notification exist, the
authorized caller supplies the already-audited data/training callback.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from typing import Callable, Mapping
import uuid

P2_DIR = Path(__file__).resolve().parent.parent / "S7_P2"
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))
P3_DIR = Path(__file__).resolve().parent
if str(P3_DIR) not in sys.path:
    sys.path.insert(0, str(P3_DIR))

import p2_data
import p3_preflight


SLOT_CHOICES = (6, 7, 8, 9)
KUO_HOST_ALIASES = {"kuo", "spark-3994"}
GPU_FRACTION_LIMIT = 0.95
GPU_PROCESS_LIMIT = 10
START_MIN_RAM_GIB = 6
PAUSE_RAM_GIB = 4
DEFAULT_MEMORY_FRACTION = 0.05
DEFAULT_MAX_RUNTIME_SECONDS = 3300
AUTHORIZATION_SCHEMA = "s7-p3-run-authorization-v1"
TOKEN_COUNT = 589
PHASE1_UNLOCK_BINDINGS = (
    "s7_p1_tree_sha256",
    "s7_a4_tree_sha256",
    "store_fingerprint_sha256",
    "parity_json_sha256",
    "cohort_ids_sha256",
    "s4_metrics_module_sha256",
    "parity_inputs_sha256",
    "data_manifest_sha256",
    "data_receipt_sha256",
    "env_receipt_sha256",
)


class P3RunBlocked(RuntimeError):
    """The P3 runner failed closed before training or label access."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_bound_receipt(name: str, spec: Mapping) -> tuple[dict, dict]:
    if not isinstance(spec, Mapping):
        raise P3RunBlocked(f"{name}: receipt binding is missing")
    path_value = spec.get("path")
    expected_sha = str(spec.get("sha256", ""))
    if not path_value or len(expected_sha) != 64:
        raise P3RunBlocked(f"{name}: receipt path/SHA-256 binding is malformed")
    path = Path(path_value).expanduser().resolve(strict=True)
    actual_sha = _sha256(path)
    if actual_sha != expected_sha:
        raise P3RunBlocked(f"{name}: receipt SHA-256 mismatch")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise P3RunBlocked(f"{name}: receipt is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise P3RunBlocked(f"{name}: receipt root must be a JSON object")
    return payload, {
        "path": str(path),
        "sha256": actual_sha,
    }


def validate_formal_prerequisites(
    authorization: Mapping,
    *,
    expected_host: str = "kuo",
) -> dict:
    """Verify the frozen P3 start conditions without touching labels."""
    if (
        not isinstance(authorization, Mapping)
        or authorization.get("schema") != AUTHORIZATION_SCHEMA
    ):
        raise P3RunBlocked(f"formal P3 requires {AUTHORIZATION_SCHEMA}")
    host = str(authorization.get("host", "")).split(".", 1)[0].lower()
    if host != expected_host:
        raise P3RunBlocked(f"formal P3 is restricted to host {expected_host!r}")

    required = (
        "p2_token_aggregate",
        "phase1_result",
        "phase1_unlock",
        "p2_training_receipt",
        "p3_synthetic_preflight",
        "main_model_notification",
    )
    receipts = {}
    bindings = {}
    for name in required:
        receipts[name], bindings[name] = _load_bound_receipt(
            name, authorization.get(name)
        )

    token = receipts["p2_token_aggregate"]
    expected_ids_sha = str(token.get("ids_sha256", ""))
    token_entries = token.get("entries")
    token_ids = (
        [str(row.get("id")) for row in token_entries if isinstance(row, Mapping)]
        if isinstance(token_entries, list)
        else []
    )
    try:
        token_requested = int(token.get("n_requested", -1))
        token_complete = int(token.get("n_complete", -1))
    except (TypeError, ValueError, OverflowError) as exc:
        raise P3RunBlocked("P2 token aggregate counts are malformed") from exc
    if (
        token.get("schema") != p2_data.TOKEN_AGGREGATE_SCHEMA
        or token.get("status") != "complete"
        or token_requested != TOKEN_COUNT
        or token_complete != TOKEN_COUNT
        or len(expected_ids_sha) != 64
        or len(token_ids) != TOKEN_COUNT
        or len(set(token_ids)) != TOKEN_COUNT
        or p2_data.id_list_sha256(token_ids) != expected_ids_sha
    ):
        raise P3RunBlocked("P3 requires a complete 589-ID P2 token aggregate")

    phase1 = receipts["phase1_result"]
    phase1_sha = bindings["phase1_result"]["sha256"]
    phase1_cohort = phase1.get("cohort", {})
    phase1_outer = phase1.get("outer", {})
    phase1_final = phase1.get("final", {})
    oof = phase1_outer.get("oof", ()) if isinstance(phase1_outer, Mapping) else ()
    oof_ids = [
        str(row.get("id")) for row in oof if isinstance(row, Mapping)
    ] if isinstance(oof, list) else []
    if (
        phase1.get("schema") != "s7-a4-phase1-result-v1"
        or not isinstance(phase1_cohort, Mapping)
        or phase1_cohort.get("n_retained") != TOKEN_COUNT
        or len(oof_ids) != TOKEN_COUNT
        or len(set(oof_ids)) != TOKEN_COUNT
        or set(oof_ids) != set(token_ids)
        or not isinstance(phase1_final, Mapping)
        or not isinstance(phase1_final.get("selected"), dict)
    ):
        raise P3RunBlocked("P3 requires a complete frozen Phase-1 result")

    unlock = receipts["phase1_unlock"]
    expires_at = unlock.get("expires_at_unix")
    expired_or_malformed = (
        expires_at is not None
        and (
            isinstance(expires_at, bool)
            or not isinstance(expires_at, (int, float))
            or not math.isfinite(float(expires_at))
            or float(expires_at) < time.time()
        )
    )
    if (
        unlock.get("schema") != "s7-a4-eval-unlock-v1"
        or unlock.get("scope") != "phase1_candidate_metrics"
        or unlock.get("authorized_by") not in ("Owner", "main_model")
        or not isinstance(unlock.get("authorization_note"), str)
        or not unlock.get("authorization_note", "").strip()
        or not isinstance(unlock.get("issued_at"), str)
        or not unlock.get("issued_at", "").strip()
        or expired_or_malformed
    ):
        raise P3RunBlocked("Phase-1 nested results are not validly unlocked")
    unlock_bound = unlock.get("bound", {})
    if (
        not isinstance(unlock_bound, Mapping)
        or unlock_bound.get("cohort_ids_sha256") != expected_ids_sha
        or any(
            len(str(unlock_bound.get(field, ""))) != 64
            or any(
                char not in "0123456789abcdef"
                for char in str(unlock_bound.get(field, "")).lower()
            )
            for field in PHASE1_UNLOCK_BINDINGS
        )
    ):
        raise P3RunBlocked(
            "Phase-1 unlock lacks complete current-schema code/store/data bindings"
        )

    p2_receipt = receipts["p2_training_receipt"]
    p2_modes = p2_receipt.get("modes", ())
    p2_folds = p2_receipt.get("folds", ())
    p2_token_receipt = p2_receipt.get("token_aggregate_receipt", {})
    try:
        p2_seeds = tuple(map(int, p2_receipt.get("seeds", ())))
        p2_fold_numbers = {
            int(row.get("fold", -1))
            for row in p2_folds
            if isinstance(row, Mapping)
        } if isinstance(p2_folds, list) else set()
    except (TypeError, ValueError, OverflowError) as exc:
        raise P3RunBlocked("the formal Phase-2 receipt is malformed") from exc
    if (
        p2_receipt.get("schema") != "s7-p2-nested-training-receipt-v1"
        or p2_receipt.get("status") != "PASS_TRAINED"
        or p2_receipt.get("cohort_ids_sha256") != expected_ids_sha
        or p2_receipt.get("phase1_result_sha256") != phase1_sha
        or not isinstance(p2_token_receipt, Mapping)
        or p2_token_receipt.get("sha256")
            != bindings["p2_token_aggregate"]["sha256"]
        or p2_receipt.get("outer_predictions_are_oof") is not True
        or p2_fold_numbers != {1, 2, 3, 4, 5}
        or p2_seeds != (20261208, 20261209, 20261210)
        or not isinstance(p2_modes, (list, tuple))
        or any(not isinstance(mode, str) for mode in p2_modes)
        or "P2" not in p2_modes
        or len(set(p2_modes)) != len(p2_modes)
    ):
        raise P3RunBlocked("the formal Phase-2 nested run is missing or mismatched")

    try:
        checked_preflight = p3_preflight.validate_synthetic_preflight(
            receipts["p3_synthetic_preflight"]
        )
    except (TypeError, ValueError) as exc:
        raise P3RunBlocked("the P3 synthetic parameter/runtime preflight did not pass") from exc

    notification = receipts["main_model_notification"]
    notification_expires = notification.get("expires_at_unix")
    notification_expired_or_malformed = (
        notification_expires is not None
        and (
            isinstance(notification_expires, bool)
            or not isinstance(notification_expires, (int, float))
            or not math.isfinite(float(notification_expires))
            or float(notification_expires) < time.time()
        )
    )
    if (
        notification.get("schema") != "s7-p3-main-model-authorization-v1"
        or notification.get("authorized") is not True
        or notification.get("authorized_by") != "main_model"
        or not isinstance(notification.get("authorization_note"), str)
        or not notification.get("authorization_note", "").strip()
        or not isinstance(notification.get("issued_at"), str)
        or not notification.get("issued_at", "").strip()
        or notification_expired_or_malformed
        or notification.get("phase1_result_sha256") != phase1_sha
        or notification.get("phase1_unlock_sha256")
            != bindings["phase1_unlock"]["sha256"]
        or notification.get("p2_training_receipt_sha256")
            != bindings["p2_training_receipt"]["sha256"]
        or notification.get("p3_synthetic_preflight_sha256")
            != bindings["p3_synthetic_preflight"]["sha256"]
    ):
        raise P3RunBlocked("the required main-model start notification is absent")

    return {
        "schema": AUTHORIZATION_SCHEMA,
        "status": "PASS_AUTHORIZED",
        "host": host,
        "n_ids": TOKEN_COUNT,
        "cohort_ids_sha256": expected_ids_sha,
        "phase1_result_sha256": phase1_sha,
        "p3_synthetic_preflight": receipts["p3_synthetic_preflight"],
        "p3_synthetic_preflight_validation": checked_preflight,
        "receipts": bindings,
        "labels_opened": False,
        "formal_training_started": False,
    }


def _short_hostname(hostname: str | None = None) -> str:
    return (hostname or socket.gethostname()).split(".", 1)[0].lower()


def _is_expected_host(observed: str, expected_host: str) -> bool:
    if str(expected_host).lower() == "kuo":
        return str(observed).lower() in KUO_HOST_ALIASES
    return str(observed).lower() == str(expected_host).lower()


def acquire_p3_slot(
    central_ledger: Path,
    slot: int,
    *,
    run_id: str,
    memory_fraction: float = DEFAULT_MEMORY_FRACTION,
    max_runtime_seconds: int = DEFAULT_MAX_RUNTIME_SECONDS,
    expected_host: str = "kuo",
) -> Path:
    """Atomically claim only slots 6–9 under P2's shared fraction guard."""
    slot = int(slot)
    fraction = float(memory_fraction)
    runtime = int(max_runtime_seconds)
    if slot not in SLOT_CHOICES:
        raise P3RunBlocked(f"P3 is restricted to GPU slots {SLOT_CHOICES}")
    if not 0.0 < fraction <= GPU_FRACTION_LIMIT:
        raise P3RunBlocked("P3 memory fraction must be in (0,0.95]")
    if runtime < 1:
        raise P3RunBlocked("P3 max runtime must be positive")
    if not _is_expected_host(_short_hostname(), expected_host):
        raise P3RunBlocked(f"P3 training is restricted to host {expected_host!r}")

    # Imported lazily: synthetic CPU tests do not require Linux GPU commands.
    from encode_s7_p2_tokens import (
        active_fraction_report,
        free_available_gib,
        GPU_FRACTION_LIMIT as SHARED_FRACTION_LIMIT,
        GPU_PROCESS_LIMIT as SHARED_PROCESS_LIMIT,
    )

    ledger = Path(central_ledger).expanduser().resolve(strict=True)
    root = ledger.parent
    guard_path = root / ".gpu_memory_fraction_guard"
    free_gib = int(free_available_gib())
    if free_gib < START_MIN_RAM_GIB:
        raise P3RunBlocked(
            f"P3 RAM guard requires {START_MIN_RAM_GIB} GiB free; found {free_gib}"
        )
    with guard_path.open("a+") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            report = active_fraction_report(
                ledger,
                requested_fraction=fraction,
                current_pid=os.getpid(),
            )
            if (
                not report.get("allowed")
                or report.get("gpu_process_limit") != SHARED_PROCESS_LIMIT
                or report.get("fraction_limit") != SHARED_FRACTION_LIMIT
                or int(report.get("active_process_count", SHARED_PROCESS_LIMIT))
                    >= SHARED_PROCESS_LIMIT
            ):
                raise P3RunBlocked(
                    "shared GPU process/fraction gate blocked P3: "
                    + json.dumps(report, sort_keys=True)
                )
            lock_path = root / f"gpu_slot{slot}.lock"
            try:
                lock_path.mkdir()
            except FileExistsError as exc:
                raise P3RunBlocked(
                    f"slot {slot} is already owned; it was left untouched"
                ) from exc
            owner = {
                "agent": "S7_P3_TRAIN",
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "slot": slot,
                "run_id": str(run_id),
                "started_unix": time.time(),
                "memory_fraction": fraction,
                "memory_cap_fraction": fraction,
                "gpu_process_limit": SHARED_PROCESS_LIMIT,
                "fraction_limit": SHARED_FRACTION_LIMIT,
                "max_runtime_seconds": runtime,
                "free_ram_gib_at_start": free_gib,
                "purpose": "S7-P3 nested/final readout training",
            }
            try:
                owner_path = lock_path / "owner.json"
                with owner_path.open("x", encoding="utf-8") as stream:
                    json.dump(owner, stream, sort_keys=True)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            except Exception:
                try:
                    lock_path.rmdir()
                except OSError:
                    pass
                raise
            return lock_path
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def release_p3_slot(lock_path: Path, *, run_id: str) -> bool:
    """Release only this process's P3-owned lock; never clean stale locks."""
    lock_path = Path(lock_path)
    try:
        owner_path = lock_path / "owner.json"
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        owner.get("agent") != "S7_P3_TRAIN"
        or int(owner.get("pid", -1)) != os.getpid()
        or owner.get("host") != socket.gethostname()
        or owner.get("run_id") != str(run_id)
        or int(owner.get("slot", -1)) not in SLOT_CHOICES
    ):
        return False
    owner_path.unlink()
    try:
        lock_path.rmdir()
    except OSError:
        return False
    return True


def check_p3_resources(
    *,
    central_ledger: Path,
    lock_path: Path,
    slot: int,
    run_id: str,
    memory_fraction: float,
    elapsed_seconds: float,
    max_runtime_seconds: int,
) -> dict:
    """Check P3 ownership, runtime, shared GPU budget, and RAM during a fit."""
    lock_path = Path(lock_path)
    try:
        owner = json.loads((lock_path / "owner.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise P3RunBlocked("P3 owner record disappeared or became invalid") from exc
    if (
        owner.get("agent") != "S7_P3_TRAIN"
        or owner.get("host") != socket.gethostname()
        or int(owner.get("pid", -1)) != os.getpid()
        or owner.get("run_id") != str(run_id)
        or int(owner.get("slot", -1)) != int(slot)
        or int(slot) not in SLOT_CHOICES
    ):
        raise P3RunBlocked("P3 no longer owns its registered GPU slot")
    if float(elapsed_seconds) > int(max_runtime_seconds):
        raise P3RunBlocked("P3 exceeded its registered maximum runtime")

    from encode_s7_p2_tokens import active_fraction_report, free_available_gib

    free_gib = int(free_available_gib())
    if free_gib < PAUSE_RAM_GIB:
        raise P3RunBlocked(
            f"P3 RAM guard requires {PAUSE_RAM_GIB} GiB free during training"
        )
    report = active_fraction_report(
        central_ledger,
        requested_fraction=float(memory_fraction),
        current_pid=os.getpid(),
    )
    if not report.get("allowed"):
        raise P3RunBlocked(
            "shared GPU process/fraction gate blocked the active P3 fit: "
            + json.dumps(report, sort_keys=True)
        )
    return {
        "free_ram_gib": free_gib,
        "active_process_count": int(report["active_process_count"]),
        "projected_fraction_sum": float(report["projected_fraction_sum"]),
        "elapsed_seconds": float(elapsed_seconds),
    }


def run_authorized_formal(
    *,
    authorization: Mapping,
    central_ledger: Path,
    slot: int,
    run_callback: Callable,
    memory_fraction: float = DEFAULT_MEMORY_FRACTION,
    max_runtime_seconds: int = DEFAULT_MAX_RUNTIME_SECONDS,
    expected_host: str = "kuo",
) -> dict:
    """Verify all gates, acquire one safe slot, then call the P3 fit adapter."""
    if not callable(run_callback):
        raise P3RunBlocked("formal P3 runner requires an explicit fit callback")
    verified = validate_formal_prerequisites(
        authorization, expected_host=expected_host
    )
    run_id = str(uuid.uuid4())
    lock_path = acquire_p3_slot(
        central_ledger,
        slot,
        run_id=run_id,
        memory_fraction=memory_fraction,
        max_runtime_seconds=max_runtime_seconds,
        expected_host=expected_host,
    )
    started = time.monotonic()
    last_resource_check = float("-inf")

    def runtime_check(*, force=False):
        nonlocal last_resource_check
        elapsed = time.monotonic() - started
        if elapsed > int(max_runtime_seconds):
            raise P3RunBlocked("P3 exceeded its registered maximum runtime")
        if force or elapsed - last_resource_check >= 30.0:
            check_p3_resources(
                central_ledger=central_ledger,
                lock_path=lock_path,
                slot=int(slot),
                run_id=run_id,
                memory_fraction=float(memory_fraction),
                elapsed_seconds=elapsed,
                max_runtime_seconds=int(max_runtime_seconds),
            )
            last_resource_check = elapsed

    try:
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise P3RunBlocked("formal P3 training requires PyTorch") from exc
        if not torch.cuda.is_available():
            raise P3RunBlocked("formal P3 training requires the guarded CUDA device")
        torch.cuda.set_per_process_memory_fraction(
            float(memory_fraction), device=0
        )
        runtime_check(force=True)
        result = run_callback(
            authorization=verified,
            slot=int(slot),
            lock_path=lock_path,
            run_id=run_id,
            max_runtime_seconds=int(max_runtime_seconds),
            runtime_check=runtime_check,
        )
        runtime_check()
    finally:
        released = release_p3_slot(lock_path, run_id=run_id)
        if not released:
            raise P3RunBlocked(
                "P3 fit ended but its owned slot could not be safely released"
            )
    return {
        "schema": "s7-p3-runner-result-v1",
        "status": "PASS_TRAINED",
        "authorization": verified,
        "slot": int(slot),
        "run_id": run_id,
        "result": result,
    }


__all__ = [
    "AUTHORIZATION_SCHEMA",
    "P3RunBlocked",
    "SLOT_CHOICES",
    "acquire_p3_slot",
    "check_p3_resources",
    "release_p3_slot",
    "run_authorized_formal",
    "validate_formal_prerequisites",
]
