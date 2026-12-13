#!/usr/bin/env python3
"""Resource-gated five-fold W2-R supervisor for Kuo."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from w2r_analysis import DEFERRED_ARMS
from w2r_model import ARM_NAMES, PRIMARY_TRAINING_ARMS
from w2r_training import SEEDS
from w2r_resources import (
    MAX_GPU_PROCESSES,
    MAX_TOTAL_GPU_FRACTION,
    MIN_FREE_GIB_TO_LAUNCH,
    free_available_gib,
    gpu_fraction_guard,
    gpu_resource_snapshot,
)

MIN_W2R_SLOT_FRACTION = 0.05
MAX_W2R_SLOT_FRACTION = 0.25
MAX_W2R_CONCURRENT_FOLDS = 2


def _vllm_present() -> bool:
    output = subprocess.check_output(
        ["ps", "-eo", "args="], text=True, errors="replace"
    )
    return any("vllm" in line.lower() for line in output.splitlines())


def _write_state(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _parse_fold_worker_command(
    argv: list[str],
    *,
    runner: Path,
    pool_manifest: Path,
    feature_store: Path,
    output_root: Path,
) -> int | None:
    """Return the fold only for a runner matching this exact W2-R run."""
    expected_runner = str(runner.resolve())
    if expected_runner not in argv:
        return None

    def option_path(option: str) -> Path | None:
        try:
            value = argv[argv.index(option) + 1]
        except (ValueError, IndexError):
            return None
        return Path(value).resolve()

    try:
        fold = int(argv[argv.index("--fold") + 1])
    except (ValueError, IndexError):
        return None
    if (
        option_path("--pool-manifest") != pool_manifest.resolve()
        or option_path("--feature-store") != feature_store.resolve()
        or option_path("--output-root") != output_root.resolve()
        or fold not in (1, 2, 3, 4, 5)
    ):
        return None
    return fold


def _fold_receipt_passes(
    receipt: dict | None,
    fold: int,
    token_dtype: str,
    training_arms: tuple[str, ...] = PRIMARY_TRAINING_ARMS,
    phase: str = "primary",
) -> bool:
    expected_fits = {
        (arm, int(seed))
        for arm in training_arms
        for seed in SEEDS
    }
    actual_fits = (
        {
            (str(item.get("arm")), int(item.get("seed", -1)))
            for item in receipt.get("fits", [])
            if isinstance(item, dict)
        }
        if receipt
        else set()
    )
    return bool(
        receipt
        and receipt.get("status") == "PASS_FOLD_TRAINING_AND_OOF"
        and int(receipt.get("fold", -1)) == int(fold)
        and receipt.get("run_phase", "primary") == phase
        and int(receipt.get("fit_count", -1)) == len(expected_fits)
        and receipt.get("token_storage_dtype") == token_dtype
        and len(receipt.get("fits", [])) == len(expected_fits)
        and actual_fits == expected_fits
        and all(
            isinstance(item, dict)
            and isinstance(item.get("training_receipt"), dict)
            and item["training_receipt"].get("status") == "PASS_TRAINED"
            for item in receipt["fits"]
        )
    )


def _run_manifest_compatible_for_resume(existing: dict, requested: dict) -> bool:
    """Allow scheduler-only GPU reservation changes without changing training."""
    if existing == requested:
        return True
    existing_contract = dict(existing)
    requested_contract = dict(requested)
    old_fraction = existing_contract.pop("memory_fraction", None)
    new_fraction = requested_contract.pop("memory_fraction", None)
    old_arms = existing_contract.pop("training_arms", None)
    new_arms = requested_contract.pop("training_arms", None)
    old_scope = existing_contract.pop("execution_scope_amendment", None)
    new_scope = requested_contract.pop("execution_scope_amendment", None)
    old_deferred = existing_contract.pop("deferred_arms", None)
    new_deferred = requested_contract.pop("deferred_arms", None)
    if old_arms is None and new_arms is None:
        old_arms = new_arms = list(ARM_NAMES)
    elif old_arms is None:
        old_arms = list(ARM_NAMES)
    elif new_arms is None:
        new_arms = list(ARM_NAMES)
    try:
        old_fraction = float(old_fraction)
        new_fraction = float(new_fraction)
    except (TypeError, ValueError):
        return False
    return bool(
        existing_contract == requested_contract
        and isinstance(old_arms, list)
        and isinstance(new_arms, list)
        and set(new_arms).issubset(set(old_arms))
        and old_scope in (None, new_scope)
        and new_scope == "W2-A1"
        and old_deferred in (None, new_deferred)
        and new_deferred in (["C-xshuffle", "C-scalar"], [])
        and math.isfinite(old_fraction)
        and math.isfinite(new_fraction)
        and 0.0 < old_fraction <= MAX_W2R_SLOT_FRACTION
        and MIN_W2R_SLOT_FRACTION <= new_fraction <= MAX_W2R_SLOT_FRACTION
    )


def _read_fold_receipt(output_root: Path, fold: int) -> dict | None:
    path = output_root / f"fold_{fold}" / "fold_receipt.json"
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _validate_store_receipt(feature_store: Path, pool_manifest: Path) -> dict:
    index_path = feature_store / "index.json"
    receipt_path = feature_store.parent / "feature_store_receipt.json"
    if not index_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError("W2-R full float32 store index/receipt is incomplete")
    index = json.loads(index_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    token_dtype = str(index.get("token_dtype"))
    store_contracts = {
        "float32": (
            "S6_W2R_PCW_TOKEN_MEMMAP_V1",
            "PASS_FLOAT32_MEMMAP_STORE",
        ),
        "float16": (
            "S6_W2R_PCW_TOKEN_MEMMAP_F16_V1",
            "PASS_FLOAT16_MEMMAP_STORE",
        ),
    }
    if token_dtype not in store_contracts:
        raise ValueError(f"unsupported W2-R token storage dtype: {token_dtype}")
    expected_format, expected_status = store_contracts[token_dtype]
    if (
        index.get("status") != expected_status
        or index.get("format") != expected_format
        or index.get("sequence_count") != 511
        or index.get("all_tokens_finite_at_write") is not True
        or receipt.get("status") != expected_status
        or receipt.get("sequence_count") != 511
        or receipt.get("total_windows") != index.get("total_windows")
        or receipt.get("root") != str(feature_store.resolve())
        or receipt.get("token_dtype", token_dtype) != token_dtype
        or receipt.get(
            "token_file",
            index.get(
                "token_file",
                "pcw_tokens.float32"
                if token_dtype == "float32"
                else "pcw_tokens.float16",
            ),
        )
        != index.get(
            "token_file",
            "pcw_tokens.float32"
            if token_dtype == "float32"
            else "pcw_tokens.float16",
        )
        or receipt.get("encoder_invocations") != 0
        or receipt.get("label_reads") != 0
        or receipt.get("metric_or_score_reads") != 0
        or receipt.get("device") != "cuda"
        or not 0.0 < float(receipt.get("cuda_memory_fraction", 1.0)) <= 0.95
        or float(index.get("disk_reserve_fraction", -1.0)) < 0.20
    ):
        raise ValueError(
            "W2-R float32 full-store inventory or resource receipt failed validation"
        )
    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    if (
        len(pool) != 511
        or pool.series.astype(str).nunique() != 511
        or pool.group.astype(str).nunique() != 381
        or int(pool.n_windows.astype(int).sum()) != int(index["total_windows"])
    ):
        raise ValueError("W2-R store receipt differs from frozen 511/381 pool inventory")
    expected = {
        str(row.series): (
            str(row.group),
            int(row.fold),
            int(row.n_windows),
        )
        for row in pool.itertuples(index=False)
    }
    stored = index.get("sequences", {})
    receipt_rows = {
        str(row["sequence"]): row
        for row in receipt.get("sequence_receipts", [])
    }
    hashes = receipt.get("token_hash_receipts", {})
    if (
        len(expected) != 511
        or set(stored) != set(expected)
        or set(receipt_rows) != set(expected)
        or set(hashes) != set(expected)
        or len(receipt_rows) != 511
    ):
        raise ValueError("W2-R full-store sequence/hash inventory is incomplete")
    for name, (group, fold, windows) in expected.items():
        index_row = stored[name]
        receipt_row = receipt_rows[name]
        if (
            str(index_row.get("group")) != group
            or int(index_row.get("fold", -1)) != fold
            or int(index_row.get("window_count", -1)) != windows
            or str(receipt_row.get("group")) != group
            or int(receipt_row.get("fold", -1)) != fold
            or int(receipt_row.get("windows", -1)) != windows
            or str(receipt_row.get("token_sha256")) != str(hashes[name])
        ):
            raise ValueError(f"{name}: store index/receipt differs from frozen pool")
    return {
        "index": index,
        "receipt_path": str(receipt_path.resolve()),
        "sequence_count": len(expected),
        "group_count": int(pool.group.astype(str).nunique()),
        "total_windows": int(index["total_windows"]),
    }


def supervise(
    *,
    python: Path,
    runner: Path,
    pool_manifest: Path,
    feature_store: Path,
    output_root: Path,
    log_root: Path,
    state_path: Path,
    central_ledger: Path,
    folds: tuple[int, ...],
    training_arms: tuple[str, ...] = PRIMARY_TRAINING_ARMS,
    phase: str = "primary",
    memory_fraction: float,
    max_concurrent_folds: int | None = None,
    resume: bool = False,
) -> dict:
    if (
        not folds
        or len(set(folds)) != len(folds)
        or set(folds) != {1, 2, 3, 4, 5}
    ):
        raise ValueError("formal W2-R training requires all five frozen fold shards")
    if not (
        MIN_W2R_SLOT_FRACTION <= memory_fraction <= MAX_W2R_SLOT_FRACTION
    ):
        raise ValueError("W2-R minimum slot fraction must be in [0.05,0.25]")
    expected_arms_by_phase = {
        "primary": tuple(PRIMARY_TRAINING_ARMS),
        "deferred": tuple(DEFERRED_ARMS),
    }
    if phase not in expected_arms_by_phase:
        raise ValueError("W2-A1 phase must be primary or deferred")
    if tuple(training_arms) != expected_arms_by_phase[phase]:
        raise ValueError(
            f"W2-A1 {phase} phase must contain exactly "
            f"{expected_arms_by_phase[phase]}"
        )
    if max_concurrent_folds is not None and max_concurrent_folds < 1:
        raise ValueError("max_concurrent_folds must be positive when supplied")
    if not feature_store.is_dir():
        raise FileNotFoundError("full float32 W2-R feature store is not ready")
    if not pool_manifest.is_file() or not runner.is_file():
        raise FileNotFoundError("frozen training inputs or W2-R runner are missing")
    validated_store = _validate_store_receipt(feature_store, pool_manifest)
    output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    run_manifest_path = output_root / "W2R_RUN.json"
    run_manifest = {
        "protocol": "W2-R_PREREG_v3_639d44b",
        "pool_manifest": str(pool_manifest.resolve()),
        "feature_store": str(feature_store.resolve()),
        "validated_feature_store": {
            key: value
            for key, value in validated_store.items()
            if key != "index"
        },
        "folds": list(folds),
        "memory_fraction": float(memory_fraction),
        "training_arms": list(training_arms),
        "execution_scope_amendment": "W2-A1",
        "deferred_arms": (
            list(DEFERRED_ARMS) if phase == "primary" else []
        ),
    }
    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text())
        if not resume or not _run_manifest_compatible_for_resume(
            existing, run_manifest
        ):
            raise FileExistsError(
                "existing W2-R output requires --resume and an identical run contract"
            )
        if existing != run_manifest:
            _write_state(run_manifest_path, run_manifest)
    elif any(output_root.iterdir()):
        raise FileExistsError(
            f"refusing to adopt a nonempty output root without W2R_RUN.json: {output_root}"
        )
    else:
        _write_state(run_manifest_path, run_manifest)

    initially_active = gpu_resource_snapshot(central_ledger)
    max_slots = min(
        len(folds),
        MAX_W2R_CONCURRENT_FOLDS,
        len(folds) if max_concurrent_folds is None else max_concurrent_folds,
    )

    previous_state = {}
    if resume and state_path.is_file():
        try:
            previous_state = json.loads(state_path.read_text())
        except (OSError, json.JSONDecodeError):
            previous_state = {}

    started = time.time()
    active: dict[int, dict] = {}
    completed: dict[int, dict] = {}
    if resume:
        resource_fractions = initially_active.get("fractions_by_pid", {})
        for fold_key, old_item in previous_state.get("active", {}).items():
            try:
                fold = int(fold_key)
                pid = int(old_item["pid"])
            except (TypeError, ValueError, KeyError):
                continue
            if fold not in folds:
                continue
            proc = Path(f"/proc/{pid}")
            try:
                argv = [
                    value.decode(errors="replace")
                    for value in (proc / "cmdline").read_bytes().split(b"\0")
                    if value
                ]
                proc_state = (proc / "stat").read_text().split()[2]
            except OSError:
                continue
            if proc_state == "Z" or _parse_fold_worker_command(
                argv,
                runner=runner,
                pool_manifest=pool_manifest,
                feature_store=feature_store,
                output_root=output_root,
            ) != fold:
                continue
            fraction_row = resource_fractions.get(str(pid), {})
            fraction = float(old_item.get("memory_fraction", 0.0))
            if (
                not str(fraction_row.get("source", "")).startswith("slot-owner:S6_W2R")
                or abs(float(fraction_row.get("fraction", -1.0)) - fraction) > 1e-9
            ):
                raise RuntimeError(
                    f"cannot adopt fold {fold} PID {pid}: matching shared W2-R slot owner is absent"
                )
            active[fold] = {
                "pid": pid,
                "process": None,
                "adopted": True,
                "log": str(old_item.get("log", log_root / f"fold_{fold}.log")),
                "started_unix": float(old_item.get("started_unix", started)),
                "memory_fraction": fraction,
            }

        for fold in folds:
            if fold in active:
                continue
            receipt = _read_fold_receipt(output_root, fold)
            if _fold_receipt_passes(
                receipt,
                fold,
                str(validated_store["index"]["token_dtype"]),
                training_arms,
                phase,
            ):
                completed[fold] = {
                    "pid": None,
                    "return_code": 0,
                    "log": str(log_root / f"fold_{fold}.log"),
                    "receipt": receipt,
                    "ended_unix": time.time(),
                    "resumed_from_fold_receipt": True,
                }
    pending = [fold for fold in folds if fold not in active and fold not in completed]
    failed = False
    state = {
        "status": "W2R_TRAINING_SLOTS_LAUNCHING",
        "started_unix": started,
        "folds": list(folds),
        "active_gpu_pids_before": initially_active["active_pids"],
        "active_gpu_resource_snapshot_before": initially_active,
        "existing_gpu_process_count": len(initially_active["active_pids"]),
        "w2r_minimum_slot_fraction": float(memory_fraction),
        "w2r_maximum_slot_fraction": MAX_W2R_SLOT_FRACTION,
        "w2r_max_concurrent_slots": max_slots,
        "w2r_concurrency_cap": MAX_W2R_CONCURRENT_FOLDS,
        "w2r_slot_ids": [6, 7, 8, 9],
        "configured_max_concurrent_folds": max_concurrent_folds,
        "active_over_configured_limit_on_resume": len(active) > max_slots,
        "max_total_fraction": MAX_TOTAL_GPU_FRACTION,
        "max_gpu_processes": MAX_GPU_PROCESSES,
        "vllm_present_at_launch": _vllm_present(),
        "min_free_gib_to_launch": MIN_FREE_GIB_TO_LAUNCH,
        "pause_running_work_below_free_gib": 4,
        "single_process_rss_limit_gib": None,
        "active": {
            str(key): {
                "pid": value["pid"],
                "log": value["log"],
                "memory_fraction": value["memory_fraction"],
                "started_unix": value["started_unix"],
                "adopted": bool(value.get("adopted", False)),
            }
            for key, value in active.items()
        },
        "completed": {str(key): value for key, value in completed.items()},
        "adopted_folds": sorted(active),
        "pending_folds": list(pending),
    }
    _write_state(state_path, state)

    def launch_available() -> None:
        nonlocal failed
        if not pending or len(active) >= max_slots or failed:
            return
        available = free_available_gib()
        if available < MIN_FREE_GIB_TO_LAUNCH:
            state["launch_paused_reason"] = (
                f"free -g available={available} GiB < "
                f"{MIN_FREE_GIB_TO_LAUNCH} GiB"
            )
            state["available_free_gib"] = available
            _write_state(state_path, state)
            return

        active_fractions = {
            int(item["pid"]): float(item["memory_fraction"])
            for item in active.values()
        }
        snapshot = gpu_resource_snapshot(
            central_ledger, extra_fractions=active_fractions
        )
        current_count = len(snapshot["active_pids"])
        current_fraction = float(snapshot["total_fraction"])
        process_slots = min(
            len(pending),
            max_slots - len(active),
            MAX_GPU_PROCESSES - current_count,
        )
        remaining_fraction = MAX_TOTAL_GPU_FRACTION - current_fraction
        fraction_slots = math.floor(
            (remaining_fraction + 1e-9) / memory_fraction
        )
        slot_count = min(process_slots, fraction_slots)
        if slot_count < 1:
            state["launch_paused_reason"] = (
                f"shared GPU budget blocks launch: active={snapshot['active_pids']}, "
                f"fraction={current_fraction:.4f}/{MAX_TOTAL_GPU_FRACTION:.2f}, "
                f"free -g={available} GiB"
            )
            state["last_resource_snapshot"] = snapshot
            state["available_free_gib"] = available
            _write_state(state_path, state)
            return

        vllm_present = _vllm_present()
        # Reserve only the measured W2-R footprint.  Do not consume all
        # remaining shared headroom merely because it is available.
        assigned_fraction = float(memory_fraction)
        fold = pending[0]
        log_path = log_root / f"fold_{fold}.log"
        log_stream = log_path.open("ab", buffering=0)
        command = [
            str(python),
            str(runner),
            "--fold",
            str(fold),
            "--pool-manifest",
            str(pool_manifest),
            "--feature-store",
            str(feature_store),
            "--output-root",
            str(output_root),
            "--device",
            "cuda",
            "--memory-fraction",
            f"{assigned_fraction:.6f}",
            "--phase",
            phase,
            "--arms",
            *training_arms,
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["S6_W2R_TORCH_THREADS"] = "1"
        env["VLLM_PRESENT"] = "1" if vllm_present else "0"
        env["S4LAB_LEDGER"] = str(central_ledger.resolve())
        try:
            with gpu_fraction_guard(central_ledger):
                latest = gpu_resource_snapshot(
                    central_ledger, extra_fractions=active_fractions
                )
                projected = float(latest["total_fraction"]) + assigned_fraction
                if (
                    len(latest["active_pids"]) + 1 > MAX_GPU_PROCESSES
                    or projected > MAX_TOTAL_GPU_FRACTION + 1e-9
                ):
                    state["launch_paused_reason"] = (
                        "shared GPU budget changed before shard launch"
                    )
                    state["last_resource_snapshot"] = latest
                    state["last_projected_fraction"] = projected
                    _write_state(state_path, state)
                    log_stream.close()
                    return
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
        except Exception:
            log_stream.close()
            raise
        log_stream.close()
        pending.pop(0)
        active[fold] = {
            "pid": process.pid,
            "process": process,
            "log": str(log_path),
            "started_unix": time.time(),
            "memory_fraction": float(assigned_fraction),
        }
        state["active"] = {
            str(key): {
                "pid": value["pid"],
                "log": value["log"],
                "memory_fraction": value["memory_fraction"],
                "started_unix": value["started_unix"],
            }
            for key, value in active.items()
        }
        state["active_over_configured_limit_on_resume"] = (
            len(active) > max_slots
        )
        state["pending_folds"] = list(pending)
        state["last_launch_available_free_gib"] = available
        state["last_resource_snapshot"] = latest
        state["last_projected_fraction"] = projected
        state["vllm_present_during_launch"] = vllm_present
        state["launch_paused_reason"] = None
        _write_state(state_path, state)
        if pending and len(active) < max_slots and not failed:
            launch_available()

    launch_available()
    while active or pending:
        for fold, item in list(active.items()):
            process = item["process"]
            if process is None:
                proc = Path(f"/proc/{int(item['pid'])}")
                if proc.exists():
                    try:
                        argv = [
                            value.decode(errors="replace")
                            for value in (proc / "cmdline").read_bytes().split(b"\0")
                            if value
                        ]
                        proc_state = (proc / "stat").read_text().split()[2]
                    except OSError:
                        argv = []
                        proc_state = "Z"
                    if proc_state != "Z" and _parse_fold_worker_command(
                        argv,
                        runner=runner,
                        pool_manifest=pool_manifest,
                        feature_store=feature_store,
                        output_root=output_root,
                    ) == fold:
                        continue
                receipt = _read_fold_receipt(output_root, fold)
                return_code = (
                    0
                    if _fold_receipt_passes(
                        receipt,
                        fold,
                        str(validated_store["index"]["token_dtype"]),
                        training_arms,
                        phase,
                    )
                    else 1
                )
            else:
                return_code = process.poll()
            if return_code is None:
                continue
            receipt = _read_fold_receipt(output_root, fold)
            completed[fold] = {
                "pid": item["pid"],
                "return_code": int(return_code),
                "log": item["log"],
                "receipt": receipt,
                "ended_unix": time.time(),
            }
            if return_code != 0 or not receipt or receipt.get("status") != "PASS_FOLD_TRAINING_AND_OOF":
                failed = True
            del active[fold]
        state["active"] = {
            str(key): {
                "pid": value["pid"],
                "log": value["log"],
                "memory_fraction": value["memory_fraction"],
                "started_unix": value["started_unix"],
            }
            for key, value in active.items()
        }
        state["active_over_configured_limit_on_resume"] = (
            len(active) > max_slots
        )
        state["completed"] = {str(key): value for key, value in completed.items()}
        state["pending_folds"] = list(pending)
        state["vllm_present"] = _vllm_present()
        state["available_free_gib"] = free_available_gib()
        active_fractions = {
            int(item["pid"]): float(item["memory_fraction"])
            for item in active.values()
        }
        resource_now = gpu_resource_snapshot(
            central_ledger, extra_fractions=active_fractions
        )
        state["resource_snapshot"] = resource_now
        if (
            len(resource_now["active_pids"]) > MAX_GPU_PROCESSES
            or resource_now["total_fraction"] > MAX_TOTAL_GPU_FRACTION + 1e-9
        ):
            state["resource_violation"] = {
                "kind": "SHARED_GPU_BUDGET",
                "observed_pids": resource_now["active_pids"],
                "observed_fraction_sum": resource_now["total_fraction"],
                "process_limit": MAX_GPU_PROCESSES,
                "fraction_limit": MAX_TOTAL_GPU_FRACTION,
            }
            failed = True
        _write_state(state_path, state)
        if failed:
            # Do not start further shards after a failed fold. Let already-active
            # folds finish cleanly and preserve their receipts for diagnosis.
            pending.clear()
        else:
            launch_available()
        if active:
            time.sleep(15)
        elif pending and not failed:
            time.sleep(30)

    final_success = (
        not failed
        and set(completed) == set(folds)
        and all(
            value["return_code"] == 0
            and value["receipt"]
            and value["receipt"].get("status") == "PASS_FOLD_TRAINING_AND_OOF"
            for value in completed.values()
        )
    )
    state.update(
        {
            "status": "PASS_ALL_FIVE_FOLD_SHARDS"
            if final_success
            else "FAIL_W2R_TRAINING_SHARDS",
            "ended_unix": time.time(),
            "elapsed_wall_seconds": time.time() - started,
            "active": {},
            "completed": {str(key): value for key, value in completed.items()},
            "pending_folds": list(pending),
            "active_gpu_resource_snapshot_at_end": gpu_resource_snapshot(
                central_ledger
            ),
            "available_free_gib_at_end": free_available_gib(),
        }
    )
    _write_state(state_path, state)
    if not final_success:
        raise RuntimeError(f"W2-R training shard supervisor failed: {state_path}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--feature-store", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--phase", choices=("primary", "deferred"), default="primary"
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=ARM_NAMES,
        default=list(PRIMARY_TRAINING_ARMS),
    )
    parser.add_argument("--memory-fraction", type=float, default=0.08)
    parser.add_argument("--max-concurrent-folds", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--central-ledger",
        type=Path,
        default=Path(
            os.environ.get(
                "S4LAB_LEDGER",
                str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
            )
        ),
    )
    args = parser.parse_args()
    result = supervise(
        python=args.python,
        runner=args.runner,
        pool_manifest=args.pool_manifest,
        feature_store=args.feature_store,
        output_root=args.output_root,
        log_root=args.log_root,
        state_path=args.state,
        central_ledger=args.central_ledger,
        folds=tuple(args.folds),
        training_arms=tuple(args.arms),
        phase=args.phase,
        memory_fraction=args.memory_fraction,
        max_concurrent_folds=args.max_concurrent_folds,
        resume=args.resume,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
