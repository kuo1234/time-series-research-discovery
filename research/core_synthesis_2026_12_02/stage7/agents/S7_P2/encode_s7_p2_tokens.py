#!/usr/bin/env python3
"""Encode and persist only the S7-P2 layer-12 column-mean tokens.

The renderer and encoder implementation are loaded read-only from the frozen
S4_BENCH harness.  Output files contain [n_windows, 15, 896] only; raw 225-token
views and rendered images are temporary and discarded after each ID.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
P1_DIR = HERE.parent / "S7_P1"
if str(P1_DIR) not in sys.path:
    sys.path.insert(0, str(P1_DIR))

import encode_s7_tokens as common  # noqa: E402
import s7_p1 as s7  # noqa: E402
from p2_data import (  # noqa: E402
    TOKEN_AGGREGATE_SCHEMA,
    TOKEN_SCHEMA,
    array_sha256,
    id_file_stem,
    starts_sha256,
    window_order_sha256,
)
import s7_p2_render_cache as render_cache  # noqa: E402

WINDOW = 240
STRIDE = 60
N_COLS = 15
D_TOKEN = 896
DEFAULT_MEMORY_CAP_FRACTION = 0.05
GPU_PROCESS_LIMIT = 10
GPU_FRACTION_LIMIT = 0.95
START_MIN_RAM_GIB = 6
PAUSE_RAM_GIB = 4
SLOT_CHOICES = (6, 7, 8, 9)
LAB2_HOST_SHORTNAME = "uscc-lab"
S4_METADATA_RECEIPT_SCHEMA = "s4-bench-s7p2-metadata-receipt-v1"
A2_PARITY_RECEIPT_SCHEMA = "s7-p2-a2-lab2-parity-receipt-v1"
LEGACY_TOKEN_SCHEMA = "s7-p2-column-token-v1"
PHASE1_WORKFLOW_DIR = (
    Path.home() / "core2612/S7/out/S7_A3_G1_PILOT025_20261210"
)
PHASE1_SHARD_IDS = tuple(range(6))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest_series_hashes(
    manifest_path: Path,
    *,
    expected_ids: list[str],
) -> dict[str, dict[str, str]]:
    """Read the per-series hashes bound by the S7 input manifest."""
    expected = set(map(str, expected_ids))
    found: dict[str, dict[str, str]] = {}
    with Path(manifest_path).expanduser().open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        required = {"id", "sha256", "z_sha256", "source_file"}
        if not required.issubset(set(reader.fieldnames or ())):
            raise ValueError(
                f"S7 input manifest lacks required columns {sorted(required)}"
            )
        for row in reader:
            sid = str(row.get("id", ""))
            if sid not in expected:
                continue
            if sid in found:
                raise ValueError(f"S7 input manifest has duplicate ID {sid}")
            values = {
                "sha256": str(row.get("sha256", "")).lower(),
                "z_sha256": str(row.get("z_sha256", "")).lower(),
                "source_file": str(row.get("source_file", "")),
            }
            if any(
                not re.fullmatch(r"[0-9a-f]{64}", values[key])
                for key in ("sha256", "z_sha256")
            ):
                raise ValueError(f"{sid}: S7 input manifest has an invalid series SHA")
            if not values["source_file"]:
                raise ValueError(f"{sid}: S7 input manifest has an empty source_file")
            found[sid] = values
    missing = sorted(expected.difference(found))
    if missing:
        raise ValueError(
            f"S7 input manifest is missing hashes for {len(missing)} eligible IDs"
        )
    return found


def validate_input_series_hashes(
    record: Mapping,
    row: Mapping,
    *,
    series_id: str,
) -> tuple[str, str]:
    """Bind both raw and normalized data arrays to the source S7 manifest."""
    observed_raw = str(record["sha256"].item()).lower()
    observed_z = str(record["z_sha256"].item()).lower()
    expected_raw = str(row.get("_source_series_sha256", "")).lower()
    expected_z = str(row.get("_source_z_sha256", "")).lower()
    if observed_raw != expected_raw:
        raise ValueError(f"{series_id}: raw-series SHA differs from the S7 manifest")
    if observed_z != expected_z:
        raise ValueError(
            f"{series_id}: normalized-series SHA differs from the S7 manifest"
        )
    return observed_raw, observed_z


def require_a2_arm64_render_cache(cached_render, *, series_id: str):
    """Disallow x86_64 rendering fallback for S7-P2-A2 cache-only runs."""
    if cached_render is None:
        raise FileNotFoundError(
            f"{series_id}: required validated ARM64 render cache is missing; "
            "local rendering is disabled for S7-P2-A2"
        )
    return cached_render


def assert_a2_lab2_host(hostname: str | None = None) -> str:
    """Restrict the A2 pre-Phase-1 path to the explicitly authorized lab2 host."""
    observed = (hostname or socket.gethostname()).split(".", 1)[0].lower()
    if observed != LAB2_HOST_SHORTNAME:
        raise RuntimeError(
            f"S7-P2-A2 lab2 encode is authorized only on "
            f"{LAB2_HOST_SHORTNAME!r}, not {observed!r}"
        )
    return observed


def assert_encode_host(args) -> str:
    if bool(getattr(args, "a2_lab2", False)):
        return assert_a2_lab2_host()
    return common.assert_kuo_host()


def atomic_json(path: Path, value: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(
        value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False,
    ) + "\n"
    staged.write_text(payload, encoding="utf-8")
    staged.replace(path)
    return file_sha256(path)


def column_average_layer12(patch_tokens: np.ndarray) -> np.ndarray:
    """Average the 15 patch rows into 15 columns without storing raw tokens."""
    values = np.asarray(patch_tokens, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (225, D_TOKEN):
        raise ValueError(f"expected layer-12 patch tokens [N,225,896], got {values.shape}")
    if not np.isfinite(values).all():
        raise FloatingPointError("layer-12 patch tokens contain non-finite values")
    # The flattened 225 patches use row-major 15x15 raster order.
    columns = values.reshape(len(values), 15, 15, D_TOKEN).mean(axis=1)
    if columns.shape != (len(values), N_COLS, D_TOKEN):
        raise AssertionError("column average produced an unexpected shape")
    return columns.astype(np.float32, copy=False)


def free_available_gib() -> int:
    output = subprocess.check_output(["free", "-g"], text=True)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            return int(fields[6])
    raise RuntimeError("cannot parse available RAM from `free -g`")


def gpu_pids() -> set[int]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    return {
        int(line.strip().split(",", 1)[0])
        for line in output.splitlines()
        if line.strip().split(",", 1)[0].isdigit()
    }


def gpu_process_memory_bytes(pid: int) -> int | None:
    """Read the process's current physical GPU footprint from nvidia-smi."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 2 and fields[0].isdigit() and int(fields[0]) == int(pid):
            try:
                return int(float(fields[1]) * (1 << 20))
            except ValueError:
                return None
    return None


def _read_owner(lock_path: Path) -> dict:
    for name in ("owner.json", "owner"):
        try:
            text = (lock_path / name).read_text(encoding="utf-8")
        except OSError:
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = {}
        if isinstance(value, dict):
            return value
    return {}


def _pid_running(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def active_fraction_report(
    central_ledger: Path,
    *,
    requested_fraction: float,
    current_pid: int | None = None,
) -> dict:
    """Count GPU PIDs and canonical slots 0-9; unknown users cost 0.25."""
    root = Path(central_ledger).expanduser().resolve().parent
    gpu = gpu_pids()
    if current_pid is not None:
        gpu.discard(int(current_pid))
    owner_by_pid = {}
    for lock_path in root.glob("gpu_slot*.lock"):
        match = re.fullmatch(r"gpu_slot([0-9]+)\.lock", lock_path.name)
        if not match or int(match.group(1)) not in range(10):
            continue
        owner = _read_owner(lock_path)
        try:
            pid = int(owner["pid"])
        except (KeyError, TypeError, ValueError):
            continue
        if owner.get("host") == socket.gethostname() and _pid_running(pid):
            owner_by_pid[pid] = owner
    active = gpu | set(owner_by_pid)
    if current_pid is not None:
        active.discard(int(current_pid))
    fractions = {}
    for pid in sorted(active):
        owner = owner_by_pid.get(pid, {})
        raw = owner.get("memory_fraction", owner.get("gpu_memory_fraction"))
        try:
            fraction = float(raw)
            if not 0.0 < fraction <= 1.0:
                raise ValueError
            source = "slot-owner"
        except (TypeError, ValueError):
            fraction, source = 0.25, "unknown-owner-fallback"
        fractions[str(pid)] = {"fraction": fraction, "source": source}
    existing_decimal = sum(
        (Decimal(str(row["fraction"])) for row in fractions.values()),
        start=Decimal("0"),
    )
    requested_decimal = Decimal(str(float(requested_fraction)))
    projected_decimal = existing_decimal + requested_decimal
    existing = float(existing_decimal)
    projected = float(projected_decimal)
    return {
        "gpu_pids": sorted(gpu),
        "active_pids": sorted(active),
        "active_process_count": len(active),
        "fractions_by_pid": fractions,
        "existing_fraction_sum": existing,
        "requested_fraction": float(requested_fraction),
        "projected_fraction_sum": projected,
        "gpu_process_limit": GPU_PROCESS_LIMIT,
        "fraction_limit": GPU_FRACTION_LIMIT,
        "allowed": (
            len(active) < GPU_PROCESS_LIMIT
            and projected_decimal <= Decimal(str(GPU_FRACTION_LIMIT))
        ),
    }


def validate_phase1_complete_receipt(
    path: Path | None,
    *,
    expected_ids: list[str],
) -> dict | None:
    """Accept only a receipt that explicitly attests the full eligible 589 IDs."""
    if path is None:
        return None
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    expected_hash = data_id_hash(expected_ids)
    completed = value.get(
        "n_completed_ids",
        value.get("n_complete", value.get("n_ids")),
    )
    status = str(value.get("status", "")).lower()
    if (
        status not in {
            "complete",
            "pass_encoded",
            "pass_stream_complete",
            "pass_stream_encoded",
        }
        or int(completed or -1) != len(expected_ids)
        or value.get("ids_sha256", value.get("cohort_ids_sha256")) != expected_hash
    ):
        raise ValueError(
            "Phase-1 completion receipt must attest a complete 589-ID eligible cohort"
        )
    return {
        "source": "receipt",
        "path": str(Path(path).resolve()),
        "sha256": file_sha256(Path(path)),
        "status": "complete",
        "receipt_status": status,
        "n_completed_ids": int(completed),
        "ids_sha256": expected_hash,
    }


def validate_phase1_complete_workflow_log(
    path: Path,
    *,
    expected_ids: list[str],
) -> dict:
    """Accept only the workflow's terminal marker for all six completed shards."""
    path = Path(path).expanduser().resolve(strict=True)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start_indices = [
        index for index, line in enumerate(lines)
        if line.startswith("===== START encode ")
    ]
    if not start_indices:
        raise ValueError("Phase-1 workflow log has no encode-stage start marker")
    stage_lines = lines[start_indices[-1]:]
    end_markers = [
        index for index, line in enumerate(stage_lines)
        if line.startswith("===== END encode ")
    ]
    expected_end = "===== END encode exit_code=0 result_status=complete ====="
    if not end_markers or stage_lines[end_markers[-1]].strip() != expected_end:
        raise ValueError("Phase-1 workflow log lacks a successful encode end marker")
    final_markers = [
        line[len("controller_final="):]
        for line in stage_lines[:end_markers[-1]]
        if line.startswith("controller_final=")
    ]
    if not final_markers:
        raise ValueError("Phase-1 workflow log lacks controller_final details")
    try:
        final = json.loads(final_markers[-1])
    except json.JSONDecodeError as exc:
        raise ValueError("Phase-1 controller_final marker is malformed") from exc
    completed_shards = final.get("completed_shards")
    if (
        final.get("status") != "complete"
        or int(final.get("n_eligible_ids", -1)) != len(expected_ids)
        or int(final.get("n_completed_shards", -1)) != len(PHASE1_SHARD_IDS)
        or set(completed_shards or ()) != set(PHASE1_SHARD_IDS)
        or final.get("pending_shards")
        or final.get("failures")
    ):
        raise ValueError(
            "Phase-1 workflow log does not attest all eligible IDs and six shards"
        )
    return {
        "source": "workflow_log",
        "path": str(path),
        "sha256": file_sha256(path),
        "status": "complete",
        "n_completed_ids": int(final["n_eligible_ids"]),
        "n_completed_shards": int(final["n_completed_shards"]),
        "completed_shards": sorted(map(int, completed_shards)),
        "completion_marker": expected_end,
    }


def find_phase1_complete_workflow_log(
    workflow_dir: Path,
    *,
    expected_ids: list[str],
) -> dict | None:
    """Use only the newest workflow log, preventing stale success from reopening."""
    paths = sorted(
        (
            path for path in Path(workflow_dir).expanduser().glob(
                "full_pool_workflow*.log"
            )
            if not path.name.endswith("_launcher.log")
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not paths:
        return None
    try:
        return validate_phase1_complete_workflow_log(
            paths[0], expected_ids=expected_ids
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def is_valid_phase1_completion_proof(proof: Mapping | None) -> bool:
    if not isinstance(proof, Mapping) or proof.get("status") != "complete":
        return False
    if int(proof.get("n_completed_ids", -1)) != 589:
        return False
    if proof.get("source") == "receipt":
        return bool(proof.get("sha256") and proof.get("ids_sha256"))
    if proof.get("source") == "workflow_log":
        return (
            int(proof.get("n_completed_shards", -1)) == len(PHASE1_SHARD_IDS)
            and set(proof.get("completed_shards", ())) == set(PHASE1_SHARD_IDS)
            and proof.get("completion_marker")
                == "===== END encode exit_code=0 result_status=complete ====="
        )
    return False


def is_encode_schedule_authorized(
    phase1_completion_proof: Mapping | None,
    *,
    a2_lab2_authorized: bool = False,
) -> bool:
    """A2 authorizes only lab2 token encoding; it does not attest Phase-1 done."""
    if a2_lab2_authorized:
        assert_a2_lab2_host()
        return True
    return is_valid_phase1_completion_proof(phase1_completion_proof)


def phase1_receipt_claims_full_pool(path: Path | None) -> bool:
    """Cheap fail-fast check, before the encoder appears in GPU process scans."""
    if path is None:
        return False
    try:
        value = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        status = str(value.get("status", "")).lower()
        completed = value.get(
            "n_completed_ids",
            value.get("n_complete", value.get("n_ids")),
        )
        return (
            status in {
                "complete",
                "pass_encoded",
                "pass_stream_complete",
                "pass_stream_encoded",
            }
            and int(completed or -1) == 589
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def load_s4_metadata_receipt(
    path: Path,
    *,
    expected_ids: list[str],
    artifact_rows_by_id: Mapping[str, Mapping],
    expected_commit: str,
    expected_weight_sha256: str,
) -> tuple[dict[str, dict], dict]:
    """Validate compact metadata exported read-only from the pinned S4 artifacts."""
    path = Path(path).expanduser().resolve(strict=True)
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("schema") != S4_METADATA_RECEIPT_SCHEMA
        or value.get("s4_artifact_manifest_sha256")
        != common.S4_ARTIFACT_MANIFEST_SHA256
        or int(value.get("n_ids", -1)) != len(expected_ids)
        or value.get("status") != "complete"
        or str(value.get("source_host", "")).split(".", 1)[0].lower()
            != "spark-3994"
    ):
        raise ValueError("invalid or incomplete S4_BENCH metadata receipt")
    entries = value.get("entries")
    if not isinstance(entries, list):
        raise ValueError("S4_BENCH metadata receipt has no entries")
    by_id = {}
    for entry in entries:
        sid = str(entry.get("id", ""))
        if not sid or sid in by_id or sid not in set(expected_ids):
            raise ValueError(f"unexpected or duplicate S4 metadata ID {sid!r}")
        artifact_row = artifact_rows_by_id.get(sid)
        if (
            not isinstance(artifact_row, Mapping)
            or entry.get("artifact_manifest_row") != dict(artifact_row)
            or str(entry.get("artifact_sha256", "")).lower()
                != str(artifact_row.get("output_sha256", "")).lower()
        ):
            raise ValueError(f"{sid}: S4 metadata receipt is not bound to manifest")
        image_sha = str(entry.get("image_sha256", "")).lower()
        code_sha = str(entry.get("s4_artifact_code_sha256", "")).lower()
        if (
            len(image_sha) != 64
            or any(char not in "0123456789abcdef" for char in image_sha)
            or len(code_sha) != 64
            or any(char not in "0123456789abcdef" for char in code_sha)
            or not str(entry.get("artifact_path", ""))
            or not str(entry.get("upstream_commit", "")).startswith(
                expected_commit[:7]
            )
            or str(entry.get("weights_sha256", "")).lower()
                != expected_weight_sha256.lower()
        ):
            raise ValueError(f"{sid}: invalid S4 metadata provenance")
        by_id[sid] = dict(entry)
    if set(by_id) != set(map(str, expected_ids)):
        raise ValueError(
            "S4 metadata receipt does not cover exactly the eligible 589 IDs"
        )
    return by_id, {
        "path": str(path),
        "sha256": file_sha256(path),
        "source_host": value.get("source_host"),
        "schema": value["schema"],
    }


def validate_a2_parity_receipt(
    path: Path,
    *,
    expected_ids: list[str],
    max_relative_l2: float = 1e-3,
) -> dict:
    """Require a passing three-ID parity receipt before A2 full-pool encoding."""
    path = Path(path).expanduser().resolve(strict=True)
    value = json.loads(path.read_text(encoding="utf-8"))
    assert_a2_lab2_host()
    comparisons = value.get("comparisons")
    eligible = set(map(str, expected_ids))
    if (
        value.get("schema") != A2_PARITY_RECEIPT_SCHEMA
        or value.get("status") != "pass"
        or str(value.get("host", "")).split(".", 1)[0].lower()
            != LAB2_HOST_SHORTNAME
        or value.get("s4_artifact_manifest_sha256")
            != common.S4_ARTIFACT_MANIFEST_SHA256
        or not isinstance(comparisons, list)
        or len(comparisons) != 3
        or int(value.get("n_ids", -1)) != 3
    ):
        raise ValueError("A2 requires a valid lab2 three-ID parity PASS receipt")
    try:
        receipt_tolerance = float(value["tolerance_relative_l2"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("A2 parity receipt has no valid relative-L2 tolerance") from exc
    if (
        not 0.0 < receipt_tolerance <= max_relative_l2
        or not 0.0 < max_relative_l2 <= 1e-3
    ):
        raise ValueError("A2 parity tolerance must be no greater than 1e-3")
    compared_ids = []
    for comparison in comparisons:
        if not isinstance(comparison, Mapping):
            raise ValueError("A2 parity comparisons must be JSON objects")
        sid = str(comparison.get("id", ""))
        try:
            error = float(comparison["relative_l2_error"])
            row_tolerance = float(comparison.get("tolerance", receipt_tolerance))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{sid}: invalid A2 parity comparison") from exc
        if (
            sid not in eligible
            or not np.isfinite(error)
            or not 0.0 <= error <= row_tolerance <= max_relative_l2
            or comparison.get("pass") is not True
        ):
            raise ValueError(f"{sid}: A2 parity comparison failed its tolerance")
        compared_ids.append(sid)
    if len(set(compared_ids)) != 3:
        raise ValueError("A2 parity receipt must attest three distinct eligible IDs")
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "ids": sorted(compared_ids),
        "tolerance_relative_l2": receipt_tolerance,
    }


def acquire_p2_slot(
    central_ledger: Path,
    slot: int,
    *,
    run_id: str,
    memory_fraction: float,
    max_runtime_seconds: int,
    phase1_completion_proof: Mapping | None,
    a2_lab2_authorized: bool = False,
) -> Path:
    """Atomically mkdir one of slots 6-9 and write this process's owner record."""
    if int(slot) not in SLOT_CHOICES:
        raise ValueError(f"S7-P2 token encode is restricted to slots {SLOT_CHOICES}")
    central_ledger = Path(central_ledger).expanduser().resolve(strict=True)
    root = central_ledger.parent
    guard_path = root / ".gpu_memory_fraction_guard"
    with guard_path.open("a+") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            if not is_encode_schedule_authorized(
                phase1_completion_proof,
                a2_lab2_authorized=a2_lab2_authorized,
            ):
                raise RuntimeError(
                    "S7-P2 encode requires verified Phase-1 completion or "
                    "the explicitly authorized S7-P2-A2 lab2 path"
                )
            report = active_fraction_report(
                central_ledger,
                requested_fraction=memory_fraction,
                current_pid=os.getpid(),
            )
            if not report["allowed"]:
                raise RuntimeError(
                    "GPU process/fraction gate blocked S7-P2 encode: "
                    + json.dumps(report, sort_keys=True)
                )
            lock_path = root / f"gpu_slot{int(slot)}.lock"
            try:
                lock_path.mkdir()
            except FileExistsError as exc:
                raise RuntimeError(
                    f"slot {slot} is already locked; left it untouched: {lock_path}"
                ) from exc
            owner = {
                "agent": "S7_P2_TOKEN_ENCODE",
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "slot": int(slot),
                "run_id": str(run_id),
                "started_utc": utc_now(),
                "memory_fraction": float(memory_fraction),
                "memory_cap_fraction": float(memory_fraction),
                "memory_fraction_source": "startup_cap_pending_first_forward",
                "gpu_process_limit": GPU_PROCESS_LIMIT,
                "max_runtime_seconds": int(max_runtime_seconds),
                "purpose": "S7-P2 layer-12 column-mean token encode",
            }
            try:
                owner_path = lock_path / "owner.json"
                with owner_path.open("x", encoding="utf-8") as stream:
                    json.dump(owner, stream, sort_keys=True)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            except Exception:
                # The directory was created by this invocation; only remove it if empty.
                try:
                    lock_path.rmdir()
                except OSError:
                    pass
                raise
            return lock_path
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def release_p2_slot(lock_path: Path, *, run_id: str) -> bool:
    """Remove only a slot whose owner marker still identifies this run/PID."""
    lock_path = Path(lock_path)
    try:
        owner_path = lock_path / "owner.json"
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        owner.get("agent") != "S7_P2_TOKEN_ENCODE"
        or int(owner.get("pid", -1)) != os.getpid()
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


def update_p2_slot_observed_fraction(
    central_ledger: Path,
    slot: int,
    *,
    run_id: str,
    observed_fraction: float,
    memory_cap_fraction: float,
) -> float:
    """Replace the provisional slot declaration with measured CUDA usage."""
    observed = max(float(observed_fraction), 1e-6)
    cap = float(memory_cap_fraction)
    if not 0.0 < observed <= cap + 1e-4:
        raise RuntimeError(
            f"observed GPU fraction {observed:.6f} exceeds startup cap {cap:.6f}"
        )
    root = Path(central_ledger).expanduser().resolve(strict=True).parent
    lock_path = root / f"gpu_slot{int(slot)}.lock"
    owner_path = lock_path / "owner.json"
    guard_path = root / ".gpu_memory_fraction_guard"
    with guard_path.open("a+") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            if (
                owner.get("agent") != "S7_P2_TOKEN_ENCODE"
                or owner.get("host") != socket.gethostname()
                or int(owner.get("pid", -1)) != os.getpid()
                or int(owner.get("slot", -1)) != int(slot)
                or owner.get("run_id") != str(run_id)
            ):
                raise RuntimeError(
                    "refusing to update a GPU slot not owned by this encode run"
                )
            owner["memory_fraction"] = observed
            owner["memory_cap_fraction"] = cap
            owner["memory_fraction_source"] = (
                "max_cuda_reserved_or_nvidia_smi_process_peak_fraction"
            )
            owner["observed_gpu_peak_fraction"] = observed
            staged = owner_path.with_name(
                f"{owner_path.name}.{os.getpid()}.tmp"
            )
            staged.write_text(
                json.dumps(owner, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.replace(staged, owner_path)
            return observed
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def check_runtime_resources(
    *,
    central_ledger: Path,
    requested_fraction: float,
    starting: bool,
    phase1_completion_proof: Mapping | None = None,
    a2_lab2_authorized: bool = False,
) -> dict:
    available = free_available_gib()
    floor = START_MIN_RAM_GIB if starting else PAUSE_RAM_GIB
    if available < floor:
        raise RuntimeError(
            f"available RAM {available} GiB is below the "
            f"{'start' if starting else 'in-flight pause'} floor {floor} GiB"
        )
    fractions = active_fraction_report(
        central_ledger,
        requested_fraction=requested_fraction,
        current_pid=os.getpid(),
    )
    schedule_ready = is_encode_schedule_authorized(
        phase1_completion_proof,
        a2_lab2_authorized=a2_lab2_authorized,
    )
    if starting and not schedule_ready:
        raise RuntimeError(
            "S7-P2 encode schedule is closed: waiting for verified full-pool "
            "Phase-1 completion receipt/workflow marker or authorized A2 lab2 path"
        )
    if not fractions["allowed"]:
        raise RuntimeError(
            "GPU process/fraction gate blocked S7-P2 encode; stop or pause: "
            + json.dumps(fractions, sort_keys=True)
        )
    return {
        "available_ram_gib": available,
        "gpu_gate": fractions,
        "phase1_completion_proof": dict(phase1_completion_proof)
            if phase1_completion_proof is not None else None,
        "a2_lab2_authorized": bool(a2_lab2_authorized),
        "schedule_ready": schedule_ready,
    }


def _load_frozen_encoder(args):
    """Use the same checkpoint, source tree, renderer, and S4_BENCH ClipAD."""
    import torch
    import open_clip

    sys.path.insert(0, str(Path(args.harness_dir).resolve()))
    import s4_vit4ts

    assert_encode_host(args)
    gate = check_runtime_resources(
        central_ledger=args.central_ledger,
        requested_fraction=args.memory_fraction,
        starting=True,
        phase1_completion_proof=getattr(args, "_phase1_completion_proof", None),
        a2_lab2_authorized=bool(getattr(args, "_a2_lab2_authorized", False)),
    )
    runtime_snapshot = s4_vit4ts.runtime_policy_snapshot(current_pid=os.getpid())
    if runtime_snapshot.get("vllm_present"):
        raise RuntimeError("vLLM is present; S7-P2 will not alter its GPU policy")
    if not torch.cuda.is_available():
        raise RuntimeError("S7-P2 layer token encode requires CUDA")
    torch.cuda.set_per_process_memory_fraction(
        float(args.memory_fraction), device=0
    )
    torch.manual_seed(202712060001)
    np.random.seed(202712060001 % (2**32))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    source_root = args.upstream_src.expanduser().resolve(strict=True)
    mu, ClipAD, preprocess, draw_image, upstream_commit = s4_vit4ts.load_source(
        source_root, args.expected_commit
    )
    if upstream_commit[:7] != args.expected_commit[:7]:
        raise RuntimeError(f"unexpected S4 source commit {upstream_commit}")
    weights = args.weights.expanduser().resolve(strict=True)
    weight_sha = file_sha256(weights)
    if weight_sha != s4_vit4ts.WEIGHTS_SHA256:
        raise RuntimeError(f"unexpected pretrained weights SHA-256: {weight_sha}")
    original_create = open_clip.create_model_and_transforms

    def pinned_create(model_name, *pos, **kw):
        if (
            model_name == "ViT-B-16-plus-240"
            and kw.get("pretrained") == "laion400m_e31"
        ):
            kw["pretrained"] = str(weights)
        return original_create(model_name, *pos, **kw)

    open_clip.create_model_and_transforms = pinned_create
    model = ClipAD(
        model_name="ViT-B-16-plus-240",
        device=torch.device("cuda:0"),
        image_size=(240, 240),
    )
    model.eval()
    return (
        torch, s4_vit4ts, mu, model, preprocess, draw_image, upstream_commit,
        weight_sha, gate,
    )


def _token_paths(output_dir: Path, series_id: str) -> tuple[Path, Path]:
    stem = id_file_stem(series_id)
    return Path(output_dir) / f"{stem}.npy", Path(output_dir) / f"{stem}.json"


def validate_existing_token(
    output_dir: Path,
    series_id: str,
    *,
    image_sha256: str,
    manifest_sha256: str,
    weight_sha256: str,
) -> bool:
    token_path, meta_path = _token_paths(output_dir, series_id)
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    starts = np.asarray(metadata.get("view_starts", []), dtype=np.int64)
    phase1_starts = metadata.get("phase1_starts")
    png_sha256 = str(metadata.get("png_bytes_sha256", ""))
    return bool(
        metadata.get("schema") == TOKEN_SCHEMA
        and metadata.get("id") == str(series_id)
        and metadata.get("token_dtype") == str(tokens.dtype)
        and tokens.dtype == np.float16
        and tokens.shape == tuple(metadata.get("token_shape", ()))
        and tokens.shape[1:] == (N_COLS, D_TOKEN)
        and array_sha256(tokens) == metadata.get("token_sha256")
        and file_sha256(token_path) == metadata.get("token_file_sha256")
        and metadata.get("image_sha256") == image_sha256
        and metadata.get("manifest_sha256") == manifest_sha256
        and metadata.get("weights_sha256") == weight_sha256
        and len(starts) == len(tokens)
        and isinstance(phase1_starts, dict)
        and phase1_starts.get("view_starts") == starts.tolist()
        and phase1_starts.get("sha256") == starts_sha256(starts)
        and metadata.get("phase1_starts_sha256") == starts_sha256(starts)
        and metadata.get("window_order")
            == "ascending_view_index_then_phase1_start"
        and metadata.get("window_order_sha256") == window_order_sha256(starts)
        and re.fullmatch(r"[0-9a-f]{64}", png_sha256)
        and int(metadata.get("n_png_frames", -1)) == len(tokens)
        and metadata.get("decoded_image_sha256") == image_sha256
        and isinstance(metadata.get("renderer_program_sha256"), str)
        and len(metadata["renderer_program_sha256"]) == 64
    )


def upgrade_existing_token_receipt(
    output_dir: Path,
    series_id: str,
    *,
    image_sha256: str,
    raw_series_sha256: str,
    normalized_series_sha256: str,
    manifest_sha256: str,
    weight_sha256: str,
    s4_artifact_file_sha256: str,
    starts: np.ndarray,
    png_bytes_sha256: str,
    n_png_frames: int,
    renderer_sha256: str,
    renderer_program_sha256: str,
    image_render_provenance: Mapping,
) -> dict | None:
    """Rebind an intact legacy fp16 token to the A3 receipt using validated PNGs."""
    token_path, meta_path = _token_paths(output_dir, series_id)
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    starts = np.asarray(starts, dtype=np.int64)
    if (
        metadata.get("schema") != LEGACY_TOKEN_SCHEMA
        or metadata.get("status") != "complete"
        or metadata.get("id") != str(series_id)
        or metadata.get("token_source") != "S4_BENCH.layer12.P.column_mean"
        or tokens.dtype != np.float16
        or tokens.ndim != 3
        or tokens.shape != (len(starts), N_COLS, D_TOKEN)
        or list(tokens.shape) != metadata.get("token_shape")
        or metadata.get("token_dtype") != "float16"
        or array_sha256(tokens) != metadata.get("token_sha256")
        or file_sha256(token_path) != metadata.get("token_file_sha256")
        or metadata.get("image_sha256") != image_sha256
        or metadata.get("raw_series_sha256") != raw_series_sha256
        or metadata.get("normalized_series_sha256") != normalized_series_sha256
        or metadata.get("manifest_sha256") != manifest_sha256
        or metadata.get("weights_sha256") != weight_sha256
        or str(metadata.get("upstream_commit", ""))[:7]
            != render_cache.S4_UPSTREAM_COMMIT
        or metadata.get("encoder_version")
            != f"ViT-B-16-plus-240@{metadata.get('upstream_commit')}"
        or metadata.get("s4_artifact_file_sha256")
            != s4_artifact_file_sha256
        or metadata.get("view_starts") != starts.tolist()
        or not np.array_equal(
            starts,
            np.arange(
                0,
                max(0, int(metadata.get("series_length", 0)) - WINDOW + 1),
                STRIDE,
                dtype=np.int64,
            ),
        )
        or len(png_bytes_sha256) != 64
        or n_png_frames != len(starts)
    ):
        return None
    if (
        image_render_provenance.get("mode") != "pinned_arm64_render_cache"
        or str(image_render_provenance.get("host", "")).split(".", 1)[0]
            != render_cache.CACHE_HOST
        or str(image_render_provenance.get("architecture", "")).lower()
            not in {"aarch64", "arm64"}
        or image_render_provenance.get("renderer_program_sha256")
            != renderer_program_sha256
        or image_render_provenance.get("png_bytes_sha256") != png_bytes_sha256
        or int(image_render_provenance.get("n_png_frames", -1)) != n_png_frames
        or any(
            not re.fullmatch(
                r"[0-9a-f]{64}",
                str(image_render_provenance.get(field, "")).lower(),
            )
            for field in ("cache_file_sha256", "cache_receipt_sha256")
        )
    ):
        return None
    upgraded = dict(metadata)
    upgraded.update({
        "schema": TOKEN_SCHEMA,
        "phase1_starts": {
            "source": "frozen S7-P1 240/60 all-window geometry",
            "view_starts": starts.tolist(),
            "sha256": starts_sha256(starts),
        },
        "phase1_starts_sha256": starts_sha256(starts),
        "window_order": "ascending_view_index_then_phase1_start",
        "window_order_sha256": window_order_sha256(starts),
        "png_bytes_sha256": png_bytes_sha256,
        "n_png_frames": int(n_png_frames),
        "decoded_image_sha256": image_sha256,
        "renderer_sha256": renderer_sha256,
        "renderer_program_sha256": renderer_program_sha256,
        "image_render_provenance": dict(image_render_provenance),
        "a3_receipt_upgrade": "validated existing fp16 token plus pinned ARM64 PNG cache",
        "token_file_sha256": file_sha256(token_path),
    })
    atomic_json(meta_path, upgraded)
    return upgraded


def validate_legacy_token_for_supersession(
    output_dir: Path,
    series_id: str,
    *,
    image_sha256: str,
    raw_series_sha256: str,
    normalized_series_sha256: str,
    manifest_sha256: str,
    weight_sha256: str,
    s4_artifact_file_sha256: str,
    upstream_commit: str,
    starts: np.ndarray,
    expected_shape: tuple[int, ...],
) -> dict | None:
    """Validate a legacy token before allowing a changed-image re-encode."""
    token_path, meta_path = _token_paths(output_dir, series_id)
    if not token_path.exists() and not meta_path.exists():
        return None
    if not token_path.is_file() or not meta_path.is_file():
        raise RuntimeError(
            f"{series_id}: refusing to replace an incomplete existing token pair"
        )
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"{series_id}: refusing to replace an unreadable existing token"
        ) from exc
    starts = np.asarray(starts, dtype=np.int64)
    old_image_sha256 = str(metadata.get("image_sha256", "")).lower()
    if (
        metadata.get("schema") != LEGACY_TOKEN_SCHEMA
        or metadata.get("status") != "complete"
        or metadata.get("id") != str(series_id)
        or metadata.get("token_source") != "S4_BENCH.layer12.P.column_mean"
        or tokens.dtype != np.float16
        or tokens.shape != expected_shape
        or list(tokens.shape) != metadata.get("token_shape")
        or metadata.get("token_dtype") != "float16"
        or array_sha256(tokens) != metadata.get("token_sha256")
        or file_sha256(token_path) != metadata.get("token_file_sha256")
        or metadata.get("raw_series_sha256") != raw_series_sha256
        or metadata.get("normalized_series_sha256") != normalized_series_sha256
        or metadata.get("manifest_sha256") != manifest_sha256
        or metadata.get("weights_sha256") != weight_sha256
        or str(metadata.get("upstream_commit", ""))[:7]
            != str(upstream_commit)[:7]
        or metadata.get("encoder_version")
            != f"ViT-B-16-plus-240@{metadata.get('upstream_commit')}"
        or metadata.get("s4_artifact_file_sha256")
            != s4_artifact_file_sha256
        or metadata.get("view_starts") != starts.tolist()
        or int(metadata.get("series_length", -1)) < WINDOW
        or not np.array_equal(
            starts,
            np.arange(
                0,
                max(0, int(metadata.get("series_length", 0)) - WINDOW + 1),
                STRIDE,
                dtype=np.int64,
            ),
        )
        or not re.fullmatch(r"[0-9a-f]{64}", old_image_sha256)
    ):
        raise RuntimeError(
            f"{series_id}: existing legacy token cannot be safely superseded"
        )
    if old_image_sha256 == image_sha256:
        raise RuntimeError(
            f"{series_id}: matching-image legacy token failed receipt upgrade; "
            "refusing to re-encode or overwrite it"
        )
    return {
        "token_path": token_path,
        "metadata_path": meta_path,
        "metadata": metadata,
        "token_file_sha256": file_sha256(token_path),
    }


def archive_superseded_legacy_token(
    output_dir: Path,
    series_id: str,
    candidate: Mapping,
    *,
    replacement_token_sha256: str,
    replacement_image_sha256: str,
) -> Path:
    """Preserve a verified v1 token before replacing it with changed-image tokens."""
    archived_dir = Path(output_dir) / "superseded_v1"
    archived_dir.mkdir(parents=True, exist_ok=True)
    old_sha = str(candidate["metadata"]["token_sha256"])
    stem = f"{id_file_stem(series_id)}.{old_sha}"
    archived_token = archived_dir / f"{stem}.npy"
    archived_meta = archived_dir / f"{stem}.json"
    source_token = Path(candidate["token_path"])
    if file_sha256(source_token) != candidate["token_file_sha256"]:
        raise RuntimeError(
            f"{series_id}: legacy token changed after supersession validation"
        )
    if archived_token.exists():
        if file_sha256(archived_token) != candidate["token_file_sha256"]:
            raise RuntimeError(
                f"{series_id}: conflicting superseded token archive already exists"
            )
    else:
        staged = archived_token.with_name(
            f".{archived_token.name}.{os.getpid()}.tmp"
        )
        shutil.copyfile(source_token, staged)
        os.replace(staged, archived_token)
    if archived_meta.exists():
        archived = json.loads(archived_meta.read_text(encoding="utf-8"))
        if (
            archived.get("token_sha256") != old_sha
            or archived.get("superseded_by_token_sha256")
                != replacement_token_sha256
        ):
            raise RuntimeError(
                f"{series_id}: conflicting superseded receipt already exists"
            )
    else:
        archived = dict(candidate["metadata"])
    archived.update({
        "status": "superseded_pending",
        "superseded_token_file": archived_token.name,
        "superseded_from": str(source_token),
        "superseded_by_token_sha256": replacement_token_sha256,
        "superseded_by_image_sha256": replacement_image_sha256,
        "superseded_utc": utc_now(),
    })
    atomic_json(archived_meta, archived)
    return archived_meta


def mark_superseded_legacy_token(
    receipt_path: Path,
    *,
    replacement_token_sha256: str,
    replacement_image_sha256: str,
) -> None:
    """Finalize the archive marker after the replacement receipt is durable."""
    receipt_path = Path(receipt_path)
    metadata = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (
        metadata.get("status") not in {"superseded_pending", "superseded"}
        or metadata.get("superseded_by_token_sha256")
            != replacement_token_sha256
        or metadata.get("superseded_by_image_sha256")
            != replacement_image_sha256
    ):
        raise RuntimeError(
            f"conflicting superseded token receipt: {receipt_path}"
        )
    metadata["status"] = "superseded"
    metadata["superseded_utc"] = utc_now()
    atomic_json(receipt_path, metadata)


def encode_one(
    row: dict,
    *,
    args,
    torch,
    s4_vit4ts,
    model,
    preprocess,
    draw_image,
    upstream_commit: str,
    weight_sha256: str,
    manifest_sha256: str,
    artifact_manifest_row: Mapping,
    deadline: float,
    run_id: str,
) -> dict:
    sid = str(row["id"])
    metadata_entry = row.get("_s4_metadata_entry")
    if metadata_entry is not None:
        image_sha256 = str(metadata_entry["image_sha256"])
        artifact_path = str(metadata_entry["artifact_path"])
        artifact_sha256 = str(metadata_entry["artifact_sha256"])
        s4_code_sha = str(metadata_entry["s4_artifact_code_sha256"])
        artifact_commit = str(metadata_entry["upstream_commit"])
        artifact_weight = str(metadata_entry["weights_sha256"])
    else:
        (
            image_sha256, artifact_path, s4_code_sha, artifact_commit,
            artifact_weight, _meta,
        ) = common.expected_image_sha256(
            args.s4_vit_dir,
            sid,
            manifest_row=artifact_manifest_row,
        )
        artifact_sha256 = (
            file_sha256(Path(artifact_path)) if artifact_path else ""
        )
    if (
        artifact_commit[:7] != args.expected_commit[:7]
        or artifact_weight != weight_sha256
        or not artifact_path
    ):
        raise RuntimeError(f"{sid}: frozen S4_BENCH artifact provenance mismatch")
    if validate_existing_token(
        args.output_dir,
        sid,
        image_sha256=image_sha256,
        manifest_sha256=manifest_sha256,
        weight_sha256=weight_sha256,
    ):
        return {
            "id": sid,
            "status": "already_complete",
            "token_sha256": json.loads(meta_path.read_text())["token_sha256"],
            "gpu_peak_reserved_fraction": float(
                json.loads(meta_path.read_text()).get(
                    "gpu_peak_reserved_fraction", 0.0
                )
            ),
            "memory_fraction": float(
                json.loads(meta_path.read_text()).get("memory_fraction", 0.0)
            ),
        }

    record = s4_vit4ts.load_series(
        common.s4_vit4ts_record_path(args.data_dir, sid),
        include_all=False,
        metadata={
            "source_dataset": str(row["dataset"]),
            "source_file": str(row["_source_file"]),
        },
    )
    if str(record["id"].item()) != sid:
        raise ValueError(f"{sid}: loaded raw-series ID mismatch")
    raw_sha, normalized_sha = validate_input_series_hashes(
        record, row, series_id=sid
    )
    x = np.asarray(record["x"], dtype=np.float64)
    n_views = max(0, (len(x) - WINDOW) // STRIDE + 1)
    if n_views < 1:
        raise ValueError(f"{sid}: no 240-point S4_BENCH render windows")
    scratch = Path(args.output_dir) / ".scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    image_render_provenance = {
        "mode": "lab2_local_renderer",
        "host": socket.gethostname(),
        "architecture": platform.machine().lower(),
        "renderer_sha256": file_sha256(args.harness_dir / "s4_vit4ts.py"),
        "renderer_program_sha256": file_sha256(
            args.harness_dir / "s4_vit4ts.py"
        ),
        "cache_file_sha256": None,
        "cache_receipt_sha256": None,
    }
    with tempfile.TemporaryDirectory(prefix=f"{id_file_stem(sid)}.", dir=scratch) as work:
        work_path = Path(work)
        cached_render = None
        if args.s4_render_cache_dir is not None:
            cached_render = render_cache.load_render_cache(
                args.s4_render_cache_dir,
                sid,
                expected_image_sha256=image_sha256,
                raw_series_sha256=raw_sha,
                normalized_series_sha256=normalized_sha,
                s4_artifact_code_sha256=s4_code_sha,
                upstream_commit=artifact_commit,
                n_views=n_views,
                scratch_dir=work_path / "cached_images",
            )
        if args.a2_lab2:
            cached_render = require_a2_arm64_render_cache(
                cached_render, series_id=sid
            )
        if cached_render is None:
            z, images = s4_vit4ts.render_views(
                x, preprocess, draw_image, 0.1, work_path / "render"
            )
            if len(z) != len(x):
                raise ValueError(f"{sid}: S4 preprocessing changed series length")
            image_render_provenance["mode"] = "lab2_local_renderer"
        else:
            images, cache_metadata = cached_render
            image_render_provenance = {
                "mode": "pinned_arm64_render_cache",
                "host": cache_metadata["render_host"],
                "architecture": cache_metadata["render_arch"],
                "render_method": cache_metadata["provenance"]["render_method"],
                "renderer_program_sha256": (
                    cache_metadata["provenance"]["renderer_program_sha256"]
                ),
                "renderer_sha256": file_sha256(
                    args.harness_dir / "s4_vit4ts.py"
                ),
                "cache_file_sha256": cache_metadata["cache_file_sha256"],
                "cache_receipt_sha256": file_sha256(
                    render_cache.render_cache_paths(
                        args.s4_render_cache_dir, sid
                    )[1]
                ),
                "cache_format": cache_metadata["cache_format"],
            }
        starts = np.arange(0, len(x) - WINDOW + 1, STRIDE, dtype=np.int64)
        if len(starts) != n_views or len(images) != n_views:
            raise ValueError(f"{sid}: S4_BENCH renderer output is misaligned")
        observed_image_sha = s4_vit4ts.array_sha256(images)
        if observed_image_sha != image_sha256:
            raise RuntimeError(
                f"{sid}: image SHA mismatch with S4_BENCH artifact "
                f"({observed_image_sha} != {image_sha256}); preserve the gate "
                "and provide a validated ARM64 render cache from spark-3994"
            )
        if cached_render is not None:
            png_hashes = cache_metadata.get("png_bytes_sha256_by_view", [])
        else:
            png_hashes = [
                hashlib.sha256(render_cache._png_for_image(image)).hexdigest()
                for image in images
            ]
        if len(png_hashes) != len(starts) or any(
            not re.fullmatch(r"[0-9a-f]{64}", str(value))
            for value in png_hashes
        ):
            raise ValueError(f"{sid}: PNG-byte hashes do not cover render windows")
        png_bytes_sha256 = hashlib.sha256(
            "".join(png_hashes).encode("ascii")
        ).hexdigest()
        renderer_program_sha256 = str(
            image_render_provenance.get("renderer_program_sha256", "")
        ).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", renderer_program_sha256):
            raise ValueError(f"{sid}: invalid renderer program SHA-256")
        image_render_provenance["png_bytes_sha256"] = png_bytes_sha256
        image_render_provenance["n_png_frames"] = len(png_hashes)
        upgraded = upgrade_existing_token_receipt(
            args.output_dir,
            sid,
            image_sha256=image_sha256,
            raw_series_sha256=raw_sha,
            normalized_series_sha256=normalized_sha,
            manifest_sha256=manifest_sha256,
            weight_sha256=weight_sha256,
            s4_artifact_file_sha256=artifact_sha256,
            starts=starts,
            png_bytes_sha256=png_bytes_sha256,
            n_png_frames=len(png_hashes),
            renderer_sha256=file_sha256(args.harness_dir / "s4_vit4ts.py"),
            renderer_program_sha256=renderer_program_sha256,
            image_render_provenance=image_render_provenance,
        )
        if upgraded is not None:
            common.append_jsonl(args.central_ledger, {
                "event": "s7_p2_token_receipt_upgrade",
                "run_id": run_id,
                "id": sid,
                "token_sha256": upgraded["token_sha256"],
                "token_file_sha256": upgraded["token_file_sha256"],
                "png_bytes_sha256": upgraded["png_bytes_sha256"],
                "decoded_image_sha256": upgraded["decoded_image_sha256"],
                "phase1_starts_sha256": upgraded["phase1_starts_sha256"],
                "renderer_program_sha256": renderer_program_sha256,
                "weights_sha256": weight_sha256,
            })
            return {
                "id": sid,
                "status": "receipt_upgraded",
                "token_sha256": upgraded["token_sha256"],
                "gpu_peak_reserved_fraction": float(
                    upgraded.get("gpu_peak_reserved_fraction", 0.0)
                ),
                "memory_fraction": float(
                    upgraded.get("memory_fraction", 0.0)
                ),
            }
        superseded_legacy = validate_legacy_token_for_supersession(
            args.output_dir,
            sid,
            image_sha256=image_sha256,
            raw_series_sha256=raw_sha,
            normalized_series_sha256=normalized_sha,
            manifest_sha256=manifest_sha256,
            weight_sha256=weight_sha256,
            s4_artifact_file_sha256=artifact_sha256,
            upstream_commit=upstream_commit,
            starts=starts,
            expected_shape=(n_views, N_COLS, D_TOKEN),
        )
        tokens = np.empty((n_views, N_COLS, D_TOKEN), dtype=np.float32)
        forward_batches = []
        observed_memory_fraction = 0.0
        peak_process_memory_bytes = 0
        started = time.perf_counter()
        for begin in range(0, n_views, args.batch_size):
            if time.monotonic() + args.batch_reserve_seconds >= deadline:
                raise TimeoutError(
                    f"{sid}: slot time reserve reached before the next encode batch"
                )
            resources = check_runtime_resources(
                central_ledger=args.central_ledger,
                requested_fraction=(
                    observed_memory_fraction
                    if observed_memory_fraction > 0.0
                    else args.memory_fraction
                ),
                starting=False,
            )
            end = min(n_views, begin + args.batch_size)
            torch.cuda.synchronize()
            batch_started = time.perf_counter()
            pixels = np.ascontiguousarray(images[begin:end], dtype=np.float32)
            batch = torch.from_numpy(pixels).to("cuda:0", dtype=torch.float32)
            with torch.no_grad():
                _layer, _middle, patch, _extra, _lmask, _mmask = (
                    model.encode_image(batch, s4_vit4ts.PATCH)
                )
            patch_np = patch.squeeze(2).detach().float().cpu().numpy()
            tokens[begin:end] = column_average_layer12(patch_np)
            torch.cuda.synchronize()
            total_memory = int(torch.cuda.get_device_properties(0).total_memory)
            peak_reserved_bytes = int(torch.cuda.max_memory_reserved(0))
            process_memory_bytes = gpu_process_memory_bytes(os.getpid()) or 0
            peak_process_memory_bytes = max(
                peak_process_memory_bytes, process_memory_bytes
            )
            measured_bytes = max(peak_reserved_bytes, peak_process_memory_bytes)
            observed_memory_fraction = update_p2_slot_observed_fraction(
                args.central_ledger,
                args.slot,
                run_id=run_id,
                observed_fraction=measured_bytes / total_memory,
                memory_cap_fraction=args.memory_fraction,
            )
            forward_batches.append({
                "view_start": int(begin),
                "view_stop": int(end),
                "n_forward": int(end - begin),
                "gpu_seconds": float(time.perf_counter() - batch_started),
                "available_ram_gib_after_batch": resources["available_ram_gib"],
                "status": "ok",
                "gpu_peak_reserved_fraction": peak_reserved_bytes / total_memory,
                "gpu_process_memory_bytes": process_memory_bytes or None,
                "memory_fraction": observed_memory_fraction,
            })
            common.append_jsonl(args.central_ledger, {
                "event": "s7_p2_token_forward_batch",
                "run_id": run_id,
                "id": sid,
                "view_start": int(begin),
                "view_stop": int(end),
                "n_forward": int(end - begin),
                "gpu_seconds": float(forward_batches[-1]["gpu_seconds"]),
                "device": "cuda:0",
                "memory_fraction": observed_memory_fraction,
                "memory_cap_fraction": float(args.memory_fraction),
                "memory_fraction_source": (
                    "max_cuda_reserved_or_nvidia_smi_process_peak_fraction"
                ),
                "encoder_program_sha256": file_sha256(Path(__file__)),
                "token_dtype": args.token_dtype,
            })
            del pixels, batch, _layer, _middle, patch, _extra, _lmask, _mmask, patch_np
        torch.cuda.synchronize()
        elapsed = float(time.perf_counter() - started)

    token_dtype = np.float16 if args.token_dtype == "fp16" else np.float32
    stored = np.ascontiguousarray(tokens, dtype=token_dtype)
    token_sha = array_sha256(stored)
    token_path, meta_path = _token_paths(args.output_dir, sid)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    staged_token = token_path.with_name(f"{token_path.name}.{os.getpid()}.tmp")
    with staged_token.open("wb") as stream:
        np.save(stream, stored, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    superseded_receipt_path = None
    if superseded_legacy is not None:
        superseded_receipt_path = archive_superseded_legacy_token(
            args.output_dir,
            sid,
            superseded_legacy,
            replacement_token_sha256=token_sha,
            replacement_image_sha256=image_sha256,
        )
    staged_token.replace(token_path)
    metadata = {
        "schema": TOKEN_SCHEMA,
        "id": sid,
        "status": "complete",
        "token_source": "S4_BENCH.layer12.P.column_mean",
        "token_dtype": str(stored.dtype),
        "token_shape": list(stored.shape),
        "token_sha256": token_sha,
        "token_file": token_path.name,
        "token_file_sha256": file_sha256(token_path),
        "series_length": int(len(x)),
        "view_starts": starts.tolist(),
        "phase1_starts": {
            "source": "frozen S7-P1 240/60 all-window geometry",
            "view_starts": starts.tolist(),
            "sha256": starts_sha256(starts),
        },
        "phase1_starts_sha256": starts_sha256(starts),
        "window_order": "ascending_view_index_then_phase1_start",
        "window_order_sha256": window_order_sha256(starts),
        "png_bytes_sha256": png_bytes_sha256,
        "n_png_frames": len(png_hashes),
        "decoded_image_sha256": observed_image_sha,
        "image_sha256": image_sha256,
        "raw_series_sha256": raw_sha,
        "normalized_series_sha256": normalized_sha,
        "manifest_sha256": manifest_sha256,
        "s4_artifact_file": str(artifact_path),
        "s4_artifact_file_sha256": artifact_sha256,
        "s4_artifact_code_sha256": s4_code_sha,
        "upstream_commit": upstream_commit,
        "encoder_version": f"ViT-B-16-plus-240@{upstream_commit}",
        "weights_sha256": weight_sha256,
        "renderer_sha256": file_sha256(args.harness_dir / "s4_vit4ts.py"),
        "renderer_program_sha256": renderer_program_sha256,
        "image_render_provenance": image_render_provenance,
        "encoder_program_sha256": file_sha256(Path(__file__)),
        "s4_metadata_receipt_sha256": getattr(
            args, "_s4_metadata_receipt_sha256", None
        ),
        "encode_schedule_authorization": (
            "S7-P2-A2 lab2 pre-Phase-1 token encoding"
            if bool(getattr(args, "_a2_lab2_authorized", False))
            else "verified full-pool Phase-1 completion"
        ),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "slot": int(args.slot),
        "memory_fraction": float(observed_memory_fraction),
        "batch_size": int(args.batch_size),
        "n_forward": int(sum(row["n_forward"] for row in forward_batches)),
        "forward_batches": forward_batches,
        "encode_seconds": elapsed,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "gpu_peak_process_memory_bytes": int(peak_process_memory_bytes),
        "gpu_total_memory_bytes": int(
            torch.cuda.get_device_properties(0).total_memory
        ),
        "created_utc": utc_now(),
    }
    metadata["gpu_peak_allocated_fraction"] = (
        metadata["gpu_peak_allocated_bytes"] / metadata["gpu_total_memory_bytes"]
    )
    metadata["gpu_peak_reserved_fraction"] = (
        metadata["gpu_peak_reserved_bytes"] / metadata["gpu_total_memory_bytes"]
    )
    metadata["gpu_peak_process_fraction"] = (
        metadata["gpu_peak_process_memory_bytes"] / metadata["gpu_total_memory_bytes"]
    )
    metadata["memory_fraction"] = max(
        metadata["gpu_peak_reserved_fraction"],
        metadata["gpu_peak_process_fraction"],
    )
    if metadata["memory_fraction"] > args.memory_fraction + 1e-4:
        raise RuntimeError(
            f"{sid}: measured GPU usage exceeded startup cap "
            f"({metadata['memory_fraction']:.6f} > {args.memory_fraction})"
        )
    metadata["memory_cap_fraction"] = float(args.memory_fraction)
    metadata["memory_fraction_source"] = (
        "max_cuda_reserved_or_nvidia_smi_process_peak_fraction"
    )
    atomic_json(meta_path, metadata)
    if superseded_receipt_path is not None:
        mark_superseded_legacy_token(
            superseded_receipt_path,
            replacement_token_sha256=token_sha,
            replacement_image_sha256=image_sha256,
        )
    return {
        "id": sid,
        "status": "encoded",
        "token_sha256": token_sha,
        "token_file_sha256": metadata["token_file_sha256"],
        "n_forward": metadata["n_forward"],
        "encode_seconds": elapsed,
        "gpu_peak_reserved_fraction": metadata["gpu_peak_reserved_fraction"],
        "memory_fraction": metadata["memory_fraction"],
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--upstream-src", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--s4-vit-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path, required=True)
    parser.add_argument(
        "--s4-metadata-receipt",
        type=Path,
        help=(
            "compact S4_BENCH image/provenance metadata exported read-only "
            "from the pinned artifacts; avoids copying full S4 artifact files"
        ),
    )
    parser.add_argument(
        "--s4-render-cache-dir",
        type=Path,
        help=(
            "validated lossless PNG caches rendered on the original ARM64 S4 "
            "host; required for S7-P2-A2 lab2 encoding"
        ),
    )
    parser.add_argument(
        "--a2-lab2",
        action="store_true",
        help=(
            "authorize pre-Phase-1 token encoding only on the S7-P2-A2 lab2 host"
        ),
    )
    parser.add_argument(
        "--a2-parity-receipt",
        type=Path,
        help=(
            "passing three-ID lab2 parity receipt; required for full-pool "
            "S7-P2-A2 encoding (omit only for an exact three-ID parity run)"
        ),
    )
    parser.add_argument(
        "--central-ledger",
        type=Path,
        default=Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--slot", type=int, choices=SLOT_CHOICES, required=True)
    parser.add_argument(
        "--memory-cap-fraction",
        dest="memory_fraction",
        type=float,
        default=DEFAULT_MEMORY_CAP_FRACTION,
        help=(
            "per-process CUDA allocator safety cap for the run; after the first "
            "forward batch, the slot declaration is lowered to measured usage"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batch-reserve-seconds", type=int, default=75)
    parser.add_argument("--token-dtype", choices=("fp16",), default="fp16")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument(
        "--phase1-complete-receipt",
        type=Path,
        help=(
            "verified full 589-ID Phase-1 completion receipt; otherwise the "
            "latest Phase-1 workflow log must carry the full-pool encode marker"
        ),
    )
    parser.add_argument("--max-runtime-seconds", type=int, default=3300)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if not 0.0 < args.memory_fraction <= GPU_FRACTION_LIMIT:
        raise ValueError("--memory-cap-fraction must be in (0,0.95]")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    assert_encode_host(args)
    if args.a2_lab2:
        if args.phase1_complete_receipt is not None:
            raise ValueError(
                "--a2-lab2 cannot be combined with a Phase-1 completion receipt"
            )
        if args.s4_metadata_receipt is None:
            raise ValueError(
                "--a2-lab2 requires a compact S4_BENCH metadata receipt"
            )
        if args.a2_parity_receipt is None:
            if (
                args.ids is None
                or len(args.ids) != 3
                or len(set(map(str, args.ids))) != 3
            ):
                raise ValueError(
                    "--a2-lab2 requires --a2-parity-receipt except for an "
                    "exact three-ID parity run"
                )
        if args.s4_render_cache_dir is None:
            raise ValueError(
                "--a2-lab2 requires --s4-render-cache-dir; local rendering "
                "fallback is disabled"
            )
        if not args.s4_render_cache_dir.is_dir():
            raise ValueError("--s4-render-cache-dir must be an existing directory")
    else:
        if args.s4_render_cache_dir is not None:
            raise ValueError("--s4-render-cache-dir is available only with --a2-lab2")
        if args.a2_parity_receipt is not None:
            raise ValueError("--a2-parity-receipt requires --a2-lab2")
        if (
            args.phase1_complete_receipt is None
            and find_phase1_complete_workflow_log(
                PHASE1_WORKFLOW_DIR,
                expected_ids=["eligible"] * 589,
            ) is None
        ):
            raise RuntimeError(
                "S7-P2 encode is disabled until the newest Phase-1 workflow log "
                "attests successful full-pool encode completion"
            )
        if (
            args.phase1_complete_receipt is not None
            and not phase1_receipt_claims_full_pool(args.phase1_complete_receipt)
        ):
            raise RuntimeError(
                "S7-P2 encode requires a receipt claiming complete status for all 589 IDs"
            )
    records, excluded = s7.build_cohort_metadata(
        args.manifest, args.groups, args.lineage
    )
    if len(records) != 589 or len(excluded) != 11:
        raise RuntimeError("S7-P2 token encode requires the 589-ID eligible cohort")
    eligible_records = list(records)
    expected_ids = [str(row["id"]) for row in eligible_records]
    a2_parity_info = None
    if args.a2_parity_receipt is not None:
        a2_parity_info = validate_a2_parity_receipt(
            args.a2_parity_receipt,
            expected_ids=expected_ids,
        )
    args._a2_parity_receipt_sha256 = (
        a2_parity_info["sha256"] if a2_parity_info else None
    )
    source_hashes = load_manifest_series_hashes(
        args.manifest,
        expected_ids=expected_ids,
    )
    for row in eligible_records:
        source_hash = source_hashes[str(row["id"])]
        row["_source_series_sha256"] = source_hash["sha256"]
        row["_source_z_sha256"] = source_hash["z_sha256"]
        row["_source_file"] = source_hash["source_file"]
    if args.a2_lab2:
        phase1_complete = None
    else:
        phase1_complete = validate_phase1_complete_receipt(
            args.phase1_complete_receipt,
            expected_ids=expected_ids,
        )
        if phase1_complete is None:
            phase1_complete = find_phase1_complete_workflow_log(
                PHASE1_WORKFLOW_DIR,
                expected_ids=expected_ids,
            )
        if not is_valid_phase1_completion_proof(phase1_complete):
            raise RuntimeError(
                "S7-P2 encode is disabled until verified full-pool Phase-1 "
                "completion is recorded"
            )
    if args.ids:
        requested = set(map(str, args.ids))
        record_ids = {str(row["id"]) for row in records}
        if not requested <= record_ids:
            raise ValueError(f"--ids contains ineligible IDs: {sorted(requested-record_ids)}")
        records = [row for row in records if str(row["id"]) in requested]
    manifest_sha = file_sha256(args.manifest)
    s4_manifest = common.load_s4_artifact_manifest(
        args.s4_artifact_manifest,
        expected_sha256=common.S4_ARTIFACT_MANIFEST_SHA256,
        expected_series_count=600,
    )
    rows_by_id = s4_manifest["rows_by_id"]
    weight_sha256 = file_sha256(args.weights)
    metadata_entries = None
    metadata_receipt_info = None
    if args.s4_metadata_receipt is not None:
        metadata_entries, metadata_receipt_info = load_s4_metadata_receipt(
            args.s4_metadata_receipt,
            expected_ids=expected_ids,
            artifact_rows_by_id=rows_by_id,
            expected_commit=args.expected_commit,
            expected_weight_sha256=weight_sha256,
        )
    if args.a2_lab2 and metadata_entries is None:
        raise RuntimeError("S7-P2-A2 requires complete S4_BENCH metadata")
    args._s4_metadata_receipt_sha256 = (
        metadata_receipt_info["sha256"] if metadata_receipt_info else None
    )
    args._a2_lab2_authorized = bool(args.a2_lab2)
    for row in records:
        sid = str(row["id"])
        if sid not in rows_by_id:
            raise RuntimeError(f"{sid}: absent from frozen S4_BENCH artifact manifest")
        row["_s4_artifact_manifest_row"] = rows_by_id[sid]
        if metadata_entries is not None:
            row["_s4_metadata_entry"] = metadata_entries[sid]
        else:
            actual_artifact_sha = file_sha256(
                common.s4_artifact_path(
                    args.s4_vit_dir, row["_s4_artifact_manifest_row"]
                )
            )
            if actual_artifact_sha != str(
                row["_s4_artifact_manifest_row"].get("output_sha256", "")
            ).lower():
                raise RuntimeError(f"{sid}: S4_BENCH artifact SHA differs from manifest")
    pending = []
    for row in records:
        sid = str(row["id"])
        if metadata_entries is not None:
            image_sha = metadata_entries[sid]["image_sha256"]
        else:
            image_sha, *_ = common.expected_image_sha256(
                args.s4_vit_dir,
                sid,
                manifest_row=row["_s4_artifact_manifest_row"],
            )
        if not validate_existing_token(
            args.output_dir,
            sid,
            image_sha256=image_sha,
            manifest_sha256=manifest_sha,
            weight_sha256=weight_sha256,
        ):
            pending.append(row)
    if not pending:
        print(json.dumps({
        "status": "PASS_ALREADY_COMPLETE",
            "n_ids": len(records),
            "token_receipt_sha256": write_aggregate_receipt(
                args.output_dir,
                records,
                manifest_sha,
                a2_parity_receipt_sha256=args._a2_parity_receipt_sha256,
            ),
        }, sort_keys=True))
        return 0

    run_id = f"s7p2-token-{uuid.uuid4().hex}"
    args._phase1_completion_proof = phase1_complete
    args._a2_lab2_authorized = bool(args.a2_lab2)
    check_runtime_resources(
        central_ledger=args.central_ledger,
        requested_fraction=args.memory_fraction,
        starting=True,
        phase1_completion_proof=phase1_complete,
        a2_lab2_authorized=bool(args.a2_lab2),
    )
    lock_path = acquire_p2_slot(
        args.central_ledger,
        args.slot,
        run_id=run_id,
        memory_fraction=args.memory_fraction,
        max_runtime_seconds=args.max_runtime_seconds,
        phase1_completion_proof=phase1_complete,
        a2_lab2_authorized=bool(args.a2_lab2),
    )
    started = time.monotonic()
    deadline = started + args.max_runtime_seconds
    run_rows = []
    try:
        common.append_jsonl(args.central_ledger, {
            "event": "s7_p2_token_encode_start",
            "run_id": run_id,
            "slot": int(args.slot),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "memory_fraction": float(args.memory_fraction),
            "memory_cap_fraction": float(args.memory_fraction),
            "memory_fraction_source": "startup_cap_pending_first_forward",
            "phase1_completion_proof": phase1_complete,
            "encode_schedule_authorization": (
                "S7-P2-A2 lab2 pre-Phase-1 token encoding"
                if args.a2_lab2
                else "verified full-pool Phase-1 completion"
            ),
            "s4_metadata_receipt_sha256": args._s4_metadata_receipt_sha256,
            "a2_parity_receipt_sha256": args._a2_parity_receipt_sha256,
            "requested_ids_sha256": data_id_hash([row["id"] for row in records]),
            "encoder_program_sha256": file_sha256(Path(__file__)),
        })
        (
            torch, s4_vit4ts, _mu, encoder, preprocess, draw_image,
            upstream_commit, weights_sha, gate,
        ) = _load_frozen_encoder(args)
        for index, row in enumerate(pending, 1):
            if time.monotonic() + args.batch_reserve_seconds >= deadline:
                raise TimeoutError("S7-P2 slot time limit reached; stop before next ID")
            run_rows.append(encode_one(
                row,
                args=args,
                torch=torch,
                s4_vit4ts=s4_vit4ts,
                model=encoder,
                preprocess=preprocess,
                draw_image=draw_image,
                upstream_commit=upstream_commit,
                weight_sha256=weights_sha,
                manifest_sha256=manifest_sha,
                artifact_manifest_row=row["_s4_artifact_manifest_row"],
                deadline=deadline,
                run_id=run_id,
            ))
            available = free_available_gib()
            if available < PAUSE_RAM_GIB:
                raise RuntimeError(
                    f"available RAM fell below {PAUSE_RAM_GIB} GiB; paused after {row['id']}"
                )
            write_aggregate_receipt(
                args.output_dir,
                records,
                manifest_sha,
                a2_parity_receipt_sha256=args._a2_parity_receipt_sha256,
            )
            print(f"S7-P2 encode {index}/{len(pending)}: {row['id']}", flush=True)
        receipt_sha = write_aggregate_receipt(
            args.output_dir,
            records,
            manifest_sha,
            a2_parity_receipt_sha256=args._a2_parity_receipt_sha256,
        )
        observed_fraction = max(
            (float(row.get("memory_fraction", 0.0)) for row in run_rows),
            default=0.0,
        )
        common.append_jsonl(args.central_ledger, {
            "event": "s7_p2_token_encode_complete",
            "run_id": run_id,
            "slot": int(args.slot),
            "n_requested": len(records),
            "n_encoded_this_run": sum(row["status"] == "encoded" for row in run_rows),
            "aggregate_receipt_sha256": receipt_sha,
            "memory_fraction": observed_fraction,
            "memory_cap_fraction": float(args.memory_fraction),
            "memory_fraction_source": (
                "max_cuda_reserved_or_nvidia_smi_process_peak_fraction"
                if observed_fraction else "no_forward"
            ),
        })
        print(json.dumps({
            "status": "PASS_ENCODED",
            "n_requested": len(records),
            "n_encoded_this_run": sum(row["status"] == "encoded" for row in run_rows),
            "slot": args.slot,
            "memory_fraction": observed_fraction,
            "memory_cap_fraction": args.memory_fraction,
            "resource_gate": gate,
            "aggregate_receipt_sha256": receipt_sha,
        }, sort_keys=True))
        return 0
    finally:
        if not release_p2_slot(lock_path, run_id=run_id):
            print(
                f"WARNING: slot owner changed; left lock untouched: {lock_path}",
                file=sys.stderr,
            )


def write_aggregate_receipt(
    output_dir: Path,
    records: list[dict],
    manifest_sha256: str,
    *,
    a2_parity_receipt_sha256: str | None = None,
) -> str:
    entries = []
    complete = True
    for row in records:
        sid = str(row["id"])
        token_path, meta_path = _token_paths(output_dir, sid)
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            complete = False
            continue
        required_a3_metadata = (
            "decoded_image_sha256",
            "raw_series_sha256",
            "normalized_series_sha256",
            "png_bytes_sha256",
            "n_png_frames",
            "phase1_starts",
            "phase1_starts_sha256",
            "window_order",
            "window_order_sha256",
            "renderer_program_sha256",
            "image_render_provenance",
        )
        if (
            not token_path.is_file()
            or metadata.get("schema") != TOKEN_SCHEMA
            or metadata.get("id") != sid
            or metadata.get("status") != "complete"
            or not metadata.get("token_sha256")
            or not metadata.get("token_file_sha256")
            or any(metadata.get(field) in (None, "", {}) for field in required_a3_metadata)
        ):
            complete = False
            continue
        entries.append({
            "id": sid,
            "token_file": token_path.name,
            "token_file_sha256": metadata["token_file_sha256"],
            "token_metadata_file_sha256": file_sha256(meta_path),
            "token_sha256": metadata["token_sha256"],
            "image_sha256": metadata["image_sha256"],
            "decoded_image_sha256": metadata["decoded_image_sha256"],
            "raw_series_sha256": metadata["raw_series_sha256"],
            "normalized_series_sha256": metadata["normalized_series_sha256"],
            "png_bytes_sha256": metadata["png_bytes_sha256"],
            "n_png_frames": metadata["n_png_frames"],
            "series_length": metadata["series_length"],
            "token_shape": metadata["token_shape"],
            "token_dtype": metadata["token_dtype"],
            "view_starts": metadata["view_starts"],
            "phase1_starts": metadata["phase1_starts"],
            "phase1_starts_sha256": metadata["phase1_starts_sha256"],
            "window_order": metadata["window_order"],
            "window_order_sha256": metadata["window_order_sha256"],
            "host": metadata["host"],
            "encoder_version": metadata["encoder_version"],
            "upstream_commit": metadata["upstream_commit"],
            "weights_sha256": metadata["weights_sha256"],
            "renderer_sha256": metadata["renderer_sha256"],
            "renderer_program_sha256": metadata["renderer_program_sha256"],
            "image_render_provenance": metadata.get(
                "image_render_provenance", {}
            ),
            "encoder_program_sha256": metadata["encoder_program_sha256"],
            "s4_artifact_file_sha256": metadata["s4_artifact_file_sha256"],
        })
    hosts = sorted({str(entry["host"]) for entry in entries})
    encoder_versions = sorted(
        {str(entry["encoder_version"]) for entry in entries}
    )
    upstream_commits = sorted({str(entry["upstream_commit"]) for entry in entries})
    weight_hashes = sorted({str(entry["weights_sha256"]) for entry in entries})
    renderer_program_hashes = sorted(
        {str(entry["renderer_program_sha256"]) for entry in entries}
    )
    renderer_hashes = sorted(
        {str(entry["renderer_sha256"]) for entry in entries}
    )
    result = {
        "schema": TOKEN_AGGREGATE_SCHEMA,
        "status": "complete" if complete and len(entries) == len(records) else "partial",
        "n_requested": len(records),
        "n_complete": len(entries),
        "ids_sha256": data_id_hash([str(row["id"]) for row in records]),
        "manifest_sha256": manifest_sha256,
        "token_source": "S4_BENCH.layer12.P.column_mean",
        "encode_schedule_authorization": (
            "S7-P2-A2 lab2 pre-Phase-1 token encoding"
            if a2_parity_receipt_sha256
            else "S7-P2-A2 three-ID parity bootstrap"
        ),
        "a2_parity_receipt_sha256": a2_parity_receipt_sha256,
        "host": hosts[0] if len(hosts) == 1 else hosts,
        "encoder_version": (
            encoder_versions[0] if len(encoder_versions) == 1 else encoder_versions
        ),
        "upstream_commit": (
            upstream_commits[0]
            if len(upstream_commits) == 1 else upstream_commits
        ),
        "weights_sha256": (
            weight_hashes[0] if len(weight_hashes) == 1 else weight_hashes
        ),
        "renderer_program_sha256": (
            renderer_program_hashes[0]
            if len(renderer_program_hashes) == 1
            else renderer_program_hashes
        ),
        "renderer_sha256": (
            renderer_hashes[0]
            if len(renderer_hashes) == 1
            else renderer_hashes
        ),
        "entries": entries,
        "created_utc": utc_now(),
    }
    return atomic_json(Path(output_dir) / "aggregate_receipt.json", result)


def data_id_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
