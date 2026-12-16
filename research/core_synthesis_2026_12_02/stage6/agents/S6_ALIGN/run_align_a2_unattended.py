#!/usr/bin/env python3
"""Fail-fast, resource-gated Kuo orchestration for the frozen S6_ALIGN-A2 run."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

# The W2-R code directory is a read-only shared source tree. Never emit .pyc
# files beside it when importing its scheduler/resource guards.
sys.dont_write_bytecode = True


HOME = Path.home()
CODE_DIR = Path(__file__).resolve().parent
AGENTS_DIR = CODE_DIR.parent
W2R_CODE = AGENTS_DIR / "S6_W2R"
RUN_ROOT = HOME / "HDD" / "S6_ALIGN_A2_RUN_20261211"
TRAINING_ROOT = RUN_ROOT / "training"
PROVENANCE_ROOT = RUN_ROOT / "provenance"
LOG_ROOT = RUN_ROOT / "logs"
STATE_PATH = RUN_ROOT / "orchestrator_state.json"
MAIN_LOG_PATH = RUN_ROOT / "orchestrator.log"

APPROVED_W2R_ROOT = HOME / "HDD" / "S6_W2R_RUN_20261210"
FEATURE_STORE = APPROVED_W2R_ROOT / "feature_store"
W2R_TRAINING_ROOT = APPROVED_W2R_ROOT / "training"
POOL_MANIFEST = HOME / "core2612" / "S5_P5" / "inputs" / "p5_d_a_pool_manifest.csv"
DATA_DIR = (
    HOME / "core2612" / "S4_MAIN" / "lab_remote" / "sp" / "data" / "tsbadu" / "TSB-AD-U"
)
CENTRAL_LEDGER = HOME / "core2612" / "S4_LEDGER" / "stage4_ledger.jsonl"
METRIC_LAB = HOME / "core2612" / "S4_MAIN" / "lab_remote" / "code" / "lab.py"
METRIC_VENDOR = (
    HOME
    / "core2612"
    / "S4_MAIN"
    / "lab_remote"
    / "sp"
    / "assets"
    / "remote"
    / "i96_code_v5"
    / "vendor_i94"
)
PYTHON = HOME / "vlm4ts_phase_r" / "venv" / "bin" / "python"

STORE_SHA_RECEIPT = PROVENANCE_ROOT / "w2r_store_readonly_sha_receipt.json"
PREFLIGHT_RECEIPT = TRAINING_ROOT / "preflight_receipt.json"
SMOKE_RECEIPT = TRAINING_ROOT / "natural_data_smoke.json"
PREF_SCORES = TRAINING_ROOT / "pref_scores.json"
ANALYSIS_JSON = TRAINING_ROOT / "analysis.json"
ANALYSIS_REPORT = TRAINING_ROOT / "analysis_report.md"

P5_ROOT = HOME / "core2612" / "S5_P5"
P5_CODE = P5_ROOT / "code_s1fix"
GROUPS_V2 = CODE_DIR / "groups_v2.csv"
GROUPS_V2_SHA = "21c83496f3bec4d89b0b81407d53c465a710abf65b6499915b239cddb6e60c6c"
P4_CODE = HOME / "core2612" / "S5_P4" / "code"
S4_CODE = HOME / "core2612" / "S4_MAIN" / "lab_remote" / "code"
P2_CODE = HOME / "core2612" / "S5_P2" / "code"
P3_CODE = HOME / "core2612" / "S5_P3" / "code"
P4_INDEX = HOME / "core2612" / "S5_P4" / "store" / "sequence_index.csv"
P1_INDEX = HOME / "core2612" / "S5_P1" / "store" / "sequence_index.csv"
P1_STORE = HOME / "core2612" / "S5_P1" / "store"
E21_CSV = S4_CODE / "e21_list.csv"
LINEAGE_MANIFEST = P5_ROOT / "inputs" / "p5_training_lineage_exclusion_v1.csv"
CACHE_DIR = HOME / "core2612" / "S4_MAIN" / "lab_remote" / "cache"
S4LAB_SP = HOME / "core2612" / "S4_MAIN" / "lab_remote" / "sp"
S4LAB_WEIGHTS = (
    HOME
    / ".claude-science-scratch"
    / "weights"
    / "vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
)

SEEDS = (20261208, 20261209, 20261210)
ARMS = ("C", "C-shuffle")
GPU_SLOTS = (6, 7, 8, 9)
MAX_GPU_FRACTION = 0.95
MAX_GPU_PROCESSES = 10
MIN_AVAILABLE_BYTES = 6 * 1024**3
POLL_SECONDS = 60
PROGRESS_SECONDS = 300

STAGE7_MARKERS = (
    "/core2612/S7/",
    "S7_A3_G1_PILOT025_20261210",
    "full_pool_encode_retry10e",
    "s7_failfast_watch_retry10e",
    "S7_P1_STREAM",
    "S7_P2_A3_tokens_kuo_20261211",
)
STAGE7_OUT = HOME / "core2612" / "S7" / "out" / "S7_A3_G1_PILOT025_20261210"
STAGE8_ROOT = HOME / "vlm4ts_stage8"
STAGE8_G1PRIME_STATUS = (
    STAGE8_ROOT
    / "g1prime_a4_20261212_r2"
    / "g1prime_waiter_status.json"
)


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _json_write_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class RunState:
    def __init__(self, *, resume_from_step: int | None = None):
        if resume_from_step is not None:
            if not STATE_PATH.is_file():
                raise FileNotFoundError(f"resume state is missing: {STATE_PATH}")
            self.value = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if (
                self.value.get("schema") != "S6_ALIGN_A2_UNATTENDED_STATE_V1"
                or self.value.get("status") not in ("FAILED", "RUNNING")
            ):
                raise ValueError("only the existing interrupted/failed A2 run can be resumed")
            if self.value.get("status") == "RUNNING":
                interrupted = self.value.get("steps", {}).get(
                    str(resume_from_step)
                )
                if not isinstance(interrupted, dict) or interrupted.get(
                    "status"
                ) != "RUNNING":
                    raise ValueError(
                        "running-state resume requires the requested step to be active"
                    )
                interrupted["status"] = "INTERRUPTED"
                interrupted["ended_at"] = now()
                interrupted["result"] = {
                    "reason": (
                        "orchestrator was safely restarted while waiting at the "
                        "higher-priority GPU gate"
                    )
                }
            self.value.setdefault("resume_attempts", []).append(
                {
                    "at": now(),
                    "from_step": str(resume_from_step),
                    "pid": os.getpid(),
                }
            )
            self.value["status"] = "RUNNING"
            self.value["pid"] = os.getpid()
        else:
            if STATE_PATH.exists():
                raise FileExistsError(f"refusing to overwrite existing state: {STATE_PATH}")
            self.value = {
                "schema": "S6_ALIGN_A2_UNATTENDED_STATE_V1",
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "created_at": now(),
                "status": "RUNNING",
                "steps": {},
                "events": [],
            }
        self.current_step: str | None = None
        self.save(
            "orchestrator_resumed"
            if resume_from_step is not None
            else "orchestrator_started",
            (
                {"pid": os.getpid(), "from_step": str(resume_from_step)}
                if resume_from_step is not None
                else {"pid": os.getpid()}
            ),
        )

    def save(self, event: str, detail: dict | None = None) -> None:
        self.value["updated_at"] = now()
        self.value["events"].append(
            {"at": now(), "step": self.current_step, "event": event, "detail": detail or {}}
        )
        _json_write_atomic(STATE_PATH, self.value)

    def start_step(self, key: str, name: str) -> None:
        self.current_step = key
        previous = self.value["steps"].get(key)
        if previous is not None:
            self.value.setdefault("step_history", {}).setdefault(key, []).append(
                previous
            )
        self.value["steps"][key] = {
            "name": name,
            "status": "RUNNING",
            "started_at": now(),
        }
        self.save("step_started", {"name": name})
        log(f"STEP {key} START: {name}")

    def progress(self, detail: dict) -> None:
        step = self.value["steps"].get(self.current_step or "")
        if step is not None:
            step["latest_progress"] = detail
            step["last_progress_at"] = now()
        self.save("step_waiting", detail)
        log(f"WAIT {self.current_step}: {json.dumps(detail, sort_keys=True)}")

    def end_step(self, status: str, detail: dict | None = None) -> None:
        key = self.current_step
        if key is None:
            return
        step = self.value["steps"][key]
        step["status"] = status
        step["ended_at"] = now()
        step["result"] = detail or {}
        self.save("step_ended", {"status": status, **(detail or {})})
        log(f"STEP {key} {status}: {json.dumps(detail or {}, sort_keys=True)}")
        self.current_step = None


STATE: RunState | None = None


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def _cmdline(pid: int) -> str:
    try:
        return (
            Path("/proc") / str(pid) / "cmdline"
        ).read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def _pid_alive(pid: int) -> bool:
    return pid > 0 and (Path("/proc") / str(pid)).exists()


def _process_rows() -> list[tuple[int, str]]:
    rows = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        pid = int(path.name)
        command = _cmdline(pid)
        if command:
            rows.append((pid, command))
    return rows


def _stage7_busy() -> list[dict]:
    # Only the prerequisite four-ID encode is an unconditional S7 blocker.
    # Other S7 work (e.g. CPU-heavy Phase 1) shares resources through the common
    # GPU/slot/RAM guard below rather than being treated as an idle-only lock.
    busy = []
    reencode_processes = [
        {"pid": pid, "command": command[:300]}
        for pid, command in _process_rows()
        if pid != os.getpid()
        and _is_python_command(command)
        and "encode" in command.lower()
        and any(marker in command for marker in STAGE7_MARKERS)
    ]
    completion = _stage7_reencode_completion(STAGE7_OUT)
    tracking = (
        STATE.value.setdefault("stage7_reencode_gate", {})
        if STATE is not None
        else {}
    )
    observed_pids = set(map(int, tracking.get("observed_encode_pids", [])))
    current_pids = {int(row["pid"]) for row in reencode_processes}
    if reencode_processes:
        new_pids = sorted(current_pids - observed_pids)
        if new_pids and STATE is not None:
            tracking["observed_encode_pids"] = sorted(observed_pids | current_pids)
            tracking["last_observed_active_at"] = now()
            tracking["status_file_at_last_start"] = completion.get("status_file")
            tracking["status_mtime_ns_at_last_start"] = completion.get(
                "status_mtime_ns"
            )
            STATE.save(
                "stage7_reencode_active",
                {
                    "active_processes": reencode_processes,
                    "status_file": completion.get("status_file"),
                    "status_mtime_ns": completion.get("status_mtime_ns"),
                },
            )
    status_unchanged_since_encode_start = bool(
        completion.get("candidate_found")
        and completion.get("status_file")
        == tracking.get("status_file_at_last_start")
        and completion.get("status_mtime_ns")
        == tracking.get("status_mtime_ns_at_last_start")
    )
    if (
        not reencode_processes
        and observed_pids
        and (completion.get("candidate_found") is False or status_unchanged_since_encode_start)
    ):
        if not tracking.get("encode_process_ended_at"):
            tracking["encode_process_ended_at"] = now()
            tracking["ended_process_pids"] = sorted(observed_pids)
            if STATE is not None:
                STATE.save(
                    "stage7_reencode_process_ended",
                    {
                        "ended_process_pids": sorted(observed_pids),
                        "status_file": completion.get("latest_status_file"),
                    },
                )

    process_ended = bool(
        not reencode_processes
        and observed_pids
        and (
            completion.get("candidate_found") is False
            or status_unchanged_since_encode_start
        )
    )
    if not completion.get("complete") and not reencode_processes and not process_ended:
        busy.append(
            {
                "source": "stage7_reencode_gate",
                "reason": completion.get(
                    "reason",
                    "awaiting an authoritative four-ID re-encode completion signal",
                ),
                "status_file": completion.get("status_file"),
                "status": completion.get("status"),
                "active_encode_processes": reencode_processes,
            }
        )
    elif reencode_processes:
        busy.append(
            {
                "source": "stage7_reencode_gate",
                "reason": "S7 re-encode process is still active",
                "active_encode_processes": reencode_processes,
            }
        )
    return busy


def _stage7_reencode_completion(status_dir: Path) -> dict:
    """Require a dedicated four-ID repair receipt or a previously observed encode exit."""
    status_paths = sorted(
        status_dir.glob("*status*.json"),
        key=lambda path: path.stat().st_mtime_ns,
    ) if status_dir.is_dir() else []
    candidates = []
    latest_status = None
    for path in status_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            if any(token in path.name.lower() for token in ("repair", "reencode", "re-encode")):
                candidates.append((path, None, f"malformed status: {exc}"))
            continue
        status = str(payload.get("status", "")).strip().upper()
        latest_status = {
            "latest_status_file": str(path),
            "latest_status": status or "MISSING_STATUS_FIELD",
            "latest_failed_step": payload.get("failed_step"),
        }
        serialized = json.dumps(payload, sort_keys=True, default=str).lower()
        name = path.name.lower()
        is_repair_status = any(
            token in name or token in serialized
            for token in ("repair", "reencode", "re-encode", "re_encode")
        )
        if is_repair_status:
            candidates.append((path, payload, None))

    if not candidates:
        reason = "no dedicated S7 four-ID repair/re-encode status file is present"
        if latest_status:
            reason += (
                f"; latest S7 status is {latest_status['latest_status']} at "
                f"{latest_status['latest_status_file']}"
            )
            if latest_status.get("latest_failed_step"):
                reason += f" (failed_step={latest_status['latest_failed_step']})"
        return {
            "candidate_found": False,
            "complete": False,
            "reason": reason,
            **(latest_status or {}),
        }

    path, payload, parse_error = candidates[-1]
    if payload is None:
        return {
            "candidate_found": True,
            "complete": False,
            "status_file": str(path),
            "status": "MALFORMED",
            "status_mtime_ns": path.stat().st_mtime_ns,
            "reason": parse_error,
        }

    status = str(payload.get("status", "")).strip().upper()
    successful_status = (
        status in {"PASS", "PASSED", "COMPLETE", "COMPLETED", "SUCCESS", "SUCCEEDED", "DONE"}
        or status.startswith(("PASS_", "COMPLETE_", "COMPLETED_", "SUCCESS_", "SUCCEEDED_"))
    )
    target_ids = payload.get("target_ids")
    target_set = (
        set(map(str, target_ids))
        if isinstance(target_ids, list)
        and len(target_ids) == 4
        and all(isinstance(value, str) for value in target_ids)
        else set()
    )
    steps = payload.get("steps", {})
    encode_step = (
        steps.get("reencode_four_ids_frozen_tree", {})
        if isinstance(steps, dict)
        else {}
    )
    encode_result = (
        encode_step.get("result", {}) if isinstance(encode_step, dict) else {}
    )
    verified_stores = (
        encode_step.get("verified_stores", {})
        if isinstance(encode_step, dict)
        else {}
    )
    observed_ids = encode_result.get("ids", [])
    verified_ids = (
        verified_stores.get("ids", []) if isinstance(verified_stores, dict) else []
    )
    expected_tree = payload.get("frozen_s7_p1_tree_sha256")
    actual_tree = (
        encode_result.get("tree_sha256")
        if isinstance(encode_result, dict)
        else None
    )
    verified_tree = (
        verified_stores.get("tree_sha256")
        if isinstance(verified_stores, dict)
        else None
    )

    if payload.get("schema") == "s7-source-repair-closeout-v1":
        # The gatefix receipt uses COMPLETE_RECEIPTS_ONLY: S7's encode and
        # closeout steps succeeded, while forbidden unlock/fingerprint actions
        # intentionally remain unperformed.
        all_closeout_steps_succeeded = bool(steps) and all(
            isinstance(step, dict) and step.get("status") == "SUCCEEDED"
            for step in steps.values()
        )
        complete = (
            status in {"COMPLETE", "COMPLETE_RECEIPTS_ONLY"}
            and payload.get("main_chain_status") == "COMPLETE"
            and bool(payload.get("ended_utc"))
            and all_closeout_steps_succeeded
            and isinstance(encode_step, dict)
            and encode_step.get("status") == "SUCCEEDED"
            and encode_step.get("ended_utc") is not None
            and isinstance(encode_result, dict)
            and encode_result.get("status") == "COMPLETE"
            and isinstance(verified_stores, dict)
            and verified_stores.get("status") == "COMPLETE"
            and len(target_set) == 4
            and isinstance(observed_ids, list)
            and len(observed_ids) == 4
            and set(map(str, observed_ids)) == target_set
            and isinstance(verified_ids, list)
            and len(verified_ids) == 4
            and set(map(str, verified_ids)) == target_set
            and expected_tree
            and actual_tree == expected_tree
            and verified_tree == expected_tree
        )
        evidence = {
            "main_chain_status": payload.get("main_chain_status"),
            "encode_step_status": encode_step.get("status")
            if isinstance(encode_step, dict)
            else None,
            "encode_result_status": encode_result.get("status")
            if isinstance(encode_result, dict)
            else None,
            "target_id_count": len(target_set),
            "encode_id_count": len(observed_ids)
            if isinstance(observed_ids, list)
            else None,
            "verified_id_count": len(verified_ids)
            if isinstance(verified_ids, list)
            else None,
            "tree_sha256_matches": bool(
                expected_tree
                and actual_tree == expected_tree
                and verified_tree == expected_tree
            ),
            "all_closeout_steps_succeeded": all_closeout_steps_succeeded,
        }
    else:
        # Keep support for small standalone repair receipts, but only compare
        # explicit string-ID arrays. Lists of per-ID result objects are not IDs.
        explicit_id_lists = []

        def collect_string_id_lists(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    lowered = str(key).lower()
                    if (
                        ("id" in lowered or "series" in lowered)
                        and isinstance(child, list)
                        and len(child) == 4
                        and all(isinstance(item, str) for item in child)
                    ):
                        explicit_id_lists.append(set(child))
                    collect_string_id_lists(child)
            elif isinstance(value, list):
                for child in value:
                    collect_string_id_lists(child)

        collect_string_id_lists(payload)
        has_four_id_evidence = bool(explicit_id_lists) or any(
            marker in path.name.lower()
            for marker in ("four", "4_id", "4id")
        )
        if explicit_id_lists and any(
            ids != explicit_id_lists[0] for ids in explicit_id_lists[1:]
        ):
            has_four_id_evidence = False
        complete = successful_status and has_four_id_evidence
        evidence = {"explicit_four_id_lists": len(explicit_id_lists)}
    return {
        "candidate_found": True,
        "complete": complete,
        "status_file": str(path),
        "status": status or "MISSING_STATUS_FIELD",
        "status_mtime_ns": path.stat().st_mtime_ns,
        "evidence": evidence,
        "reason": (
            "S7 four-ID re-encode is explicitly complete"
            if complete
            else (
                "S7 repair closeout/encode evidence is incomplete or inconsistent"
                if payload.get("schema") == "s7-source-repair-closeout-v1"
                else (
                    "S7 repair status is not successful"
                    if not successful_status
                    else "S7 repair status does not prove completion of exactly four IDs"
                )
            )
        ),
    }


def _stage8_g1prime_completion(status_file: Path) -> dict:
    """Read only the designated G1' waiter receipt and fail closed."""
    if not status_file.is_file():
        return {
            "complete": False,
            "status_file": str(status_file),
            "status": "MISSING",
            "reason": "designated Stage 8 G1' waiter status file does not exist",
        }
    try:
        payload = json.loads(status_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "complete": False,
            "status_file": str(status_file),
            "status": "MALFORMED",
            "reason": f"designated Stage 8 G1' waiter status is unreadable: {exc}",
        }
    if not isinstance(payload, dict):
        return {
            "complete": False,
            "status_file": str(status_file),
            "status": "MALFORMED",
            "reason": "designated Stage 8 G1' waiter status must contain a JSON object",
        }
    status = payload.get("status")
    service_closed = payload.get("service_closed")
    complete = status in {"COMPLETE", "FAILED_CLOSED"} and service_closed is True
    if complete:
        reason = (
            f"Stage 8 G1' waiter status is {status} and service_closed=true"
        )
    elif status in {"COMPLETE", "FAILED_CLOSED"}:
        reason = (
            f"Stage 8 G1' waiter status is {status}, but service_closed is not true"
        )
    else:
        reason = (
            f"Stage 8 G1' waiter status {status!r} is not an allowed terminal "
            "state (COMPLETE or FAILED_CLOSED)"
        )
    return {
        "complete": complete,
        "status_file": str(status_file),
        "status": status if isinstance(status, str) else "MISSING_STATUS_FIELD",
        "service_closed": service_closed,
        "reason": reason,
    }


def _stage8_g1prime_busy() -> list[dict]:
    completion = _stage8_g1prime_completion(STAGE8_G1PRIME_STATUS)
    if completion.get("complete"):
        return []
    return [
        {
            "source": "stage8_g1prime_gate",
            "reason": completion.get("reason"),
            "status_file": completion.get("status_file"),
            "status": completion.get("status"),
            "service_closed": completion.get("service_closed"),
        }
    ]


def _stage7_pilot_busy(gpu_pids=None) -> list[dict]:
    if gpu_pids is None:
        gpu_pids = _w2r_resources().gpu_resource_snapshot(CENTRAL_LEDGER)["gpu_pids"]
    blockers = []
    for phase in ("P2", "P3"):
        path = HOME / "core2612" / f"S7_{phase}_RUN_20261212" / "STATUS.json"
        payload = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            payload = data if isinstance(data, dict) else {}
            status = payload.get("status")
        except FileNotFoundError:
            status = "MISSING"
        except (OSError, ValueError):
            status = "UNREADABLE"
        step = payload.get("step")
        # A CUDA worker overrides a stale CPU-wait or completion receipt.
        workers = [
            pid for pid in gpu_pids
            if pid in (payload.get("pid"), payload.get("supervisor_pid"))
            or f"S7_{phase}" in _cmdline(pid)
        ]
        complete = status in ("PASS", "SUCCEEDED", "COMPLETE", "COMPLETED", "DONE",
                              "SUCCESS", f"{phase}_COMPLETE")
        cpu_wait = (
            phase == "P2" and status == "P2_RUNNING"
            and step in ("STARTING", "WAIT_PHASE1", "INPUTS")
        ) or (phase == "P3" and status == "P3_WAITING_P2")
        if workers or not (complete or cpu_wait):
            blockers.append({"source": f"S7_{phase}", "status": status, "step": step,
                             "gpu_pids": workers, "status_file": str(path)})
    return blockers


def _gpu_priority_busy(gpu_pids=None) -> list[dict]:
    return _stage7_busy() + _stage8_g1prime_busy() + _stage7_pilot_busy(gpu_pids)


def _active_w2r_training() -> list[dict]:
    active = []
    for pid, command in _process_rows():
        if pid == os.getpid():
            continue
        if any(
            marker in command
            for marker in ("run_w2r_train.py", "launch_w2r_train_slots.py")
        ):
            active.append({"pid": pid, "command": command[:300]})
    return active


def _is_python_command(command: str) -> bool:
    executable = command.strip().split(maxsplit=1)[0] if command.strip() else ""
    return Path(executable).name.startswith(("python", "pypy"))


def _available_memory_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is absent from /proc/meminfo")


def _w2r_resources():
    sys.path.insert(0, str(W2R_CODE))
    import w2r_resources

    if tuple(w2r_resources.W2R_GPU_SLOTS) != GPU_SLOTS:
        raise RuntimeError(
            f"W2-R shared scheduler slots differ from frozen ALIGN slots: "
            f"{w2r_resources.W2R_GPU_SLOTS}"
        )
    return w2r_resources


def _valid_fit_counts() -> dict[str, int]:
    counts = {arm: 0 for arm in ARMS}
    for arm in ARMS:
        for fold in range(1, 6):
            for seed in SEEDS:
                receipt_path = (
                    W2R_TRAINING_ROOT
                    / "models"
                    / f"fold_{fold}"
                    / arm
                    / f"seed_{seed}.receipt.json"
                )
                try:
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
                if (
                    receipt.get("status") == "PASS_TRAINED"
                    and receipt.get("arm") == arm
                    and int(receipt.get("seed", -1)) == seed
                    and int(receipt.get("fold", -1)) == fold
                ):
                    counts[arm] += 1
    return counts


def _w2r_supervisor_complete() -> tuple[bool, dict]:
    supervisor_path = W2R_TRAINING_ROOT.parent / "train_supervisor.json"
    try:
        supervisor = json.loads(supervisor_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return False, {"supervisor": "missing_or_invalid"}
    completed = supervisor.get("completed", {})
    ready = (
        supervisor.get("status") == "PASS_ALL_FIVE_FOLD_SHARDS"
        and set(map(str, supervisor.get("folds", []))) == {"1", "2", "3", "4", "5"}
        and set(map(str, completed)) == {"1", "2", "3", "4", "5"}
        and not supervisor.get("pending_folds")
        and not supervisor.get("active")
        and all(int(row.get("return_code", -1)) == 0 for row in completed.values())
    )
    return ready, {
        "status": supervisor.get("status"),
        "active_folds": sorted(map(str, supervisor.get("active", {}))),
        "pending_folds": supervisor.get("pending_folds", []),
        "completed_folds": sorted(map(str, completed)),
    }


def _required_paths() -> dict[str, Path]:
    return {
        "python": PYTHON,
        "align_preflight": CODE_DIR / "run_align_preflight.py",
        "align_smoke": CODE_DIR / "run_align_smoke.py",
        "align_pilot": CODE_DIR / "run_align_pilot.sh",
        "align_fold": CODE_DIR / "run_align_fold.py",
        "align_pref_scores": CODE_DIR / "run_align_pref_scores.py",
        "align_analysis": CODE_DIR / "run_align_analysis.py",
        "align_binding": CODE_DIR / "align_binding.py",
        "copy_verifier": CODE_DIR / "verify_align_copy.py",
        "pool_manifest": POOL_MANIFEST,
        "feature_store_index": FEATURE_STORE / "index.json",
        "w2r_training": W2R_TRAINING_ROOT,
        "data_dir": DATA_DIR,
        "central_ledger": CENTRAL_LEDGER,
        "metric_lab": METRIC_LAB,
        "metric_vendor": METRIC_VENDOR,
        "p5_code": P5_CODE / "p5_probe.py",
        "p5_rr": P5_CODE / "rr_features.py",
        "groups_v2": GROUPS_V2,
        "p4_code": P4_CODE,
        "s4_code": S4_CODE,
        "p2_code": P2_CODE,
        "p3_code": P3_CODE,
        "p4_index": P4_INDEX,
        "p1_index": P1_INDEX,
        "p1_store": P1_STORE,
        "e21_csv": E21_CSV,
        "lineage_manifest": LINEAGE_MANIFEST,
        "cache_dir": CACHE_DIR,
        "s4_sp": S4LAB_SP,
        "pinned_encoder_weights": S4LAB_WEIGHTS,
    }


def _validate_resume_step(resume_from_step: int) -> dict:
    """Revalidate durable evidence before resuming the exact failed pipeline step."""
    if resume_from_step not in (3, 4, 5, 6):
        raise ValueError("only steps 3–6 can be resumed")
    if not STATE_PATH.is_file():
        raise FileNotFoundError(f"resume state is missing: {STATE_PATH}")
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    steps = state.get("steps", {})
    expected_keys = {str(step) for step in range(1, resume_from_step + 1)}
    state_status = state.get("status")
    step_status = steps.get(str(resume_from_step), {}).get("status")
    safe_waiting_resume = (
        state_status == "RUNNING"
        and resume_from_step in (4, 5)
        and step_status == "RUNNING"
        and steps[str(resume_from_step)]
        .get("latest_progress", {})
        .get("gate")
        == "gpu_ram_slots"
        and bool(
            steps[str(resume_from_step)]
            .get("latest_progress", {})
            .get("active_higher_priority_work")
        )
    )
    if (
        state.get("schema") != "S6_ALIGN_A2_UNATTENDED_STATE_V1"
        or state_status not in ("FAILED", "RUNNING")
        or set(steps) != expected_keys
        or any(
            steps[str(step)].get("status") != "PASS"
            for step in range(1, resume_from_step)
        )
        or not (
            (state_status == "FAILED" and step_status == "FAIL")
            or safe_waiting_resume
        )
    ):
        raise ValueError(
            f"resume is allowed only at failed step {resume_from_step}, or at "
            "step 4 or 5 while durably waiting on higher-priority GPU work"
        )
    if state_status == "FAILED":
        failure = str(
            steps[str(resume_from_step)].get("result", {}).get("error", "")
        )
        expected_log = f"step_{resume_from_step:02d}_"
        if expected_log not in failure:
            raise ValueError(
                f"failed step {resume_from_step} is not its recorded pipeline failure"
            )

    active_orchestrators = [
        {"pid": pid, "command": command[:300]}
        for pid, command in _process_rows()
        if pid != os.getpid()
        and _is_python_command(command)
        and "run_align_a2_unattended.py" in command
        and "S6_ALIGN_A2_RUN_20261211" in command
    ]
    if active_orchestrators:
        raise RuntimeError(
            f"cannot resume while an ALIGN orchestrator is active: "
            f"{active_orchestrators[:3]}"
        )
    active_workers = [
        {"pid": pid, "command": command[:300]}
        for pid, command in _process_rows()
        if pid != os.getpid()
        and any(
            marker in command
            for marker in (
                "run_align_smoke.py",
                "run_align_pref_scores.py",
                "run_align_analysis.py",
                "run_align_fold.py",
                "run_align_pilot.sh",
                "align_training.py",
            )
        )
    ]
    if active_workers:
        raise RuntimeError(
            "cannot resume while an ALIGN smoke/fit worker is active: "
            f"{active_workers[:3]}"
        )
    old_pid = int(state.get("pid", -1))
    if old_pid > 0 and _pid_alive(old_pid):
        old_command = _cmdline(old_pid)
        if (
            _is_python_command(old_command)
            and "run_align_a2_unattended.py" in old_command
            and "S6_ALIGN_A2_RUN_20261211" in old_command
        ):
            raise RuntimeError(
                f"cannot resume while previous orchestrator PID {old_pid} is alive"
            )

    step1 = steps["1"].get("result", {})
    expected_counts = {arm: 15 for arm in ARMS}
    current_counts = _valid_fit_counts()
    supervisor_ok, supervisor = _w2r_supervisor_complete()
    active_w2r = _active_w2r_training()
    if (
        step1.get("fit_receipts_by_arm") != expected_counts
        or step1.get("primary_fit_receipt_total") != 30
        or step1.get("w2r_files_modified") is not False
        or current_counts != expected_counts
        or not supervisor_ok
        or active_w2r
    ):
        raise RuntimeError(
            "step-1 W2-R evidence no longer matches its PASS receipt: "
            f"recorded={step1.get('fit_receipts_by_arm')}, "
            f"current={current_counts}, supervisor={supervisor}, "
            f"active={active_w2r}"
        )

    step2 = steps["2"].get("result", {})
    receipt = _expect_receipt(
        STORE_SHA_RECEIPT, "PASS_S6_ALIGN_SOURCE_COPY_SHA256"
    )
    if (
        step2.get("receipt") != str(STORE_SHA_RECEIPT)
        or step2.get("file_count") != receipt.get("file_count")
        or step2.get("source_read_only") is not True
        or receipt.get("source_read_only") is not True
        or receipt.get("staged_root") != str(FEATURE_STORE.resolve())
        or receipt.get("verification_mode")
        not in ("verified_staged_copy", "approved_source_in_place_read_only")
    ):
        raise RuntimeError("step-2 read-only store SHA evidence failed revalidation")

    if resume_from_step == 3:
        if TRAINING_ROOT.exists() and any(TRAINING_ROOT.iterdir()):
            raise RuntimeError(
                "step-3 resume is blocked because ALIGN training output already exists"
            )
        forbidden_outputs = (
            PREFLIGHT_RECEIPT,
            SMOKE_RECEIPT,
            PREF_SCORES,
            ANALYSIS_JSON,
            ANALYSIS_REPORT,
        )
    else:
        preflight = _expect_receipt(
            PREFLIGHT_RECEIPT, "PASS_S6_ALIGN_PILOT_PREFLIGHT"
        )
        step3 = steps["3"].get("result", {})
        binding = preflight.get("w2r_reuse_binding")
        if (
            step3.get("receipt") != str(PREFLIGHT_RECEIPT)
            or step3.get("w2r_reuse_binding_sha256")
            != preflight.get("w2r_reuse_binding_sha256")
            or not isinstance(binding, dict)
            or binding.get("binding_sha256")
            != preflight.get("w2r_reuse_binding_sha256")
        ):
            raise RuntimeError(
                "resume is blocked because the durable preflight binding "
                "does not match step-3 PASS evidence"
            )
        from align_binding import verify_w2r_reuse_binding

        verify_w2r_reuse_binding(binding)
        fold_dirs = [
            path
            for path in TRAINING_ROOT.glob("fold_*")
            if path.is_dir() and any(path.iterdir())
        ]
        if resume_from_step == 4 and (fold_dirs or (TRAINING_ROOT / "models").exists()):
            raise RuntimeError(
                f"step-4 resume is blocked because training outputs exist: {fold_dirs}"
            )
        forbidden_outputs = (PREF_SCORES, ANALYSIS_JSON, ANALYSIS_REPORT)
        if resume_from_step == 4:
            forbidden_outputs += (SMOKE_RECEIPT,)
        else:
            smoke = _expect_receipt(SMOKE_RECEIPT, "PASS_S6_ALIGN_REAL_DATA_SMOKE")
            if (
                steps["4"]["result"].get("receipt") != str(SMOKE_RECEIPT)
                or smoke.get("heldout_sequences_loaded") is not False
                or smoke.get("gpu_memory_fraction") != 0.05
                or smoke.get("pool_manifest_sha256") != preflight["inputs"]["pool_manifest_sha256"]
                or smoke.get("copy_receipt_sha256") != preflight["inputs"]["copy_receipt_sha256"]
            ):
                raise RuntimeError("inconsistent smoke evidence")
            if resume_from_step == 6:
                verified = _validate_fold_receipts(binding["binding_sha256"])
                step5 = steps["5"]["result"]
                if any(step5.get(key) != value for key, value in verified.items()):
                    raise RuntimeError("step-5 fit counts differ from the five fold receipts")
    present = [str(path) for path in forbidden_outputs if path.exists()]
    if present:
        raise RuntimeError(
            f"step-{resume_from_step} resume refuses pre-existing downstream "
            f"outputs: {present}"
        )
    if not _w2r_supervisor_complete()[0] or _active_w2r_training():
        raise RuntimeError("W2-R changed or resumed during step-3 resume validation")
    return {
        "resume_from_step": resume_from_step,
        "revalidated_steps": [str(step) for step in range(1, resume_from_step)],
        "fit_receipts_by_arm": current_counts,
        "store_sha_file_count": receipt.get("file_count"),
        "training_output_absent": not any(
            path.is_dir() and any(path.iterdir())
            for path in (*TRAINING_ROOT.glob("fold_*"), TRAINING_ROOT / "models", TRAINING_ROOT / "oof")
        ),
        "active_orchestrators": [],
        "active_w2r_training": [],
    }


def _validate_setup(*, dry_run: bool, resume_from_step: int | None = None) -> dict:
    if not CODE_DIR.is_dir() or not W2R_CODE.is_dir():
        raise FileNotFoundError("isolated S6_ALIGN-A2 code or read-only W2-R code is missing")
    missing = {
        name: str(path)
        for name, path in _required_paths().items()
        if not path.exists()
    }
    if missing:
        raise FileNotFoundError(f"required Kuo input/code paths are missing: {missing}")
    if hashlib.sha256(GROUPS_V2.read_bytes()).hexdigest() != GROUPS_V2_SHA:
        raise ValueError("groups_v2 differs from the Stage 4 manifest")
    if not CENTRAL_LEDGER.is_file():
        raise FileNotFoundError(f"shared GPU ledger is missing: {CENTRAL_LEDGER}")
    index = json.loads((FEATURE_STORE / "index.json").read_text(encoding="utf-8"))
    if index.get("token_dtype") != "float16":
        raise ValueError("ALIGN requires the frozen W2-R fp16 token store")
    if (
        RUN_ROOT.resolve().is_relative_to(APPROVED_W2R_ROOT.resolve())
        or APPROVED_W2R_ROOT.resolve().is_relative_to(RUN_ROOT.resolve())
    ):
        raise ValueError("S6_ALIGN output must not overlap the W2-R run root")
    resume_validation = None
    if resume_from_step is not None:
        resume_validation = _validate_resume_step(resume_from_step)
    else:
        if TRAINING_ROOT.exists():
            raise FileExistsError(f"refusing to reuse existing ALIGN training root: {TRAINING_ROOT}")
        if RUN_ROOT.exists() and any(RUN_ROOT.iterdir()):
            raise FileExistsError(f"refusing to reuse non-empty ALIGN run root: {RUN_ROOT}")
        if STATE_PATH.exists():
            raise FileExistsError(f"refusing to overwrite existing state: {STATE_PATH}")
    resources = _w2r_resources()
    if not hasattr(resources, "gpu_resource_snapshot"):
        raise RuntimeError("W2-R shared GPU resource guard is unavailable")
    return {
        "code_dir": str(CODE_DIR),
        "w2r_code": str(W2R_CODE.resolve()),
        "training_root": str(TRAINING_ROOT),
        "store_dtype": index.get("token_dtype"),
        "planned_fit_count": 30,
        "planned_fit_count_by_arm": {"C-align": 15, "C-misalign": 15},
        "parallel_folds": 2,
        "gpu_slots": list(GPU_SLOTS),
        "resume_validation": resume_validation,
        "current_w2r_fit_receipts": _valid_fit_counts(),
        "resource_slots": list(resources.W2R_GPU_SLOTS),
        "required_paths": {name: str(path) for name, path in _required_paths().items()},
    }


def _run_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHON": str(PYTHON),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "S4LAB_SP": str(S4LAB_SP),
            "S4LAB_DEVICE": "cuda",
            "S4LAB_CACHE": str(CACHE_DIR),
            "S4LAB_WEIGHTS": str(S4LAB_WEIGHTS),
            "S4LAB_LEDGER": str(CENTRAL_LEDGER),
        }
    )
    return env


def _wait_for_ram(label: str) -> int:
    last_log = 0.0
    while True:
        available = _available_memory_bytes()
        if available >= MIN_AVAILABLE_BYTES:
            return available
        if time.monotonic() - last_log >= PROGRESS_SECONDS:
            detail = {
                "gate": "available_ram",
                "stage": label,
                "available_gib": round(available / 1024**3, 2),
                "minimum_gib": 6,
            }
            if STATE is not None:
                STATE.progress(detail)
            else:
                log(f"WAIT: {detail}")
            last_log = time.monotonic()
        time.sleep(POLL_SECONDS)


def _wait_for_stage7_idle(label: str) -> None:
    last_log = 0.0
    while True:
        busy = _stage7_busy()
        if not busy:
            return
        if time.monotonic() - last_log >= PROGRESS_SECONDS:
            detail = {
                "gate": "stage7_idle",
                "stage": label,
                "active_stage7": busy[:20],
            }
            if STATE is not None:
                STATE.progress(detail)
            else:
                log(f"WAIT: {detail}")
            last_log = time.monotonic()
        time.sleep(POLL_SECONDS)


def _wait_for_gpu_guard(
    label: str,
    *,
    fraction: float,
    concurrent: int = 1,
    require_stage7_idle: bool = True,
    min_ram_gib: float = 6,
) -> dict:
    resources = _w2r_resources()
    minimum_ram_bytes = int(min_ram_gib * 1024**3)
    last_log = 0.0
    while True:
        ram_bytes = _available_memory_bytes()
        snapshot = resources.gpu_resource_snapshot(CENTRAL_LEDGER)
        higher_priority = _gpu_priority_busy(snapshot["gpu_pids"]) if require_stage7_idle else []
        occupied_slots = [
            slot
            for slot in GPU_SLOTS
            if (CENTRAL_LEDGER.parent / f"gpu_slot{slot}.lock").exists()
        ]
        projected = float(snapshot["total_fraction"]) + float(fraction) * concurrent
        process_count = len(snapshot["active_pids"]) + concurrent
        free_slots = len(GPU_SLOTS) - len(occupied_slots)
        allowed = (
            ram_bytes >= minimum_ram_bytes
            and not higher_priority
            and projected <= MAX_GPU_FRACTION + 1e-9
            and process_count <= MAX_GPU_PROCESSES
            and free_slots >= concurrent
        )
        if allowed:
            return {
                "available_ram_gib": round(ram_bytes / 1024**3, 2),
                "existing_gpu_fraction_sum": snapshot["total_fraction"],
                "projected_gpu_fraction_sum": projected,
                "maximum_gpu_fraction_sum": MAX_GPU_FRACTION,
                "active_gpu_pids": snapshot["active_pids"],
                "free_align_slots": sorted(set(GPU_SLOTS) - set(occupied_slots)),
                "reserved_align_slots": occupied_slots,
                "requested_fraction_each": fraction,
                "concurrent_launches": concurrent,
                "minimum_available_ram_gib": min_ram_gib,
                "higher_priority_work_clear": True,
            }
        if time.monotonic() - last_log >= PROGRESS_SECONDS:
            detail = {
                "gate": "gpu_ram_slots",
                "stage": label,
                "available_ram_gib": round(ram_bytes / 1024**3, 2),
                "minimum_available_ram_gib": min_ram_gib,
                "existing_gpu_fraction_sum": snapshot["total_fraction"],
                "projected_gpu_fraction_sum": projected,
                "maximum_gpu_fraction_sum": MAX_GPU_FRACTION,
                "active_gpu_pids": snapshot["active_pids"],
                "free_align_slots": sorted(set(GPU_SLOTS) - set(occupied_slots)),
                "required_concurrent_slots": concurrent,
                "active_higher_priority_work": higher_priority[:20],
            }
            if STATE is not None:
                STATE.progress(detail)
            else:
                log(f"WAIT: {detail}")
            last_log = time.monotonic()
        time.sleep(POLL_SECONDS)


def _run_command(step: str, args: list[str | Path], log_name: str) -> None:
    log_path = LOG_ROOT / log_name
    command = [str(arg) for arg in args]
    log(f"EXEC {step}: {' '.join(command)}; log={log_path}")
    with log_path.open("a", encoding="utf-8") as stream:
        result = subprocess.run(
            command,
            cwd=CODE_DIR,
            env=_run_env(),
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"{step} exited with code {result.returncode}; see {log_path}"
        )


def _expect_receipt(path: Path, expected_status: str) -> dict:
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"missing or malformed receipt {path}: {exc}") from exc
    if receipt.get("status") != expected_status:
        raise RuntimeError(
            f"{path}: expected status {expected_status}, got {receipt.get('status')!r}"
        )
    return receipt


def _step1_wait_for_w2r() -> dict:
    assert STATE is not None
    last_log = 0.0
    while True:
        counts = _valid_fit_counts()
        supervisor_ok, supervisor = _w2r_supervisor_complete()
        workers = _active_w2r_training()
        ready = (
            all(counts[arm] == 15 for arm in ARMS)
            and supervisor_ok
            and not workers
        )
        if ready:
            return {
                "fit_receipts_by_arm": counts,
                "primary_fit_receipt_total": sum(counts.values()),
                "supervisor": supervisor,
                "active_w2r_training_processes": [],
                "w2r_files_modified": False,
            }
        if time.monotonic() - last_log >= PROGRESS_SECONDS:
            STATE.progress(
                {
                    "gate": "w2r_primary_fit_receipts",
                    "fit_receipts_by_arm": counts,
                    "required_by_arm": {arm: 15 for arm in ARMS},
                    "supervisor": supervisor,
                    "active_w2r_training_processes": workers,
                    "w2r_files_modified": False,
                }
            )
            last_log = time.monotonic()
        time.sleep(POLL_SECONDS)


def _step2_store_sha() -> dict:
    _wait_for_stage7_idle("W2-R store SHA receipt")
    _wait_for_ram("W2-R store SHA receipt")
    if STORE_SHA_RECEIPT.exists():
        raise FileExistsError(f"refusing to overwrite store SHA receipt: {STORE_SHA_RECEIPT}")
    _run_command(
        "read-only W2-R store verification",
        [
            PYTHON,
            CODE_DIR / "verify_align_copy.py",
            "verify-source-store",
            "--source-root",
            APPROVED_W2R_ROOT,
            "--source-store",
            FEATURE_STORE,
            "--output",
            STORE_SHA_RECEIPT,
        ],
        "step_02_store_sha.log",
    )
    receipt = _expect_receipt(STORE_SHA_RECEIPT, "PASS_S6_ALIGN_SOURCE_COPY_SHA256")
    return {
        "receipt": str(STORE_SHA_RECEIPT),
        "file_count": receipt.get("file_count"),
        "verification_mode": receipt.get("verification_mode"),
        "source_read_only": receipt.get("source_read_only"),
        "w2r_files_modified": False,
    }


def _step3_preflight() -> dict:
    _wait_for_stage7_idle("S6_ALIGN preflight")
    _wait_for_ram("S6_ALIGN preflight")
    _run_command(
        "ALIGN-A2 preflight",
        [
            PYTHON,
            CODE_DIR / "run_align_preflight.py",
            "--pool-manifest",
            POOL_MANIFEST,
            "--feature-store",
            FEATURE_STORE,
            "--w2r-training-root",
            W2R_TRAINING_ROOT,
            "--data-dir",
            DATA_DIR,
            "--copy-receipt",
            STORE_SHA_RECEIPT,
            "--metric-lab",
            METRIC_LAB,
            "--metric-vendor",
            METRIC_VENDOR,
            "--output",
            PREFLIGHT_RECEIPT,
        ],
        "step_03_preflight.log",
    )
    receipt = _expect_receipt(PREFLIGHT_RECEIPT, "PASS_S6_ALIGN_PILOT_PREFLIGHT")
    if receipt.get("planned_fit_count") != 30:
        raise RuntimeError("preflight did not freeze exactly 30 new ALIGN fits")
    if receipt.get("planned_fit_count_by_new_arm") != {
        "C-align": 15,
        "C-misalign": 15,
    }:
        raise RuntimeError("preflight per-arm fit counts differ from ALIGN-A2")
    return {
        "receipt": str(PREFLIGHT_RECEIPT),
        "planned_fit_count": receipt["planned_fit_count"],
        "planned_fit_count_by_new_arm": receipt["planned_fit_count_by_new_arm"],
        "w2r_reuse_binding_sha256": receipt.get("w2r_reuse_binding_sha256"),
        "training_started": receipt.get("training_started"),
    }


def _step4_real_data_smoke() -> dict:
    gate = _wait_for_gpu_guard(
        "0.05 real-data smoke",
        fraction=0.05,
        concurrent=1,
        require_stage7_idle=True,
    )
    _run_command(
        "0.05 real-data smoke",
        [
            PYTHON,
            CODE_DIR / "run_align_smoke.py",
            "--output",
            SMOKE_RECEIPT,
            "--pool-manifest",
            POOL_MANIFEST,
            "--feature-store",
            FEATURE_STORE,
            "--data-dir",
            DATA_DIR,
            "--copy-receipt",
            STORE_SHA_RECEIPT,
            "--central-ledger",
            CENTRAL_LEDGER,
            "--fold",
            "1",
            "--sequence-count",
            "1",
            "--sample-count",
            "8",
            "--memory-fraction",
            "0.05",
        ],
        "step_04_real_data_smoke.log",
    )
    receipt = _expect_receipt(SMOKE_RECEIPT, "PASS_S6_ALIGN_REAL_DATA_SMOKE")
    if receipt.get("gpu_memory_fraction") != 0.05:
        raise RuntimeError("real-data smoke GPU fraction is not exactly 0.05")
    if receipt.get("heldout_sequences_loaded") is not False:
        raise RuntimeError("real-data smoke unexpectedly loaded held-out sequences")
    return {
        "receipt": str(SMOKE_RECEIPT),
        "gpu_fraction": receipt["gpu_memory_fraction"],
        "gpu_slot": receipt.get("gpu_slot"),
        "sampled_window_count": receipt.get("sampled_window_count"),
        "resource_guard": gate,
    }


def _validate_fold_receipts(binding_sha: str) -> dict:
    fit_count_by_arm = {"C-align": 0, "C-misalign": 0}
    for fold in range(1, 6):
        path = TRAINING_ROOT / f"fold_{fold}" / "fold_receipt.json"
        receipt = _expect_receipt(path, "PASS_FOLD_TRAINING_AND_OOF")
        if (
            int(receipt.get("fold", -1)) != fold
            or receipt.get("executed_arms") != ["C-align", "C-misalign"]
            or set(map(int, receipt.get("seeds", []))) != set(SEEDS)
            or int(receipt.get("fit_count", -1)) != 6
            or receipt.get("w2r_reuse_binding_sha256") != binding_sha
        ):
            raise RuntimeError(f"fold {fold}: ALIGN receipt failed fit/binding checks")
        for arm in ("C-align", "C-misalign"):
            rows = [row for row in receipt["fits"] if row["arm"] == arm]
            if {row["seed"] for row in rows if row["fit_status"] == "PASS_TRAINED"} != set(SEEDS):
                raise RuntimeError(f"fold {fold}: incomplete {arm} seed receipts")
            count = sum(row.get("arm") == arm for row in receipt.get("fits", []))
            if count != 3:
                raise RuntimeError(f"fold {fold}: expected 3 {arm} fit receipts, found {count}")
            fit_count_by_arm[arm] += count
    if fit_count_by_arm != {"C-align": 15, "C-misalign": 15}:
        raise RuntimeError(f"new ALIGN fit receipt counts are wrong: {fit_count_by_arm}")
    return {"fit_count_by_new_arm": fit_count_by_arm, "fit_count_total": 30}


def _step5_train() -> dict:
    preflight = _expect_receipt(
        PREFLIGHT_RECEIPT, "PASS_S6_ALIGN_PILOT_PREFLIGHT"
    )
    binding_sha = str(preflight.get("w2r_reuse_binding_sha256", ""))
    if len(binding_sha) != 64:
        raise RuntimeError("preflight binding SHA is malformed")
    gate = _wait_for_gpu_guard(
        "two-fold ALIGN training launch",
        fraction=0.05,
        concurrent=2,
        require_stage7_idle=True,
    )
    _run_command(
        "formal ALIGN training (two concurrent folds maximum)",
        [
            "bash",
            CODE_DIR / "run_align_pilot.sh",
            POOL_MANIFEST,
            FEATURE_STORE,
            DATA_DIR,
            TRAINING_ROOT,
            CENTRAL_LEDGER,
            STORE_SHA_RECEIPT,
            W2R_TRAINING_ROOT,
            "2",
        ],
        "step_05_formal_training.log",
    )
    fits = _validate_fold_receipts(binding_sha)
    return {
        "training_root": str(TRAINING_ROOT),
        "parallel_folds_maximum": 2,
        "gpu_fraction_per_fold": 0.05,
        "gpu_slots": list(GPU_SLOTS),
        "resource_guard_before_launch": gate,
        **fits,
    }


def _step6_pref_scores() -> dict:
    gate = _wait_for_gpu_guard(
        "P-REF scoring",
        fraction=0.08,
        concurrent=1,
        require_stage7_idle=True,
        min_ram_gib=20,
    )
    _run_command(
        "registered P-REF scoring",
        [
            PYTHON,
            CODE_DIR / "run_align_pref_scores.py",
            "--p5-code",
            P5_CODE,
            "--p4-code",
            P4_CODE,
            "--s4-code",
            S4_CODE,
            "--p2-code",
            P2_CODE,
            "--p3-code",
            P3_CODE,
            "--p5-root",
            P5_ROOT,
            "--pool-manifest",
            POOL_MANIFEST,
            "--p4-index",
            P4_INDEX,
            "--p1-index",
            P1_INDEX,
            "--p1-store",
            P1_STORE,
            "--e21-csv",
            E21_CSV,
            "--lineage-manifest",
            LINEAGE_MANIFEST,
            "--data-dir",
            DATA_DIR,
            "--cache-dir",
            CACHE_DIR,
            "--training-root",
            TRAINING_ROOT,
            "--w2r-training-root",
            W2R_TRAINING_ROOT,
            "--preflight-receipt",
            PREFLIGHT_RECEIPT,
            "--output",
            PREF_SCORES,
            "--central-ledger",
            CENTRAL_LEDGER,
            "--memory-fraction",
            "0.08",
        ],
        "step_06_pref_scores.log",
    )
    receipt = _expect_receipt(PREF_SCORES, "PASS_ALIGN_PREF_CACHE_ONLY_SCORES")
    if receipt.get("w2r_reuse_binding_sha256") != _expect_receipt(
        PREFLIGHT_RECEIPT, "PASS_S6_ALIGN_PILOT_PREFLIGHT"
    ).get("w2r_reuse_binding_sha256"):
        raise RuntimeError("P-REF receipt does not carry the frozen W2-R binding")
    return {
        "receipt": str(PREF_SCORES),
        "gpu_fraction": 0.08,
        "resource_guard_before_launch": gate,
        "w2r_reuse_binding_sha256": receipt.get("w2r_reuse_binding_sha256"),
    }


def _format_contrast(value: dict | None) -> str:
    if not isinstance(value, dict):
        return "n/a"
    return (
        f"Δ={value.get('difference', 'n/a')}; "
        f"95% CI [{value.get('ci_low_2_5', 'n/a')}, "
        f"{value.get('ci_high_97_5', 'n/a')}]"
    )


def _source_sensitivity(rows, manifest, bootstrap):
    """Regroup already-scored OOF series; never substitute the v2 fold column."""
    import pandas as pd

    mapping = pd.read_csv(manifest, dtype=str)
    mapping = mapping.loc[mapping.dataset == "TSB-AD-U"].copy()
    mapping["sequence"] = mapping.series_id.str.removesuffix(".csv")
    metrics = rows[["sequence", "group", "seed", "arm", "stratum", "fold", "vus_pr"]]
    data = metrics.merge(mapping[["sequence", "family", "group_id", "group_v1"]],
                         on="sequence", how="left", validate="many_to_one")
    if data[["family", "group_id", "group_v1"]].isna().any().any() or not data.group.eq(data.group_v1).all():
        raise ValueError("incomplete or inconsistent v1→v2 sequence mapping")
    data = data.loc[data.family != "OPPORTUNITY"]
    ensemble = data.loc[data.seed.astype(str) == "ensemble"]

    def means(frame):
        scores = frame.pivot(index="sequence", columns="arm", values="vus_pr")
        if scores.isna().any().any():
            raise ValueError("incomplete paired OOF series")
        sources = frame.drop_duplicates("sequence").set_index("sequence").group_id
        return scores.groupby(sources).mean()

    def aligned_delta(frame):
        values = means(frame)
        return values["C-align"] - values["C-full"]

    table = means(ensemble)
    pairs = [("C-align", "C-full"), ("C-align", "C-misalign"), ("C-align", "B"),
             ("C-full", "B"), ("C-misalign", "C-full")]
    return {
        "manifest_sha256": GROUPS_V2_SHA,
        "sequences": int(ensemble.sequence.nunique()),
        "groups": len(table),
        "cross_fold_sources": int((ensemble.groupby("group_id").fold.nunique() > 1).sum()),
        "mean_vus_pr": table.mean().to_dict(),
        "contrasts": {f"{a}_minus_{b}": bootstrap((table[a] - table[b]).to_dict())
                      for a, b in pairs},
        "by_stratum": {key: bootstrap(aligned_delta(frame).to_dict())
                       for key, frame in ensemble.groupby("stratum")},
        "by_seed": {str(key): float(aligned_delta(frame).mean())
                    for key, frame in data.groupby("seed") if str(key) != "ensemble"},
    }


def _render_analysis_report(summary: dict) -> str:
    contrasts = summary.get("natural_VUS_PR_contrasts", {})
    lines = [
        "# S6_ALIGN outcome report",
        "",
        f"- Outcome: **{summary.get('outcome', 'unknown')}**",
        f"- Analysis status: `{summary.get('status', 'unknown')}`",
        f"- W2-R reuse binding SHA-256: "
        f"`{summary.get('execution_provenance', {}).get('w2r_reuse_binding_sha256', 'missing')}`",
        "- Preregistration: PREREG_ALIGN §3–§5 + ALIGN-A1/A2; no post-result tuning.",
        "- **Source leakage:** groups_v1 split same-machine SMD and same-trace "
        "Exathlon sequences across folds in the wider benchmark. Stage 7's 2026-12-15 "
        "source-isolated rerun found inflated learned-method performance. ALIGN uses "
        "v1 folds (SMD present, no Exathlon in this pool); absolute scores may be "
        "optimistic and paired differences are not evidence of unseen-source generalization.",
        "",
        "## Registered criteria",
        "",
        f"- AL1 C-align − C-full: **{summary.get('AL1', {}).get('passed')}** — "
        f"{_format_contrast(summary.get('AL1', {}).get('contrast'))}",
        f"- AL2 C-align − C-misalign: **{summary.get('AL2', {}).get('passed')}** — "
        f"{_format_contrast(summary.get('AL2', {}).get('contrast'))}",
        f"- AL3 C-align − B (point-estimate guard only): "
        f"**{summary.get('AL3', {}).get('passed')}** — "
        f"{_format_contrast(summary.get('AL3', {}).get('contrast'))}",
        f"- AL4 P-REF/stratum guard: **{summary.get('AL4', {}).get('passed')}**",
        f"- AL1 seed deltas: `{summary['AL1']['per_seed_C_align_minus_C_full']}`",
    ]
    for key, results in summary["AL4"].items():
        if isinstance(results, dict):
            for label, value in results.items():
                lines.append(f"- {key} / {label}: {_format_contrast(value)}")
    lines += [
        "",
        "## Other registered natural-task contrasts",
        "",
    ]
    for key in (
        "C-align_minus_C-full",
        "C-align_minus_C-misalign",
        "C-align_minus_B",
        "C-full_minus_B",
        "C-misalign_minus_C-full",
    ):
        lines.append(f"- `{key}`: {_format_contrast(contrasts.get(key))}")
    sensitivity = summary["source_sensitivity"]
    lines += [
        "", "## Scoring-only sensitivity (descriptive, not a new registered decision)", "",
        "Same v1 OOF predictions; remove OPPORTUNITY, average sequences within "
        "groups_v2 sources, then weight sources equally. Paired source bootstrap "
        "(10,000, seed 202712111001). No retraining: regrouping cannot undo leakage. "
        "The controlled P-REF probe is unchanged.",
        f"- {sensitivity['sequences']} sequences, {sensitivity['groups']} sources; "
        f"{sensitivity['cross_fold_sources']} span multiple v1 folds.",
        f"- Mean VUS-PR: `{sensitivity['mean_vus_pr']}`",
        f"- C-align − C-full by seed: `{sensitivity['by_seed']}`",
    ]
    for section in ("contrasts", "by_stratum"):
        for label, value in sensitivity[section].items():
            lines.append(f"- {label} ({section}): {_format_contrast(value)}")
    lines.extend(
        [
            "",
            "## Alignment diagnostics",
            "",
            "Counts are selected query-patch/reference entries pooled across seeds; "
            "valid lag uses the frozen confidence threshold.",
            "",
        ]
    )
    diagnostics = summary.get("alignment_diagnostics", {})
    strata = summary.get("alignment_diagnostics_by_stratum", {})
    for arm in ("C-align", "C-misalign"):
        whole = diagnostics.get(arm, {})
        lines.append(f"### {arm}")
        lines.append("")
        lines.append(
            f"- Valid lag distribution (points): "
            f"`{whole.get('valid_lag_points_counts', {})}`"
        )
        lines.append(
            f"- Fallback: {whole.get('fallback_fraction', 'n/a')}; "
            f"boundary clipping: {whole.get('boundary_clipping_fraction', 'n/a')}"
        )
        lines.append(
            f"- Candidate-band overlap: "
            f"{whole.get('candidate_band_overlap_fraction', 'n/a')}; "
            f"mean Jaccard: {whole.get('candidate_band_mean_jaccard', 'n/a')}; "
            f"pooled Jaccard: {whole.get('candidate_band_pooled_jaccard', 'n/a')}"
        )
        lines.append(
            f"- Same top patch as C-full: {whole.get('same_top_patch_fraction', 'n/a')} "
            f"({whole.get('same_top_patch_comparison', 'n/a')})"
        )
        lines.append("")
        for stratum in ("UCR", "MULTI", "NONUCR"):
            value = strata.get(arm, {}).get(stratum, {})
            lines.append(
                f"- {stratum}: lag={value.get('valid_lag_points_counts', {})}; "
                f"fallback={value.get('fallback_fraction', 'n/a')}; "
                f"clipping={value.get('boundary_clipping_fraction', 'n/a')}; "
                f"overlap={value.get('candidate_band_overlap_fraction', 'n/a')}; "
                f"same patch={value.get('same_top_patch_fraction', 'n/a')}"
            )
        lines.append("")
    lines.extend(
        [
            "## Claim boundary",
            "",
            "- AL1 is not a single-factor alignment effect: search range, row constraint, "
            "and hard/soft aggregation differ from C-full.",
            "- C-misalign is not a strict no-signal negative control; two bandwidth-1 "
            "bands can share one column.",
            "- AL3 is a point-estimate guard, not evidence of a positive increment over B.",
            "- Only if all four criteria pass: under the frozen pairing/supervision contract, estimated "
            "temporal alignment is more useful than the misaligned control. No novelty "
            "claim over RegAD or InCTRL.",
            "",
            "## Artifacts",
            "",
            f"- Machine-readable result: `{ANALYSIS_JSON}`",
            f"- Per-sequence metrics, OOF diagnostics, and event coverage: "
            f"`{TRAINING_ROOT / 'artifacts'}`",
            f"- P-REF receipt: `{PREF_SCORES}`",
            f"- W2-R SHA receipt: `{STORE_SHA_RECEIPT}`",
            "",
        ]
    )
    return "\n".join(lines)


def _step7_analyze() -> dict:
    _wait_for_stage7_idle("ALIGN analysis")
    _wait_for_ram("ALIGN analysis")
    _run_command(
        "registered AL1-AL4 analysis",
        [
            PYTHON,
            CODE_DIR / "run_align_analysis.py",
            "--pool-manifest",
            POOL_MANIFEST,
            "--feature-store",
            FEATURE_STORE,
            "--training-root",
            TRAINING_ROOT,
            "--w2r-training-root",
            W2R_TRAINING_ROOT,
            "--preflight-receipt",
            PREFLIGHT_RECEIPT,
            "--pref-scores",
            PREF_SCORES,
            "--metric-lab",
            METRIC_LAB,
            "--vendor",
            METRIC_VENDOR,
            "--central-ledger",
            CENTRAL_LEDGER,
            "--output",
            ANALYSIS_JSON,
        ],
        "step_07_analysis.log",
    )
    summary = _expect_receipt(ANALYSIS_JSON, "PASS_S6_ALIGN_ANALYSIS")
    return {
        "analysis_json": str(ANALYSIS_JSON),
        "outcome": summary.get("outcome"),
        "AL1": summary.get("AL1", {}).get("passed"),
        "AL2": summary.get("AL2", {}).get("passed"),
        "AL3": summary.get("AL3", {}).get("passed"),
        "AL4": summary.get("AL4", {}).get("passed"),
        "groups": summary.get("groups"),
        "sequences": summary.get("sequences"),
    }


def _step8_report() -> dict:
    _wait_for_ram("final Markdown report")
    import pandas as pd
    from run_align_analysis import _group_bootstrap

    summary = _expect_receipt(ANALYSIS_JSON, "PASS_S6_ALIGN_ANALYSIS")
    if ANALYSIS_REPORT.exists():
        raise FileExistsError(f"refusing to overwrite report: {ANALYSIS_REPORT}")
    rows = pd.read_csv(TRAINING_ROOT / "artifacts/s6_align_per_sequence_metrics.csv",
                       dtype={"sequence": str, "seed": str}, float_precision="round_trip")
    if rows.sequence.nunique() != summary["sequences"] or hashlib.sha256(GROUPS_V2.read_bytes()).hexdigest() != GROUPS_V2_SHA:
        raise ValueError("inconsistent sensitivity inputs")
    sensitivity = _source_sensitivity(rows, GROUPS_V2, _group_bootstrap)
    summary["source_sensitivity"] = sensitivity
    report = _render_analysis_report(summary)
    with (TRAINING_ROOT / "source_sensitivity.json").open("x") as out:
        json.dump(sensitivity, out, indent=2, allow_nan=False)
    ANALYSIS_REPORT.write_text(report, encoding="utf-8")
    return {"report": str(ANALYSIS_REPORT), "analysis_json": str(ANALYSIS_JSON)}


def _execute_pipeline(*, resume_from_step: int | None = None) -> None:
    global STATE
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    PROVENANCE_ROOT.mkdir(parents=True, exist_ok=True)
    STATE = RunState(resume_from_step=resume_from_step)
    try:
        if resume_from_step is None:
            STATE.start_step("1", "Wait for all 30 W2-R C/C-shuffle fit receipts")
            detail = _step1_wait_for_w2r()
            STATE.end_step("PASS", detail)

            STATE.start_step("2", "Create read-only SHA receipt for the W2-R fp16 store")
            detail = _step2_store_sha()
            STATE.end_step("PASS", detail)

        if resume_from_step is None or resume_from_step <= 3:
            STATE.start_step("3", "Run full ALIGN-A2 preflight and create reuse binding")
            detail = _step3_preflight()
            STATE.end_step("PASS", detail)

        if resume_from_step is None or resume_from_step <= 4:
            STATE.start_step("4", "Run 0.05-fraction formal-data smoke test")
            detail = _step4_real_data_smoke()
            STATE.end_step("PASS", detail)

        if resume_from_step is None or resume_from_step <= 5:
            STATE.start_step("5", "Train 30 C-align/C-misalign fits; at most two folds")
            detail = _step5_train()
            STATE.end_step("PASS", detail)

        STATE.start_step("6", "Score registered P-REF conditions for AL4")
        detail = _step6_pref_scores()
        STATE.end_step("PASS", detail)

        STATE.start_step("7", "Analyze registered AL1-AL4 and secondary contrasts")
        detail = _step7_analyze()
        STATE.end_step("PASS", detail)

        STATE.start_step("8", "Write concise Markdown report beside analysis JSON")
        detail = _step8_report()
        STATE.end_step("PASS", detail)

        STATE.value["status"] = "COMPLETE"
        STATE.value["completed_at"] = now()
        STATE.save("orchestrator_completed", {"analysis": str(ANALYSIS_JSON)})
        log("ALL STEPS COMPLETE")
    except BaseException as exc:
        if STATE.current_step is not None:
            STATE.end_step(
                "FAIL",
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
        STATE.value["status"] = "FAILED"
        STATE.value["failed_at"] = now()
        STATE.value["failure"] = f"{type(exc).__name__}: {exc}"
        STATE.save("orchestrator_failed", {"error": STATE.value["failure"]})
        log(f"STOP: {type(exc).__name__}: {exc}")
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate paths, scheduler slot policy, and planned commands without writing",
    )
    parser.add_argument(
        "--resume-from-step",
        type=int,
        choices=(3, 4, 5, 6),
        help=(
            "resume the existing failed A2 run at steps 3–6, after "
            "independently revalidating its durable PASS evidence"
        ),
    )
    args = parser.parse_args()
    try:
        plan = _validate_setup(
            dry_run=args.dry_run,
            resume_from_step=args.resume_from_step,
        )
        if args.dry_run:
            print(json.dumps({"status": "PASS_DRY_RUN", **plan}, indent=2, sort_keys=True))
            return 0
        if _available_memory_bytes() < MIN_AVAILABLE_BYTES:
            raise MemoryError("cannot launch orchestrator below the 6-GiB RAM floor")
        _execute_pipeline(resume_from_step=args.resume_from_step)
        return 0
    except BaseException as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
