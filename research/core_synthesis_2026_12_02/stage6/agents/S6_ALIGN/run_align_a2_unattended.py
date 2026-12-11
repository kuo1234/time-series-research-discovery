#!/usr/bin/env python3
"""Fail-fast, resource-gated Kuo orchestration for the frozen S6_ALIGN-A2 run."""
from __future__ import annotations

import argparse
import datetime as dt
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
P5_CODE = P5_ROOT / "code"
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
    def __init__(self):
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
        self.save("orchestrator_started", {"pid": os.getpid()})

    def save(self, event: str, detail: dict | None = None) -> None:
        self.value["updated_at"] = now()
        self.value["events"].append(
            {"at": now(), "step": self.current_step, "event": event, "detail": detail or {}}
        )
        _json_write_atomic(STATE_PATH, self.value)

    def start_step(self, key: str, name: str) -> None:
        self.current_step = key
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
    busy = []
    ledger_root = CENTRAL_LEDGER.parent
    for slot in range(6):
        lock_dir = ledger_root / f"gpu_slot{slot}.lock"
        owner_path = lock_dir / "owner.json"
        try:
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            pid = int(owner.get("pid", -1))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            owner = None
            pid = -1
        if owner and _pid_alive(pid):
            busy.append({"source": "slot", "slot": slot, "pid": pid, "agent": owner.get("agent")})
    for pid, command in _process_rows():
        if pid == os.getpid():
            continue
        if any(marker in command for marker in STAGE7_MARKERS):
            busy.append({"source": "process", "pid": pid, "command": command[:300]})
    return busy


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


def _validate_setup(*, dry_run: bool) -> dict:
    if not CODE_DIR.is_dir() or not W2R_CODE.is_dir():
        raise FileNotFoundError("isolated S6_ALIGN-A2 code or read-only W2-R code is missing")
    missing = {
        name: str(path)
        for name, path in _required_paths().items()
        if not path.exists()
    }
    if missing:
        raise FileNotFoundError(f"required Kuo input/code paths are missing: {missing}")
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
    if TRAINING_ROOT.exists():
        raise FileExistsError(f"refusing to reuse existing ALIGN training root: {TRAINING_ROOT}")
    if RUN_ROOT.exists() and any(RUN_ROOT.iterdir()):
        raise FileExistsError(f"refusing to reuse non-empty ALIGN run root: {RUN_ROOT}")
    if not dry_run and STATE_PATH.exists():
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
        stage7 = _stage7_busy() if require_stage7_idle else []
        snapshot = resources.gpu_resource_snapshot(CENTRAL_LEDGER)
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
            and not stage7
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
                "active_stage7": stage7[:20],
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
            "- Maximum claim: under the frozen pairing/supervision contract, estimated "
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
    summary = _expect_receipt(ANALYSIS_JSON, "PASS_S6_ALIGN_ANALYSIS")
    if ANALYSIS_REPORT.exists():
        raise FileExistsError(f"refusing to overwrite report: {ANALYSIS_REPORT}")
    ANALYSIS_REPORT.write_text(_render_analysis_report(summary), encoding="utf-8")
    return {"report": str(ANALYSIS_REPORT), "analysis_json": str(ANALYSIS_JSON)}


def _execute_pipeline() -> None:
    global STATE
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    PROVENANCE_ROOT.mkdir(parents=True, exist_ok=True)
    if TRAINING_ROOT.exists():
        raise FileExistsError(f"refusing to reuse existing ALIGN training root: {TRAINING_ROOT}")
    STATE = RunState()
    try:
        STATE.start_step("1", "Wait for all 30 W2-R C/C-shuffle fit receipts")
        detail = _step1_wait_for_w2r()
        STATE.end_step("PASS", detail)

        STATE.start_step("2", "Create read-only SHA receipt for the W2-R fp16 store")
        detail = _step2_store_sha()
        STATE.end_step("PASS", detail)

        STATE.start_step("3", "Run full ALIGN-A2 preflight and create reuse binding")
        detail = _step3_preflight()
        STATE.end_step("PASS", detail)

        STATE.start_step("4", "Run 0.05-fraction formal-data smoke test")
        detail = _step4_real_data_smoke()
        STATE.end_step("PASS", detail)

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
    args = parser.parse_args()
    try:
        plan = _validate_setup(dry_run=args.dry_run)
        if args.dry_run:
            print(json.dumps({"status": "PASS_DRY_RUN", **plan}, indent=2, sort_keys=True))
            return 0
        if _available_memory_bytes() < MIN_AVAILABLE_BYTES:
            raise MemoryError("cannot launch orchestrator below the 6-GiB RAM floor")
        _execute_pipeline()
        return 0
    except BaseException as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
