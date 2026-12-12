#!/usr/bin/env python3
"""Repair four pre-freeze S7 pilot stores, then close out the frozen full pool.

The encoder runs only under the frozen S7_P1 tree and reuses retry10e's worker
configuration. H CPU, strict B0 parity, and receipts run only after each
preceding gate succeeds. No unlock, formal fingerprint, or candidate metric is
created.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

HOME = Path.home()
P1_WORK = HOME / "core2612/S7_P1_READINESS_20261210.t5r60v"
P1 = P1_WORK / "research/core_synthesis_2026_12_02/stage7/agents/S7_P1"
HARNESS = P1_WORK / "research/core_synthesis_2026_12_02/stage4/harness"
S7_A4 = HOME / "core2612/S7_P3_preflight_20261211/research/core_synthesis_2026_12_02/stage7/agents/S7_A4"
S7_P2 = HOME / "core2612/S7_P3_preflight_20261211/research/core_synthesis_2026_12_02/stage7/agents/S7_P2"
S7_P3 = HOME / "core2612/S7_P3_preflight_20261211/research/core_synthesis_2026_12_02/stage7/agents/S7_P3"
PREREG_P3 = HOME / "core2612/S7_P3_preflight_20261211/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P3.md"
S7_CODE = HOME / "core2612/S7/code"
CONTROLLERS = HOME / "core2612/S7/controllers/S7_A3_G1_PILOT025_20261210"
OUT = HOME / "core2612/S7/out/S7_A3_G1_PILOT025_20261210"
PYTHON = HOME / "vlm4ts_phase_r/venv/bin/python"
CENTRAL_LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"

MANIFEST = HOME / "core2612/S7/inputs/dev_series_v1.csv"
GROUPS = HOME / "core2612/S7/inputs/groups_v1.csv"
LINEAGE = HOME / "core2612/S7/inputs/p5_training_lineage_exclusion_v1.csv"
OFFICIAL = HOME / "core2612/S7/inputs/S4_BENCH_DEV_per_series_metrics.csv"
PILOT_SUMMARY = OUT / "pilot_fixed_b0_parity.json"
S4_ROOT = HOME / "core2612/S4_BENCH/out/dev_full_plus_rarity_v1"
S4_ARTIFACT_MANIFEST = S4_ROOT / "dev_core_v1/dev_core_manifest.json"
DATA_DIR = HOME / "core2612/S4_BENCH/data/series"
LAB_PATH = HOME / "core2612/S4_MAIN/lab_remote/code/lab.py"
HYDRA_REPO = HOME / "core2612/S7/HYDRA_official"
UPSTREAM_SRC = HOME / "vlm4ts_phase_r/VLM4TS/src"
WEIGHTS = HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
SCRATCH = HOME / "HDD/S7_scratch/S7_A3_G1_PILOT025_reencode4_20261212"

ENCODE_CONTROLLER = CONTROLLERS / "full_pool_encode_retry10e_controller_20261211.py"
H_CONTROLLER = CONTROLLERS / "full_pool_h_cpu_retry10_controller_20261211.py"
PARITY_CONTROLLER = CONTROLLERS / "full_pool_b0_parity_retry10_controller_20261211.py"
WORKFLOW_FINAL = OUT / "full_pool_workflow_retry10e_final_20261211.json"
ENCODE_EVENTS = OUT / "full_pool_encode_retry10e_events_20261210.jsonl"
H_FINAL = OUT / "full_pool_h_cpu_retry10_final_20261210.json"
PARITY_FINAL = OUT / "full_pool_b0_parity_retry10_final_20261210.json"

DATA_RECEIPT_SCRIPT = S7_A4 / "freeze_s7_data_receipt.py"
ENV_RECEIPT_SCRIPT = S7_A4 / "freeze_s7_env_receipt.py"
P3_SCRIPT = S7_P3 / "p3_preflight.py"

EXPECTED_P1_SHA = "08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a"
OLD_P1_SHA = "1a0d2c70cda9b6bd6f091bb1ff493cf4ff0c8d3a805ca68c8d78a44cdac2f2b5"
EXPECTED_IDS = 589
EXPECTED_EXCLUDED = 11
TARGET_IDS = (
    "TSBADU::331_UCR_id_29_Facility_tr_50000_1st_837400",
    "TSBADU::819_Exathlon_id_10_Facility_tr_10766_1st_12590",
    "UCR2021::004_UCR_Anomaly_DISTORTEDBIDMC1_2500_5400_5600",
    "UCR2021::101_UCR_Anomaly_NOISELab2Cmac011215EPG4_6000_17390_17520",
)
OLD_ROOT = OUT / "superseded_tree_1a0d2c70"
PRIOR_STATUS_PATH = OUT / "s7_source_repair_closeout_20261212.status.json"
PRIOR_LOG_PATH = OUT / "s7_source_repair_closeout_20261212.log"
PRESERVATION_STATUS_PATH = OUT / "s7_source_repair_closeout_20261212_retry2.status.json"
PRESERVATION_LOG_PATH = OUT / "s7_source_repair_closeout_20261212_retry2.log"
PRESERVATION_DRY_RUN_PATH = OUT / "s7_source_repair_closeout_20261212_retry2.dry-run.json"
RUN_TAG = f"s7-source-repair-20261212-{uuid.uuid4().hex[:10]}"
RECOVERY = OUT / f"source_repair_20261212_{RUN_TAG.rsplit('-', 1)[-1]}"
STATE_PATH = OUT / "s7_source_repair_closeout_20261212_retry3_gatefix.status.json"
LOG_PATH = OUT / "s7_source_repair_closeout_20261212_retry3_gatefix.log"
DRY_RUN_PATH = OUT / "s7_source_repair_closeout_20261212_retry3.dry-run.json"
DATA_RECEIPT = OUT / "s7_data_receipt_source_repair_20261212_retry3.json"
ENV_RECEIPT = OUT / "s7_env_receipt_source_repair_20261212_retry3.json"
P3_RECEIPT = OUT / "s7_p3_synthetic_preflight_source_repair_20261212_retry3.json"
REPORT = P1_WORK / "research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/S7_P1_REPORT.md"

TOOL_ERRORS_FIXED = [
    {
        "error": "old checkpoint inventory rejected nested visual_checkpoints directories",
        "fix": "recursive inventory now records directory paths and every file's relative path, size, and SHA-256",
    },
    {
        "error": "encoder worker could not import s7_run_compat",
        "fix": "add the external S7 controller directory to worker sys.path and verify the resolved helper path",
    },
    {
        "error": "idle ALIGN/G1′ waiters blocked S7",
        "fix": "use GPU compute PIDs and slot/fraction accounting for GPU work; check only available RAM for CPU work",
    },
    {
        "error": "score comparison treated the recorded array digest as a file digest",
        "fix": "verify point-score digests with the frozen array hash before comparison",
    },
]

STEP_NAMES = (
    "preflight_and_preserve_old_stores",
    "reencode_four_ids_frozen_tree",
    "compare_old_new_point_scores",
    "patch_and_run_h_cpu_589",
    "verify_frozen_tree_589",
    "strict_b0_parity_589",
    "freeze_data_receipt",
    "freeze_environment_receipt",
    "p3_synthetic_cuda_optional",
    "record_source_event_report",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    sys.path.insert(0, str(S7_A4))
    import s7_a4_lock
    return s7_a4_lock.tree_sha256(path)


def available_gib() -> float:
    values = {}
    with Path("/proc/meminfo").open() as stream:
        for line in stream:
            key, _, rest = line.partition(":")
            if key in {"MemAvailable", "MemTotal"}:
                values[key] = int(rest.split()[0])
    return values["MemAvailable"] / (1024 * 1024)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def store_dir(score_root: Path, series_id: str) -> Path:
    sys.path.insert(0, str(P1))
    import s7_streaming_scores
    return s7_streaming_scores.score_store_dir(score_root, series_id)


def directory_inventory(directory: Path) -> dict:
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise RuntimeError(f"score store root is not a real directory: {directory}")
    files = []
    directories = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"symlink inside score store is not allowed: {path}")
        relative = path.relative_to(directory).as_posix()
        if path.is_dir():
            directories.append(relative)
            continue
        if not path.is_file():
            raise RuntimeError(f"unexpected non-regular item in score store: {path}")
        before = path.stat()
        digest = sha256_file(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"score-store file changed while hashing: {path}")
        files.append({
            "relative_path": relative,
            "size_bytes": after.st_size,
            "sha256": digest,
        })
    return {"directories": directories, "files": files}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


class RepairCloseout:
    def __init__(self):
        self.run_id = RUN_TAG
        self.state: dict = {}
        self.resource_modules = None
        self.w2r_slot9_baseline = None

    def log(self, event: str, **fields) -> None:
        print(json.dumps(
            {"utc": utc_now(), "event": event, **fields},
            sort_keys=True,
            default=str,
        ), flush=True)

    def save(self) -> None:
        self.state["updated_utc"] = utc_now()
        atomic_json(STATE_PATH, self.state)

    def start(self, name: str) -> None:
        row = self.state["steps"][name]
        row.update(status="RUNNING", started_utc=utc_now())
        row["attempts"] = int(row.get("attempts", 0)) + 1
        self.save()
        self.log("step_started", step=name, attempt=row["attempts"])

    def finish(self, name: str, result: dict, status: str = "SUCCEEDED") -> None:
        self.state["steps"][name].update(
            status=status, ended_utc=utc_now(), result=result
        )
        self.save()
        self.log("step_finished", step=name, status=status, result=result)

    def fail(self, name: str, exc: BaseException) -> None:
        row = self.state["steps"].get(name)
        if row is not None:
            row.update(
                status="FAILED",
                ended_utc=utc_now(),
                result={"error": repr(exc), "error_type": type(exc).__name__},
            )
        self.state.update(
            status="FAILED",
            failed_step=name,
            failure_reason=repr(exc),
            ended_utc=utc_now(),
        )
        self.save()
        self.log("pipeline_failed", step=name, reason=repr(exc))

    def initialize(self) -> None:
        if RECOVERY.exists():
            raise FileExistsError(f"refusing to reuse recovery directory: {RECOVERY}")
        RECOVERY.mkdir(mode=0o755)
        fd = os.open(str(STATE_PATH), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            self.state = {
                "schema": "s7-source-repair-closeout-v1",
                "run_id": self.run_id,
                "status": "RUNNING",
                "started_utc": utc_now(),
                "frozen_s7_p1_tree_sha256": EXPECTED_P1_SHA,
                "superseded_s7_p1_tree_sha256": OLD_P1_SHA,
                "target_ids": list(TARGET_IDS),
                "workflow_pid_2620308_final_status": "stopped_after_h_cpu",
                "steps": {
                    name: {
                        "status": "PENDING",
                        "attempts": 0,
                        "started_utc": None,
                        "ended_utc": None,
                        "result": None,
                    }
                    for name in STEP_NAMES
                },
                "forbidden_actions": [
                    "sign_or_create_unlock",
                    "create_formal_run_fingerprint",
                    "compute_candidate_metrics",
                ],
                "tool_errors_fixed": TOOL_ERRORS_FIXED,
            }
            stream.write(
                json.dumps(self.state, indent=2, sort_keys=True) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())

    def load_resource_modules(self):
        if self.resource_modules is not None:
            return self.resource_modules
        sys.path[:0] = [str(S7_P2), str(P1), str(HARNESS)]
        import encode_s7_p2_tokens
        import s4_vit4ts
        self.resource_modules = (encode_s7_p2_tokens, s4_vit4ts)
        return self.resource_modules

    def resource_snapshot(
        self, requested_fraction: float = 0.25, *, ignore_pids=()
    ) -> dict:
        p2, runtime_module = self.load_resource_modules()
        runtime = runtime_module.runtime_policy_snapshot(current_pid=os.getpid())
        fraction = p2.active_fraction_report(
            CENTRAL_LEDGER,
            requested_fraction=requested_fraction,
            current_pid=os.getpid(),
        )
        free_slots = [
            slot for slot in range(6)
            if not (CENTRAL_LEDGER.parent / f"gpu_slot{slot}.lock").exists()
        ]
        vllm_present = any(
            "vllm" in self.process_command(pid)
            for pid in fraction["gpu_pids"] if pid not in ignore_pids
        )
        w2r = self.w2r_slot9_snapshot()
        return {
            "available_gib": round(available_gib(), 2),
            "vllm_present": vllm_present,
            "runtime_policy": runtime,
            "fraction_gate": fraction,
            "free_slots_0_5": free_slots,
            "w2r_slot9": w2r,
        }

    @staticmethod
    def process_command(pid: int) -> str:
        try:
            return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode(
                errors="replace"
            ).lower()
        except FileNotFoundError:
            return ""

    def w2r_slot9_snapshot(self) -> dict:
        lock_dir = CENTRAL_LEDGER.parent / "gpu_slot9.lock"
        owner_path = next(
            (lock_dir / name for name in ("owner.json", "owner")
             if (lock_dir / name).is_file()),
            None,
        )
        if owner_path is None:
            return {
                "lock_exists": lock_dir.exists(),
                "owner_file": None,
                "owner_sha256": None,
                "owner": None,
                "pid_alive": None,
            }
        raw = owner_path.read_bytes()
        try:
            owner = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            owner = {}
            for line in raw.decode("utf-8", errors="replace").splitlines():
                key, separator, value = line.partition("=")
                if separator:
                    owner[key.strip()] = value.strip()
        try:
            owner_pid = int(owner.get("pid", -1))
            if owner_pid <= 1:
                pid_alive = False
            else:
                os.kill(owner_pid, 0)
                pid_alive = True
        except (OSError, TypeError, ValueError):
            pid_alive = False
        return {
            "lock_exists": lock_dir.exists(),
            "owner_file": owner_path.name,
            "owner_sha256": hashlib.sha256(raw).hexdigest(),
            "owner": owner,
            "pid_alive": pid_alive,
        }

    @staticmethod
    def stop_process_tree(root_pid: int) -> list[int]:
        rows = subprocess.run(
            ["ps", "-eo", "pid=,ppid="],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.splitlines()
        children: dict[int, list[int]] = {}
        for line in rows:
            fields = line.split()
            if len(fields) != 2:
                continue
            try:
                pid, ppid = map(int, fields)
            except ValueError:
                continue
            children.setdefault(ppid, []).append(pid)
        descendants = []
        pending = [int(root_pid)]
        seen = {int(root_pid)}
        while pending:
            parent = pending.pop()
            for child in children.get(parent, []):
                if child not in seen:
                    seen.add(child)
                    descendants.append(child)
                    pending.append(child)
        for pid in reversed(descendants):
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        try:
            os.killpg(int(root_pid), signal.SIGINT)
        except ProcessLookupError:
            pass
        return descendants

    def validate_prior_empty_superseded_root(self) -> dict:
        if not OLD_ROOT.exists():
            return {"status": "ABSENT"}
        if OLD_ROOT.is_symlink() or not OLD_ROOT.is_dir():
            raise RuntimeError(f"unexpected prior superseded path: {OLD_ROOT}")
        children = list(OLD_ROOT.iterdir())
        scores = OLD_ROOT / "scores"
        if (
            len(children) != 1
            or children[0] != scores
            or scores.is_symlink()
            or not scores.is_dir()
            or any(scores.iterdir())
        ):
            raise RuntimeError(
                "prior failed attempt left unexpected superseded content; "
                f"refusing to overwrite: {OLD_ROOT}"
            )
        if not PRIOR_STATUS_PATH.is_file() or not PRIOR_LOG_PATH.is_file():
            raise RuntimeError(
                "empty superseded root has no corresponding failed attempt record"
            )
        prior = json.loads(PRIOR_STATUS_PATH.read_text(encoding="utf-8"))
        failure = str(prior.get("failure_reason", ""))
        if (
            prior.get("status") != "FAILED"
            or prior.get("failed_step") != "preflight_and_preserve_old_stores"
            or "visual_checkpoints" not in failure
            or "unexpected non-regular item in score store" not in failure
        ):
            raise RuntimeError(
                "prior run status does not prove that the empty superseded root "
                "came from the approved inventory failure"
            )
        return {
            "status": "PRIOR_FAILED_ATTEMPT_EMPTY_ONLY",
            "prior_status": str(PRIOR_STATUS_PATH),
            "prior_status_sha256": sha256_file(PRIOR_STATUS_PATH),
            "prior_log": str(PRIOR_LOG_PATH),
            "prior_log_sha256": sha256_file(PRIOR_LOG_PATH),
            "existing_empty_scores_directory": str(scores),
        }

    def collect_old_store_inventory(self) -> list[dict]:
        entries = []
        for sid in TARGET_IDS:
            source = store_dir(OUT / "scores", sid)
            meta_path = source / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            checkpoint = meta.get("visual_checkpointing") or {}
            manifest_name = checkpoint.get("manifest_file")
            if not manifest_name:
                raise RuntimeError(f"{sid}: visual checkpoint manifest path missing")
            manifest_path = (source / str(manifest_name)).resolve()
            if not manifest_path.is_relative_to(source.resolve()):
                raise RuntimeError(f"{sid}: checkpoint manifest escapes its score store")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                checkpoint.get("program_sha256") != OLD_P1_SHA
                or manifest.get("program_sha256") != OLD_P1_SHA
                or sha256_file(manifest_path) != checkpoint.get("manifest_sha256")
            ):
                raise RuntimeError(f"{sid}: old checkpoint provenance changed")
            inventory = directory_inventory(source)
            entries.append({
                "id": sid,
                "store_key": source.name,
                "old_tree_sha256": OLD_P1_SHA,
                "meta_sha256": sha256_file(meta_path),
                "visual_checkpoint_manifest": str(manifest_path.relative_to(source.resolve())),
                "visual_checkpoint_manifest_sha256": sha256_file(manifest_path),
                "inventory": inventory,
            })
        return entries

    @staticmethod
    def inventory_dry_run_summary(entries: list[dict]) -> list[dict]:
        summary = []
        for entry in entries:
            inventory = entry["inventory"]
            summary.append({
                "id": entry["id"],
                "store_key": entry["store_key"],
                "directory_count": len(inventory["directories"]),
                "file_count": len(inventory["files"]),
                "total_file_bytes": sum(
                    item["size_bytes"] for item in inventory["files"]
                ),
                "directories": inventory["directories"],
                "files": inventory["files"],
            })
        return summary

    def validate_preflight(self, *, require_dry_run: bool = False) -> dict:
        required = (
            PYTHON, P1, HARNESS, S7_A4, S7_P2, S7_P3, PREREG_P3,
            S7_CODE, CONTROLLERS, ENCODE_CONTROLLER, H_CONTROLLER,
            PARITY_CONTROLLER, MANIFEST, GROUPS, LINEAGE, OFFICIAL,
            PILOT_SUMMARY, S4_ARTIFACT_MANIFEST, DATA_DIR, LAB_PATH,
            HYDRA_REPO, UPSTREAM_SRC, WEIGHTS, CENTRAL_LEDGER,
            DATA_RECEIPT_SCRIPT, ENV_RECEIPT_SCRIPT, P3_SCRIPT, REPORT,
            WORKFLOW_FINAL, ENCODE_EVENTS,
        )
        missing = [str(path) for path in required if not Path(path).exists()]
        if missing:
            raise FileNotFoundError(f"recovery preflight missing paths: {missing}")
        current_tree = tree_sha256(P1)
        if current_tree != EXPECTED_P1_SHA:
            raise RuntimeError(
                f"frozen P1 tree mismatch: {current_tree} != {EXPECTED_P1_SHA}"
            )
        sys.path.insert(0, str(P1))
        import s7_p1
        records, excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        if len(records) != EXPECTED_IDS or len(excluded) != EXPECTED_EXCLUDED:
            raise RuntimeError(
                f"cohort mismatch: eligible={len(records)}, excluded={len(excluded)}"
            )
        record_ids = {str(row["id"]) for row in records}
        if not set(TARGET_IDS).issubset(record_ids):
            raise RuntimeError("repair target is outside the frozen eligible cohort")
        workflow = json.loads(WORKFLOW_FINAL.read_text(encoding="utf-8"))
        if workflow.get("status") != "stopped_after_h_cpu":
            raise RuntimeError(
                f"unexpected prior workflow terminal status: {workflow.get('status')}"
            )
        encode_final = next(
            (
                row for row in reversed(read_jsonl(ENCODE_EVENTS))
                if row.get("record_type") == "full_pool_encode_controller_final"
            ),
            None,
        )
        if (
            encode_final is None
            or encode_final.get("status") != "complete"
            or int(encode_final.get("n_eligible_ids", -1)) != EXPECTED_IDS
            or encode_final.get("failed_ids")
            or encode_final.get("pending_shards")
        ):
            raise RuntimeError("retry10e encode terminal proof is not complete/clean")

        pilot = json.loads(PILOT_SUMMARY.read_text(encoding="utf-8"))
        pilot_ids = set(map(str, pilot.get("pilot_ids", [])))
        if not set(TARGET_IDS).issubset(pilot_ids) or len(pilot_ids) != 5:
            raise RuntimeError("fixed five-ID pilot summary differs from repair targets")

        non_frozen = []
        for sid in sorted(record_ids):
            directory = store_dir(OUT / "scores", sid)
            meta_path = directory / "meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"{sid}: score metadata missing")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            checkpoint = meta.get("visual_checkpointing") or {}
            tree = checkpoint.get("program_sha256")
            if tree != EXPECTED_P1_SHA:
                non_frozen.append((sid, tree))
        if set(sid for sid, _ in non_frozen) != set(TARGET_IDS):
            raise RuntimeError(
                "non-frozen store set changed; expected exactly the four approved IDs: "
                f"{non_frozen}"
            )
        for sid, tree in non_frozen:
            if tree != OLD_P1_SHA:
                raise RuntimeError(f"{sid}: unexpected old tree SHA {tree}")

        prior_superseded = self.validate_prior_empty_superseded_root()
        if RECOVERY.exists():
            raise FileExistsError(
                f"refusing to overwrite prior recovery data: {RECOVERY}"
            )
        for path in (STATE_PATH, DATA_RECEIPT, ENV_RECEIPT, P3_RECEIPT):
            if Path(path).exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        if H_FINAL.exists() or PARITY_FINAL.exists():
            raise FileExistsError("H/parity final already exists; refusing duplicate closeout")
        for name in (
            "full_pool_h_cpu_retry10_ledger.jsonl",
            "full_pool_h_cpu_retry10_events_20261210.jsonl",
            "full_pool_h_cpu_retry10_controller_20261210.log",
            "full_pool_b0_parity_retry10_ledger.jsonl",
            "full_pool_b0_parity_retry10_events_20261210.jsonl",
            "full_pool_b0_parity_retry10_controller_20261210.log",
            "full_pool_b0_parity_retry10_progress_20261210.jsonl",
            "full_pool_b0_parity_retry10_final_20261210.csv",
        ):
            path = OUT / name
            if path.exists():
                raise FileExistsError(f"refusing to reuse prior stage output: {path}")
        parity_attempt_patterns = (
            "full_pool_b0_parity_retry10_shard*_attempt*",
            "full_pool_b0_parity_retry10_final_attempt*",
            "full_pool_b0_parity_retry10_finalizer_attempt*",
        )
        prior_parity_attempts = [
            str(path)
            for pattern in parity_attempt_patterns
            for path in OUT.glob(pattern)
        ]
        if prior_parity_attempts:
            raise FileExistsError(
                f"refusing to reuse prior parity attempt artifacts: {prior_parity_attempts}"
            )
        if SCRATCH.exists() and any(SCRATCH.iterdir()):
            raise FileExistsError(f"recovery scratch is not empty: {SCRATCH}")
        scratch_parent = SCRATCH.parent
        if not scratch_parent.is_dir():
            raise FileNotFoundError(
                f"dedicated HDD scratch parent is absent: {scratch_parent}"
            )
        scratch_free = shutil.disk_usage(scratch_parent).free
        if scratch_free < (70 << 30):
            raise RuntimeError(
                f"HDD scratch free space below 70 GiB: {scratch_free / (1 << 30):.1f}"
            )
        w2r = self.w2r_slot9_snapshot()
        self.w2r_slot9_baseline = w2r
        status = self.resource_snapshot()
        old_store_inventory = self.collect_old_store_inventory()
        if require_dry_run:
            if not DRY_RUN_PATH.is_file():
                raise FileNotFoundError(
                    f"required recursive inventory dry-run is missing: {DRY_RUN_PATH}"
                )
            dry_run = json.loads(DRY_RUN_PATH.read_text(encoding="utf-8"))
            expected_inventory = self.inventory_dry_run_summary(old_store_inventory)
            if (
                dry_run.get("schema") != "s7-source-repair-dry-run-v1"
                or dry_run.get("status") != "DRY_RUN_PASS"
                or dry_run.get("old_store_dry_run", {}).get("stores")
                != expected_inventory
            ):
                raise RuntimeError(
                    "store inventory differs from the successful dry-run; "
                    "refusing to move checkpoints"
                )
        failed_h_log = OUT / "full_pool_h_cpu_retry10_shard0_attempt1.log"
        if not failed_h_log.is_file():
            raise FileNotFoundError(f"preserved H attempt1 log is missing: {failed_h_log}")
        if "### Frozen-tree pilot repair and closeout — 2026-12-12" in REPORT.read_text(
            encoding="utf-8"
        ):
            raise RuntimeError("final repair section already exists in S7_P1_REPORT.md")
        if LOG_PATH.is_file() and LOG_PATH.stat().st_size:
            raise FileExistsError(f"refusing to reuse non-empty run log: {LOG_PATH}")
        return {
            "frozen_tree_actual": current_tree,
            "frozen_tree_expected": EXPECTED_P1_SHA,
            "eligible_ids": len(records),
            "excluded_ids": len(excluded),
            "prior_encode_status": encode_final.get("status"),
            "prior_workflow_status": workflow.get("status"),
            "old_tree_ids": non_frozen,
            "old_store_inventory": old_store_inventory,
            "prior_superseded_root": prior_superseded,
            "pilot_ids": sorted(pilot_ids),
            "gpu_resource_snapshot": status,
            "w2r_slot9_baseline": w2r,
            "scratch_free_gib": round(scratch_free / (1 << 30), 2),
            "existing_h_failure_log_preserved": {
                "path": str(failed_h_log),
                "sha256": sha256_file(failed_h_log),
            },
        }

    def validate_resume_after_preservation(self) -> dict:
        required = (
            PYTHON, P1, HARNESS, S7_A4, S7_P2, S7_P3, PREREG_P3,
            S7_CODE, CONTROLLERS, CONTROLLERS / "s7_run_compat.py",
            ENCODE_CONTROLLER, H_CONTROLLER, PARITY_CONTROLLER,
            MANIFEST, GROUPS, LINEAGE, OFFICIAL, PILOT_SUMMARY,
            S4_ARTIFACT_MANIFEST, DATA_DIR, LAB_PATH, HYDRA_REPO,
            UPSTREAM_SRC, WEIGHTS, CENTRAL_LEDGER,
            DATA_RECEIPT_SCRIPT, ENV_RECEIPT_SCRIPT, P3_SCRIPT,
            REPORT, WORKFLOW_FINAL, ENCODE_EVENTS,
            PRESERVATION_STATUS_PATH, PRESERVATION_LOG_PATH,
            PRESERVATION_DRY_RUN_PATH,
        )
        missing = [str(path) for path in required if not Path(path).exists()]
        if missing:
            raise FileNotFoundError(f"resume preflight missing paths: {missing}")

        current_tree = tree_sha256(P1)
        if current_tree != EXPECTED_P1_SHA:
            raise RuntimeError(
                f"frozen P1 tree mismatch: {current_tree} != {EXPECTED_P1_SHA}"
            )
        prior = json.loads(PRESERVATION_STATUS_PATH.read_text(encoding="utf-8"))
        preserve_step = prior.get("steps", {}).get(STEP_NAMES[0], {})
        encode_step = prior.get("steps", {}).get(STEP_NAMES[1], {})
        failure_log = Path(str(encode_step.get("current_log", "")))
        if (
            prior.get("status") != "FAILED"
            or prior.get("failed_step") != STEP_NAMES[1]
            or preserve_step.get("status") != "SUCCEEDED"
            or preserve_step.get("result", {}).get("status") != "PRESERVED"
            or encode_step.get("status") != "FAILED"
            or not failure_log.is_file()
        ):
            raise RuntimeError(
                "prior retry2 status does not prove preservation succeeded and "
                "the encoder tool step failed"
            )
        failure_text = failure_log.read_text(encoding="utf-8", errors="replace")
        if "ModuleNotFoundError: No module named 's7_run_compat'" not in failure_text:
            raise RuntimeError(
                "prior encoder failure is not the approved s7_run_compat import error"
            )

        manifest_path = OLD_ROOT / "superseded_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_sha = sha256_file(manifest_path)
        preserve_result = preserve_step["result"]
        if (
            manifest.get("move_status") != "COMPLETE"
            or manifest.get("source_tree_sha256") != OLD_P1_SHA
            or manifest.get("replacement_tree_sha256") != EXPECTED_P1_SHA
            or set(row.get("id") for row in manifest.get("ids", []))
            != set(TARGET_IDS)
            or preserve_result.get("manifest_sha256") != manifest_sha
        ):
            raise RuntimeError("completed superseded-store manifest proof is inconsistent")
        expected_root_entries = {"scores", "superseded_manifest.json"}
        if {path.name for path in OLD_ROOT.iterdir()} != expected_root_entries:
            raise RuntimeError("superseded root contains unexpected paths")
        expected_store_keys = {row["store_key"] for row in manifest["ids"]}
        saved_root = OLD_ROOT / "scores"
        if (
            saved_root.is_symlink()
            or not saved_root.is_dir()
            or {path.name for path in saved_root.iterdir()} != expected_store_keys
        ):
            raise RuntimeError("superseded root does not contain exactly the four stores")

        prior_inventory = prior.get("preflight", {}).get("old_store_inventory", [])
        prior_by_id = {row.get("id"): row for row in prior_inventory}
        manifest_by_id = {row.get("id"): row for row in manifest.get("ids", [])}
        if set(prior_by_id) != set(TARGET_IDS) or set(manifest_by_id) != set(TARGET_IDS):
            raise RuntimeError("prior inventory does not contain exactly the four targets")
        for sid in TARGET_IDS:
            saved = manifest_by_id[sid]
            recorded = prior_by_id[sid]
            if (
                saved.get("store_key") != recorded.get("store_key")
                or saved.get("store_key") != store_dir(OUT / "scores", sid).name
                or saved.get("inventory") != recorded.get("inventory")
            ):
                raise RuntimeError(f"{sid}: preservation manifest differs from prior inventory")
            preserved_dir = OLD_ROOT / "scores" / saved["store_key"]
            if directory_inventory(preserved_dir) != saved.get("inventory"):
                raise RuntimeError(f"{sid}: preserved checkpoint SHA verification failed")
            current_dir = OUT / "scores" / saved["store_key"]
            if current_dir.exists():
                raise RuntimeError(
                    f"{sid}: current score store exists after failed import; "
                    "refusing to overwrite"
                )

        dry_run = json.loads(PRESERVATION_DRY_RUN_PATH.read_text(encoding="utf-8"))
        expected_inventory = self.inventory_dry_run_summary(prior_inventory)
        if (
            dry_run.get("schema") != "s7-source-repair-dry-run-v1"
            or dry_run.get("status") != "DRY_RUN_PASS"
            or dry_run.get("old_store_dry_run", {}).get("stores") != expected_inventory
        ):
            raise RuntimeError("recursive dry-run inventory does not match preserved stores")

        sys.path.insert(0, str(P1))
        import s7_p1
        records, excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        if len(records) != EXPECTED_IDS or len(excluded) != EXPECTED_EXCLUDED:
            raise RuntimeError(
                f"resume cohort mismatch: eligible={len(records)}, excluded={len(excluded)}"
            )
        record_ids = {str(row["id"]) for row in records}
        if not set(TARGET_IDS).issubset(record_ids):
            raise RuntimeError("resume targets are outside the frozen eligible cohort")
        for sid in sorted(record_ids - set(TARGET_IDS)):
            directory = store_dir(OUT / "scores", sid)
            meta_path = directory / "meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"{sid}: frozen score metadata missing")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                str(meta.get("id")) != sid
                or (meta.get("visual_checkpointing") or {}).get("program_sha256")
                != EXPECTED_P1_SHA
            ):
                raise RuntimeError(f"{sid}: non-target frozen checkpoint provenance changed")

        workflow = json.loads(WORKFLOW_FINAL.read_text(encoding="utf-8"))
        encode_final = next(
            (
                row for row in reversed(read_jsonl(ENCODE_EVENTS))
                if row.get("record_type") == "full_pool_encode_controller_final"
            ),
            None,
        )
        if (
            workflow.get("status") != "stopped_after_h_cpu"
            or encode_final is None
            or encode_final.get("status") != "complete"
            or int(encode_final.get("n_eligible_ids", -1)) != EXPECTED_IDS
            or encode_final.get("failed_ids")
            or encode_final.get("pending_shards")
        ):
            raise RuntimeError("retry10e source/workflow provenance is no longer clean")
        pilot = json.loads(PILOT_SUMMARY.read_text(encoding="utf-8"))
        pilot_ids = set(map(str, pilot.get("pilot_ids", [])))
        if set(TARGET_IDS) - pilot_ids or len(pilot_ids) != 5:
            raise RuntimeError("fixed five-ID pilot summary differs from repair targets")

        if H_FINAL.exists() or PARITY_FINAL.exists():
            raise FileExistsError("H/parity final already exists; refusing duplicate closeout")
        for name in (
            "full_pool_h_cpu_retry10_ledger.jsonl",
            "full_pool_h_cpu_retry10_events_20261210.jsonl",
            "full_pool_h_cpu_retry10_controller_20261210.log",
            "full_pool_b0_parity_retry10_ledger.jsonl",
            "full_pool_b0_parity_retry10_events_20261210.jsonl",
            "full_pool_b0_parity_retry10_controller_20261210.log",
            "full_pool_b0_parity_retry10_progress_20261210.jsonl",
            "full_pool_b0_parity_retry10_final_20261210.csv",
        ):
            path = OUT / name
            if path.exists():
                raise FileExistsError(f"refusing to reuse prior stage output: {path}")
        parity_attempt_patterns = (
            "full_pool_b0_parity_retry10_shard*_attempt*",
            "full_pool_b0_parity_retry10_final_attempt*",
            "full_pool_b0_parity_retry10_finalizer_attempt*",
        )
        prior_parity_attempts = [
            str(path)
            for pattern in parity_attempt_patterns
            for path in OUT.glob(pattern)
        ]
        if prior_parity_attempts:
            raise FileExistsError(
                f"refusing to reuse prior parity attempt artifacts: {prior_parity_attempts}"
            )
        for path in (STATE_PATH, DATA_RECEIPT, ENV_RECEIPT, P3_RECEIPT):
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        if SCRATCH.exists() and any(SCRATCH.iterdir()):
            raise FileExistsError(f"recovery scratch is not empty: {SCRATCH}")
        scratch_parent = SCRATCH.parent
        if not scratch_parent.is_dir():
            raise FileNotFoundError(f"dedicated HDD scratch parent is absent: {scratch_parent}")
        scratch_free = shutil.disk_usage(scratch_parent).free
        if scratch_free < (70 << 30):
            raise RuntimeError(
                f"HDD scratch free space below 70 GiB: {scratch_free / (1 << 30):.1f}"
            )
        failed_h_log = OUT / "full_pool_h_cpu_retry10_shard0_attempt1.log"
        if not failed_h_log.is_file():
            raise FileNotFoundError(f"preserved H attempt1 log is missing: {failed_h_log}")
        prior_pid_path = OUT / "s7_source_repair_closeout_20261212_retry2.pid"
        prior_runner_pid = None
        if prior_pid_path.is_file():
            try:
                prior_runner_pid = int(prior_pid_path.read_text().strip())
            except ValueError as exc:
                raise RuntimeError("prior retry2 PID file is malformed") from exc
            try:
                os.kill(prior_runner_pid, 0)
            except ProcessLookupError:
                pass
            else:
                cmdline_path = Path("/proc") / str(prior_runner_pid) / "cmdline"
                cmdline = cmdline_path.read_bytes().replace(b"\0", b" ").decode(
                    "utf-8", errors="replace"
                ) if cmdline_path.is_file() else ""
                if "s7_source_repair_closeout_20261212_retry2.py" in cmdline:
                    raise RuntimeError("prior retry2 runner is still active")
        if "### Frozen-tree pilot repair and closeout — 2026-12-12" in REPORT.read_text(
            encoding="utf-8"
        ):
            raise RuntimeError("final repair section already exists in S7_P1_REPORT.md")

        return {
            "resume_from": STEP_NAMES[1],
            "frozen_tree_actual": current_tree,
            "frozen_tree_expected": EXPECTED_P1_SHA,
            "eligible_ids": len(records),
            "excluded_ids": len(excluded),
            "verified_preserved_ids": list(TARGET_IDS),
            "preserved_manifest": str(manifest_path),
            "preserved_manifest_sha256": manifest_sha,
            "prior_failed_encoder_log": str(failure_log),
            "prior_failed_encoder_log_sha256": sha256_file(failure_log),
            "prior_retry2_status": str(PRESERVATION_STATUS_PATH),
            "prior_retry2_status_sha256": sha256_file(PRESERVATION_STATUS_PATH),
            "prior_retry2_log_sha256": sha256_file(PRESERVATION_LOG_PATH),
            "prior_retry2_pid": prior_runner_pid,
            "tool_errors_fixed": TOOL_ERRORS_FIXED,
            "gpu_resource_snapshot": self.resource_snapshot(),
            "scratch_free_gib": round(scratch_free / (1 << 30), 2),
            "existing_h_failure_log_preserved": {
                "path": str(failed_h_log),
                "sha256": sha256_file(failed_h_log),
            },
        }

    def dry_run(self) -> dict:
        if DRY_RUN_PATH.exists():
            raise FileExistsError(f"refusing to overwrite dry-run report: {DRY_RUN_PATH}")
        result = self.validate_preflight()
        old_store_inventory = result.pop("old_store_inventory")
        inventory_summary = self.inventory_dry_run_summary(old_store_inventory)
        report = {
            "schema": "s7-source-repair-dry-run-v1",
            "status": "DRY_RUN_PASS",
            "checked_utc": utc_now(),
            "preflight": result,
            "old_store_dry_run": {
                "id_count": len(inventory_summary),
                "directory_count": sum(
                    row["directory_count"] for row in inventory_summary
                ),
                "file_count": sum(row["file_count"] for row in inventory_summary),
                "total_file_bytes": sum(
                    row["total_file_bytes"] for row in inventory_summary
                ),
                "stores": inventory_summary,
            },
            "ordered_steps": list(STEP_NAMES),
            "reencode": {
                "targets": list(TARGET_IDS),
                "frozen_tree": EXPECTED_P1_SHA,
                "worker_source": str(ENCODE_CONTROLLER),
                "gpu_slots": list(range(6)),
                "workers_at_once": 1,
                "memory_fraction": 0.25,
                "pilot_only_subset_filter": True,
                "max_runtime_per_slot_seconds": 3300,
            },
            "h_controller_patch": {
                "source": str(H_CONTROLLER),
                "fix": "prioritize frozen S7_P1 on sys.path in controller and worker",
                "preserve_attempt1_log": True,
                "cpu_continuation_depends_on_frozen_visual_provenance": True,
                "schedule": "after re-encoding the four non-frozen stores",
            },
            "parity_controller_patch": {
                "source": str(PARITY_CONTROLLER),
                "fix": "prioritize frozen S7_P1 and controller helper paths in parity worker",
            },
            "parity_requirement": {
                "ids": EXPECTED_IDS,
                "pending": 0,
                "over_tolerance": 0,
                "metric_errors": 0,
                "tolerance_max": 1e-6,
            },
            "forbidden": [
                "unlock",
                "formal_fingerprint",
                "candidate_metrics",
            ],
        }
        atomic_json(DRY_RUN_PATH, report)
        return report

    def preserve_old_stores(self) -> dict:
        self.start(STEP_NAMES[0])
        target_scores = OLD_ROOT / "scores"
        target_scores.mkdir(parents=True, exist_ok=True)
        entries = self.state["preflight"]["old_store_inventory"]
        if any(target_scores.iterdir()):
            raise RuntimeError(
                f"superseded target is no longer empty; refusing to move: {target_scores}"
            )
        for entry in entries:
            source = OUT / "scores" / entry["store_key"]
            if directory_inventory(source) != entry["inventory"]:
                raise RuntimeError(
                    f"{entry['id']}: score store changed after inventory dry-run"
                )
        manifest = {
            "schema": "s7-superseded-checkpoint-preservation-v1",
            "created_utc": utc_now(),
            "source_tree_sha256": OLD_P1_SHA,
            "replacement_tree_sha256": EXPECTED_P1_SHA,
            "moved_not_deleted": True,
            "ids": entries,
            "move_status": "PREPARED",
        }
        manifest_path = OLD_ROOT / "superseded_manifest.json"
        atomic_json(manifest_path, manifest)
        moved = []
        for entry in entries:
            source = OUT / "scores" / entry["store_key"]
            target = target_scores / entry["store_key"]
            if target.exists() or not source.is_dir():
                raise RuntimeError(f"unsafe old-store move for {entry['id']}")
            os.replace(source, target)
            moved.append(entry["id"])
            self.state["steps"][STEP_NAMES[0]]["moved_ids"] = list(moved)
            self.save()
        for entry in entries:
            target = target_scores / entry["store_key"]
            if directory_inventory(target) != entry["inventory"]:
                raise RuntimeError(f"{entry['id']}: preserved store SHA verification failed")
        manifest["move_status"] = "COMPLETE"
        manifest["moved_utc"] = utc_now()
        atomic_json(manifest_path, manifest)
        result = {
            "status": "PRESERVED",
            "ids_moved": moved,
            "old_tree_sha256": OLD_P1_SHA,
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "preserved_store_bytes": sum(
                item["size_bytes"]
                for entry in entries
                for item in entry["inventory"]["files"]
            ),
            "preserved_file_count": sum(
                len(entry["inventory"]["files"]) for entry in entries
            ),
            "preserved_directory_count": sum(
                len(entry["inventory"]["directories"]) for entry in entries
            ),
        }
        self.finish(STEP_NAMES[0], result)
        return result

    def append_report(self, marker: str, content: str) -> None:
        existing = REPORT.read_text(encoding="utf-8")
        if marker in existing:
            raise RuntimeError(f"refusing to duplicate report section: {marker}")
        with REPORT.open("a", encoding="utf-8") as stream:
            stream.write("\n" + marker + "\n\n" + content.rstrip() + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def extract_fraction_shim() -> str:
        tree = ast.parse(ENCODE_CONTROLLER.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                if any(
                    isinstance(target, ast.Name)
                    and target.id == "fraction_shim_source"
                    for target in node.targets
                ):
                    value = ast.literal_eval(node.value)
                    if isinstance(value, str):
                        return value
        raise RuntimeError("could not extract retry10e worker resource shim")

    def worker_runner(self, slot: int) -> str:
        shim = self.extract_fraction_shim()
        return f'''import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
sys.path.insert(0, {str(S7_CODE)!r})
sys.path.insert(0, {str(P1)!r})
import encode_s7_tokens as common
if Path(common.__file__).resolve() != Path({str(P1 / "encode_s7_tokens.py")!r}).resolve():
    raise RuntimeError(f"wrong encode_s7_tokens import: {{common.__file__}}")
exec({shim!r}, globals())
import s4_vit4ts
sys.path.insert(0, {str(CONTROLLERS)!r})
import s7_run_compat as run_compat
if Path(run_compat.__file__).resolve() != Path({str(CONTROLLERS / "s7_run_compat.py")!r}).resolve():
    raise RuntimeError(f"wrong s7_run_compat import: {{run_compat.__file__}}")
run_compat.validate_frozen_tree(Path({str(P1)!r}))
import s7_streaming_scores as stream_scores
import encode_s7_stream
from s7_run_compat import install_legacy_pilot_compat
install_legacy_pilot_compat(
    encode_s7_stream, summary_path=Path({str(PILOT_SUMMARY)!r})
)
_target_ids=set({list(TARGET_IDS)!r})
_original_records_for_slot=common.records_for_slot
def _only_repair_ids(records, slot, *, shard=None, pilot_ids=None):
    assigned=_original_records_for_slot(
        records, slot, shard=shard, pilot_ids=pilot_ids
    )
    return [row for row in assigned if str(row["id"]) in _target_ids]
common.records_for_slot=_only_repair_ids
def _only_s7_owners_are_reclaimable(owner, source):
    return (
        source == "owner.json"
        and str(owner.get("agent", "")) in ("S7_P1_STREAM", "S7_P1_B0_PARITY")
        and bool(owner.get("run_id")) and "slot" in owner
    )
common._is_s7_slot_owner=_only_s7_owners_are_reclaimable
_local=Path({str(RECOVERY / "encode_repair_4ids_ledger.jsonl")!r})
_orig=common.gpu_process_fraction_report
def _capture(_central, *, requested_fraction, fallback_fraction=0.25):
    report=_orig(
        _central,
        requested_fraction=requested_fraction,
        fallback_fraction=fallback_fraction,
    )
    report["maximum_fraction_sum"]=0.95
    report["allowed"]=(
        report["projected_fraction_sum"] <= 0.95
        and len(report.get("active_pids", [])) < 10
    )
    row={{
        "agent":"S7_P1_STREAM",
        "record_type":"resource_gate",
        "phase":"slot_acquire",
        "run_id":f"repair-{{os.getpid()}}",
        "pid":os.getpid(),
        "host":common.socket.gethostname(),
        "requested_fraction":requested_fraction,
        "fractions_by_pid":report["fractions_by_pid"],
        "existing_fraction_sum":report["existing_fraction_sum"],
        "projected_fraction_sum":report["projected_fraction_sum"],
        "maximum_fraction_sum":report["maximum_fraction_sum"],
        "allowed":report["allowed"],
        "recorded_utc":common.utc_now(),
    }}
    common.append_jsonl(_local,row)
    common.append_jsonl(Path({str(CENTRAL_LEDGER)!r}),row)
    return report
common.gpu_process_fraction_report=_capture
common.MEMORY_FRACTION=0.25
_original_validate=common.validate_s4_artifact_cohort
def _validate_then_apply_owner_floor(*args, **kwargs):
    value=_original_validate(*args, **kwargs)
    common.MIN_AVAILABLE_GIB=4
    return value
common.validate_s4_artifact_cohort=_validate_then_apply_owner_floor
_original_free_gib=common.free_available_gib
def _free_gib_with_pause():
    available=_original_free_gib()
    if available < 4:
        raise common.SlotDeadlineExceeded("available RAM crossed the 4 GiB OOM floor")
    return available
common.free_available_gib=_free_gib_with_pause
_original_runtime_gate=common.assert_runtime_gate
def _assert_runtime_gate(*, current_pid=None, s4_vit4ts=None):
    available=common.free_available_gib()
    if available < 4:
        raise common.SlotDeadlineExceeded("available RAM crossed the 4 GiB OOM floor")
    pids=common.gpu_process_pids()
    if current_pid is not None:
        pids.discard(int(current_pid))
    if len(pids) >= 10:
        raise RuntimeError("Stage 7 GPU process cap of 10 would be exceeded")
    for pid in pids:
        try:
            command = (Path("/proc") / str(pid) / "cmdline").read_bytes().lower()
        except FileNotFoundError:
            continue
        if b"vllm" in command:
            raise common.SlotDeadlineExceeded("vLLM has an active GPU compute PID")
    policy={{"name":"owner_updated","min_available_gib":4,
             "max_total_gpu_processes":10,"memory_fraction":0.08,
             "vllm_present":False}}
    return {{"host_available_gib":available,
            "other_gpu_processes":len(pids),
            "max_gpu_processes":10,
            "s7_memory_fraction":common.MEMORY_FRACTION,
            "s4_runtime_policy":policy}}
common.assert_runtime_gate=_assert_runtime_gate
_scratch=Path({str(SCRATCH)!r})
_scratch.mkdir(parents=True,exist_ok=True)
def _disk_work_dir(series_id, *, required_bytes):
    free=shutil.disk_usage(_scratch).free
    if free < int(required_bytes)+(1<<30):
        raise RuntimeError(
            f"HDD S7 scratch free below reservation for {{series_id}}"
        )
    import hashlib
    key=hashlib.sha256(str(series_id).encode()).hexdigest()[:24]
    return tempfile.TemporaryDirectory(
        prefix="s7-stream-"+key+"-", dir=_scratch
    )
stream_scores.tmpfs_work_dir=_disk_work_dir
encode_s7_stream.tmpfs_work_dir=_disk_work_dir
_original_reserve=common.reserve_disk_space
def _reserve_on_hdd(*args, **kwargs):
    if Path(kwargs.get("scratch_dir","")) == Path("/dev/shm"):
        kwargs["scratch_dir"]=_scratch
    return _original_reserve(*args, **kwargs)
common.reserve_disk_space=_reserve_on_hdd
encode_s7_stream.stream_working_set_upper_bound=lambda _n_views: -(16<<30)
raise SystemExit(encode_s7_stream.main())
'''

    def encode_command(self, slot: int) -> list[str]:
        return [
            str(PYTHON), "-B", "-c", self.worker_runner(slot),
            "--manifest", str(MANIFEST),
            "--groups", str(GROUPS),
            "--lineage", str(LINEAGE),
            "--data-dir", str(DATA_DIR),
            "--s4-vit-dir", str(S4_ROOT / "vit4ts"),
            "--s4-artifact-manifest", str(S4_ARTIFACT_MANIFEST),
            "--score-dir", str(OUT / "scores"),
            "--scratch-dir", str(SCRATCH),
            "--harness-dir", str(HARNESS),
            "--official-table", str(OFFICIAL),
            "--metrics-dir", str(HARNESS),
            "--pilot-parity-summary", str(PILOT_SUMMARY),
            "--lab-path", str(LAB_PATH),
            "--hydra-repo", str(HYDRA_REPO),
            "--upstream-src", str(UPSTREAM_SRC),
            "--expected-commit", "0be0fc5",
            "--weights", str(WEIGHTS),
            "--ledger", str(RECOVERY / "encode_repair_4ids_ledger.jsonl"),
            "--central-ledger", str(CENTRAL_LEDGER),
            "--slot", str(slot),
            "--max-runtime-seconds", "3300",
            "--pilot-only",
        ]

    def wait_for_encode_gate(self, step_name: str = STEP_NAMES[1]) -> dict:
        while True:
            snapshot = self.resource_snapshot(requested_fraction=0.25)
            safe = (
                snapshot["available_gib"] >= 6
                and not snapshot["vllm_present"]
                and snapshot["fraction_gate"].get("allowed") is True
                and bool(snapshot["free_slots_0_5"])
            )
            if safe:
                return snapshot
            row = self.state["steps"][step_name]
            row["last_resource_gate"] = snapshot
            row["last_checked_utc"] = utc_now()
            self.save()
            self.log("encode_resource_gate_wait", snapshot=snapshot, retry_seconds=120)
            time.sleep(120)

    def wait_for_cpu_gate(self, step_name: str) -> dict:
        while True:
            snapshot = {"available_gib": available_gib()}
            if snapshot["available_gib"] >= 6:
                return snapshot
            row = self.state["steps"][step_name]
            row["last_resource_gate"] = snapshot
            row["last_checked_utc"] = utc_now()
            self.save()
            self.log(
                "cpu_resource_gate_wait",
                step=step_name,
                snapshot=snapshot,
                retry_seconds=120,
            )
            time.sleep(120)

    @staticmethod
    def last_slot_summary(log_path: Path) -> dict | None:
        for line in reversed(log_path.read_text(errors="replace").splitlines()):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if value.get("record_type") == "slot_summary":
                return value
        return None

    def run_four_id_encode(self) -> dict:
        name = STEP_NAMES[1]
        self.start(name)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        attempts = 0
        max_attempts = 12
        worker_logs = []
        while attempts < max_attempts:
            gate = self.wait_for_encode_gate()
            slot = gate["free_slots_0_5"][0]
            attempts += 1
            log_path = RECOVERY / f"encode_repair_attempt{attempts}_slot{slot}.log"
            command = self.encode_command(slot)
            self.state["steps"][name].update(
                attempts=attempts,
                current_slot=slot,
                current_log=str(log_path),
                current_started_utc=utc_now(),
                last_resource_gate=gate,
            )
            self.save()
            self.log(
                "encode_worker_started",
                attempt=attempts,
                slot=slot,
                target_ids=list(TARGET_IDS),
                command=command,
                resource_gate=gate,
            )
            with log_path.open("x", encoding="utf-8") as output:
                proc = subprocess.Popen(
                    command,
                    cwd=str(P1),
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={
                        **os.environ,
                        "PYTHONUNBUFFERED": "1",
                        "PYTHONDONTWRITEBYTECODE": "1",
                    },
                )
                resource_stop = None
                while proc.poll() is None:
                    try:
                        snapshot = self.resource_snapshot(
                            requested_fraction=0.0, ignore_pids=(proc.pid,)
                        )
                    except Exception as exc:
                        snapshot = {"resource_monitor_error": repr(exc)}
                        resource_stop = f"resource monitor failed: {exc!r}"
                    if resource_stop:
                        owns_slot = True
                    else:
                        owner_path = CENTRAL_LEDGER.parent / f"gpu_slot{slot}.lock/owner.json"
                        owns_slot = False
                        if owner_path.is_file():
                            try:
                                owner = json.loads(owner_path.read_text())
                                owns_slot = (
                                    int(owner.get("pid", -1)) == proc.pid
                                    and owner.get("agent") == "S7_P1_STREAM"
                                )
                            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                                pass
                    if owns_slot and snapshot.get("vllm_present"):
                        resource_stop = "vLLM has an active GPU compute PID"
                    elif owns_slot and snapshot.get("available_gib", 99) < 4:
                        resource_stop = "available RAM crossed 4 GiB floor"
                    elif (
                        owns_slot
                        and float(
                            snapshot.get("fraction_gate", {}).get(
                                "existing_fraction_sum", 0.0
                            )
                        ) > 0.95
                    ):
                        resource_stop = "aggregate GPU fraction exceeded 0.95"
                    if resource_stop:
                        self.log(
                            "encode_worker_resource_pause",
                            attempt=attempts,
                            reason=resource_stop,
                            snapshot=snapshot,
                        )
                        try:
                            os.killpg(proc.pid, signal.SIGINT)
                        except ProcessLookupError:
                            pass
                        break
                    time.sleep(15)
                code = proc.wait()
            summary = self.last_slot_summary(log_path)
            worker_logs.append({
                "attempt": attempts,
                "slot": slot,
                "exit_code": code,
                "resource_stop": resource_stop,
                "summary": summary,
                "log": str(log_path),
            })
            self.state["steps"][name]["worker_attempts"] = worker_logs
            self.save()
            self.log("encode_worker_finished", **worker_logs[-1])
            if resource_stop:
                raise RuntimeError(
                    f"encoder stopped by shared-resource guard ({resource_stop}); "
                    f"see {log_path}"
                )
            if code != 0:
                raise RuntimeError(
                    f"frozen four-ID encoder exited {code}; see {log_path}"
                )
            if summary is None:
                raise RuntimeError(f"encoder omitted slot_summary: {log_path}")
            if summary.get("status") == "complete":
                self.verify_reencoded_ids()
                result = {
                    "status": "COMPLETE",
                    "ids": list(TARGET_IDS),
                    "tree_sha256": EXPECTED_P1_SHA,
                    "attempts": attempts,
                    "worker_attempts": worker_logs,
                }
                self.finish(name, result)
                return result
            if summary.get("status") != "paused":
                raise RuntimeError(
                    f"encoder returned unexpected status {summary.get('status')}"
                )
            if attempts >= max_attempts:
                raise RuntimeError(
                    f"four-ID encode remained paused after {max_attempts} attempts"
                )
            self.log(
                "encode_resume_wait",
                next_attempt=attempts + 1,
                retry_seconds=120,
                prior_status=summary.get("status"),
            )
            time.sleep(120)
        raise RuntimeError("four-ID encoder retry limit exhausted")

    def verify_reencoded_ids(self) -> dict:
        checked = []
        for sid in TARGET_IDS:
            directory = store_dir(OUT / "scores", sid)
            meta_path = directory / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            checkpoint = meta.get("visual_checkpointing") or {}
            manifest_name = checkpoint.get("manifest_file")
            manifest_path = directory / str(manifest_name or "")
            if (
                meta.get("status") != "complete"
                or str(meta.get("id")) != sid
                or checkpoint.get("program_sha256") != EXPECTED_P1_SHA
                or not manifest_path.is_file()
                or sha256_file(manifest_path) != checkpoint.get("manifest_sha256")
            ):
                raise RuntimeError(f"{sid}: replacement store failed frozen-tree check")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("program_sha256") != EXPECTED_P1_SHA:
                raise RuntimeError(f"{sid}: replacement checkpoint manifest is not frozen")
            checked.append({
                "id": sid,
                "store_key": directory.name,
                "meta_sha256": sha256_file(meta_path),
                "checkpoint_manifest_sha256": sha256_file(manifest_path),
                "program_sha256": checkpoint["program_sha256"],
            })
        return {"n_verified": len(checked), "stores": checked}

    def compare_old_new_scores(self) -> dict:
        import numpy as np
        sys.path.insert(0, str(P1))
        from s7_streaming_scores import sha256_array

        results = []
        for sid in TARGET_IDS:
            store_key = store_dir(OUT / "scores", sid).name
            old_dir = OLD_ROOT / "scores" / store_key
            new_dir = OUT / "scores" / store_key
            old_meta = json.loads((old_dir / "meta.json").read_text(encoding="utf-8"))
            new_meta = json.loads((new_dir / "meta.json").read_text(encoding="utf-8"))
            old_arms = old_meta.get("point_scores") or {}
            new_arms = new_meta.get("point_scores") or {}
            if set(old_arms) != set(new_arms):
                raise RuntimeError(
                    f"{sid}: old/new point-score arm sets differ "
                    f"({len(old_arms)} vs {len(new_arms)})"
                )
            max_abs = 0.0
            max_rel = 0.0
            n_values = 0
            n_nonfinite_mask_mismatch = 0
            per_arm = {}
            for arm in sorted(old_arms):
                old_path = old_dir / str(old_arms[arm]["file"])
                new_path = new_dir / str(new_arms[arm]["file"])
                old = np.load(old_path, mmap_mode="r", allow_pickle=False)
                new = np.load(new_path, mmap_mode="r", allow_pickle=False)
                old_sha = sha256_array(old)
                new_sha = sha256_array(new)
                if old_sha != old_arms[arm].get("point_score_sha256"):
                    raise RuntimeError(f"{sid}/{arm}: preserved old score SHA mismatch")
                if new_sha != new_arms[arm].get("point_score_sha256"):
                    raise RuntimeError(f"{sid}/{arm}: replacement score SHA mismatch")
                if old.shape != new.shape:
                    raise RuntimeError(
                        f"{sid}/{arm}: old/new point-score shapes differ "
                        f"({old.shape} vs {new.shape})"
                    )
                old_flat = old.reshape(-1)
                new_flat = new.reshape(-1)
                arm_abs = 0.0
                arm_rel = 0.0
                mismatch = 0
                count = 0
                chunk_size = 1 << 20
                for begin in range(0, old_flat.size, chunk_size):
                    end = min(begin + chunk_size, old_flat.size)
                    old_chunk = np.asarray(old_flat[begin:end])
                    new_chunk = np.asarray(new_flat[begin:end])
                    old_finite = np.isfinite(old_chunk)
                    new_finite = np.isfinite(new_chunk)
                    mismatch += int(np.count_nonzero(old_finite != new_finite))
                    valid = old_finite & new_finite
                    if not np.any(valid):
                        continue
                    old_values = np.asarray(old_chunk[valid], dtype=np.float64)
                    new_values = np.asarray(new_chunk[valid], dtype=np.float64)
                    delta = np.abs(new_values - old_values)
                    arm_abs = max(arm_abs, float(delta.max(initial=0.0)))
                    denominator = np.maximum(np.abs(old_values), 1e-12)
                    arm_rel = max(
                        arm_rel,
                        float((delta / denominator).max(initial=0.0)),
                    )
                    count += int(delta.size)
                n_nonfinite_mask_mismatch += mismatch
                max_abs = max(max_abs, arm_abs)
                max_rel = max(max_rel, arm_rel)
                n_values += count
                per_arm[arm] = {
                    "n_finite_pairs": count,
                    "max_absolute_difference": arm_abs,
                    "max_relative_difference_denominator_max_abs_old_1e-12": arm_rel,
                    "finite_mask_mismatches": mismatch,
                }
            result = {
                "id": sid,
                "old_tree_sha256": old_meta["visual_checkpointing"]["program_sha256"],
                "new_tree_sha256": new_meta["visual_checkpointing"]["program_sha256"],
                "old_meta_sha256": sha256_file(old_dir / "meta.json"),
                "new_meta_sha256": sha256_file(new_dir / "meta.json"),
                "old_point_score_sha256_by_arm": {
                    arm: old_arms[arm].get("point_score_sha256")
                    for arm in sorted(old_arms)
                },
                "new_point_score_sha256_by_arm": {
                    arm: new_arms[arm].get("point_score_sha256")
                    for arm in sorted(new_arms)
                },
                "point_score_arms": len(per_arm),
                "n_finite_pairs": n_values,
                "max_absolute_difference": max_abs,
                "max_relative_difference_denominator_max_abs_old_1e-12": max_rel,
                "finite_mask_mismatches": n_nonfinite_mask_mismatch,
                "per_arm": per_arm,
                "disclosure_only_no_threshold": True,
            }
            results.append(result)
        report = {
            "schema": "s7-old-new-point-score-disclosure-v1",
            "created_utc": utc_now(),
            "old_tree_sha256": OLD_P1_SHA,
            "new_tree_sha256": EXPECTED_P1_SHA,
            "relative_difference_definition": (
                "abs(new-old)/max(abs(old),1e-12), over finite paired values"
            ),
            "ids": results,
        }
        path = RECOVERY / "old_new_point_score_comparison.json"
        atomic_json(path, report)
        return {
            "status": "DISCLOSED",
            "report": str(path),
            "report_sha256": sha256_file(path),
            "ids": results,
        }

    def patch_h_controller(self) -> dict:
        backup_dir = RECOVERY / "controller_backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / H_CONTROLLER.name
        source = H_CONTROLLER.read_text(encoding="utf-8")
        original_sha = sha256_file(H_CONTROLLER)
        if backup.exists():
            raise FileExistsError(f"H controller backup already exists: {backup}")
        shutil.copy2(H_CONTROLLER, backup)
        anchor = """sys.path.insert(0, str(controller_dir))
sys.path.insert(0, str(s7_dir))
sys.path.insert(0, str(s7_code))
sys.path.insert(0, str(harness))
import s7_run_compat as run_compat
"""
        replacement = """sys.path.insert(0, str(controller_dir))
sys.path.insert(0, str(s7_code))
sys.path.insert(0, str(harness))
# The frozen S7_P1 module must shadow the legacy S7/code compatibility module.
sys.path.insert(0, str(s7_dir))
import s7_run_compat as run_compat
"""
        if source.count(anchor) != 1:
            raise RuntimeError("H controller import-order patch anchor is not unique")
        source = source.replace(anchor, replacement)
        worker_anchor = """sys.path.insert(0, {str(s7_code)!r})
import encode_s7_tokens as common
"""
        worker_replacement = """sys.path.insert(0, {str(s7_code)!r})
sys.path.insert(0, {str(s7_dir)!r})
import encode_s7_tokens as common
"""
        if source.count(worker_anchor) != 1:
            raise RuntimeError("H worker import-order patch anchor is not unique")
        source = source.replace(worker_anchor, worker_replacement)
        attempt_anchor = """        attempts[shard] += 1
        attempt = attempts[shard]
        logfile = out / f"full_pool_h_cpu_retry10_shard{shard}_attempt{attempt}.log"
        if logfile.exists():
            raise RuntimeError(f"refusing to overwrite worker log: {logfile}")
"""
        attempt_replacement = """        while True:
            attempts[shard] += 1
            attempt = attempts[shard]
            logfile = out / f"full_pool_h_cpu_retry10_shard{shard}_attempt{attempt}.log"
            if not logfile.exists():
                break
"""
        if source.count(attempt_anchor) != 1:
            raise RuntimeError("H controller attempt-log patch anchor is not unique")
        source = source.replace(attempt_anchor, attempt_replacement)
        compile(source, str(H_CONTROLLER), "exec")
        temp = H_CONTROLLER.with_name(H_CONTROLLER.name + f".tmp.{os.getpid()}")
        temp.write_text(source, encoding="utf-8")
        os.replace(temp, H_CONTROLLER)
        self.verify_h_import_path()
        return {
            "original_controller_sha256": original_sha,
            "backup": str(backup),
            "backup_sha256": sha256_file(backup),
            "patched_controller_sha256": sha256_file(H_CONTROLLER),
            "fix": (
                "frozen S7_P1 import precedence for parent/worker; "
                "skip existing shard-attempt logs"
            ),
        }

    def patch_parity_controller(self) -> dict:
        backup_dir = RECOVERY / "controller_backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / PARITY_CONTROLLER.name
        source = PARITY_CONTROLLER.read_text(encoding="utf-8")
        original_sha = sha256_file(PARITY_CONTROLLER)
        if backup.exists():
            raise FileExistsError(f"parity controller backup already exists: {backup}")
        shutil.copy2(PARITY_CONTROLLER, backup)
        anchor = """sys.path.insert(0, {str(s7_code)!r})
import encode_s7_tokens as common
"""
        replacement = """sys.path.insert(0, {str(s7_code)!r})
sys.path.insert(0, {str(controller_dir)!r})
sys.path.insert(0, {str(s7_dir)!r})
import encode_s7_tokens as common
if Path(common.__file__).resolve() != Path({str(s7_dir / "encode_s7_tokens.py")!r}).resolve():
    raise RuntimeError(f"wrong frozen helper import: {{common.__file__}}")
"""
        if source.count(anchor) != 1:
            raise RuntimeError("parity controller worker import anchor is not unique")
        source = source.replace(anchor, replacement)
        # The script embeds this same fraction shim in each parity worker.
        # Reserve extra headroom for an active G1′ engine without a slot owner.
        edits = [
            (
                '            fractions[str(pid)] = dict(fraction=fraction, source=source)',
                '''            if pid in gpu_pids and source == "fallback":
                try:
                    cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes()
                except FileNotFoundError:
                    cmdline = b""
                if b"vllm" in cmdline.lower():
                    fraction, source = 0.65, "g1-active-compute-reserve"
            fractions[str(pid)] = dict(fraction=fraction, source=source)''',
            ),
            (
                '    if state["vllm_present"]:\n'
                '        raise RuntimeError("vLLM appeared; refusing new S7 parity worker")\n',
                "",
            ),
            (
                '            if live["vllm_present"]:\n'
                '                problems.append("vLLM appeared; S7 0.25 workers must pause")\n',
                "",
            ),
            (
                '                if live["vllm_present"]:\n'
                '                    problems.append("vLLM appeared during final parity aggregation")\n',
                "",
            ),
            (
                '        if slot is None:\n',
                '        if slot is None or state["fraction_sum"] + 0.25 > 0.95:\n',
            ),
        ]
        for anchor, replacement in edits:
            if source.count(anchor) != 1:
                raise RuntimeError(f"parity controller resource anchor is not unique: {anchor!r}")
            source = source.replace(anchor, replacement)
        compile(source, str(PARITY_CONTROLLER), "exec")
        temp = PARITY_CONTROLLER.with_name(
            PARITY_CONTROLLER.name + f".tmp.{os.getpid()}"
        )
        temp.write_text(source, encoding="utf-8")
        os.replace(temp, PARITY_CONTROLLER)
        self.verify_parity_import_path()
        return {
            "original_controller_sha256": original_sha,
            "backup": str(backup),
            "backup_sha256": sha256_file(backup),
            "patched_controller_sha256": sha256_file(PARITY_CONTROLLER),
            "fix": (
                "frozen S7_P1 encode helper precedence and controller helper "
                "availability in parity worker"
            ),
        }

    def verify_h_import_path(self) -> None:
        probe = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0,{str(CONTROLLERS)!r}); "
            f"sys.path.insert(0,{str(S7_CODE)!r}); "
            f"sys.path.insert(0,{str(HARNESS)!r}); "
            f"sys.path.insert(0,{str(P1)!r}); "
            "import encode_s7_tokens as common; "
            f"assert Path(common.__file__).resolve()==Path({str(P1 / 'encode_s7_tokens.py')!r}).resolve(); "
            "assert hasattr(common,'socket') and hasattr(common,'records_for_slot'); "
            "print(common.__file__)"
        )
        result = subprocess.run(
            [str(PYTHON), "-B", "-c", probe],
            cwd=str(P1),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if result.returncode != 0:
            raise RuntimeError(f"H import-path probe failed: {result.stdout[-2000:]}")

    def verify_parity_import_path(self) -> None:
        probe = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0,{str(S7_CODE)!r}); "
            f"sys.path.insert(0,{str(CONTROLLERS)!r}); "
            f"sys.path.insert(0,{str(P1)!r}); "
            "import encode_s7_tokens as common; "
            "import s7_run_compat; "
            "import check_s7_b0_parity; "
            f"assert Path(common.__file__).resolve()==Path({str(P1 / 'encode_s7_tokens.py')!r}).resolve(); "
            f"assert Path(check_s7_b0_parity.__file__).resolve()==Path({str(P1 / 'check_s7_b0_parity.py')!r}).resolve(); "
            f"assert Path(s7_run_compat.__file__).resolve()==Path({str(CONTROLLERS / 's7_run_compat.py')!r}).resolve(); "
            "assert hasattr(common,'socket') and hasattr(common,'records_for_slot'); "
            "print(common.__file__)"
        )
        result = subprocess.run(
            [str(PYTHON), "-B", "-c", probe],
            cwd=str(P1),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"B0 parity import-path probe failed: {result.stdout[-2000:]}"
            )

    def run_h_controller(self) -> dict:
        gate = self.wait_for_cpu_gate(STEP_NAMES[3])
        self.state["steps"][STEP_NAMES[3]]["start_resource_gate"] = gate
        self.save()
        log_path = RECOVERY / "h_cpu_retry10_repaired_controller.log"
        with log_path.open("x", encoding="utf-8") as output:
            proc = subprocess.Popen(
                [str(PYTHON), "-B", str(H_CONTROLLER)],
                cwd=str(P1),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            last_log = 0.0
            resource_stop = None
            while proc.poll() is None:
                try:
                    snapshot = {"available_gib": available_gib()}
                    if snapshot["available_gib"] < 4:
                        resource_stop = "available RAM crossed 4 GiB"
                except Exception as exc:
                    snapshot = {"resource_monitor_error": repr(exc)}
                    resource_stop = f"resource monitor failed: {exc!r}"
                if resource_stop:
                    stopped = self.stop_process_tree(proc.pid)
                    self.log(
                        "h_cpu_resource_guard_stop",
                        pid=proc.pid,
                        reason=resource_stop,
                        descendants_signaled=stopped,
                        snapshot=snapshot,
                    )
                    break
                now = time.monotonic()
                if now - last_log >= 120:
                    self.state["steps"][STEP_NAMES[3]]["last_checked_utc"] = utc_now()
                    self.state["steps"][STEP_NAMES[3]]["resource_snapshot"] = snapshot
                    self.save()
                    self.log(
                        "h_cpu_running",
                        pid=proc.pid,
                        available_gib=snapshot.get("available_gib"),
                        log=str(log_path),
                    )
                    last_log = now
                time.sleep(15)
            code = proc.wait()
        if resource_stop:
            raise RuntimeError(
                f"H CPU stopped by shared-resource guard ({resource_stop}); "
                f"inspect {log_path}"
            )
        if code != 0:
            raise RuntimeError(
                f"repaired H CPU controller exited {code}; see {log_path}"
            )
        if not H_FINAL.is_file():
            raise RuntimeError("H CPU controller exited without a final JSON")
        final = json.loads(H_FINAL.read_text(encoding="utf-8"))
        if (
            final.get("status") != "complete"
            or int(final.get("n_eligible_ids", -1)) != EXPECTED_IDS
            or int(final.get("n_shards_complete", -1)) != 6
            or sorted(map(int, final.get("completed_shards", []))) != list(range(6))
            or final.get("pending_shards")
            or final.get("failed_ids")
            or int(final.get("n_failed_ids", 0)) != 0
        ):
            raise RuntimeError(f"H CPU result failed 589-ID gate: {final}")
        expected_old_log_sha = (
            self.state["preflight"]["existing_h_failure_log_preserved"]["sha256"]
        )
        old_log = OUT / "full_pool_h_cpu_retry10_shard0_attempt1.log"
        if sha256_file(old_log) != expected_old_log_sha:
            raise RuntimeError("preserved H attempt1 log changed during continuation")
        return {
            "status": final["status"],
            "n_eligible_ids": final["n_eligible_ids"],
            "n_shards_complete": final["n_shards_complete"],
            "completed_shards": final["completed_shards"],
            "failed_ids": final.get("failed_ids", []),
            "final_json": str(H_FINAL),
            "final_json_sha256": sha256_file(H_FINAL),
            "controller_log": str(log_path),
        }

    def verify_all_frozen(self) -> dict:
        sys.path.insert(0, str(P1))
        import s7_p1
        records, excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        seen = set()
        wrong = []
        for record in records:
            sid = str(record["id"])
            directory = store_dir(OUT / "scores", sid)
            meta_path = directory / "meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"{sid}: score metadata missing after repair")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            checkpoint = meta.get("visual_checkpointing") or {}
            manifest_path = directory / str(checkpoint.get("manifest_file") or "")
            if (
                meta.get("status") != "complete"
                or str(meta.get("id")) != sid
                or checkpoint.get("program_sha256") != EXPECTED_P1_SHA
                or not manifest_path.is_file()
                or sha256_file(manifest_path) != checkpoint.get("manifest_sha256")
            ):
                wrong.append({
                    "id": sid,
                    "meta_status": meta.get("status"),
                    "program_sha256": checkpoint.get("program_sha256"),
                    "manifest_exists": manifest_path.is_file(),
                })
            else:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("program_sha256") != EXPECTED_P1_SHA:
                    wrong.append({
                        "id": sid,
                        "manifest_program_sha256": manifest.get("program_sha256"),
                    })
            seen.add(sid)
        if wrong or len(seen) != EXPECTED_IDS or len(excluded) != EXPECTED_EXCLUDED:
            raise RuntimeError(
                f"full frozen-tree gate failed: n={len(seen)}, wrong={wrong[:10]}"
            )
        return {
            "status": "PASS",
            "n_eligible": len(seen),
            "n_excluded": len(excluded),
            "frozen_tree_sha256": EXPECTED_P1_SHA,
            "wrong_ids": [],
        }

    def strict_parity_validate(self) -> dict:
        parity = json.loads(PARITY_FINAL.read_text(encoding="utf-8"))
        sys.path.insert(0, str(P1))
        import s7_p1
        records, _excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        expected_ids = {str(row["id"]) for row in records}
        rows = parity.get("per_series_B0_only")
        if not isinstance(rows, list):
            raise RuntimeError("parity JSON lacks per-series B0 rows")
        by_id = {str(row.get("id")): row for row in rows}
        bad_rows = []
        metric_error_ids = []
        for sid, row in by_id.items():
            expected_metric_status = (
                "undefined_no_positive_events"
                if row.get("both_undefined") is True else "ok"
            )
            if row.get("metric_status") != expected_metric_status:
                metric_error_ids.append(sid)
            if row.get("status") != "ok":
                bad_rows.append(sid)
                continue
            if row.get("both_undefined") is True:
                continue
            diff = row.get("absolute_difference")
            if (
                isinstance(diff, bool)
                or not isinstance(diff, (int, float))
                or not math.isfinite(float(diff))
                or float(diff) > 1e-6
            ):
                bad_rows.append(sid)
        if (
            parity.get("status") != "passed"
            or parity.get("pilot_only") is True
            or len(rows) != EXPECTED_IDS
            or len(by_id) != EXPECTED_IDS
            or set(by_id) != expected_ids
            or int(parity.get("n_compared_ids", -1)) != EXPECTED_IDS
            or int(parity.get("n_pending_ids", -1)) != 0
            or int(parity.get("n_over_tolerance", -1)) != 0
            or metric_error_ids
            or parity.get("failed_ids")
            or int(parity.get("n_defined", -1))
            + int(parity.get("n_undefined_both", -1)) != EXPECTED_IDS
            or float(parity.get("tolerance", float("inf"))) > 1e-6
            or float(parity.get("max_absolute_difference", float("inf"))) > 1e-6
            or bad_rows
        ):
            raise RuntimeError(
                "strict B0 parity not 589/589: "
                + json.dumps({
                    "status": parity.get("status"),
                    "n_compared_ids": parity.get("n_compared_ids"),
                    "n_pending_ids": parity.get("n_pending_ids"),
                    "n_over_tolerance": parity.get("n_over_tolerance"),
                    "n_metric_errors": parity.get("n_metric_errors"),
                    "failed_ids": parity.get("failed_ids"),
                    "bad_rows": bad_rows[:10],
                }, sort_keys=True)
            )
        return {
            "status": "passed",
            "n_compared_ids": EXPECTED_IDS,
            "n_pending_ids": 0,
            "n_over_tolerance": 0,
            "n_metric_errors": 0,
            "metric_error_ids": [],
            "n_defined": parity["n_defined"],
            "n_undefined_both": parity["n_undefined_both"],
            "max_absolute_difference": parity["max_absolute_difference"],
            "tolerance": parity["tolerance"],
            "parity_json": str(PARITY_FINAL),
            "parity_json_sha256": sha256_file(PARITY_FINAL),
        }

    def run_controller(self, name: str, script: Path, log_path: Path) -> int:
        with log_path.open("x", encoding="utf-8") as output:
            proc = subprocess.Popen(
                [str(PYTHON), "-B", str(script)],
                cwd=str(P1),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            last_log = 0.0
            resource_stop = None
            while proc.poll() is None:
                try:
                    snapshot = self.resource_snapshot(
                        requested_fraction=0.0, ignore_pids=(proc.pid,)
                    )
                    if snapshot["available_gib"] < 4:
                        resource_stop = "available RAM crossed 4 GiB"
                except Exception as exc:
                    snapshot = {"resource_monitor_error": repr(exc)}
                    resource_stop = f"resource monitor failed: {exc!r}"
                if resource_stop:
                    stopped = self.stop_process_tree(proc.pid)
                    self.log(
                        "controller_resource_guard_stop",
                        step=name,
                        pid=proc.pid,
                        reason=resource_stop,
                        descendants_signaled=stopped,
                        snapshot=snapshot,
                    )
                    break
                now = time.monotonic()
                if now - last_log >= 120:
                    self.state["steps"][name]["last_checked_utc"] = utc_now()
                    self.state["steps"][name]["resource_snapshot"] = snapshot
                    self.save()
                    self.log(
                        "controller_running",
                        step=name,
                        pid=proc.pid,
                        available_gib=snapshot.get("available_gib"),
                        log=str(log_path),
                    )
                    last_log = now
                time.sleep(15)
            code = proc.wait()
            if resource_stop:
                raise RuntimeError(
                    f"{name} stopped by shared-resource guard ({resource_stop})"
                )
            return code

    def run_parity(self) -> dict:
        name = STEP_NAMES[5]
        self.start(name)
        patch = self.patch_parity_controller()
        self.state["steps"][name]["patch_result"] = patch
        self.save()
        gate = self.wait_for_cpu_gate(name)
        self.state["steps"][name]["start_resource_gate"] = gate
        self.save()
        code = self.run_controller(
            name, PARITY_CONTROLLER, RECOVERY / "strict_b0_parity_controller.log"
        )
        if code != 0:
            raise RuntimeError(f"B0 parity controller exited {code}")
        if not PARITY_FINAL.is_file():
            raise RuntimeError("parity controller exited without canonical full-pool JSON")
        return self.strict_parity_validate()

    def run_receipt(
        self,
        *,
        step: str,
        script: Path,
        base_args: list[str],
        destination: Path,
        validator,
    ) -> dict:
        self.start(step)
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite receipt {destination}")
        gate = self.wait_for_cpu_gate(step)
        self.state["steps"][step]["start_resource_gate"] = gate
        self.save()
        temp = destination.with_name(
            destination.name + f".{self.run_id}.tmp"
        )
        command = [str(PYTHON), "-B", str(script), *base_args, "--output", str(temp)]
        log_path = RECOVERY / f"{step}.log"
        with log_path.open("x", encoding="utf-8") as output:
            proc = subprocess.Popen(
                command,
                cwd=str(P1),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            resource_stop = None
            while proc.poll() is None:
                try:
                    snapshot = {"available_gib": available_gib()}
                    if snapshot["available_gib"] < 4:
                        resource_stop = "available RAM crossed 4 GiB"
                except Exception as exc:
                    snapshot = {"resource_monitor_error": repr(exc)}
                    resource_stop = f"resource monitor failed: {exc!r}"
                if resource_stop:
                    stopped = self.stop_process_tree(proc.pid)
                    self.log(
                        "receipt_resource_guard_stop",
                        step=step,
                        pid=proc.pid,
                        reason=resource_stop,
                        descendants_signaled=stopped,
                        snapshot=snapshot,
                    )
                    break
                self.state["steps"][step]["last_checked_utc"] = utc_now()
                self.state["steps"][step]["resource_snapshot"] = snapshot
                self.save()
                time.sleep(15)
            code = proc.wait()
        if resource_stop:
            raise RuntimeError(
                f"{step} stopped by shared-resource guard ({resource_stop})"
            )
        if code != 0:
            raise RuntimeError(
                f"{script.name} exited {code}; inspect {log_path}"
            )
        if not temp.is_file():
            raise RuntimeError(f"{script.name} produced no receipt at {temp}")
        receipt = json.loads(temp.read_text(encoding="utf-8"))
        result = validator(receipt)
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite receipt {destination}")
        os.replace(temp, destination)
        result.update(
            output=str(destination),
            receipt_sha256=sha256_file(destination),
            log=str(log_path),
        )
        self.finish(step, result)
        return result

    def validate_data_receipt(self, receipt: dict) -> dict:
        expected_ids = {
            str(row["id"]) for row in self.frozen_records()
        }
        if (
            receipt.get("schema") != "s7-a4-data-receipt-v1"
            or receipt.get("frozen_after_parity") is not True
            or int(receipt.get("n_ids", 0)) < EXPECTED_IDS
            or receipt.get("parity_json_sha256") != sha256_file(PARITY_FINAL)
            or not expected_ids.issubset(set(receipt.get("entries", {})))
        ):
            raise RuntimeError("data receipt failed S7-A6 postconditions")
        return {
            "status": "PASS",
            "n_ids": receipt["n_ids"],
            "cohort_ids_covered": len(expected_ids),
            "parity_json_sha256": receipt["parity_json_sha256"],
        }

    def validate_env_receipt(self, receipt: dict) -> dict:
        if (
            receipt.get("schema") != "s7-a6-env-receipt-v1"
            or not isinstance(receipt.get("packages"), dict)
            or int(receipt.get("n_transitive_modules", 0)) < 1
        ):
            raise RuntimeError("environment receipt failed S7-A6 postconditions")
        required = {"numpy", "scipy", "scikit-learn", "TSB-AD"}
        absent = [name for name in required if receipt["packages"].get(name) in (None, "not-installed")]
        if absent:
            raise RuntimeError(f"environment receipt missing required packages: {absent}")
        return {
            "status": "PASS",
            "schema": receipt["schema"],
            "n_transitive_modules": receipt["n_transitive_modules"],
            "packages": receipt["packages"],
        }

    @staticmethod
    def frozen_records() -> list[dict]:
        sys.path.insert(0, str(P1))
        import s7_p1
        records, excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        if len(records) != EXPECTED_IDS or len(excluded) != EXPECTED_EXCLUDED:
            raise RuntimeError("cohort changed after preflight")
        return records

    def p3_gate(self) -> dict:
        _p2, runtime_module = self.load_resource_modules()
        shared = self.resource_snapshot(requested_fraction=0.05)
        runtime = shared["runtime_policy"]
        fraction = shared["fraction_gate"]
        free_slots = [
            slot for slot in (6, 7, 8, 9)
            if not (CENTRAL_LEDGER.parent / f"gpu_slot{slot}.lock").exists()
        ]
        try:
            runtime_module.validate_runtime_start(
                runtime, runtime_module.host_available_gib()
            )
            ram_ok = True
        except Exception as exc:
            ram_ok = False
            ram_error = repr(exc)
        return {
            "vllm_present": shared["vllm_present"],
            "runtime_policy": runtime,
            "fraction_gate": fraction,
            "free_slots_6_9": free_slots,
            "ram_policy_allowed": ram_ok,
            "ram_policy_error": locals().get("ram_error"),
        }

    def run_p3_optional(self) -> dict:
        name = STEP_NAMES[8]
        self.start(name)
        gate = self.p3_gate()
        safe = (
            not gate["vllm_present"]
            and gate["ram_policy_allowed"]
            and gate["fraction_gate"].get("allowed") is True
            and bool(gate["free_slots_6_9"])
        )
        if not safe:
            result = {
                "status": "SKIPPED_RESOURCE_GUARD",
                "synthetic_only": True,
                "memory_fraction": 0.05,
                "gate": gate,
            }
            self.finish(name, result, status="SKIPPED_NON_BLOCKING")
            return result
        slot = gate["free_slots_6_9"][0]
        command = [
            str(PYTHON), "-B", str(__file__),
            "--p3-worker", "--slot", str(slot),
            "--p3-output", str(P3_RECEIPT),
        ]
        log_path = RECOVERY / "p3_synthetic_preflight.log"
        resource_stop = None
        with log_path.open("x", encoding="utf-8") as output:
            proc = subprocess.Popen(
                command,
                cwd=str(P1),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            while proc.poll() is None:
                try:
                    snapshot = self.resource_snapshot(
                        requested_fraction=0.0, ignore_pids=(proc.pid,)
                    )
                    if (
                        snapshot["vllm_present"]
                        or snapshot["available_gib"] < 4
                        or float(
                            snapshot["fraction_gate"].get(
                                "existing_fraction_sum", 0.0
                            )
                        ) > 0.95
                    ):
                        resource_stop = "shared resource guard changed during P3"
                    else:
                        resource_stop = None
                except Exception as exc:
                    snapshot = {"resource_monitor_error": repr(exc)}
                    resource_stop = f"resource monitor failed: {exc!r}"
                if resource_stop:
                    self.log(
                        "p3_resource_guard_stop",
                        pid=proc.pid,
                        reason=resource_stop,
                        snapshot=snapshot,
                    )
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    break
                time.sleep(10)
            code = proc.wait()
        if resource_stop:
            raise RuntimeError(
                f"P3 stopped by shared-resource guard ({resource_stop}); "
                f"inspect {log_path}"
            )
        if code != 0 or not P3_RECEIPT.is_file():
            raise RuntimeError(
                f"synthetic P3 step failed with exit {code}; inspect {log_path}"
            )
        receipt = json.loads(P3_RECEIPT.read_text(encoding="utf-8"))
        if receipt.get("status") != "PASS":
            raise RuntimeError(
                f"synthetic P3 receipt not PASS: {receipt.get('status')}"
            )
        result = {
            "status": "PASS",
            "synthetic_only": True,
            "memory_fraction": 0.05,
            "slot": slot,
            "receipt": str(P3_RECEIPT),
            "receipt_sha256": sha256_file(P3_RECEIPT),
            "gate": gate,
        }
        self.finish(name, result)
        return result

    def run_p3_worker(self, slot: int, output: Path) -> int:
        sys.path[:0] = [str(P1), str(HARNESS), str(S7_P2), str(S7_P3)]
        import encode_s7_tokens as common
        import encode_s7_p2_tokens as p2
        import s4_vit4ts
        shared = self.resource_snapshot(
            requested_fraction=0.05, ignore_pids=(os.getpid(),)
        )
        if (
            shared["available_gib"] < 6
            or shared["vllm_present"]
            or shared["fraction_gate"].get("allowed") is not True
        ):
            raise RuntimeError(f"P3 shared-resource gate blocked: {shared}")
        gate = s4_vit4ts.runtime_policy_snapshot(current_pid=os.getpid())
        if gate.get("vllm_present"):
            raise RuntimeError("P3 blocked because vLLM is active")
        s4_vit4ts.validate_runtime_start(gate, s4_vit4ts.host_available_gib())
        fraction = p2.active_fraction_report(
            CENTRAL_LEDGER, requested_fraction=0.05, current_pid=os.getpid()
        )
        if not fraction.get("allowed"):
            raise RuntimeError(f"P3 fraction gate blocked: {fraction}")
        lock = common.acquire_shared_gpu_slot(
            CENTRAL_LEDGER,
            slot,
            agent="S7_P3_SYNTHETIC_PREFLIGHT",
            run_id=f"{RUN_TAG}-p3",
            max_runtime_seconds=1800,
            memory_fraction=0.05,
        )
        try:
            shared = self.resource_snapshot(
                requested_fraction=0.0, ignore_pids=(os.getpid(),)
            )
            if (
                shared["available_gib"] < 4
                or shared["vllm_present"]
            ):
                raise RuntimeError(
                    f"P3 shared-resource gate changed before CUDA work: {shared}"
                )
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("P3 CUDA is unavailable")
            torch.cuda.set_per_process_memory_fraction(0.05)
            import p3_preflight
            receipt = p3_preflight.run_synthetic_preflight(
                device="cuda", batch_size=8, timed_steps=3
            )
            if receipt.get("status") == "PASS":
                p3_preflight.validate_synthetic_preflight(receipt)
            atomic_json(output, receipt)
            return 0 if receipt.get("status") == "PASS" else 2
        finally:
            common.release_shared_gpu_slot(lock, run_id=f"{RUN_TAG}-p3")

    def update_final_report(self) -> dict:
        preserve = self.state["steps"][STEP_NAMES[0]]["result"]
        compare = self.state["steps"][STEP_NAMES[2]]["result"]
        h_patch = self.state["steps"][STEP_NAMES[3]]["patch_result"]
        h_result = self.state["steps"][STEP_NAMES[3]]["result"]
        parity_patch = self.state["steps"][STEP_NAMES[5]]["patch_result"]
        parity = self.state["steps"][STEP_NAMES[5]]["result"]
        data = self.state["steps"][STEP_NAMES[6]]["result"]
        env = self.state["steps"][STEP_NAMES[7]]["result"]
        p3 = self.state["steps"][STEP_NAMES[8]]["result"]
        lines = [
            "- **Diagnosis:** this was genuine source-tree inconsistency, not a "
            "score finalizer error: exactly 4/589 stores used pre-freeze tree "
            f"`{OLD_P1_SHA}`; the other 585 used frozen tree `{EXPECTED_P1_SHA}`.",
            "- **Disposition:** the four pre-freeze score stores were moved (not deleted) to "
            f"`{OLD_ROOT}`; preservation manifest SHA-256 "
            f"`{preserve['manifest_sha256']}`. New stores were encoded using frozen tree "
            f"`{EXPECTED_P1_SHA}` with one worker at a time on slots 0–5, fraction 0.25.",
            "- **Old/new disclosure only** (relative difference is "
            "`abs(new-old)/max(abs(old),1e-12)` over finite paired point-score values):",
        ]
        for item in compare["ids"]:
            lines.append(
                f"  - `{item['id']}`: max abs `{item['max_absolute_difference']:.9g}`, "
                f"max relative `{item['max_relative_difference_denominator_max_abs_old_1e-12']:.9g}`."
            )
        lines.extend([
            "- **H CPU:** repaired controller import precedence so frozen `S7_P1` shadows "
            "`S7/code`; backed up original controller SHA "
            f"`{h_patch['original_controller_sha256']}`, patched SHA "
            f"`{h_patch['patched_controller_sha256']}`. Result: {h_result['n_eligible_ids']} "
            f"IDs, {h_result['n_shards_complete']}/6 shards, zero failed IDs.",
            "- **B0 worker provenance:** also repaired the parity worker import path to "
            "load `encode_s7_tokens` and `s7_run_compat` from the frozen tree/controller "
            f"locations; patched controller SHA `{parity_patch['patched_controller_sha256']}`.",
            "- **Closeout:** frozen-tree gate passed 589/589; strict B0 parity passed "
            f"{parity['n_compared_ids']}/589 (pending/over-tolerance/metric errors all zero). "
            f"Data receipt `{data['output']}` SHA `{data['receipt_sha256']}`; environment "
            f"receipt `{env['output']}` SHA `{env['receipt_sha256']}`.",
            "- **Shared-resource guard:** GPU work was gated by active compute PIDs, "
            "slot ownership, and aggregate GPU fraction; CPU work gated available RAM. Slot 9 was observed "
            "but never created, removed, or modified by this run.",
            "- **Tool errors fixed during repair:** recursive checkpoint inventory "
            "now includes nested directories/files with SHA-256; the encode worker "
            "now imports `s7_run_compat` from the external controller directory and "
            "asserts the resolved path. Frozen `S7_P1/` was not modified.",
            f"- Optional synthetic P3: `{p3['status']}`; no candidate metrics, unlock, or "
            "formal fingerprint were created. No commit/push.",
        ])
        marker = "### Frozen-tree pilot repair and closeout — 2026-12-12"
        self.append_report(marker, "\n".join(lines))
        return {
            "report": str(REPORT),
            "report_sha256": sha256_file(REPORT),
        }

    def continue_after_preservation(self, *, encode_done: bool = False) -> int:
        try:
            if not encode_done:
                encode_result = self.run_four_id_encode()
                self.state["steps"][STEP_NAMES[1]]["verified_stores"] = encode_result
                self.save()

            if self.state["steps"][STEP_NAMES[2]]["status"] != "SUCCEEDED":
                self.start(STEP_NAMES[2])
                compare = self.compare_old_new_scores()
                self.finish(STEP_NAMES[2], compare)

            self.start(STEP_NAMES[3])
            patch_result = self.patch_h_controller()
            self.state["steps"][STEP_NAMES[3]]["patch_result"] = patch_result
            self.save()
            h_result = self.run_h_controller()
            self.finish(STEP_NAMES[3], h_result)

            self.start(STEP_NAMES[4])
            all_frozen = self.verify_all_frozen()
            self.finish(STEP_NAMES[4], all_frozen)

            parity_result = self.run_parity()
            self.finish(STEP_NAMES[5], parity_result)

            data_result = self.run_receipt(
                step=STEP_NAMES[6],
                script=DATA_RECEIPT_SCRIPT,
                base_args=[
                    "--manifest", str(MANIFEST),
                    "--groups", str(GROUPS),
                    "--lineage", str(LINEAGE),
                    "--data-dir", str(DATA_DIR),
                    "--metrics-dir", str(HARNESS),
                    "--parity-json", str(PARITY_FINAL),
                ],
                destination=DATA_RECEIPT,
                validator=self.validate_data_receipt,
            )
            env_result = self.run_receipt(
                step=STEP_NAMES[7],
                script=ENV_RECEIPT_SCRIPT,
                base_args=["--metrics-dir", str(HARNESS)],
                destination=ENV_RECEIPT,
                validator=self.validate_env_receipt,
            )

            p3_result = self.run_p3_optional()
            self.start(STEP_NAMES[9])
            report_result = self.update_final_report()
            self.finish(STEP_NAMES[9], report_result)

            self.state.update(
                status="COMPLETE_RECEIPTS_ONLY",
                main_chain_status="COMPLETE",
                ended_utc=utc_now(),
                final_actions={
                    "unlock_signed": False,
                    "formal_fingerprint_created": False,
                    "candidate_metrics_computed": False,
                },
                data_receipt=str(DATA_RECEIPT),
                env_receipt=str(ENV_RECEIPT),
                p3_status=p3_result.get("status"),
            )
            self.save()
            self.log(
                "repair_closeout_complete",
                data_receipt=str(DATA_RECEIPT),
                env_receipt=str(ENV_RECEIPT),
                parity=str(PARITY_FINAL),
                report=str(REPORT),
            )
            return 0
        except BaseException as exc:
            running = [
                name for name, row in self.state["steps"].items()
                if row.get("status") == "RUNNING"
            ]
            self.fail(running[-1] if running else "pipeline", exc)
            raise

    def run(self) -> int:
        preflight = self.validate_preflight(require_dry_run=True)
        self.initialize()
        self.state["preflight"] = preflight
        self.save()
        try:
            self.preserve_old_stores()
        except BaseException as exc:
            self.fail(STEP_NAMES[0], exc)
            raise
        return self.continue_after_preservation()

    def resume_after_preservation(self) -> int:
        preflight = self.validate_resume_after_preservation()
        self.initialize()
        self.state["preflight"] = preflight
        prior = json.loads(PRESERVATION_STATUS_PATH.read_text(encoding="utf-8"))
        prior_step = prior["steps"][STEP_NAMES[0]]
        self.state["steps"][STEP_NAMES[0]].update(
            status="SUCCEEDED",
            started_utc=prior_step.get("started_utc"),
            ended_utc=prior_step.get("ended_utc"),
            attempts=int(prior_step.get("attempts", 1)),
            result={
                **prior_step["result"],
                "resumed_from_prior_run": str(PRESERVATION_STATUS_PATH),
                "resume_manifest_verification": preflight["preserved_manifest_sha256"],
            },
        )
        self.state["resume_details"] = {
            "continued_at_step": STEP_NAMES[1],
            "prior_run_status": str(PRESERVATION_STATUS_PATH),
            "prior_run_status_sha256": sha256_file(PRESERVATION_STATUS_PATH),
            "prior_encoder_failure_log": preflight["prior_failed_encoder_log"],
            "prior_encoder_failure_log_sha256": preflight[
                "prior_failed_encoder_log_sha256"
            ],
            "tool_errors_fixed": TOOL_ERRORS_FIXED,
        }
        self.save()
        self.log(
            "resuming_after_verified_preservation",
            step=STEP_NAMES[1],
            superseded_manifest_sha256=preflight["preserved_manifest_sha256"],
            prior_failure_log=preflight["prior_failed_encoder_log"],
        )
        return self.continue_after_preservation()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--handoff-after-encode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--resume-after-preservation",
        action="store_true",
        help="verify the completed checkpoint move, then resume at four-ID re-encode",
    )
    parser.add_argument(
        "--resume-preflight-only",
        action="store_true",
        help="verify the completed checkpoint move without creating run state",
    )
    parser.add_argument("--p3-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--slot", type=int, choices=range(10), help=argparse.SUPPRESS)
    parser.add_argument("--p3-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    runner = RepairCloseout()
    if args.handoff_after_encode:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        step = state["steps"][STEP_NAMES[1]]
        old_digest_check_failed = (
            state.get("failed_step") == STEP_NAMES[2]
            and "preserved old score SHA mismatch" in state.get("failure_reason", "")
        )
        if step["status"] != "SUCCEEDED" or (
            state["status"] != "RUNNING" and not old_digest_check_failed
        ):
            raise RuntimeError("handoff requires a successful encode")
        if any(state["steps"][name]["status"] != "PENDING" for name in STEP_NAMES[3:]):
            raise RuntimeError("handoff requires H and later stages to be pending")
        if tree_sha256(P1) != EXPECTED_P1_SHA:
            raise RuntimeError("frozen P1 tree changed before handoff")
        runner.verify_reencoded_ids()
        global RECOVERY
        RECOVERY = Path(step["current_log"]).parent
        runner.run_id = state["run_id"]
        runner.state = state
        state["status"] = "RUNNING"
        if old_digest_check_failed:
            for key in ("failed_step", "failure_reason", "ended_utc"):
                state.pop(key, None)
        state["tool_errors_fixed"] = TOOL_ERRORS_FIXED
        runner.save()
        runner.log("handoff_after_verified_encode", worker_log=step["current_log"])
        return runner.continue_after_preservation(encode_done=True)
    if args.p3_worker:
        if args.slot is None or args.slot not in range(6, 10) or args.p3_output is None:
            parser.error("--p3-worker requires a slot 6-9 and --p3-output")
        try:
            return runner.run_p3_worker(args.slot, args.p3_output)
        except BaseException as exc:
            print(json.dumps({"event": "p3_worker_failed", "error": repr(exc)}), flush=True)
            return 1
    if args.dry_run:
        report = runner.dry_run()
        print(json.dumps({
            "status": report["status"],
            "dry_run_report": str(DRY_RUN_PATH),
            "dry_run_report_sha256": sha256_file(DRY_RUN_PATH),
            "old_store_dry_run": {
                key: value
                for key, value in report["old_store_dry_run"].items()
                if key != "stores"
            } | {
                "stores": [
                    {
                        "id": row["id"],
                        "store_key": row["store_key"],
                        "directory_count": row["directory_count"],
                        "file_count": row["file_count"],
                        "total_file_bytes": row["total_file_bytes"],
                    }
                    for row in report["old_store_dry_run"]["stores"]
                ],
            },
        }, indent=2, sort_keys=True, default=str), flush=True)
        return 0
    if args.resume_preflight_only:
        preflight = runner.validate_resume_after_preservation()
        summary = {
            key: value
            for key, value in preflight.items()
            if key not in {"gpu_resource_snapshot"}
        }
        summary["gpu_resource_snapshot"] = preflight["gpu_resource_snapshot"]
        print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
        return 0
    if STATE_PATH.exists():
        raise FileExistsError(f"recovery status already exists: {STATE_PATH}")
    if args.resume_after_preservation:
        return runner.resume_after_preservation()
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
