#!/usr/bin/env python3
"""Unattended S7 retry10e closeout: encode, H, strict B0, receipts, then stop.

This CPU-side supervisor observes the existing retry10e workflow; it does not
start duplicate H/parity jobs. It never invokes a Phase-1 candidate evaluator,
creates an unlock, or creates a formal-run fingerprint. The optional P3
benchmark is synthetic-only and runs after the required receipt chain.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

HOME = Path.home()
REPO = HOME / "core2612/S7_P3_preflight_20261211/research/core_synthesis_2026_12_02/stage7"
P1_WORK = HOME / "core2612/S7_P1_READINESS_20261210.t5r60v"
S7_P1 = P1_WORK / "research/core_synthesis_2026_12_02/stage7/agents/S7_P1"
HARNESS = P1_WORK / "research/core_synthesis_2026_12_02/stage4/harness"
S7_A4 = REPO / "agents/S7_A4"
S7_P3 = REPO / "agents/S7_P3"
S7_P2 = REPO / "agents/S7_P2"
CONTROLLERS = HOME / "core2612/S7/controllers/S7_A3_G1_PILOT025_20261210"
OUT = HOME / "core2612/S7/out/S7_A3_G1_PILOT025_20261210"
PYTHON = HOME / "vlm4ts_phase_r/venv/bin/python"
EXPECTED_P1_SHA = "08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a"
EXPECTED_IDS = 589
EXPECTED_EXCLUDED = 11
PILOT_JSON = OUT / "pilot_fixed_b0_parity.json"
MANIFEST = HOME / "core2612/S7/inputs/dev_series_v1.csv"
GROUPS = HOME / "core2612/S7/inputs/groups_v1.csv"
LINEAGE = HOME / "core2612/S7/inputs/p5_training_lineage_exclusion_v1.csv"
OFFICIAL = HOME / "core2612/S7/inputs/S4_BENCH_DEV_per_series_metrics.csv"
S4_ROOT = HOME / "core2612/S4_BENCH/out/dev_full_plus_rarity_v1"
S4_ARTIFACT_MANIFEST = S4_ROOT / "dev_core_v1/dev_core_manifest.json"
DATA_DIR = HOME / "core2612/S4_BENCH/data/series"
METRICS_DIR = HARNESS
LAB_PATH = HOME / "core2612/S4_MAIN/lab_remote/code/lab.py"
HYDRA_REPO = HOME / "core2612/S7/HYDRA_official"
SCORE_DIR = OUT / "scores"
CENTRAL_LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"

ENCODE_LEDGERS = tuple(
    OUT / f"full_pool_encode_{label}_ledger.jsonl"
    for label in ("retry9", "retry10b", "retry10c", "retry10d", "retry10e")
)
ENCODE_EVENTS = OUT / "full_pool_encode_retry10e_events_20261210.jsonl"
H_FINAL = OUT / "full_pool_h_cpu_retry10_final_20261210.json"
H_EVENTS = OUT / "full_pool_h_cpu_retry10_events_20261210.jsonl"
PARITY_FINAL = OUT / "full_pool_b0_parity_retry10_final_20261210.json"
PARITY_EVENTS = OUT / "full_pool_b0_parity_retry10_events_20261210.jsonl"
WORKFLOW_SCRIPT = CONTROLLERS / "run_full_pool_retry10e_workflow_20261211.py"
ENCODE_SCRIPT = CONTROLLERS / "full_pool_encode_retry10e_controller_20261211.py"
H_SCRIPT = CONTROLLERS / "full_pool_h_cpu_retry10_controller_20261211.py"
PARITY_SCRIPT = CONTROLLERS / "full_pool_b0_parity_retry10_controller_20261211.py"
DATA_RECEIPT_SCRIPT = S7_A4 / "freeze_s7_data_receipt.py"
ENV_RECEIPT_SCRIPT = S7_A4 / "freeze_s7_env_receipt.py"
P3_PREFLIGHT_SCRIPT = S7_P3 / "p3_preflight.py"
P3_PREREG = REPO / "PREREG_S7_P3.md"

DATA_RECEIPT = OUT / "s7_data_receipt_retry10e_20261211.json"
ENV_RECEIPT = OUT / "s7_env_receipt_retry10e_20261211.json"
P3_RECEIPT = OUT / "s7_p3_synthetic_preflight_retry10e_20261211.json"
DEFAULT_STATUS = OUT / "s7_unattended_closeout_retry10e_20261211.status.json"
DEFAULT_DRY_RUN = OUT / "s7_unattended_closeout_retry10e_20261211.dry-run.json"

STEP_NAMES = (
    "encode_589_and_checkpoint_integrity",
    "h_cpu_589",
    "b0_parity_589_strict",
    "a6_full_store_integrity",
    "freeze_data_receipt",
    "freeze_environment_receipt",
    "p3_synthetic_cuda_benchmark_optional",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def available_gib() -> float:
    values = {}
    with Path("/proc/meminfo").open() as stream:
        for line in stream:
            key, _, rest = line.partition(":")
            if key in {"MemAvailable", "MemTotal"}:
                values[key] = int(rest.split()[0])
    return values["MemAvailable"] / (1024 * 1024)


def proc_cmdline(pid: int) -> str:
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(
            b"\0", b" "
        ).decode(errors="replace")
    except OSError:
        return ""


def proc_alive(pid: int) -> bool:
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
        return stat[stat.rfind(")") + 2 :].split()[0] != "Z"
    except (OSError, IndexError):
        return False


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


def last_event(path: Path, record_type: str) -> dict | None:
    return next(
        (row for row in reversed(read_jsonl(path))
         if row.get("record_type") == record_type),
        None,
    )


class Closeout:
    def __init__(self, *, workflow_pid: int, status_path: Path, dry_run: bool):
        self.workflow_pid = int(workflow_pid)
        self.status_path = Path(status_path)
        self.dry_run = dry_run
        self.run_id = f"s7-closeout-retry10e-{uuid.uuid4().hex[:12]}"
        self.state: dict = {}

    def log(self, message: str, **fields) -> None:
        print(json.dumps(
            {"utc": utc_now(), "message": message, **fields},
            sort_keys=True,
            default=str,
        ), flush=True)

    def save_state(self) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        staged = self.status_path.with_name(
            self.status_path.name + f".tmp.{os.getpid()}"
        )
        staged.write_text(
            json.dumps(self.state, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(staged, self.status_path)

    def begin(self, name: str) -> None:
        step = self.state["steps"][name]
        if step["status"] == "SUCCEEDED":
            return
        step.update(status="RUNNING", started_utc=step.get("started_utc") or utc_now())
        step["attempts"] = int(step.get("attempts", 0)) + 1
        self.state["updated_utc"] = utc_now()
        self.save_state()
        self.log("step_started", step=name, attempt=step["attempts"])

    def finish(self, name: str, result: dict, *, status: str = "SUCCEEDED") -> None:
        self.state["steps"][name].update(
            status=status, ended_utc=utc_now(), result=result
        )
        self.state["updated_utc"] = utc_now()
        self.save_state()
        self.log("step_finished", step=name, status=status, result=result)

    def fail(self, name: str, exc: BaseException) -> None:
        self.state["steps"][name].update(
            status="FAILED", ended_utc=utc_now(),
            result={"error": repr(exc), "error_type": type(exc).__name__},
        )
        self.state.update(
            status="FAILED", failed_step=name, failure_reason=repr(exc),
            ended_utc=utc_now(), updated_utc=utc_now(),
        )
        self.save_state()
        self.log("pipeline_failed", step=name, reason=repr(exc))

    def initialize(self) -> None:
        self.state = {
            "schema": "s7-unattended-closeout-status-v1",
            "run_id": self.run_id,
            "status": "RUNNING",
            "started_utc": utc_now(),
            "updated_utc": utc_now(),
            "workflow_pid": self.workflow_pid,
            "workflow_script": str(WORKFLOW_SCRIPT),
            "frozen_s7_p1_sha256_expected": EXPECTED_P1_SHA,
            "steps": {
                name: {
                    "status": "PENDING",
                    "started_utc": None,
                    "ended_utc": None,
                    "attempts": 0,
                    "result": None,
                }
                for name in STEP_NAMES
            },
            "forbidden_actions": [
                "sign_or_create_unlock",
                "create_formal_run_fingerprint",
                "compute_candidate_metrics",
            ],
            "receipts": {
                "data": str(DATA_RECEIPT),
                "environment": str(ENV_RECEIPT),
            },
        }
        self.save_state()

    def update_wait(self, name: str, detail: str) -> None:
        step = self.state["steps"][name]
        step["last_checked_utc"] = utc_now()
        step["wait_detail"] = detail
        self.state["updated_utc"] = utc_now()
        self.save_state()

    def wait_for_ram(self, *, start_floor_gib: float = 6.0) -> None:
        while available_gib() < start_floor_gib:
            value = available_gib()
            self.log("resource_pause_ram", available_gib=round(value, 2),
                     required_gib=start_floor_gib, retry_seconds=120)
            time.sleep(120)

    def validate_workflow_pid(self) -> None:
        cmd = proc_cmdline(self.workflow_pid)
        marker = str(WORKFLOW_SCRIPT)
        if marker not in cmd:
            raise RuntimeError(
                f"workflow PID {self.workflow_pid} is not the expected retry10e "
                f"workflow: {cmd!r}"
            )

    def validate_wiring(self) -> dict:
        required = (
            PYTHON, S7_P1, HARNESS, MANIFEST, GROUPS, LINEAGE, OFFICIAL,
            S4_ARTIFACT_MANIFEST, DATA_DIR, METRICS_DIR / "s4_metrics.py",
            LAB_PATH, HYDRA_REPO, PILOT_JSON, WORKFLOW_SCRIPT, ENCODE_SCRIPT,
            H_SCRIPT, PARITY_SCRIPT, DATA_RECEIPT_SCRIPT, ENV_RECEIPT_SCRIPT,
            P3_PREFLIGHT_SCRIPT, P3_PREREG, S7_P2 / "p2_model.py",
            CENTRAL_LEDGER,
        )
        missing = [str(path) for path in required if not Path(path).exists()]
        if missing:
            raise FileNotFoundError(f"closeout wiring missing paths: {missing}")
        self.validate_workflow_pid()

        sys.path[:0] = [str(S7_P1), str(HARNESS), str(CONTROLLERS), str(S7_A4)]
        import s7_a4_lock
        tree_sha = s7_a4_lock.tree_sha256(S7_P1)
        if tree_sha != EXPECTED_P1_SHA:
            raise RuntimeError(
                f"frozen S7_P1 SHA mismatch: {tree_sha} != {EXPECTED_P1_SHA}"
            )

        cohort_size, excluded_size = self.cohort_counts()
        if (cohort_size, excluded_size) != (EXPECTED_IDS, EXPECTED_EXCLUDED):
            raise RuntimeError(
                f"cohort preflight {cohort_size}/{excluded_size}, expected "
                f"{EXPECTED_IDS}/{EXPECTED_EXCLUDED}"
            )
        if H_FINAL.exists() or PARITY_FINAL.exists():
            raise FileExistsError(
                "refusing to attach to a retry10e run with pre-existing H/parity "
                f"finals: {[str(p) for p in (H_FINAL, PARITY_FINAL) if p.exists()]}"
            )
        compile_paths = (
            WORKFLOW_SCRIPT, ENCODE_SCRIPT, H_SCRIPT, PARITY_SCRIPT,
            DATA_RECEIPT_SCRIPT, ENV_RECEIPT_SCRIPT, P3_PREFLIGHT_SCRIPT,
            S7_A4 / "s7_a4_eval.py", S7_A4 / "s7_a4_run.py",
            S7_A4 / "s7_a4_data.py", S7_A4 / "s7_a4_env.py",
        )
        for path in compile_paths:
            compile(Path(path).read_text(encoding="utf-8"), str(path), "exec")

        for script in (DATA_RECEIPT_SCRIPT, ENV_RECEIPT_SCRIPT, P3_PREFLIGHT_SCRIPT):
            result = subprocess.run(
                [str(PYTHON), "-B", str(script), "--help"],
                cwd=str(S7_P1),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=90,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"{script.name} --help failed ({result.returncode}): "
                    f"{result.stdout[-3000:]}"
                )
        output_paths = (DATA_RECEIPT, ENV_RECEIPT, P3_RECEIPT, self.status_path)
        existing = [str(path) for path in output_paths if Path(path).exists()]
        if existing:
            raise FileExistsError(
                f"refusing to overwrite closeout outputs: {existing}"
            )
        if available_gib() < 6:
            raise RuntimeError(
                f"RAM start gate failed during dry-run: {available_gib():.2f} GiB"
            )
        return {
            "workflow_pid": self.workflow_pid,
            "workflow_alive": proc_alive(self.workflow_pid),
            "cohort_ids": cohort_size,
            "lineage_excluded_ids": excluded_size,
            "frozen_s7_p1_sha256": tree_sha,
            "metrics_dir": str(METRICS_DIR),
            "parity_json": str(PARITY_FINAL),
            "data_receipt_command": [
                str(PYTHON), str(DATA_RECEIPT_SCRIPT),
                "--manifest", str(MANIFEST), "--groups", str(GROUPS),
                "--lineage", str(LINEAGE), "--data-dir", str(DATA_DIR),
                "--metrics-dir", str(METRICS_DIR),
                "--parity-json", str(PARITY_FINAL),
                "--output", "<unique-temporary-path-then-atomic-publish>",
            ],
            "environment_receipt_command": [
                str(PYTHON), str(ENV_RECEIPT_SCRIPT),
                "--metrics-dir", str(METRICS_DIR),
                "--output", "<unique-temporary-path-then-atomic-publish>",
            ],
            "p3_preflight": {
                "script": str(P3_PREFLIGHT_SCRIPT),
                "synthetic_only": True,
                "allowed_slots": [6, 7, 8, 9],
                "memory_fraction": 0.05,
            },
            "candidate_metrics_or_unlock": "NOT_IN_CHAIN",
            "ram_available_gib": round(available_gib(), 2),
        }

    @staticmethod
    def cohort_counts() -> tuple[int, int]:
        import s7_p1
        records, excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        return len(records), len(excluded)

    @staticmethod
    def expected_cohort() -> list[dict]:
        import s7_p1
        records, excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        if len(records) != EXPECTED_IDS or len(excluded) != EXPECTED_EXCLUDED:
            raise RuntimeError(
                f"cohort changed: {len(records)} eligible / {len(excluded)} excluded"
            )
        return records

    def wait_for_artifact(
        self,
        *,
        step: str,
        path: Path,
        parser,
        validator,
        not_before: float,
    ) -> dict:
        self.begin(step)
        while True:
            if path.is_file() and path.stat().st_mtime >= not_before:
                try:
                    value = parser(path)
                except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                    self.log("artifact_not_ready", step=step, path=path, error=repr(exc))
                else:
                    if value is None:
                        self.update_wait(step, f"waiting for final record in {path}")
                        time.sleep(120)
                        continue
                    result = validator(value)
                    self.finish(step, result)
                    return result
            if not proc_alive(self.workflow_pid):
                raise RuntimeError(
                    f"retry10e workflow exited before {step} completed; "
                    f"expected artifact {path}"
                )
            self.update_wait(step, f"waiting for {path}")
            self.log("waiting_for_stage_artifact", step=step, path=path,
                     retry_seconds=120, ram_available_gib=round(available_gib(), 2))
            time.sleep(120)

    def validate_encode(self, row: dict) -> dict:
        if not isinstance(row, dict) or row.get("record_type") != "full_pool_encode_controller_final":
            raise RuntimeError("encode final event has the wrong record type")
        if (
            row.get("status") != "complete"
            or int(row.get("n_eligible_ids", -1)) != EXPECTED_IDS
            or int(row.get("n_completed_shards", -1)) != 6
            or sorted(map(int, row.get("completed_shards", []))) != list(range(6))
            or row.get("pending_shards")
            or row.get("failed_ids")
            or int(row.get("n_failed_ids", 0)) != 0
        ):
            raise RuntimeError(f"encode did not complete cleanly: {row}")
        tree_sha = self.current_p1_sha()
        records = self.expected_cohort()
        expected = {str(row["id"]) for row in records}
        successful = set()
        failed = set()
        for ledger in ENCODE_LEDGERS:
            for item in read_jsonl(ledger):
                if item.get("agent") not in (None, "S7_P1_STREAM"):
                    continue
                if item.get("record_type") != "per_series" or not item.get("id"):
                    continue
                sid = str(item["id"])
                if item.get("status") == "ok":
                    successful.add(sid)
                elif item.get("status") in {"failed", "error", "mismatch"}:
                    failed.add(sid)
        pilot = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
        pilot_ids = set(map(str, pilot.get("pilot_ids", [])))
        missing = sorted(expected - successful - pilot_ids)
        bad = sorted(expected & failed)
        if missing or bad:
            raise RuntimeError(
                f"encode ID integrity failed: {len(missing)} missing, "
                f"{len(bad)} failed; missing_sample={missing[:8]}, failed_sample={bad[:8]}"
            )

        sys.path.insert(0, str(S7_P1))
        import s7_streaming_scores as scores
        manifest_by_id = {str(row["id"]): row for row in records}
        checked = 0
        for sid in sorted(expected):
            meta_path = scores.score_store_dir(SCORE_DIR, sid) / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") != "complete" or str(meta.get("id")) != sid:
                raise RuntimeError(f"{sid}: missing/incomplete encode score metadata")
            checkpoint = meta.get("visual_checkpointing") or {}
            if checkpoint.get("program_sha256") != tree_sha:
                raise RuntimeError(f"{sid}: checkpoint was made under another S7_P1 tree")
            manifest_name = checkpoint.get("manifest_file")
            manifest_path = meta_path.parent / str(manifest_name or "")
            if (
                not manifest_name
                or not manifest_path.is_file()
                or sha256_file(manifest_path) != checkpoint.get("manifest_sha256")
            ):
                raise RuntimeError(f"{sid}: visual checkpoint manifest SHA mismatch")
            b0_entry = (meta.get("point_scores") or {}).get("B0")
            if not isinstance(b0_entry, dict):
                raise RuntimeError(f"{sid}: B0 point-score entry is missing")
            b0_path = meta_path.parent / str(b0_entry.get("file", ""))
            if not b0_path.is_file():
                raise RuntimeError(f"{sid}: B0 point-score file is missing")
            expected_length = int(manifest_by_id[sid].get("T", -1))
            if expected_length > 0 and int(meta.get("series_length", -1)) != expected_length:
                raise RuntimeError(f"{sid}: score length differs from frozen cohort manifest")
            checked += 1
        return {
            "status": "complete",
            "encoded_ids": len(expected),
            "checkpoint_manifests_checked": checked,
            "b0_score_files_present": checked,
            "failed_ids": [],
            "s7_p1_tree_sha256": tree_sha,
        }

    def current_p1_sha(self) -> str:
        sys.path.insert(0, str(S7_A4))
        import s7_a4_lock
        return s7_a4_lock.tree_sha256(S7_P1)

    def validate_h(self, value: dict) -> dict:
        if (
            value.get("status") != "complete"
            or int(value.get("n_eligible_ids", -1)) != EXPECTED_IDS
            or int(value.get("n_shards_complete", -1)) != 6
            or sorted(map(int, value.get("completed_shards", []))) != list(range(6))
            or value.get("failed_ids")
            or int(value.get("n_failed_ids", 0)) != 0
        ):
            raise RuntimeError(f"H CPU continuation did not complete 589 IDs: {value}")
        return {
            "status": value["status"],
            "n_eligible_ids": value["n_eligible_ids"],
            "n_shards_complete": value["n_shards_complete"],
            "failed_ids": value.get("failed_ids", []),
        }

    def validate_parity(self, value: dict) -> dict:
        if not isinstance(value, dict):
            raise RuntimeError("parity JSON is not an object")
        rows = value.get("per_series_B0_only")
        if not isinstance(rows, list):
            raise RuntimeError("parity JSON lacks per-series B0 rows")
        expected_ids = {str(row["id"]) for row in self.expected_cohort()}
        by_id = {str(row.get("id")): row for row in rows}
        if len(rows) != EXPECTED_IDS or len(by_id) != EXPECTED_IDS or set(by_id) != expected_ids:
            raise RuntimeError(
                f"parity per-series IDs are not exactly {EXPECTED_IDS}/{EXPECTED_IDS}"
            )
        failures = sorted(
            sid for sid, row in by_id.items()
            if row.get("status") != "ok"
            or (
                row.get("both_undefined") is not True
                and (
                    not isinstance(row.get("absolute_difference"), (int, float))
                    or float(row["absolute_difference"]) > 1e-6
                )
            )
        )
        fields_ok = (
            value.get("status") == "passed"
            and value.get("pilot_only") is not True
            and int(value.get("n_compared_ids", -1)) == EXPECTED_IDS
            and int(value.get("n_pending_ids", -1)) == 0
            and int(value.get("n_over_tolerance", -1)) == 0
            and int(value.get("n_metric_errors", -1)) == 0
            and not value.get("failed_ids")
            and int(value.get("n_defined", -1)) + int(value.get("n_undefined_both", -1)) == EXPECTED_IDS
            and float(value.get("tolerance", float("inf"))) <= 1e-6
            and float(value.get("max_absolute_difference", float("inf"))) <= 1e-6
            and not failures
        )
        if not fields_ok:
            raise RuntimeError(
                "S7-A6 strict B0 parity rejected: "
                + json.dumps(
                    {
                        "status": value.get("status"),
                        "n_compared_ids": value.get("n_compared_ids"),
                        "n_pending_ids": value.get("n_pending_ids"),
                        "n_over_tolerance": value.get("n_over_tolerance"),
                        "n_metric_errors": value.get("n_metric_errors"),
                        "failed_ids": value.get("failed_ids"),
                        "bad_rows": failures[:10],
                        "max_absolute_difference": value.get("max_absolute_difference"),
                    },
                    sort_keys=True,
                )
            )
        return {
            "status": "passed",
            "n_compared_ids": EXPECTED_IDS,
            "n_pending_ids": 0,
            "n_over_tolerance": 0,
            "n_metric_errors": 0,
            "n_defined": value.get("n_defined"),
            "n_undefined_both": value.get("n_undefined_both"),
            "max_absolute_difference": value.get("max_absolute_difference"),
            "tolerance": value.get("tolerance"),
            "failed_ids": [],
            "parity_json_sha256": sha256_file(PARITY_FINAL),
        }

    def run_full_store_integrity(self, parity: dict) -> dict:
        sys.path[:0] = [str(S7_P1), str(HARNESS), str(S7_A4)]
        import s7_p1
        import s7_a4_eval as ev
        import s7_a4_run as a4run

        records, excluded = s7_p1.build_cohort_metadata(MANIFEST, GROUPS, LINEAGE)
        if len(records) != EXPECTED_IDS or len(excluded) != EXPECTED_EXCLUDED:
            raise RuntimeError("S7-A6 full-store integrity cohort count mismatch")
        store = ev.PointScoreStore(
            SCORE_DIR, records, verify_all_scores=True, verify_fusion=True,
            max_failure_fraction=0.0, enforce_cap=False,
        )
        if store.failures or len(store.valid_ids) != EXPECTED_IDS:
            raise RuntimeError(
                f"full score-store integrity failed: valid={len(store.valid_ids)}, "
                f"failures={len(store.failures)}"
            )
        current_inputs = ev.current_parity_inputs(
            manifest=MANIFEST,
            groups=GROUPS,
            lineage=LINEAGE,
            official_table=OFFICIAL,
            harness_dir=HARNESS,
            metrics_dir=METRICS_DIR,
            s4_artifact_manifest=S4_ARTIFACT_MANIFEST,
            lab_path=LAB_PATH,
            hydra_repo=HYDRA_REPO,
        )
        with MANIFEST.open(newline="", encoding="utf-8") as stream:
            raw_sha = {
                str(row["id"]): str(row["sha256"])
                for row in csv.DictReader(stream)
                if row.get("id") and row.get("sha256")
            }
        provenance = ev.verify_store_provenance(
            store, current_inputs, raw_sha,
            expected_program_sha256=EXPECTED_P1_SHA,
        )
        single_retry = a4run.verify_store_single_retry(
            store, expected_program_sha256=EXPECTED_P1_SHA
        )
        parity_check = ev.check_parity_against_store(
            parity, records, store, current_inputs=current_inputs,
            expected_n=EXPECTED_IDS,
        )
        return {
            "status": "PASS",
            "n_stores": len(store.valid_ids),
            "n_store_failures": len(store.failures),
            "n_checkpoint_manifests_checked": single_retry["manifests_checked"],
            "single_retry_check": single_retry,
            "provenance_check": provenance,
            "parity_against_store": parity_check,
            "s7_p1_tree_sha256": EXPECTED_P1_SHA,
        }

    def run_monitored_store_integrity(self, parity_path: Path) -> dict:
        step = STEP_NAMES[3]
        self.begin(step)
        attempt = 0
        script = Path(__file__).resolve()
        while True:
            self.wait_for_ram()
            attempt += 1
            temp_result = OUT / (
                f".s7_store_integrity_{self.run_id}_attempt{attempt}.json"
            )
            command = [
                str(PYTHON), "-B", str(script),
                "--workflow-pid", "0",
                "--verify-store-only",
                "--parity-json", str(parity_path),
                "--verify-output", str(temp_result),
            ]
            self.log("full_store_integrity_started", attempt=attempt, command=command)
            proc = subprocess.Popen(
                command,
                cwd=str(S7_P1),
                stdin=subprocess.DEVNULL,
                stdout=None,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            paused_for_ram = False
            while proc.poll() is None:
                if available_gib() < 4.0:
                    paused_for_ram = True
                    self.log(
                        "full_store_integrity_resource_pause",
                        attempt=attempt,
                        available_gib=round(available_gib(), 2),
                    )
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    break
                time.sleep(10)
            code = proc.wait()
            if paused_for_ram:
                temp_result.unlink(missing_ok=True)
                self.wait_for_ram()
                continue
            if code != 0:
                raise RuntimeError(
                    f"full A6 store-integrity subprocess failed ({code}); see closeout log"
                )
            if not temp_result.is_file():
                raise RuntimeError("full store-integrity subprocess produced no result")
            result = json.loads(temp_result.read_text(encoding="utf-8"))
            temp_result.unlink()
            if result.get("status") != "PASS":
                raise RuntimeError(f"full A6 store-integrity check failed: {result}")
            result["attempt"] = attempt
            self.finish(step, result)
            return result

    def run_monitored_receipt(
        self, *, step: str, script: Path, base_args: list[str], final_path: Path,
        validator,
    ) -> dict:
        self.begin(step)
        if final_path.exists():
            raise FileExistsError(f"refusing to overwrite receipt: {final_path}")
        attempt = 0
        while True:
            self.wait_for_ram()
            attempt += 1
            temp_path = final_path.with_name(
                final_path.name + f".{self.run_id}.attempt{attempt}.tmp"
            )
            command = [str(PYTHON), "-B", str(script), *base_args, "--output", str(temp_path)]
            self.log("receipt_command_started", step=step, attempt=attempt, command=command)
            proc = subprocess.Popen(
                command,
                cwd=str(S7_P1),
                stdin=subprocess.DEVNULL,
                stdout=None,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            paused_for_ram = False
            while proc.poll() is None:
                if available_gib() < 4.0:
                    paused_for_ram = True
                    self.log(
                        "receipt_resource_pause",
                        step=step,
                        attempt=attempt,
                        available_gib=round(available_gib(), 2),
                    )
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    break
                time.sleep(10)
            code = proc.wait()
            if paused_for_ram:
                temp_path.unlink(missing_ok=True)
                self.wait_for_ram()
                continue
            if code != 0:
                raise RuntimeError(
                    f"{script.name} failed with exit code {code}; see closeout log"
                )
            if not temp_path.is_file():
                raise RuntimeError(f"{script.name} exited 0 without producing {temp_path}")
            receipt = json.loads(temp_path.read_text(encoding="utf-8"))
            result = validator(receipt)
            if final_path.exists():
                raise FileExistsError(f"refusing to overwrite receipt: {final_path}")
            temp_path.replace(final_path)
            result.update(
                output=str(final_path),
                receipt_sha256=sha256_file(final_path),
                attempt=attempt,
            )
            self.finish(step, result)
            return result

    def run_p3_synthetic(self) -> dict:
        step = "p3_synthetic_cuda_benchmark_optional"
        self.begin(step)
        result = {
            "synthetic_only": True,
            "allowed_slots": [6, 7, 8, 9],
            "memory_fraction": 0.05,
        }
        lock = None
        run_id = f"{self.run_id}-p3"
        try:
            self.wait_for_ram()
            sys.path[:0] = [
                str(S7_P1), str(HARNESS), str(CONTROLLERS),
                str(S7_P2), str(S7_P3),
            ]
            import encode_s7_tokens as common
            import encode_s7_p2_tokens as p2_slots
            import s4_vit4ts

            runtime = s4_vit4ts.runtime_policy_snapshot(current_pid=None)
            if runtime.get("vllm_present"):
                raise RuntimeError("P3 optional preflight blocked: vLLM is present")
            s4_vit4ts.validate_runtime_start(
                runtime, s4_vit4ts.host_available_gib()
            )
            root = CENTRAL_LEDGER.parent
            guard_path = root / ".gpu_memory_fraction_guard"
            acquired = False
            with guard_path.open("a+") as guard:
                fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
                try:
                    report = p2_slots.active_fraction_report(
                        CENTRAL_LEDGER, requested_fraction=0.05,
                        current_pid=os.getpid(),
                    )
                    result["resource_gate"] = report
                    if not report.get("allowed"):
                        raise RuntimeError(
                            "P3 optional preflight blocked by process/fraction gate: "
                            + json.dumps(report, sort_keys=True)
                        )
                    slot = next(
                        (
                            candidate for candidate in (6, 7, 8, 9)
                            if not (root / f"gpu_slot{candidate}.lock").exists()
                        ),
                        None,
                    )
                    if slot is None:
                        raise RuntimeError("P3 optional preflight has no free slot 6-9")
                    lock = common.acquire_shared_gpu_slot(
                        CENTRAL_LEDGER, slot,
                        agent="S7_P3_SYNTHETIC_PREFLIGHT",
                        run_id=run_id,
                        max_runtime_seconds=1800,
                        memory_fraction=None,
                    )
                    owner_path = lock / "owner.json"
                    owner = json.loads(owner_path.read_text(encoding="utf-8"))
                    owner.update(
                        memory_fraction=0.05,
                        memory_cap_fraction=0.05,
                        memory_fraction_source="declared_before_synthetic_cuda_benchmark",
                        purpose="synthetic-only S7-P3 CUDA timing preflight",
                    )
                    staged_owner = lock / f"owner.{os.getpid()}.tmp"
                    staged_owner.write_text(
                        json.dumps(owner, sort_keys=True) + "\n", encoding="utf-8"
                    )
                    os.replace(staged_owner, owner_path)
                    acquired = True
                    result["slot"] = slot
                finally:
                    fcntl.flock(guard.fileno(), fcntl.LOCK_UN)

            self.wait_for_ram()
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("P3 optional preflight blocked: CUDA unavailable")
            torch.cuda.set_per_process_memory_fraction(0.05)
            import p3_preflight
            receipt = p3_preflight.run_synthetic_preflight(
                device="cuda", batch_size=8, timed_steps=3
            )
            if receipt.get("status") == "PASS":
                p3_preflight.validate_synthetic_preflight(receipt)
            result.update(receipt)
            temp = P3_RECEIPT.with_name(P3_RECEIPT.name + f".tmp.{os.getpid()}")
            temp.write_text(
                json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            temp.replace(P3_RECEIPT)
            result["output"] = str(P3_RECEIPT)
            result["output_sha256"] = sha256_file(P3_RECEIPT)
            if receipt.get("status") != "PASS":
                raise RuntimeError(
                    f"P3 synthetic preflight did not pass: {receipt.get('status')}"
                )
            self.finish(step, result)
            return result
        except BaseException as exc:
            result.update(
                status="FAILED_NON_BLOCKING",
                error=repr(exc),
                ended_utc=utc_now(),
            )
            self.finish(step, result, status="FAILED_NON_BLOCKING")
            return result
        finally:
            if lock is not None and "common" in locals():
                try:
                    common.release_shared_gpu_slot(lock, run_id=run_id)
                except Exception as exc:
                    self.log("p3_slot_release_warning", error=repr(exc),
                             acquired=acquired)

    def run(self) -> int:
        self.wait_for_ram()
        wiring = self.validate_wiring()
        self.validate_workflow_pid()
        if self.status_path.exists():
            raise FileExistsError(
                f"closeout status already exists; refusing duplicate run: {self.status_path}"
            )
        self.initialize()
        self.state["preflight"] = wiring
        self.state["updated_utc"] = utc_now()
        self.save_state()
        signal.signal(signal.SIGTERM, self._signal_stop)
        signal.signal(signal.SIGINT, self._signal_stop)
        try:
            self.wait_for_artifact(
                step=STEP_NAMES[0],
                path=ENCODE_EVENTS,
                parser=lambda path: last_event(
                    path, "full_pool_encode_controller_final"
                ),
                validator=self.validate_encode,
                not_before=0,
            )
            self.wait_for_artifact(
                step=STEP_NAMES[1],
                path=H_FINAL,
                parser=lambda path: json.loads(path.read_text(encoding="utf-8")),
                validator=self.validate_h,
                not_before=0,
            )
            parity = self.wait_for_artifact(
                step=STEP_NAMES[2],
                path=PARITY_FINAL,
                parser=lambda path: json.loads(path.read_text(encoding="utf-8")),
                validator=self.validate_parity,
                not_before=0,
            )

            self.run_monitored_store_integrity(PARITY_FINAL)

            self.run_monitored_receipt(
                step=STEP_NAMES[4],
                script=DATA_RECEIPT_SCRIPT,
                base_args=[
                    "--manifest", str(MANIFEST),
                    "--groups", str(GROUPS),
                    "--lineage", str(LINEAGE),
                    "--data-dir", str(DATA_DIR),
                    "--metrics-dir", str(METRICS_DIR),
                    "--parity-json", str(PARITY_FINAL),
                ],
                final_path=DATA_RECEIPT,
                validator=self.validate_data_receipt,
            )
            self.run_monitored_receipt(
                step=STEP_NAMES[5],
                script=ENV_RECEIPT_SCRIPT,
                base_args=["--metrics-dir", str(METRICS_DIR)],
                final_path=ENV_RECEIPT,
                validator=self.validate_env_receipt,
            )

            self.state.update(
                main_chain_status="COMPLETE_RECEIPTS_ONLY",
                main_chain_ended_utc=utc_now(),
                status="P3_OPTIONAL",
                updated_utc=utc_now(),
            )
            self.save_state()
            self.log(
                "required_receipt_chain_complete",
                data_receipt=str(DATA_RECEIPT),
                env_receipt=str(ENV_RECEIPT),
                next="optional synthetic P3 preflight only",
            )
            p3_result = self.run_p3_synthetic()
            self.state.update(
                status=(
                    "COMPLETE_RECEIPTS_ONLY"
                    if p3_result.get("status") == "PASS"
                    else "COMPLETE_RECEIPTS_ONLY_P3_NON_BLOCKING_FAILURE"
                ),
                ended_utc=utc_now(),
                updated_utc=utc_now(),
                final_actions={
                    "unlock_signed": False,
                    "formal_fingerprint_created": False,
                    "candidate_metrics_computed": False,
                },
            )
            self.save_state()
            self.log("closeout_complete", status=self.state["status"])
            return 0
        except BaseException as exc:
            running = [
                name for name, row in self.state["steps"].items()
                if row["status"] == "RUNNING"
            ]
            name = running[-1] if running else "pipeline"
            self.fail(name, exc)
            raise

    def _signal_stop(self, signum, _frame) -> None:
        reason = f"received signal {signum}"
        running = [
            name for name, row in self.state.get("steps", {}).items()
            if row.get("status") == "RUNNING"
        ]
        step = running[-1] if running else "pipeline"
        self.fail(step, RuntimeError(reason))
        raise SystemExit(128 + int(signum))

    def validate_data_receipt(self, receipt: dict) -> dict:
        if (
            receipt.get("schema") != "s7-a4-data-receipt-v1"
            or receipt.get("frozen_after_parity") is not True
            or int(receipt.get("n_ids", 0)) < EXPECTED_IDS
            or receipt.get("parity_json_sha256") != sha256_file(PARITY_FINAL)
        ):
            raise RuntimeError("data receipt failed S7-A6 postcondition")
        expected = {str(row["id"]) for row in self.expected_cohort()}
        entries = receipt.get("entries") or {}
        if not expected.issubset(entries):
            raise RuntimeError("data receipt does not cover all 589 cohort IDs")
        return {
            "status": "PASS",
            "n_ids": int(receipt["n_ids"]),
            "cohort_ids_covered": len(expected),
            "parity_json_sha256": receipt["parity_json_sha256"],
        }

    @staticmethod
    def validate_env_receipt(receipt: dict) -> dict:
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema") != "s7-a6-env-receipt-v1"
        ):
            raise RuntimeError("environment receipt is missing its schema")
        if not isinstance(receipt.get("packages"), dict):
            raise RuntimeError("environment receipt lacks package versions")
        if int(receipt.get("n_transitive_modules", 0)) < 1:
            raise RuntimeError("environment receipt lacks transitive import inventory")
        return {
            "status": "PASS",
            "schema": receipt["schema"],
            "n_transitive_modules": int(receipt["n_transitive_modules"]),
            "packages": receipt["packages"],
        }


def verify_store_child(parity_path: Path, output_path: Path) -> int:
    """Fresh-process full A6 store/provenance/parity audit; never evaluates candidates."""
    if available_gib() < 6:
        raise RuntimeError("full store integrity child must start with at least 6 GiB RAM")
    payload = json.loads(Path(parity_path).read_text(encoding="utf-8"))
    checker = Closeout(workflow_pid=0, status_path=DEFAULT_STATUS, dry_run=False)
    result = checker.run_full_store_integrity(payload)
    staged = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    staged.write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(staged, output_path)
    print(json.dumps(result, sort_keys=True, default=str), flush=True)
    return 0


def dry_run(closeout: Closeout) -> int:
    wiring = closeout.validate_wiring()
    report = {
        "status": "DRY_RUN_PASS",
        "checked_utc": utc_now(),
        "wiring": wiring,
        "steps": [
            {"step": name, "action": "wait/validate then atomically record start/end/result"}
            for name in STEP_NAMES
        ],
        "dry_run_side_effects": [
            "CLI --help checks only",
            "no receipt outputs written",
            "no GPU task started",
            "no candidate metric computed",
            "no unlock or formal fingerprint created",
        ],
    }
    report_path = DEFAULT_DRY_RUN
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite dry-run report: {report_path}")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    report["dry_run_report"] = str(report_path)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow-pid", type=int, required=True)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-store-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--parity-json", type=Path, default=PARITY_FINAL,
                        help=argparse.SUPPRESS)
    parser.add_argument("--verify-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.verify_store_only:
        if args.verify_output is None:
            parser.error("--verify-output is required with --verify-store-only")
        return verify_store_child(args.parity_json, args.verify_output)
    closeout = Closeout(
        workflow_pid=args.workflow_pid,
        status_path=args.status,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        return dry_run(closeout)
    return closeout.run()


if __name__ == "__main__":
    raise SystemExit(main())
