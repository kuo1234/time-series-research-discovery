#!/usr/bin/env python3
"""Resume retry10d automatically after a resource-triggered workflow stop.

The already-running retry10d process has its original controller code loaded.
This supervisor leaves its workers alone and, only if that controller later
pauses them and exits for a recorded resource violation, starts the patched
retry10e workflow from the durable score checkpoints.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
OUT = HOME / "core2612/S7/out/S7_A3_G1_PILOT025_20261210"
CONTROLLERS = HOME / "core2612/S7/controllers/S7_A3_G1_PILOT025_20261210"
REPORT = (
    HOME
    / "core2612/S7_P1_READINESS_20261210.t5r60v/research/"
    "core_synthesis_2026_12_02/stage7/agents/S7_RUN/S7_P1_REPORT.md"
)
PYTHON = HOME / "vlm4ts_phase_r/venv/bin/python"
OLD_WORKFLOW_PID = 2195903
OLD_WORKFLOW_MARKER = "run_full_pool_retry10d_workflow_20261211.py"
OLD_FINAL = OUT / "full_pool_workflow_retry10d_final_20261211.json"
OLD_CONTROLLER_LOG = OUT / "full_pool_encode_retry10d_controller_20261210.log"
OLD_LEDGER = OUT / "full_pool_encode_retry10d_ledger.jsonl"
SUPERVISOR_LOG = OUT / "full_pool_retry10d_auto_resume_supervisor.jsonl"
NEW_WORKFLOW = CONTROLLERS / "run_full_pool_retry10e_workflow_20261211.py"
NEW_WORKFLOW_LOG = OUT / "full_pool_workflow_retry10e_launcher.log"
NEW_WATCHER = CONTROLLERS / "s7_failfast_watch_retry10e.py"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_record(row: dict) -> None:
    SUPERVISOR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SUPERVISOR_LOG.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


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


def encode_failures() -> list[str]:
    found: set[str] = set()
    if not OLD_LEDGER.is_file():
        return []
    for line in OLD_LEDGER.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            row.get("record_type") == "per_series"
            and row.get("status") in {"failed", "error"}
            and row.get("id")
        ):
            found.add(str(row["id"]))
        if row.get("record_type") == "full_pool_encode_id_failure" and row.get("id"):
            found.add(str(row["id"]))
    return sorted(found)


def launch_retry10e() -> tuple[int, int]:
    if not NEW_WORKFLOW.is_file() or not NEW_WATCHER.is_file():
        raise RuntimeError("patched retry10e workflow or fail-fast watcher is missing")
    with NEW_WORKFLOW_LOG.open("x") as log:
        workflow = subprocess.Popen(
            [str(PYTHON), "-B", "-u", str(NEW_WORKFLOW)],
            cwd=HOME,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    watcher_log = (OUT / "full_pool_retry10e_failfast_watch_launcher.log").open("x")
    try:
        watcher = subprocess.Popen(
            [
                str(PYTHON),
                "-B",
                str(NEW_WATCHER),
                "--workflow-pid",
                str(workflow.pid),
                "--poll-seconds",
                "2",
            ],
            cwd=HOME,
            stdin=subprocess.DEVNULL,
            stdout=watcher_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    finally:
        watcher_log.close()
    return workflow.pid, watcher.pid


def main() -> int:
    marker = proc_cmdline(OLD_WORKFLOW_PID)
    if OLD_WORKFLOW_MARKER not in marker:
        raise SystemExit(
            f"expected retry10d workflow PID {OLD_WORKFLOW_PID}, found {marker!r}"
        )
    append_record(
        {
            "record_type": "auto_resume_supervisor_started",
            "old_workflow_pid": OLD_WORKFLOW_PID,
            "recorded_utc": now_utc(),
        }
    )

    while proc_alive(OLD_WORKFLOW_PID):
        time.sleep(10)

    # Do not launch a second workflow if the PID was reused or the old run
    # exited for a scoring/integrity failure rather than a resource pause.
    if OLD_WORKFLOW_MARKER in proc_cmdline(OLD_WORKFLOW_PID):
        append_record(
            {
                "record_type": "auto_resume_refused",
                "reason": "workflow PID still resolves to the original command",
                "recorded_utc": now_utc(),
            }
        )
        return 2
    if not OLD_FINAL.is_file():
        append_record(
            {
                "record_type": "auto_resume_refused",
                "reason": "retry10d workflow final report is missing",
                "recorded_utc": now_utc(),
            }
        )
        return 2
    try:
        final = json.loads(OLD_FINAL.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        append_record(
            {
                "record_type": "auto_resume_refused",
                "reason": f"cannot parse retry10d final report: {exc!r}",
                "recorded_utc": now_utc(),
            }
        )
        return 2

    stage = final.get("stage_results", {}).get("encode") or {}
    resource_stop_recorded = (
        OLD_CONTROLLER_LOG.is_file()
        and "resource_stop=" in OLD_CONTROLLER_LOG.read_text(errors="replace")
    )
    failures = encode_failures()
    if (
        final.get("status") != "stopped_after_encode"
        or stage.get("status") != "stopped"
        or not resource_stop_recorded
        or failures
        or final.get("failed_ids")
    ):
        append_record(
            {
                "record_type": "auto_resume_refused",
                "reason": "exit was not an ID-clean resource-triggered encode stop",
                "workflow_status": final.get("status"),
                "encode_status": stage.get("status"),
                "resource_stop_recorded": resource_stop_recorded,
                "ledger_failed_ids": failures,
                "workflow_failed_ids": final.get("failed_ids"),
                "recorded_utc": now_utc(),
            }
        )
        return 2

    workflow_pid, watcher_pid = launch_retry10e()
    entry = {
        "record_type": "resource_stop_auto_resumed",
        "old_workflow_pid": OLD_WORKFLOW_PID,
        "new_workflow_pid": workflow_pid,
        "new_failfast_watcher_pid": watcher_pid,
        "old_workflow_status": final.get("status"),
        "old_encode_status": stage.get("status"),
        "recorded_utc": now_utc(),
    }
    append_record(entry)
    with REPORT.open("a") as stream:
        stream.write(
            f"\n### Automatic resource-stop resume — {entry['recorded_utc']}\n\n"
            f"- The already-running retry10d workers were not interrupted for "
            "the controller update. Its original controller may still pause "
            "them if its old resource gate trips; the external supervisor "
            "will then resume from checkpoints with the patched retry10e "
            f"workflow (PID `{workflow_pid}`) and fail-fast watcher "
            f"(PID `{watcher_pid}`).\n"
            "- Retry10e encode waits and rechecks resource gates every 120 "
            "seconds, counts only `S7_P1_STREAM` toward the three-shard "
            "ceiling, and continues to account for every GPU process's "
            "declared fraction. H CPU and parity shard gates also recheck "
            "every 120 seconds. No scoring-failed IDs were present at "
            "handover.\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
