#!/usr/bin/env python3
"""Stop the retry10e S7 workflow at the first per-ID encode/H/parity failure.

This external guard complements the already-running shard supervisors, which
may otherwise continue other shards after recording a failed ID. It never
touches the frozen S7_P1 source tree.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path


HOME = Path.home()
OUT = HOME / "core2612/S7/out/S7_A3_G1_PILOT025_20261210"
CONTROLLERS = HOME / "core2612/S7/controllers/S7_A3_G1_PILOT025_20261210"
RUN_REPORT = (
    HOME
    / "core2612/S7_P1_READINESS_20261210.t5r60v/research/"
    "core_synthesis_2026_12_02/stage7/agents/S7_RUN/S7_P1_REPORT.md"
)
WATCH_LOG = OUT / "full_pool_retry10e_failfast_watch_20261211.jsonl"

STAGES = (
    (
        "encode",
        OUT / "full_pool_encode_retry10e_ledger.jsonl",
        "full_pool_encode_retry10e_controller_20261211.py",
    ),
    (
        "H_CPU",
        OUT / "full_pool_h_cpu_retry10_ledger.jsonl",
        "full_pool_h_cpu_retry10_controller_20261211.py",
    ),
    (
        "B0_parity",
        OUT / "full_pool_b0_parity_retry10_ledger.jsonl",
        "full_pool_b0_parity_retry10_controller_20261211.py",
    ),
)
FAILURE_STATUSES = {"failed", "error", "mismatch", "parity_failed"}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def proc_cmdline(pid: int) -> str:
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(
            b"\0", b" "
        ).decode(errors="replace")
    except (OSError, ProcessLookupError):
        return ""


def proc_alive(pid: int) -> bool:
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
        state = stat[stat.rfind(")") + 2 :].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        return False


def process_children(pid: int) -> list[int]:
    path = Path("/proc") / str(pid) / "task" / str(pid) / "children"
    try:
        return [int(item) for item in path.read_text().split()]
    except (OSError, ValueError):
        return []


def descendants(pid: int) -> list[int]:
    found: list[int] = []
    pending = process_children(pid)
    while pending:
        child = pending.pop()
        if child in found:
            continue
        found.append(child)
        pending.extend(process_children(child))
    return found


def controller_pid(script_name: str) -> int | None:
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        command = proc_cmdline(pid)
        if str(CONTROLLERS / script_name) in command:
            return pid
    return None


def has_failure(stage: str, row: dict) -> bool:
    status = str(row.get("status", "")).lower()
    record_type = str(row.get("record_type", ""))
    if status not in FAILURE_STATUSES:
        return False
    if row.get("id") and (
        record_type.startswith("per_series")
        or record_type in {"full_pool_encode_id_failure", "full_pool_h_cpu_id_failure"}
    ):
        return True
    # A terminal controller summary can be the first durable record available
    # if a worker failed before writing its per-series row.
    return bool(row.get("failed_ids")) and (
        record_type.endswith("_final") or "controller_final" in record_type
    )


def append_watch_record(row: dict) -> None:
    WATCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with WATCH_LOG.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def stop_stage(stage: str, script_name: str, failures: list[dict]) -> dict:
    pid = controller_pid(script_name)
    children = descendants(pid) if pid is not None else []
    targets = ([pid] if pid is not None else []) + children
    stop_record = {
        "record_type": "failfast_stop",
        "stage": stage,
        "failed_ids": sorted(
            {str(row.get("id")) for row in failures if row.get("id")}
        ),
        "failure_records": failures,
        "controller_pid": pid,
        "descendant_pids": children,
        "recorded_utc": now_utc(),
    }
    append_watch_record(stop_record)

    # Interrupt the controller first so it cannot top up/requeue shards, then
    # interrupt every worker it owns. Escalate only if a process stays alive.
    for target in targets:
        if proc_alive(target):
            try:
                os.kill(target, signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and any(proc_alive(p) for p in targets):
        time.sleep(0.25)
    alive = [p for p in targets if proc_alive(p)]
    for target in alive:
        try:
            os.kill(target, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(proc_alive(p) for p in alive):
        time.sleep(0.25)
    for target in alive:
        if proc_alive(target):
            try:
                os.kill(target, signal.SIGKILL)
            except ProcessLookupError:
                pass

    report_entry = (
        f"\n### Fail-fast stop — {stop_record['recorded_utc']}\n\n"
        f"- First per-ID failure detected in `{stage}`; IDs: "
        f"{', '.join(stop_record['failed_ids']) or 'ID not recorded'}.\n"
        f"- The active controller and its workers were interrupted before "
        "the workflow could advance. See "
        "`full_pool_retry10e_failfast_watch_20261211.jsonl` for details.\n"
        "- No data-receipt freeze or candidate-metric computation is permitted "
        "after this stop.\n"
    )
    try:
        with RUN_REPORT.open("a") as stream:
            stream.write(report_entry)
    except OSError as exc:
        append_watch_record(
            {
                "record_type": "failfast_report_write_error",
                "error": repr(exc),
                "recorded_utc": now_utc(),
            }
        )
    return stop_record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()

    workflow_marker = "run_full_pool_retry10e_workflow_20261211.py"
    if workflow_marker not in proc_cmdline(args.workflow_pid):
        raise SystemExit(
            f"PID {args.workflow_pid} is not the expected retry10e workflow"
        )

    offsets: dict[Path, int] = {}
    pending: dict[Path, bytes] = {}
    while proc_alive(args.workflow_pid):
        for stage, ledger, script_name in STAGES:
            if not ledger.is_file():
                continue
            offset = offsets.get(ledger, 0)
            try:
                with ledger.open("rb") as stream:
                    size = stream.seek(0, os.SEEK_END)
                    if size < offset:
                        offset = 0
                    stream.seek(offset)
                    chunk = stream.read()
                    offsets[ledger] = stream.tell()
            except OSError:
                continue
            buffered = pending.get(ledger, b"") + chunk
            lines = buffered.split(b"\n")
            pending[ledger] = lines.pop()
            failures = []
            for line in lines:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(row, dict) and has_failure(stage, row):
                    failures.append(row)
            if failures:
                stop_stage(stage, script_name, failures)
                return 20
        time.sleep(max(0.25, args.poll_seconds))
    append_watch_record(
        {
            "record_type": "failfast_watch_workflow_exit",
            "workflow_pid": args.workflow_pid,
            "recorded_utc": now_utc(),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
