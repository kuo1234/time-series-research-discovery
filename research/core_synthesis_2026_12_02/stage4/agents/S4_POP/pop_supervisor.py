#!/usr/bin/env python3
"""Wait for an existing pilot process, recover from SSH-output loss, then evaluate."""
from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = Path.home() / "vlm4ts_phase_r/venv/bin/python3"
RUNNER = HERE / "pop_runner.py"
EVALUATOR = HERE / "evaluate_pilot.py"
RUN_MANIFEST = HERE / "run_manifest.json"
SUPERVISOR_LOG = HERE / "supervisor.log"
RUN_LOG = HERE / "pilot_run.log"
EVAL_LOG = HERE / "pilot_evaluation.log"


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with SUPERVISOR_LOG.open("a") as stream:
        stream.write(f"{timestamp} {message}\n")
        stream.flush()


def wait_for_existing(pid: int) -> None:
    if pid <= 0:
        return
    proc_cmdline = Path(f"/proc/{pid}/cmdline")
    try:
        cmdline = proc_cmdline.read_bytes()
    except FileNotFoundError:
        return
    if b"pop_runner.py" not in cmdline or b"--run" not in cmdline:
        return
    try:
        pidfd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        poller = select.poll()
        poller.register(pidfd, select.POLLIN)
        poller.poll()
    finally:
        os.close(pidfd)


def complete_run_manifest() -> bool:
    try:
        value = json.loads(RUN_MANIFEST.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return value.get("status") == "scores_written_label_free"


def run_logged(command: list[str], env: dict[str, str], logfile: Path) -> int:
    with logfile.open("a") as stream:
        return subprocess.run(
            command,
            cwd=HERE,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, default=0)
    args = parser.parse_args()

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        "S4LAB_SP": str(Path.home() / "core2612/S4_MAIN/lab_remote/sp"),
        "S4LAB_DEVICE": "cpu",
        "S4LAB_CACHE": str(Path.home() / "core2612/S4_POP/cache"),
        "S4LAB_LEDGER": str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        "S4LAB_WEIGHTS": str(
            Path.home()
            / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
        ),
        "S4_METRIC_WORKERS": "1",
    })
    log(f"supervisor started; waiting for pid={args.pid}")
    wait_for_existing(args.pid)
    log("existing pilot process exited or was absent")

    if not complete_run_manifest():
        log("run manifest incomplete; restarting label-free pilot with nohup-managed logs")
        rc = run_logged([str(PYTHON), "-u", str(RUNNER), "--run"], env, RUN_LOG)
        log(f"pilot runner exit={rc}")
        if rc != 0 or not complete_run_manifest():
            raise SystemExit(f"pilot runner did not complete successfully; see {RUN_LOG}")
    else:
        log("existing pilot manifest confirms a completed score pass")

    log("starting post-score label evaluation")
    rc = run_logged([str(PYTHON), "-u", str(EVALUATOR)], env, EVAL_LOG)
    log(f"pilot evaluator exit={rc}")
    if rc != 0:
        raise SystemExit(f"pilot evaluation failed; see {EVAL_LOG}")
    summary = json.loads((HERE / "pilot_evaluation_summary.json").read_text())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
