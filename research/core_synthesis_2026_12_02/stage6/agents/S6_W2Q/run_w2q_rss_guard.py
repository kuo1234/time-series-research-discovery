#!/usr/bin/env python3
"""Run one W2-Q child and stop only that child if its RSS approaches the cap."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_RSS_LIMIT_MIB = 11_000


def _rss_mib(pid: int) -> float | None:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    return None


def _process_group_rss_mib(pgid: int) -> float | None:
    total = 0.0
    found = False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            fields = stat.rsplit(")", 1)[1].split()
            process_group = int(fields[2])
        except (OSError, IndexError, ValueError):
            continue
        if process_group != pgid:
            continue
        rss = _rss_mib(int(entry.name))
        if rss is not None:
            total += rss
            found = True
    return total if found else None


def run_guarded(
    command: list[str],
    *,
    rss_log: Path,
    limit_mib: int = DEFAULT_RSS_LIMIT_MIB,
    poll_seconds: float = 1.0,
) -> int:
    if not command or limit_mib < 1 or poll_seconds <= 0:
        raise ValueError("a command, positive RSS limit, and positive poll interval are required")
    rss_log.parent.mkdir(parents=True, exist_ok=True)
    if rss_log.exists():
        raise FileExistsError(f"refusing to overwrite RSS guard log: {rss_log}")
    process = subprocess.Popen(command, start_new_session=True)
    peak = 0.0
    exceeded = False
    try:
        with rss_log.open("x") as stream:
            while process.poll() is None:
                current = _process_group_rss_mib(process.pid)
                if current is not None:
                    peak = max(peak, current)
                    row = {
                        "utc_epoch_seconds": time.time(),
                        "pid": process.pid,
                        "rss_mib": current,
                        "peak_rss_mib": peak,
                        "limit_mib": int(limit_mib),
                        "rss_scope": "guarded_process_group_including_workers",
                    }
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    if current >= limit_mib:
                        exceeded = True
                        print(
                            f"W2-Q RSS guard: PID {process.pid} reached "
                            f"{current:.1f} MiB (limit {limit_mib}); stopping only "
                            "the guarded process group.",
                            file=sys.stderr,
                            flush=True,
                        )
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        break
                time.sleep(poll_seconds)
        return 125 if exceeded else int(process.wait())
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rss-log", type=Path, required=True)
    parser.add_argument("--limit-mib", type=int, default=DEFAULT_RSS_LIMIT_MIB)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    raise SystemExit(
        run_guarded(
            command,
            rss_log=args.rss_log,
            limit_mib=args.limit_mib,
            poll_seconds=args.poll_seconds,
        )
    )


if __name__ == "__main__":
    main()
