"""kuo GPU-slot guard for E1 and other non-Stage-7 GPU work.

* mkdir-atomic ``gpu_slot{6..9}.lock`` with an ``owner.json`` file; only our
  own lock is ever removed;
* no ``free -g >= 20 GiB`` gate any more; the OOM safety floor is: start a new process only
  with >= 6 GiB available;
* optional waiting for a free slot; slots 0–5 remain prioritized for Stage 7.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import socket
import time
from pathlib import Path
from typing import Callable, Iterator

SLOTS = tuple(range(6, 10))
MIN_AVAILABLE_GIB_TO_START = 6
GPU_MEMORY_FRACTION = 0.05


def available_gib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // (1024 * 1024)
    raise RuntimeError("MemAvailable not found")


@contextlib.contextmanager
def slot_guard(
    *,
    agent: str,
    purpose: str,
    lock_root: Path | None = None,
    wait_seconds: float = 0.0,
    poll_seconds: float = 30.0,
    available_fn: Callable[[], int] = available_gib,
    log: Callable[[str], None] = lambda message: None,
) -> Iterator[Path]:
    root = lock_root or Path(
        os.environ.get("S6_GPU_LOCK_ROOT", str(Path.home() / "core2612" / "S4_LEDGER"))
    )
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + float(wait_seconds)
    lock = None
    while lock is None:
        for slot in SLOTS:
            candidate = root / f"gpu_slot{slot}.lock"
            try:
                candidate.mkdir()
                lock = candidate
                break
            except FileExistsError:
                continue
        if lock is None:
            if time.monotonic() >= deadline:
                raise RuntimeError("no approved kuo GPU slot (gpu_slot6..9) is available")
            log("all gpu slots busy; waiting")
            time.sleep(poll_seconds)
    try:
        owner_path = lock / "owner.json"
        owner_tmp = lock / f"owner.{os.getpid()}.tmp"
        owner_tmp.write_text(
            json.dumps(
                {
                    "agent": str(agent),
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "memory_fraction": GPU_MEMORY_FRACTION,
                    "purpose": str(purpose),
                    "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
                sort_keys=True,
            )
            + "\n"
        )
        os.replace(owner_tmp, owner_path)
        free = available_fn()
        if free < MIN_AVAILABLE_GIB_TO_START:
            raise RuntimeError(
                f"kuo: only {free} GiB RAM available; a new process needs >= "
                f"{MIN_AVAILABLE_GIB_TO_START} GiB (OOM safety floor)"
            )
        yield lock
    finally:
        (lock / "owner.json").unlink(missing_ok=True)
        lock.rmdir()


__all__ = ["MIN_AVAILABLE_GIB_TO_START", "available_gib", "slot_guard"]
