"""Shared kuo GPU-slot and host-memory preflight for Stage 6 runners."""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import socket
import subprocess
from pathlib import Path
from typing import Iterator

KUO_GPU_SLOTS = tuple(range(6))
KUO_MIN_AVAILABLE_GIB = 20


def available_memory_gib(*, runner=subprocess.run) -> int:
    completed = runner(
        ["free", "-g"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    rows = [
        row.split()
        for row in completed.stdout.splitlines()
        if row.startswith("Mem:")
    ]
    if not rows or len(rows[0]) < 7:
        raise RuntimeError("could not read kuo available memory from free -g")
    return int(rows[0][6])


@contextlib.contextmanager
def kuo_gpu_slot_guard(
    *,
    agent: str,
    purpose: str,
    lock_root: Path | None = None,
    runner=subprocess.run,
) -> Iterator[Path]:
    """Hold one shared slot0–5 lock and check >=20 GiB available RAM."""
    root = lock_root or Path(
        os.environ.get(
            "S6_GPU_LOCK_ROOT",
            str(Path.home() / "core2612" / "S4_LEDGER"),
        )
    )
    root.mkdir(parents=True, exist_ok=True)
    lock = None
    for slot in KUO_GPU_SLOTS:
        candidate = root / f"gpu_slot{slot}.lock"
        try:
            candidate.mkdir()
            lock = candidate
            break
        except FileExistsError:
            continue
    if lock is None:
        raise RuntimeError("no approved kuo GPU slot (gpu_slot0..5) is available")

    try:
        (lock / "owner").write_text(
            json.dumps(
                {
                    "agent": str(agent),
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "purpose": str(purpose),
                    "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
                sort_keys=True,
            )
            + "\n"
        )
        available = available_memory_gib(runner=runner)
        if available < KUO_MIN_AVAILABLE_GIB:
            raise RuntimeError(
                "kuo GPU work requires >=20 GiB available RAM, "
                f"got {available} GiB"
            )
        yield lock
    finally:
        (lock / "owner").unlink(missing_ok=True)
        lock.rmdir()


__all__ = [
    "KUO_GPU_SLOTS",
    "KUO_MIN_AVAILABLE_GIB",
    "available_memory_gib",
    "kuo_gpu_slot_guard",
]
