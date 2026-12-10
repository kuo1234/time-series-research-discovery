"""Kuo shared-resource gates for the W2-R runner and fold supervisor."""
from __future__ import annotations

import fcntl
import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

MIN_FREE_GIB_TO_LAUNCH = 6
PAUSE_FREE_GIB_BELOW = 4
RESUME_FREE_GIB_AT = 6
MAX_GPU_PROCESSES = 10
MAX_TOTAL_GPU_FRACTION = 0.95
UNKNOWN_GPU_PROCESS_FRACTION = 0.25
W2R_AGENT = "S6_W2R"
W2R_GPU_SLOTS = (6, 7, 8, 9)


def free_available_gib() -> int:
    """Return procps ``free -g``'s integer available-memory column."""
    result = subprocess.run(
        ["free", "-g"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    lines = [line.split() for line in result.stdout.splitlines() if line.strip()]
    header = next((line for line in lines if line[0].lower() == "total"), None)
    memory = next((line for line in lines if line[0].lower() == "mem:"), None)
    if header is None or memory is None or "available" not in header:
        raise RuntimeError("cannot parse the available column from `free -g`")
    # The heading omits the label column that appears as Mem: in the row.
    index = header.index("available") + 1
    if index >= len(memory):
        raise RuntimeError("`free -g` Mem row is shorter than its header")
    return int(memory[index])


def wait_for_launch_memory(
    *,
    minimum_gib: int = MIN_FREE_GIB_TO_LAUNCH,
    poll_seconds: float = 15.0,
    on_wait=None,
) -> int:
    while True:
        available = free_available_gib()
        if available >= minimum_gib:
            return available
        if on_wait is not None:
            on_wait(available)
        time.sleep(poll_seconds)


def pause_if_critical(
    *,
    pause_below_gib: int = PAUSE_FREE_GIB_BELOW,
    resume_at_gib: int = RESUME_FREE_GIB_AT,
    poll_seconds: float = 15.0,
    on_pause=None,
) -> int:
    """Pause existing work below 4 GiB, and resume at the 6 GiB launch floor."""
    available = free_available_gib()
    if available >= pause_below_gib:
        return available
    if on_pause is not None:
        on_pause(available)
    return wait_for_launch_memory(
        minimum_gib=resume_at_gib,
        poll_seconds=poll_seconds,
        on_wait=on_pause,
    )


def pause_if_gpu_budget_exceeded(
    central_ledger: str | Path,
    *,
    poll_seconds: float = 15.0,
    on_pause=None,
) -> dict:
    """Keep existing work paused until shared GPU count/fraction limits recover."""
    while True:
        snapshot = gpu_resource_snapshot(central_ledger)
        if (
            len(snapshot["active_pids"]) <= MAX_GPU_PROCESSES
            and snapshot["total_fraction"] <= MAX_TOTAL_GPU_FRACTION + 1e-9
        ):
            return snapshot
        if on_pause is not None:
            on_pause(snapshot)
        time.sleep(poll_seconds)


def _gpu_pids() -> set[int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    pids = set()
    for line in result.stdout.splitlines():
        try:
            pids.add(int(line.strip().split(",", 1)[0]))
        except (TypeError, ValueError):
            continue
    return pids


def _pid_is_running(pid: int) -> bool:
    return pid > 0 and Path(f"/proc/{pid}").exists()


def gpu_resource_snapshot(
    central_ledger: str | Path,
    *,
    extra_fractions: dict[int, float] | None = None,
    fallback_fraction: float = UNKNOWN_GPU_PROCESS_FRACTION,
) -> dict:
    """Account for active GPU PIDs and reservations across slots 0–9."""
    root = Path(central_ledger).resolve().parent
    gpu_pids = _gpu_pids()
    owners: dict[int, tuple[float, str]] = {}
    for lock_dir in root.glob("gpu_slot[0-9].lock"):
        owner_path = next(
            (
                path
                for path in (lock_dir / "owner.json", lock_dir / "owner")
                if path.is_file()
            ),
            None,
        )
        if owner_path is None:
            continue
        try:
            owner = json.loads(owner_path.read_text())
            pid = int(owner["pid"])
            fraction = float(
                owner.get(
                    "memory_fraction",
                    owner.get("gpu_memory_fraction", fallback_fraction),
                )
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
        if (
            owner.get("host") != socket.gethostname()
            or not _pid_is_running(pid)
            or not 0.0 < fraction <= 1.0
        ):
            continue
        owners[pid] = (fraction, str(owner.get("agent", "unknown-owner")))

    extras = {
        int(pid): float(fraction)
        for pid, fraction in (extra_fractions or {}).items()
        if int(pid) > 0 and 0.0 < float(fraction) <= 1.0
    }
    active_pids = sorted(gpu_pids | set(owners) | set(extras))
    fractions = {}
    for pid in active_pids:
        if pid in owners:
            fraction, source = owners[pid][0], f"slot-owner:{owners[pid][1]}"
        elif pid in extras:
            fraction, source = extras[pid], "w2r-supervisor"
        else:
            fraction, source = float(fallback_fraction), "fallback"
        fractions[str(pid)] = {"fraction": fraction, "source": source}
    total = float(sum(row["fraction"] for row in fractions.values()))
    return {
        "gpu_pids": sorted(gpu_pids),
        "active_pids": active_pids,
        "fractions_by_pid": fractions,
        "total_fraction": total,
        "maximum_fraction": MAX_TOTAL_GPU_FRACTION,
    }


@contextmanager
def gpu_fraction_guard(central_ledger: str | Path):
    root = Path(central_ledger).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    guard_path = root / ".gpu_memory_fraction_guard"
    with guard_path.open("a+") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def _read_owner(lock_dir: Path) -> dict | None:
    for owner_path in (lock_dir / "owner.json", lock_dir / "owner"):
        try:
            return json.loads(owner_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
    return None


def _remove_stale_owned_slot(lock_dir: Path, *, owner: dict) -> bool:
    """Remove only a dead, same-host S7/W2-R reservation with a valid identity."""
    if owner.get("host") != socket.gethostname():
        return False
    if owner.get("agent") not in {W2R_AGENT, "S7_P1_STREAM", "S7_P1_B0_PARITY"}:
        return False
    try:
        pid = int(owner["pid"])
        slot = int(owner["slot"])
    except (KeyError, TypeError, ValueError):
        return False
    if _pid_is_running(pid) or lock_dir.name != f"gpu_slot{slot}.lock":
        return False
    stale = lock_dir.with_name(f".{lock_dir.name}.stale.{time.time_ns()}.{pid}")
    try:
        lock_dir.rename(stale)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        for owner_path in (stale / "owner.json", stale / "owner"):
            if owner_path.is_file():
                owner_path.unlink()
        stale.rmdir()
    except OSError:
        return False
    return True


def acquire_shared_gpu_slot(
    central_ledger: str | Path,
    *,
    run_id: str,
    requested_fraction: float,
    preferred_slots: tuple[int, ...] = W2R_GPU_SLOTS,
    wait: bool = True,
    poll_seconds: float = 15.0,
) -> tuple[Path, dict]:
    """Acquire a canonical shared GPU slot, waiting without consuming GPU."""
    if not 0.0 < requested_fraction <= 0.95:
        raise ValueError("requested W2-R fraction must be in (0, 0.95]")
    root = Path(central_ledger).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    while True:
        available_ram = free_available_gib()
        if available_ram < MIN_FREE_GIB_TO_LAUNCH:
            if not wait:
                raise MemoryError(
                    f"free -g available={available_ram}; launch floor is "
                    f"{MIN_FREE_GIB_TO_LAUNCH} GiB"
                )
            time.sleep(poll_seconds)
            continue

        blocked = None
        with gpu_fraction_guard(central_ledger):
            snapshot = gpu_resource_snapshot(central_ledger)
            active = set(snapshot["active_pids"])
            active.discard(os.getpid())
            total_fraction = sum(
                row["fraction"]
                for pid, row in snapshot["fractions_by_pid"].items()
                if int(pid) != os.getpid()
            )
            if len(active) + 1 > MAX_GPU_PROCESSES:
                blocked = {
                    "reason": "GPU_PROCESS_COUNT",
                    "active_pids": sorted(active),
                    "limit": MAX_GPU_PROCESSES,
                }
            elif total_fraction + requested_fraction > MAX_TOTAL_GPU_FRACTION + 1e-9:
                blocked = {
                    "reason": "GPU_FRACTION",
                    "active_fraction_sum": total_fraction,
                    "requested_fraction": requested_fraction,
                    "limit": MAX_TOTAL_GPU_FRACTION,
                }
            else:
                for slot in preferred_slots:
                    lock_dir = root / f"gpu_slot{int(slot)}.lock"
                    try:
                        lock_dir.mkdir()
                    except FileExistsError:
                        owner = _read_owner(lock_dir)
                        if owner is not None and _remove_stale_owned_slot(
                            lock_dir, owner=owner
                        ):
                            try:
                                lock_dir.mkdir()
                            except FileExistsError:
                                continue
                        else:
                            continue
                    owner = {
                        "agent": W2R_AGENT,
                        "host": socket.gethostname(),
                        "pid": os.getpid(),
                        "slot": int(slot),
                        "run_id": str(run_id),
                        "started_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%S%z", time.gmtime()
                        ),
                        "memory_fraction": float(requested_fraction),
                    }
                    owner_path = lock_dir / "owner.json"
                    temporary = lock_dir / f"owner.{os.getpid()}.tmp"
                    temporary.write_text(json.dumps(owner, sort_keys=True) + "\n")
                    os.replace(temporary, owner_path)
                    snapshot.update(
                        {
                            "reservation_slot": int(slot),
                            "reservation_fraction": float(requested_fraction),
                            "reservation_ram_free_gib": available_ram,
                        }
                    )
                    return lock_dir, snapshot
                blocked = {"reason": "NO_SHARED_SLOT_LOCK_AVAILABLE"}
        if not wait:
            raise RuntimeError(f"W2-R GPU slot reservation blocked: {blocked}")
        time.sleep(poll_seconds)


def release_shared_gpu_slot(lock_dir: str | Path, *, run_id: str) -> None:
    lock_dir = Path(lock_dir)
    owner_path = lock_dir / "owner.json"
    try:
        owner = json.loads(owner_path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if (
        owner.get("agent") != W2R_AGENT
        or owner.get("host") != socket.gethostname()
        or int(owner.get("pid", -1)) != os.getpid()
        or owner.get("run_id") != run_id
    ):
        return
    owner_path.unlink(missing_ok=True)
    try:
        lock_dir.rmdir()
    except OSError:
        pass


def wait_for_fold_fraction(
    central_ledger: str | Path,
    *,
    fold_pid: int,
    fraction: float,
    poll_seconds: float = 15.0,
) -> dict:
    """Supervisor-side fraction snapshot including not-yet-visible W2-R PIDs."""
    while True:
        available = free_available_gib()
        if available < MIN_FREE_GIB_TO_LAUNCH:
            time.sleep(poll_seconds)
            continue
        with gpu_fraction_guard(central_ledger):
            snapshot = gpu_resource_snapshot(
                central_ledger, extra_fractions={fold_pid: fraction}
            )
            if (
                len(snapshot["active_pids"]) <= MAX_GPU_PROCESSES
                and snapshot["total_fraction"] <= MAX_TOTAL_GPU_FRACTION + 1e-9
            ):
                return {
                    **snapshot,
                    "free_gib": available,
                }
        time.sleep(poll_seconds)
