"""Conservative Stage-2 encode accounting with mirrored local/remote ledgers.

The local flock is the dispatch coordinator lock. GPU code must call
`dispatch_batch` rather than invoking the vision tower directly. Reservations
are durable before dispatch; unclosed reservations count against every cap.
"""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


_THIS_FILE = Path(__file__).resolve()
ROOT = next(
    (
        parent
        for parent in _THIS_FILE.parents
        if (parent / "research/core_synthesis_2026_12_02/stage2").is_dir()
    ),
    None,
)
DEFAULT_LEDGER_DIR = (
    ROOT / "research/core_synthesis_2026_12_02/stage2/ledger"
    if ROOT is not None
    else Path.home() / "core2612/S2_S2C_forkenc/stage2_ledger"
)
GLOBAL_FORWARD_CAP = 9_520
DEFAULT_AGENT_CAPS = {"S2C_forkenc": 200}
REMOTE_HOST = "kuo"


class LedgerIntegrityError(RuntimeError):
    pass


class EncodeCapError(RuntimeError):
    pass


def _json_line(row: dict) -> bytes:
    return (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _parse_text(text: str, source: str) -> list[dict]:
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerIntegrityError(f"invalid JSON in {source}:{line_number}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("n_forward"), int):
            raise LedgerIntegrityError(f"invalid ledger row in {source}:{line_number}")
        rows.append(row)
    return rows


def _read_remote_ledgers(host: str = REMOTE_HOST) -> dict[str, list[dict]]:
    code = r"""
import base64, glob, json, os
out = {}
paths = set(glob.glob(os.path.expanduser("~/core2612/S2_*/ledger.jsonl")))
paths.update(glob.glob(os.path.expanduser("~/core2612/S2_*/ledger/ledger.jsonl")))
for path in sorted(paths):
    folder = os.path.basename(os.path.dirname(path))
    if folder == "ledger":
        folder = os.path.basename(os.path.dirname(os.path.dirname(path)))
    agent = folder[3:] if folder.startswith("S2_") else folder
    with open(path, "rb") as f:
        out.setdefault(agent, []).append(base64.b64encode(f.read()).decode("ascii"))
print(json.dumps(out, sort_keys=True))
"""
    remote_cmd = "python3 -c " + shlex.quote(code)
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=30",
            host,
            remote_cmd,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise LedgerIntegrityError(f"remote ledger read failed: {proc.stderr.strip()}")
    try:
        encoded = json.loads(proc.stdout)
        return {
            agent: [
                row
                for payload in payloads
                for row in _parse_text(
                    base64.b64decode(payload).decode(), f"remote:{agent}"
                )
            ]
            for agent, payloads in encoded.items()
        }
    except Exception as exc:
        raise LedgerIntegrityError("could not parse remote ledger response") from exc


def _local_ledgers(ledger_dir: Path) -> dict[str, list[dict]]:
    out = {}
    if not ledger_dir.exists():
        raise LedgerIntegrityError(f"local ledger directory missing: {ledger_dir}")
    for path in sorted(ledger_dir.glob("*.jsonl")):
        agent = path.stem
        out[agent] = _parse_text(path.read_text(), str(path))
    return out


def _canonical(row: dict) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"))


def ledger_snapshot(
    ledger_dir: str | Path = DEFAULT_LEDGER_DIR,
    *,
    remote_ledgers: dict[str, list[dict]] | None = None,
    remote_reader: Callable[[], dict[str, list[dict]]] | None = _read_remote_ledgers,
) -> dict:
    """Return a deduplicated count across every local and remote Stage-2 ledger.

    Mirrored copies are deduplicated. New `reserved` plus `ok`/`failed` rows
    count once per (agent,batch_id); legacy one-row entries count once per
    occurrence. Divergent copies of the same batch/status fail closed.
    """
    local = _local_ledgers(Path(ledger_dir))
    remote = remote_ledgers if remote_ledgers is not None else (remote_reader() if remote_reader else {})
    agents = sorted(set(local) | set(remote))
    per_agent: dict[str, int] = {}
    batch_groups: dict[tuple[str, str], list[dict]] = {}
    errors: list[str] = []

    for agent in agents:
        sources = []
        if agent in local:
            sources.append(local[agent])
        if agent in remote:
            sources.append(remote[agent])
        for rows in sources:
            for row in rows:
                row_agent = row.get("agent", agent)
                if row_agent != agent:
                    errors.append(f"agent mismatch in {agent} ledger: {row_agent}")
                    continue
                n = int(row["n_forward"])
                if n < 0:
                    errors.append(f"negative n_forward in {agent} ledger")
                    continue
                status = row.get("status")
                batch_id = row.get("batch_id")
                if status is not None or batch_id is not None:
                    if status not in {"reserved", "ok", "failed"} or not batch_id:
                        errors.append(f"malformed batch row in {agent} ledger")
                        continue
                    batch_groups.setdefault((agent, str(batch_id)), []).append(row)
                # Legacy rows are counted below after mirrored-copy
                # deduplication, preserving repeated rows within each source.
    batch_total_by_agent = {agent: 0 for agent in agents}
    for (agent, batch_id), rows in batch_groups.items():
        by_status: dict[str, dict] = {}
        all_n = []
        for row in rows:
            status = row["status"]
            canonical = _canonical(row)
            if status in by_status and _canonical(by_status[status]) != canonical:
                errors.append(f"divergent {status} rows for {agent}:{batch_id}")
            by_status.setdefault(status, row)
            all_n.append(int(row["n_forward"]))
        if len(set(all_n)) != 1:
            errors.append(f"n_forward mismatch for {agent}:{batch_id}")
        if "reserved" not in by_status:
            errors.append(f"missing reservation for {agent}:{batch_id}")
        if {"ok", "failed"}.issubset(by_status):
            errors.append(f"multiple terminal results for {agent}:{batch_id}")
        # Reservation and result are two records for one dispatched image set.
        batch_total_by_agent[agent] = batch_total_by_agent.get(agent, 0) + max(all_n)

    for agent in agents:
        local_rows = local.get(agent, [])
        remote_rows = remote.get(agent, [])
        # Legacy count is assigned below from the deduplicated total. Batch
        # count is separately accumulated and uses a max, never reserve+result.
        batch_total = batch_total_by_agent.get(agent, 0)
        # Compute per-agent mirrored legacy count by canonical row multiplicity.
        local_counts: dict[str, int] = {}
        remote_counts: dict[str, int] = {}
        for row in local_rows:
            if "batch_id" not in row and "status" not in row:
                k = _canonical(row)
                local_counts[k] = local_counts.get(k, 0) + 1
        for row in remote_rows:
            if "batch_id" not in row and "status" not in row:
                k = _canonical(row)
                remote_counts[k] = remote_counts.get(k, 0) + 1
        legacy = sum(
            int(json.loads(k)["n_forward"]) * max(local_counts.get(k, 0), remote_counts.get(k, 0))
            for k in set(local_counts) | set(remote_counts)
        )
        per_agent[agent] = legacy + batch_total

    if errors:
        raise LedgerIntegrityError("; ".join(sorted(set(errors))))
    return {
        "total_n_forward": sum(per_agent.values()),
        "per_agent": per_agent,
        "n_agents": len(per_agent),
    }


def ledger_total(
    ledger_dir: str | Path = DEFAULT_LEDGER_DIR,
    *,
    remote_ledgers: dict[str, list[dict]] | None = None,
    remote_reader: Callable[[], dict[str, list[dict]]] | None = _read_remote_ledgers,
) -> int:
    """Total forwards in all Stage-2 ledgers, counting pending reservations."""
    return int(
        ledger_snapshot(
            ledger_dir,
            remote_ledgers=remote_ledgers,
            remote_reader=remote_reader,
        )["total_n_forward"]
    )


@contextmanager
def _local_lock(ledger_dir: Path):
    ledger_dir.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_dir / ".stage2_encode.lock"
    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _append_local(ledger_dir: Path, agent: str, row: dict) -> None:
    path = ledger_dir / f"{agent}.jsonl"
    data = _json_line(row)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def _append_remote(row: dict, host: str = REMOTE_HOST) -> None:
    code = r"""
import fcntl, json, os, sys
row = json.loads(sys.stdin.read())
out = os.path.expanduser("~/core2612/S2_S2C_forkenc")
ledger = os.path.join(out, "ledger.jsonl")
lock = os.path.join(out, ".stage2_encode.lock")
line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
with open(lock, "a+") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    if os.path.exists(ledger):
        with open(ledger) as f:
            for raw in f:
                try:
                    old = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if row.get("batch_id") and row.get("status") and (
                    old.get("batch_id"), old.get("status")
                ) == (row.get("batch_id"), row.get("status")):
                    if old != row:
                        raise RuntimeError("divergent duplicate remote ledger batch/status")
                    print("duplicate")
                    raise SystemExit(0)
    fd = os.open(ledger, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)
    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
"""
    remote_cmd = "python3 -c " + shlex.quote(code)
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=30",
            host,
            remote_cmd,
        ],
        input=json.dumps(row, sort_keys=True),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise LedgerIntegrityError(f"remote ledger append failed: {proc.stderr.strip()}")


class Stage2LedgerCoordinator:
    def __init__(
        self,
        ledger_dir: str | Path = DEFAULT_LEDGER_DIR,
        *,
        agent: str = "S2C_forkenc",
        total_cap: int = GLOBAL_FORWARD_CAP,
        agent_cap: int = DEFAULT_AGENT_CAPS["S2C_forkenc"],
        remote_reader: Callable[[], dict[str, list[dict]]] | None = _read_remote_ledgers,
        remote_writer: Callable[[dict], None] | None = _append_remote,
        allow_legacy_coordinator_for_tests: bool = False,
    ):
        self.ledger_dir = Path(ledger_dir)
        self.agent = agent
        self.total_cap = int(total_cap)
        self.agent_cap = int(agent_cap)
        self.remote_reader = remote_reader
        self.remote_writer = remote_writer
        self.allow_legacy_coordinator_for_tests = bool(
            allow_legacy_coordinator_for_tests
        )

    def reserve_batch(
        self,
        *,
        n_forward: int,
        n_new_input_images: int,
        purpose: str,
        code_sha256: str,
        inputs_sha256: str,
        batch_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        if not self.allow_legacy_coordinator_for_tests:
            raise LedgerIntegrityError(
                "per-directory Stage2LedgerCoordinator is disabled for new work; "
                "use CanonicalLedgerClient so remote cap-check and reserve share "
                "the Stage-2 canonical lock"
            )
        if n_forward < 1 or not 0 <= n_new_input_images <= n_forward:
            raise ValueError("invalid forward/image counts")
        reserved_fields = {
            "agent", "utc", "purpose", "batch_id", "status", "n_forward",
            "n_new_input_images", "gpu_seconds", "code_sha256", "inputs_sha256",
        }
        if metadata and reserved_fields.intersection(metadata):
            raise ValueError("metadata cannot override ledger reservation fields")
        batch_id = batch_id or uuid.uuid4().hex
        row = {
            "agent": self.agent,
            "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": purpose,
            "batch_id": batch_id,
            "status": "reserved",
            "n_forward": int(n_forward),
            "n_new_input_images": int(n_new_input_images),
            "gpu_seconds": 0.0,
            "code_sha256": code_sha256,
            "inputs_sha256": inputs_sha256,
            **(metadata or {}),
        }
        with _local_lock(self.ledger_dir):
            existing = _local_ledgers(self.ledger_dir).get(self.agent, [])
            if any(row.get("batch_id") == batch_id for row in existing):
                raise ValueError(f"batch_id already reserved: {batch_id}")
            remote = self.remote_reader() if self.remote_reader else {}
            if any(
                row.get("batch_id") == batch_id
                for row in remote.get(self.agent, [])
            ):
                raise ValueError(f"batch_id already exists remotely: {batch_id}")
            snapshot = ledger_snapshot(
                self.ledger_dir, remote_ledgers=remote, remote_reader=None
            )
            used = snapshot["total_n_forward"]
            agent_used = snapshot["per_agent"].get(self.agent, 0)
            if used + n_forward > self.total_cap:
                raise EncodeCapError(f"Stage-2 cap {used}+{n_forward}>{self.total_cap}")
            if agent_used + n_forward > self.agent_cap:
                raise EncodeCapError(
                    f"{self.agent} cap {agent_used}+{n_forward}>{self.agent_cap}"
                )
            # Persist the local reservation first. If SSH fails, no forward is
            # dispatched; the reservation remains conservatively chargeable.
            _append_local(self.ledger_dir, self.agent, row)
            if self.remote_writer:
                self.remote_writer(row)
        return row

    def append_result(
        self,
        reservation: dict,
        *,
        status: str,
        gpu_seconds: float,
        metadata: dict | None = None,
    ) -> dict:
        if status not in {"ok", "failed"}:
            raise ValueError("result status must be ok or failed")
        if metadata and {
            "agent", "utc", "purpose", "batch_id", "status", "n_forward",
            "n_new_input_images", "gpu_seconds", "code_sha256", "inputs_sha256",
        }.intersection(metadata):
            raise ValueError("metadata cannot override ledger result fields")
        row = {
            **reservation,
            "utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "gpu_seconds": float(gpu_seconds),
            **(metadata or {}),
        }
        with _local_lock(self.ledger_dir):
            existing = _local_ledgers(self.ledger_dir).get(self.agent, [])
            if not any(
                row.get("batch_id") == reservation["batch_id"]
                and row.get("status") == "reserved"
                for row in existing
            ):
                raise LedgerIntegrityError(
                    f"missing local reservation for {reservation['batch_id']}"
                )
            if any(
                row.get("batch_id") == reservation["batch_id"]
                and row.get("status") in {"ok", "failed"}
                for row in existing
            ):
                raise LedgerIntegrityError(
                    f"result already recorded for {reservation['batch_id']}"
                )
            _append_local(self.ledger_dir, self.agent, row)
            if self.remote_writer:
                self.remote_writer(row)
        return row

    def dispatch_batch(
        self,
        forward: Callable[[], object],
        *,
        n_forward: int,
        n_new_input_images: int,
        purpose: str,
        code_sha256: str,
        inputs_sha256: str,
        metadata: dict | None = None,
        batch_id: str | None = None,
        timer: Callable[[], float] = time.perf_counter,
    ) -> tuple[object, float, str]:
        reservation = self.reserve_batch(
            n_forward=n_forward,
            n_new_input_images=n_new_input_images,
            purpose=purpose,
            code_sha256=code_sha256,
            inputs_sha256=inputs_sha256,
            batch_id=batch_id,
            metadata=metadata,
        )
        started = timer()
        try:
            value = forward()
        except BaseException:
            elapsed = max(0.0, timer() - started)
            try:
                self.append_result(
                    reservation,
                    status="failed",
                    gpu_seconds=elapsed,
                )
            except BaseException:
                # The durable reservation still accounts for the dispatched
                # batch even if result mirroring also fails.
                pass
            raise
        elapsed = max(0.0, timer() - started)
        self.append_result(reservation, status="ok", gpu_seconds=elapsed)
        return value, elapsed, reservation["batch_id"]
