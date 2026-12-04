"""Shared Stage-2 canonical ledger client and lock-protected server.

The server is installed at ~/core2612/S2_LEDGER/canonical_ledger.py. Every
Stage-2 runner calls that one server over SSH; only the server owns the
canonical flock and performs cap-check plus durable reservation.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


SERVER_ROOT = Path.home() / "core2612" / "S2_LEDGER"
CANONICAL_LEDGER_NAME = "canonical_ledger.jsonl"
CANONICAL_LOCK_NAME = "canonical.lock"
DEFAULT_REMOTE_HOST = "kuo"
POLICY = {
    "format_version": 1,
    "forward_caps": {
        "all_stage2": 9520,
        "exploration": 7000,
        "confirm": 2520,
        "pilot_phase": {
            "smoke": 108,
            "M": 2450,
            "D_main": 1400,
            "D_sham": 1400,
            "other_exploration": 0,
        },
    },
    "pilot_arm_caps": {
        "D_sham": {
            "D_SHAM_KB": 700,
            "D_SHAM_INTERP": 700,
        },
    },
    "pilot_max_attempts": {
        "D_sham": {
            "D_SHAM_KB": 2,
            "D_SHAM_INTERP": 2,
        },
    },
    "pilot_history_forwards": 182,
    "gpu_device_hours_cap": 4.0,
}
TERMINAL_STATUSES = {"ok", "failed", "aborted"}
PILOT_PHASES = {"smoke", "M", "D_main", "D_sham"}


class CanonicalLedgerError(RuntimeError):
    """Fail-closed canonical accounting, policy, or mirror error."""


class EncodeCapError(CanonicalLedgerError):
    """A forward reservation would exceed a Stage-2 or phase cap."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_line(row: dict) -> bytes:
    return (_canonical_json(row) + "\n").encode()


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CanonicalLedgerError(
                f"invalid JSON in {path}:{line_number}"
            ) from exc
        if not isinstance(row, dict):
            raise CanonicalLedgerError(f"non-object ledger row in {path}:{line_number}")
        rows.append(row)
    return rows


def _fsync_append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, _json_line(row))
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _finite_nonnegative(value: object, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CanonicalLedgerError(f"{field} must be a finite non-negative number") from exc
    if not math.isfinite(number) or number < 0:
        raise CanonicalLedgerError(f"{field} must be a finite non-negative number")
    return number


def _account(rows: list[dict], policy: dict | None = None) -> dict:
    policy = policy or POLICY
    imports: dict[str, dict] = {}
    reservations: dict[str, dict] = {}
    results: dict[str, dict] = {}
    allocations: list[dict] = []
    committed_before_allocation = 0
    confirm_before_allocation = 0
    terminal_before_allocation: set[str] = set()
    reservations_before_allocation: set[str] = set()
    allocation_seen = False
    effective_confirm_cap = int(policy["forward_caps"]["confirm"])

    for row in rows:
        event = row.get("event")
        batch_id = row.get("batch_id")
        if not batch_id:
            raise CanonicalLedgerError("canonical row is missing batch_id")
        if event == "history_import":
            if batch_id in imports:
                raise CanonicalLedgerError(f"duplicate history import {batch_id}")
            imports[batch_id] = row
            if row.get("scope") == "confirmation":
                confirm_before_allocation += int(row.get("n_forward", 0))
            committed_before_allocation += int(row.get("n_forward", 0))
        elif event == "reservation":
            if allocation_seen and row.get("scope") == "exploration":
                raise CanonicalLedgerError(
                    "exploration reservations are closed after confirmation allocation"
                )
            if batch_id in reservations:
                raise CanonicalLedgerError(f"duplicate reservation {batch_id}")
            reservations[batch_id] = row
            reservations_before_allocation.add(batch_id)
            committed_before_allocation += int(row.get("n_forward", 0))
            if row.get("scope") == "confirmation":
                confirm_before_allocation += int(row.get("n_forward", 0))
        elif event == "result":
            if batch_id in results:
                raise CanonicalLedgerError(f"duplicate result {batch_id}")
            results[batch_id] = row
            terminal_before_allocation.add(batch_id)
        elif event == "allocation":
            if allocation_seen:
                raise CanonicalLedgerError("confirmation allocation may be recorded only once")
            allocation_seen = True
            if row.get("type") != "allocation" or row.get("phase") != "confirm":
                raise CanonicalLedgerError("malformed confirmation allocation event")
            cap = row.get("cap")
            if not isinstance(cap, int) or isinstance(cap, bool):
                raise CanonicalLedgerError("confirmation allocation cap must be an integer")
            if row.get("approved_by") != "root":
                raise CanonicalLedgerError("confirmation allocation requires approved_by='root'")
            prereg_sha = row.get("prereg_sha256")
            if not isinstance(prereg_sha, str) or re.fullmatch(r"[0-9a-f]{64}", prereg_sha) is None:
                raise CanonicalLedgerError("confirmation allocation requires a prereg SHA-256")
            if row.get("pilot_closed") is not True:
                raise CanonicalLedgerError("confirmation allocation requires pilot_closed=true")
            if confirm_before_allocation:
                raise CanonicalLedgerError(
                    "confirmation allocation must precede all confirmation reservations"
                )
            if reservations_before_allocation - terminal_before_allocation:
                raise CanonicalLedgerError(
                    "confirmation allocation cannot precede unfinished GPU reservations"
                )
            if cap < int(policy["forward_caps"]["confirm"]):
                raise CanonicalLedgerError(
                    "confirmation allocation cannot reduce the protected 2,520 base cap"
                )
            maximum = int(policy["forward_caps"]["all_stage2"]) - committed_before_allocation
            if cap > maximum:
                raise CanonicalLedgerError(
                    f"confirmation cap allocation {cap} exceeds "
                    f"9,520-current committed forwards ({maximum})"
                )
            effective_confirm_cap = cap
            allocations.append(row)
        else:
            raise CanonicalLedgerError(f"unknown canonical ledger event {event!r}")

    unknown_results = set(results) - set(reservations)
    if unknown_results:
        raise CanonicalLedgerError(
            f"result without reservation: {sorted(unknown_results)}"
        )

    total = 0
    exploration = 0
    confirmation = 0
    history_import_forwards = 0
    phases: dict[str, int] = {}
    phase_used: dict[str, int] = {}
    phase_reserved: dict[str, int] = {}
    phase_arm_forwards: dict[str, int] = {}
    gpu_hours = 0.0
    outstanding_jobs: list[dict] = []

    for row in imports.values():
        n_forward = row.get("n_forward")
        if not isinstance(n_forward, int) or n_forward < 0:
            raise CanonicalLedgerError("history import has invalid n_forward")
        scope = row.get("scope")
        if scope not in {"exploration", "confirmation"}:
            raise CanonicalLedgerError("history import has invalid scope")
        total += n_forward
        history_import_forwards += n_forward
        phase = str(row.get("phase", "legacy_history"))
        phases[phase] = phases.get(phase, 0) + n_forward
        phase_used[phase] = phase_used.get(phase, 0) + n_forward
        if scope == "exploration":
            exploration += n_forward
        elif scope == "confirmation":
            confirmation += n_forward
        gpu_hours += _finite_nonnegative(
            row.get("gpu_device_hours", 0.0), "gpu_device_hours"
        )

    for batch_id, row in reservations.items():
        n_forward = row.get("n_forward")
        if not isinstance(n_forward, int) or n_forward < 1:
            raise CanonicalLedgerError(f"reservation {batch_id} has invalid n_forward")
        scope = row.get("scope")
        phase = row.get("phase")
        if scope not in {"exploration", "confirmation"}:
            raise CanonicalLedgerError(f"reservation {batch_id} has invalid scope")
        if not isinstance(phase, str) or not phase:
            raise CanonicalLedgerError(f"reservation {batch_id} has invalid phase")
        total += n_forward
        phases[phase] = phases.get(phase, 0) + n_forward
        arm = row.get("arm")
        if isinstance(arm, str):
            arm_key = f"{phase}|{arm}"
            phase_arm_forwards[arm_key] = phase_arm_forwards.get(arm_key, 0) + n_forward
        if scope == "exploration":
            exploration += n_forward
        else:
            confirmation += n_forward
        reserved_hours = _finite_nonnegative(
            row.get("gpu_device_hours_reserved"), "gpu_device_hours_reserved"
        )
        result = results.get(batch_id)
        if result is None:
            gpu_hours += reserved_hours
            phase_reserved[phase] = phase_reserved.get(phase, 0) + n_forward
            if row.get("gpu_job_id"):
                outstanding_jobs.append(
                    {
                        "batch_id": batch_id,
                        "gpu_job_id": row["gpu_job_id"],
                        "reserved_device_hours": reserved_hours,
                        "phase": phase,
                        "n_forward": n_forward,
                        "status": "unfinished_reservation",
                    }
                )
        else:
            phase_used[phase] = phase_used.get(phase, 0) + n_forward
            if result.get("status") not in TERMINAL_STATUSES:
                raise CanonicalLedgerError(f"invalid result status for {batch_id}")
            actual_hours = _finite_nonnegative(
                result.get("gpu_device_hours_actual"), "gpu_device_hours_actual"
            )
            if actual_hours > reserved_hours + 1e-12:
                raise CanonicalLedgerError(
                    f"GPU hours for {batch_id} exceed its durable reservation"
                )
            gpu_hours += actual_hours

    caps = policy["forward_caps"]
    exploration_remaining = max(0, int(caps["exploration"]) - exploration)
    nonconfirm_forwards = total - confirmation
    pilot_end_confirm_cap = min(
        int(caps["all_stage2"]) - nonconfirm_forwards,
        int(caps["confirm"]) + exploration_remaining,
    )
    phase_caps = {
        phase: {
            "used": phase_used.get(phase, 0),
            "reserved": phase_reserved.get(phase, 0),
            "used_or_reserved": phases.get(phase, 0),
            "cap": int(cap),
            "remaining": max(0, int(cap) - phases.get(phase, 0)),
        }
        for phase, cap in caps["pilot_phase"].items()
    }
    phase_caps["legacy_history"] = {
        "used": phase_used.get("legacy_history", 0),
        "reserved": 0,
        "used_or_reserved": phases.get("legacy_history", 0),
        "cap": None,
        "remaining": None,
    }
    phase_caps["confirm"] = {
        "used": phase_used.get("confirm", 0),
        "reserved": phase_reserved.get("confirm", 0),
        "used_or_reserved": phases.get("confirm", 0),
        "cap": effective_confirm_cap,
        "remaining": max(0, effective_confirm_cap - phases.get("confirm", 0)),
    }
    if total > int(caps["all_stage2"]):
        raise EncodeCapError(f"Stage-2 total {total}>{caps['all_stage2']}")
    if exploration > int(caps["exploration"]):
        raise EncodeCapError(f"exploration total {exploration}>{caps['exploration']}")
    if confirmation > effective_confirm_cap:
        raise EncodeCapError(
            f"confirmation total {confirmation}>{effective_confirm_cap}"
        )
    for phase, cap in caps["pilot_phase"].items():
        if phases.get(phase, 0) > int(cap):
            raise EncodeCapError(f"phase {phase} total {phases[phase]}>{cap}")
    if gpu_hours > float(policy["gpu_device_hours_cap"]) + 1e-12:
        raise EncodeCapError(
            f"GPU-device-hour total {gpu_hours}>{policy['gpu_device_hours_cap']}"
        )
    return {
        "total_forwards": total,
        "history_import_forwards": history_import_forwards,
        "exploration_forwards": exploration,
        "confirmation_forwards": confirmation,
        "phase_forwards": dict(sorted(phases.items())),
        "phase_arm_forwards": dict(sorted(phase_arm_forwards.items())),
        "phase_caps": phase_caps,
        "confirmation_base_cap": int(caps["confirm"]),
        "confirmation_allocated_cap": effective_confirm_cap,
        "confirmation_extra_allocation": max(
            0, effective_confirm_cap - int(caps["confirm"])
        ),
        "pilot_end_confirmation_max_if_no_allocation": pilot_end_confirm_cap,
        "n_allocations": len(allocations),
        "gpu_device_hours_used_or_reserved": gpu_hours,
        "unfinished_jobs": sorted(outstanding_jobs, key=lambda item: item["batch_id"]),
        "n_history_imports": len(imports),
        "n_reserved_batches": len(reservations),
        "n_terminal_batches": len(results),
    }


class CanonicalLedgerStore:
    """One local filesystem implementation of the canonical remote transaction.

    `directory` is injectable only for isolated tests. Production server requests
    always instantiate it with SERVER_ROOT.
    """

    def __init__(self, directory: str | Path, policy: dict | None = None):
        self.directory = Path(directory)
        self.ledger_path = self.directory / CANONICAL_LEDGER_NAME
        self.lock_path = self.directory / CANONICAL_LOCK_NAME
        self.policy = json.loads(_canonical_json(policy or POLICY))

    def _check_caps(self, rows: list[dict], candidate: dict | None = None) -> dict:
        current = _account(rows, self.policy)
        projected_rows = rows + ([] if candidate is None else [candidate])
        projected = _account(projected_rows, self.policy)
        caps = self.policy["forward_caps"]
        if projected["total_forwards"] > caps["all_stage2"]:
            raise EncodeCapError(
                f"Stage-2 cap {current['total_forwards']}+"
                f"{candidate['n_forward'] if candidate else 0}>{caps['all_stage2']}"
            )
        if projected["exploration_forwards"] > caps["exploration"]:
            raise EncodeCapError(
                f"exploration cap {projected['exploration_forwards']}>{caps['exploration']}"
            )
        if projected["confirmation_forwards"] > projected["confirmation_allocated_cap"]:
            raise EncodeCapError(
                f"confirmation cap {projected['confirmation_forwards']}>"
                f"{projected['confirmation_allocated_cap']}"
            )
        for phase, cap in caps["pilot_phase"].items():
            used = projected["phase_forwards"].get(phase, 0)
            if used > cap:
                raise EncodeCapError(f"phase {phase} cap {used}>{cap}")
        if candidate and candidate.get("agent") == "S2C_forkenc_pilot_v1p":
            bundle_sha = candidate.get("bundle_sha256")
            if not isinstance(bundle_sha, str) or re.fullmatch(
                r"[0-9a-f]{64}", bundle_sha
            ) is None:
                raise CanonicalLedgerError(
                    "pilot reservations require a lowercase freeze-bundle SHA-256"
                )
            if not isinstance(candidate.get("arm"), str) or not candidate["arm"]:
                raise CanonicalLedgerError("pilot reservations require a named arm")
            history_forwards = sum(
                int(row.get("n_forward", 0))
                for row in rows
                if row.get("event") == "history_import"
            )
            expected_history = int(self.policy.get("pilot_history_forwards", 182))
            if history_forwards != expected_history:
                raise CanonicalLedgerError(
                    f"pilot requires fixed historical import {expected_history}, "
                    f"found {history_forwards}"
                )
            phase = candidate.get("phase")
            if phase in {"M", "D_main", "D_sham"}:
                successful_smoke_batches = set()
                for smoke in rows:
                    if smoke.get("event") != "reservation" or smoke.get("phase") != "smoke":
                        continue
                    result = next(
                        (
                            event for event in rows
                            if event.get("event") == "result"
                            and event.get("batch_id") == smoke.get("batch_id")
                            and event.get("status") == "ok"
                        ),
                        None,
                    )
                    if (
                        result is not None
                        and isinstance(bundle_sha, str)
                        and result.get("n_forward_completed")
                        == smoke.get("n_forward")
                        and smoke.get("bundle_sha256") == bundle_sha
                        and result.get("bundle_sha256") == bundle_sha
                    ):
                        successful_smoke_batches.add(smoke.get("batch_id"))
                if not successful_smoke_batches:
                    raise CanonicalLedgerError(
                        f"{phase} reservation requires a successful smoke receipt "
                        "for the same freeze bundle"
                    )
            if phase == "D_sham":
                arm = candidate.get("arm")
                arm_caps = self.policy.get("pilot_arm_caps", {}).get("D_sham", {})
                attempts = self.policy.get("pilot_max_attempts", {}).get("D_sham", {})
                if arm not in arm_caps or arm not in attempts:
                    raise CanonicalLedgerError(
                        f"D_sham reservation requires a registered arm, got {arm!r}"
                    )
                matching = [
                    row for row in rows
                    if row.get("event") == "reservation"
                    and row.get("agent") == "S2C_forkenc_pilot_v1p"
                    and row.get("phase") == "D_sham"
                    and row.get("arm") == arm
                ]
                spent = sum(int(row.get("n_forward", 0)) for row in matching)
                attempts_used = len(matching)
                arm_cap = int(arm_caps[arm])
                if attempts_used >= int(attempts[arm]):
                    raise EncodeCapError(
                        f"D_sham {arm} retry limit "
                        f"{attempts_used}/{attempts[arm]} reached"
                    )
                if spent + int(candidate.get("n_forward", 0)) > arm_cap:
                    raise EncodeCapError(
                        f"D_sham {arm} cumulative forwards "
                        f"{spent}+{candidate.get('n_forward')}>{arm_cap}"
                    )
        if (
            projected["gpu_device_hours_used_or_reserved"]
            > float(self.policy["gpu_device_hours_cap"]) + 1e-12
        ):
            raise EncodeCapError(
                "GPU-device-hour cap "
                f"{projected['gpu_device_hours_used_or_reserved']}>"
                f"{self.policy['gpu_device_hours_cap']}"
            )
        return projected

    def allocate_confirmation(
        self,
        *,
        cap: int,
        approved_by: str,
        prereg_sha256: str,
        pilot_closed: bool,
        allocation_id: str | None = None,
    ) -> dict:
        """Raise the cumulative confirmation cap with one signed allocation.

        `cap` is the resulting total confirmation phase cap, not an additive
        number. It can consume the unspent exploration allowance only after the
        root approver certifies that the pilot is closed.
        """
        if not isinstance(cap, int) or isinstance(cap, bool):
            raise CanonicalLedgerError("confirmation allocation cap must be an integer")
        if approved_by != "root":
            raise CanonicalLedgerError("confirmation allocation requires approved_by='root'")
        if re.fullmatch(r"[0-9a-f]{64}", prereg_sha256 or "") is None:
            raise CanonicalLedgerError("prereg_sha256 must be a lowercase SHA-256")
        if pilot_closed is not True:
            raise CanonicalLedgerError("pilot_closed=true is required")
        row = {
            "event": "allocation",
            "type": "allocation",
            "batch_id": allocation_id or f"confirm-cap-{uuid.uuid4().hex}",
            "utc": datetime.now(timezone.utc).isoformat(),
            "phase": "confirm",
            "cap": cap,
            "approved_by": approved_by,
            "prereg_sha256": prereg_sha256,
            "pilot_closed": True,
        }
        with _file_lock(self.lock_path):
            rows = _read_rows(self.ledger_path)
            if any(old.get("event") == "allocation" for old in rows):
                raise CanonicalLedgerError("confirmation allocation already exists")
            snapshot = _account(rows, self.policy)
            if snapshot["unfinished_jobs"]:
                raise CanonicalLedgerError(
                    "cannot allocate confirmation cap while GPU jobs are unfinished"
                )
            if snapshot["confirmation_forwards"]:
                raise CanonicalLedgerError(
                    "confirmation allocation must be recorded before confirm reservations"
                )
            maximum = int(self.policy["forward_caps"]["all_stage2"]) - snapshot["total_forwards"]
            if cap > maximum:
                raise EncodeCapError(
                    f"confirmation allocation {cap}>{maximum} "
                    "(9,520 minus all used/reserved forwards)"
                )
            if cap < int(self.policy["forward_caps"]["confirm"]):
                raise CanonicalLedgerError(
                    "allocation cap cannot reduce the protected 2,520 confirmation baseline"
                )
            projected = _account(rows + [row], self.policy)
            if projected["confirmation_allocated_cap"] != cap:
                raise CanonicalLedgerError("allocation did not set the requested confirmation cap")
            _fsync_append(self.ledger_path, row)
        return {"row": row, "snapshot": projected}

    def import_history(self, history: dict) -> dict:
        """Import a deduplicated historical ledger total exactly once."""
        batch_id = str(history.get("batch_id", ""))
        n_forward = history.get("n_forward")
        scope = history.get("scope")
        if not batch_id or not isinstance(n_forward, int) or n_forward < 0:
            raise CanonicalLedgerError("history import requires batch_id and n_forward")
        if scope not in {"exploration", "confirmation"}:
            raise CanonicalLedgerError("history import requires a valid scope")
        row = {
            "event": "history_import",
            "batch_id": batch_id,
            "utc": datetime.now(timezone.utc).isoformat(),
            "scope": scope,
            "phase": "legacy_history",
            "agent": "stage2-history-import",
            "n_forward": n_forward,
            "gpu_device_hours": _finite_nonnegative(
                history.get("gpu_device_hours", 0.0), "gpu_device_hours"
            ),
            "source_sha256": str(history.get("source_sha256", "")),
            "source_rows": int(history.get("source_rows", 0)),
            "source_agents": history.get("source_agents", []),
            "notes": str(history.get("notes", "")),
        }
        with _file_lock(self.lock_path):
            rows = _read_rows(self.ledger_path)
            matching = [r for r in rows if r.get("batch_id") == batch_id]
            if matching:
                if len(matching) == 1 and matching[0].get("event") == "history_import":
                    existing = dict(matching[0])
                    existing.pop("utc", None)
                    proposed = dict(row)
                    proposed.pop("utc", None)
                    if existing != proposed:
                        raise CanonicalLedgerError("history import batch_id conflicts")
                    return matching[0]
                raise CanonicalLedgerError("history import batch_id already used")
            if rows:
                raise CanonicalLedgerError(
                    "history must be imported before any forward reservation"
                )
            self._check_caps(rows, row)
            _fsync_append(self.ledger_path, row)
        return row

    def reserve(
        self,
        *,
        agent: str,
        scope: str,
        phase: str,
        n_forward: int,
        n_new_input_images: int,
        purpose: str,
        code_sha256: str,
        inputs_sha256: str,
        gpu_job_id: str,
        gpu_device_hours_reserved: float,
        batch_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        if not agent or not purpose or not gpu_job_id:
            raise CanonicalLedgerError("agent, purpose, and gpu_job_id are required")
        if not isinstance(n_forward, int) or n_forward < 1:
            raise CanonicalLedgerError("n_forward must be a positive integer")
        if not isinstance(n_new_input_images, int) or not 0 <= n_new_input_images <= n_forward:
            raise CanonicalLedgerError("invalid n_new_input_images")
        if scope not in {"exploration", "confirmation"}:
            raise CanonicalLedgerError("scope must be exploration or confirmation")
        if scope == "confirmation" and phase != "confirm":
            raise CanonicalLedgerError("confirmation scope requires phase='confirm'")
        if scope == "exploration" and phase == "confirm":
            raise CanonicalLedgerError("phase='confirm' cannot use exploration scope")
        phase_caps = self.policy["forward_caps"]["pilot_phase"]
        if phase not in phase_caps and phase != "confirm":
            raise CanonicalLedgerError(f"unregistered Stage-2 phase {phase!r}")
        if not code_sha256 or not inputs_sha256:
            raise CanonicalLedgerError("code and input SHA-256 are required")
        reserved_hours = _finite_nonnegative(
            gpu_device_hours_reserved, "gpu_device_hours_reserved"
        )
        if reserved_hours <= 0:
            raise CanonicalLedgerError(
                "a forward reservation must reserve positive GPU-device hours"
            )
        protected = {
            "event", "batch_id", "status", "agent", "scope", "phase", "n_forward",
            "n_new_input_images", "purpose", "code_sha256", "inputs_sha256",
            "gpu_job_id", "gpu_device_hours_reserved", "utc",
        }
        if metadata and protected.intersection(metadata):
            raise CanonicalLedgerError("metadata cannot override reservation fields")
        if phase == "D_sham":
            if not metadata or not isinstance(metadata.get("arm"), str):
                raise CanonicalLedgerError("D_sham reservation requires metadata.arm")
        row = {
            "event": "reservation",
            "batch_id": batch_id or uuid.uuid4().hex,
            "status": "reserved",
            "utc": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "scope": scope,
            "phase": phase,
            "n_forward": n_forward,
            "n_new_input_images": n_new_input_images,
            "purpose": purpose,
            "code_sha256": code_sha256,
            "inputs_sha256": inputs_sha256,
            "gpu_job_id": gpu_job_id,
            "gpu_device_hours_reserved": reserved_hours,
            **(metadata or {}),
        }
        with _file_lock(self.lock_path):
            rows = _read_rows(self.ledger_path)
            if any(r.get("batch_id") == row["batch_id"] for r in rows):
                raise CanonicalLedgerError(f"batch_id already exists: {row['batch_id']}")
            snapshot = self._check_caps(rows, row)
            # This append is the durable commit point for the cap-check/reserve
            # transaction. No runner may dispatch before it succeeds.
            _fsync_append(self.ledger_path, row)
        return {"row": row, "snapshot": snapshot}

    def finish(
        self,
        *,
        batch_id: str,
        status: str,
        gpu_device_hours_actual: float,
        result_metadata: dict | None = None,
    ) -> dict:
        if status not in TERMINAL_STATUSES:
            raise CanonicalLedgerError(f"invalid terminal status {status!r}")
        actual_hours = _finite_nonnegative(
            gpu_device_hours_actual, "gpu_device_hours_actual"
        )
        protected = {"event", "batch_id", "status", "utc", "gpu_device_hours_actual"}
        if result_metadata and protected.intersection(result_metadata):
            raise CanonicalLedgerError("result metadata cannot override result fields")
        with _file_lock(self.lock_path):
            rows = _read_rows(self.ledger_path)
            reservations = [
                row for row in rows
                if row.get("event") == "reservation" and row.get("batch_id") == batch_id
            ]
            results = [
                row for row in rows
                if row.get("event") == "result" and row.get("batch_id") == batch_id
            ]
            if len(reservations) != 1:
                raise CanonicalLedgerError(f"missing/duplicate reservation {batch_id}")
            if results:
                existing = results[0]
                if (
                    existing.get("status") == status
                    and existing.get("gpu_device_hours_actual") == actual_hours
                ):
                    return existing
                raise CanonicalLedgerError(f"terminal result already exists for {batch_id}")
            reserved_hours = float(reservations[0]["gpu_device_hours_reserved"])
            if actual_hours > reserved_hours + 1e-12:
                raise CanonicalLedgerError(
                    f"actual GPU hours {actual_hours} exceed reservation {reserved_hours}"
                )
            row = {
                "event": "result",
                "batch_id": batch_id,
                "status": status,
                "utc": datetime.now(timezone.utc).isoformat(),
                "gpu_device_hours_actual": actual_hours,
                **(result_metadata or {}),
            }
            _fsync_append(self.ledger_path, row)
        return row

    def snapshot(self) -> dict:
        with _file_lock(self.lock_path):
            rows = _read_rows(self.ledger_path)
            summary = _account(rows, self.policy)
        return {"summary": summary, "events": rows, "policy": self.policy}


def _mirror_append(path: Path, row: dict) -> None:
    """Append a canonical event locally, preserving the same batch_id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with _file_lock(lock_path):
        rows = _read_rows(path)
        matching = [
            old for old in rows
            if (old.get("event"), old.get("batch_id"))
            == (row.get("event"), row.get("batch_id"))
        ]
        if matching:
            if len(matching) == 1 and matching[0] == row:
                return
            raise CanonicalLedgerError(
                f"local mirror diverges for {row.get('batch_id')}:{row.get('event')}"
            )
        _fsync_append(path, row)


def _remote_request(
    request: dict,
    *,
    host: str = DEFAULT_REMOTE_HOST,
    timeout: int = 30,
) -> dict:
    remote_command = (
        'python3 "$HOME/core2612/S2_LEDGER/canonical_ledger.py"'
    )
    try:
        process = subprocess.run(
            [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=30",
                host,
                remote_command,
            ],
            input=_canonical_json(request),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CanonicalLedgerError(f"canonical ledger RPC failed: {exc}") from exc
    try:
        payload = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise CanonicalLedgerError(
            f"canonical ledger returned invalid JSON: {process.stderr.strip()}"
        ) from exc
    if process.returncode or payload.get("ok") is not True:
        raise CanonicalLedgerError(payload.get("error", process.stderr.strip()))
    return payload


class CanonicalLedgerClient:
    """SSH client for the one remote lock, plus an append-only local mirror."""

    def __init__(
        self,
        mirror_path: str | Path,
        *,
        host: str = DEFAULT_REMOTE_HOST,
        rpc: Callable[[dict], dict] | None = None,
    ):
        self.mirror_path = Path(mirror_path)
        self.host = host
        self.rpc = rpc or (lambda request: _remote_request(request, host=self.host))

    def import_history(self, history: dict) -> dict:
        response = self.rpc({"op": "import_history", "history": history})
        _mirror_append(self.mirror_path, response["row"])
        return response["row"]

    def reserve(self, **kwargs) -> dict:
        request = {"op": "reserve", **kwargs}
        response = self.rpc(request)
        _mirror_append(self.mirror_path, response["row"])
        return response

    def finish(self, **kwargs) -> dict:
        response = self.rpc({"op": "finish", **kwargs})
        _mirror_append(self.mirror_path, response["row"])
        return response["row"]

    def allocate_confirmation(self, **kwargs) -> dict:
        response = self.rpc({"op": "allocate_confirmation", **kwargs})
        _mirror_append(self.mirror_path, response["row"])
        return response

    def snapshot(self) -> dict:
        return self.rpc({"op": "snapshot"})

    def reconcile(self) -> dict:
        remote = self.snapshot()
        local_rows = _read_rows(self.mirror_path)
        remote_rows = remote["events"]
        keyed_remote = {
            (row.get("event"), row.get("batch_id")): row for row in remote_rows
        }
        keyed_local = {
            (row.get("event"), row.get("batch_id")): row for row in local_rows
        }
        divergent = sorted(
            str(key) for key in set(keyed_local) & set(keyed_remote)
            if keyed_local[key] != keyed_remote[key]
        )
        missing_local = sorted(
            str(key) for key in set(keyed_remote) - set(keyed_local)
        )
        local_only = sorted(str(key) for key in set(keyed_local) - set(keyed_remote))
        return {
            "match": not (divergent or missing_local or local_only),
            "canonical_summary": remote["summary"],
            "policy": remote["policy"],
            "missing_local": missing_local,
            "local_only": local_only,
            "divergent": divergent,
        }


def _serve(request: dict) -> dict:
    if not isinstance(request, dict):
        raise CanonicalLedgerError("request must be a JSON object")
    root = SERVER_ROOT
    policy_path = root / "canonical_policy.json"
    try:
        installed_policy = json.loads(policy_path.read_text())
    except OSError as exc:
        raise CanonicalLedgerError(
            f"canonical policy is missing at {policy_path}"
        ) from exc
    if installed_policy != POLICY:
        raise CanonicalLedgerError("installed canonical policy differs from code policy")
    store = CanonicalLedgerStore(root, policy=POLICY)
    operation = request.get("op")
    if operation == "import_history":
        row = store.import_history(request.get("history", {}))
        return {"ok": True, "row": row, "summary": store.snapshot()["summary"]}
    if operation == "reserve":
        result = store.reserve(**{k: v for k, v in request.items() if k != "op"})
        return {"ok": True, **result}
    if operation == "finish":
        row = store.finish(**{k: v for k, v in request.items() if k != "op"})
        return {"ok": True, "row": row, "summary": store.snapshot()["summary"]}
    if operation == "allocate_confirmation":
        result = store.allocate_confirmation(
            **{k: v for k, v in request.items() if k != "op"}
        )
        return {"ok": True, **result}
    if operation == "snapshot":
        return {"ok": True, **store.snapshot()}
    raise CanonicalLedgerError(f"unknown operation {operation!r}")


def main() -> int:
    try:
        request = json.loads(sys.stdin.read())
        response = _serve(request)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(response, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
