#!/usr/bin/env python3
"""S7-A4 evaluation lock, unlock-file verification, and append-only ledger.

Until the Owner or the main model supplies a valid unlock file, the only
official metric this package may compute is B0 (``scope="b0_parity"``).  Every
candidate-arm metric, every label read for a candidate score, and every
descriptive mechanism metric must go through :class:`EvaluationLock`.

The code never creates an unlock file.  The unlock file must be written by the
main model/Owner *outside* of ``S7_P1`` and ``S7_A4`` (so that creating it does
not change the code fingerprints it binds to).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

sys.dont_write_bytecode = True

UNLOCK_SCHEMA = "s7-a4-eval-unlock-v1"
UNLOCK_SCOPE = "phase1_candidate_metrics"
AUTHORIZED_BY = ("Owner", "main_model")
LOCKED_ARM = "B0"
LOCKED_SCOPE = "b0_parity"
UNLOCKED_SCOPES = (
    "b0_parity",
    "phase1_selection",
    "phase1_report",
    "phase1_sensitivity",
    "phase1_mechanism",
)
REQUIRED_BINDINGS = (
    "s7_p1_tree_sha256",
    "s7_a4_tree_sha256",
    "store_fingerprint_sha256",
    "parity_json_sha256",
    "cohort_ids_sha256",
)
MAX_UNLOCK_BYTES = 64 * 1024


class EvaluationLockError(PermissionError):
    """Candidate metrics were requested while the evaluation lock is closed."""


class UnlockFileError(EvaluationLockError):
    """The unlock file is missing, malformed, stale, or not bound to this run."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    """Same fingerprint as ``s7_streaming_scores.source_tree_sha256`` (``*.py`` only)."""
    directory = Path(root).expanduser().resolve(strict=True)
    digest = hashlib.sha256()
    files = sorted(directory.rglob("*.py"))
    if not files:
        raise ValueError(f"no Python sources under {directory}")
    for path in files:
        relative = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def score_sha256(score: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(score, dtype=np.float32))
    return hashlib.sha256(values.view(np.uint8)).hexdigest()


class Ledger:
    """Append-only JSONL ledger.  ``path=None`` keeps events in memory only."""

    def __init__(self, path: Path | None):
        self.path = None if path is None else Path(path)
        self.events: list[dict] = []
        self._stream = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self.path.open("a", encoding="utf-8")

    def record(self, event: str, **fields) -> dict:
        row = {
            "ts": time.time(),
            "event": str(event),
            "pid": os.getpid(),
            "host": socket.gethostname(),
            **fields,
        }
        self.events.append(row)
        if self._stream is not None:
            self._stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            self._stream.flush()
        return row

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


@dataclass(frozen=True)
class UnlockRecord:
    path: str
    sha256: str
    authorized_by: str
    issued_at: str
    note: str
    bound: Mapping[str, str]


class EvaluationLock:
    """Closed by default; opened only by a verified, run-bound unlock file."""

    def __init__(self, ledger: Ledger | None = None):
        self.ledger = ledger if ledger is not None else Ledger(None)
        self._unlock: UnlockRecord | None = None
        self.denied = 0

    @property
    def unlocked(self) -> bool:
        return self._unlock is not None

    @property
    def unlock_record(self) -> UnlockRecord | None:
        return self._unlock

    def unlock_from_file(
        self,
        path: Path | str,
        *,
        required_bindings: Mapping[str, str],
        forbidden_roots: tuple[Path, ...] = (),
        now: Callable[[], float] = time.time,
    ) -> UnlockRecord:
        """Verify an unlock file against this run's code/store/parity bindings."""
        source = Path(path).expanduser()
        if not source.is_file():
            raise UnlockFileError(f"unlock file does not exist: {source}")
        resolved = source.resolve(strict=True)
        for root in forbidden_roots:
            root = Path(root).resolve()
            if resolved == root or root in resolved.parents:
                raise UnlockFileError(
                    f"unlock file must live outside {root} (it would change the "
                    "code fingerprint it is bound to)"
                )
        if resolved.stat().st_size > MAX_UNLOCK_BYTES:
            raise UnlockFileError("unlock file is unreasonably large")
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise UnlockFileError(f"unlock file is not valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise UnlockFileError("unlock file must contain a JSON object")
        if payload.get("schema") != UNLOCK_SCHEMA:
            raise UnlockFileError(f"unlock schema must be {UNLOCK_SCHEMA!r}")
        if payload.get("scope") != UNLOCK_SCOPE:
            raise UnlockFileError(f"unlock scope must be {UNLOCK_SCOPE!r}")
        if payload.get("authorized_by") not in AUTHORIZED_BY:
            raise UnlockFileError(
                f"authorized_by must be one of {AUTHORIZED_BY}; an implementer "
                "or reviewer agent cannot unlock evaluation"
            )
        note = payload.get("authorization_note")
        if not isinstance(note, str) or not note.strip():
            raise UnlockFileError("authorization_note must be a non-empty string")
        issued_at = payload.get("issued_at")
        if not isinstance(issued_at, str) or not issued_at.strip():
            raise UnlockFileError("issued_at must be a non-empty string")
        expires = payload.get("expires_at_unix")
        if expires is not None:
            if not isinstance(expires, (int, float)) or float(expires) < now():
                raise UnlockFileError("unlock file has expired")
        bound = payload.get("bound")
        if not isinstance(bound, dict):
            raise UnlockFileError("unlock file lacks a 'bound' object")
        for key in REQUIRED_BINDINGS:
            if key not in required_bindings:
                raise UnlockFileError(f"run did not supply binding {key!r}")
            if bound.get(key) != required_bindings[key]:
                raise UnlockFileError(
                    f"unlock binding mismatch for {key}: file={bound.get(key)!r} "
                    f"run={required_bindings[key]!r}"
                )
        record = UnlockRecord(
            path=str(resolved),
            sha256=file_sha256(resolved),
            authorized_by=str(payload["authorized_by"]),
            issued_at=str(issued_at),
            note=str(note),
            bound={key: str(bound[key]) for key in REQUIRED_BINDINGS},
        )
        self._unlock = record
        self.ledger.record(
            "evaluation_unlock_verified",
            unlock_path=record.path,
            unlock_file_sha256=record.sha256,
            authorized_by=record.authorized_by,
            issued_at=record.issued_at,
            authorization_note=record.note,
            bound=dict(record.bound),
        )
        return record

    def authorize(self, *, arm: str, scope: str, what: str = "official_metric") -> None:
        """Raise unless this arm/scope may be evaluated in the current lock state."""
        if self.unlocked:
            if scope not in UNLOCKED_SCOPES:
                self._deny(arm, scope, what, "unknown scope")
            return
        if arm != LOCKED_ARM or scope != LOCKED_SCOPE:
            self._deny(arm, scope, what, "evaluation is locked to B0 parity")

    def _deny(self, arm: str, scope: str, what: str, reason: str) -> None:
        self.denied += 1
        self.ledger.record(
            "evaluation_denied", arm=str(arm), scope=str(scope),
            what=str(what), reason=reason,
        )
        raise EvaluationLockError(
            f"{what} for arm={arm!r}, scope={scope!r} refused: {reason}; an "
            "unlock file from the Owner or main model is required for any "
            "candidate component"
        )


class GatedMetric:
    """Official-metric callable that cannot be reached around the lock.

    ``raw_evaluator(sid, float32_score) -> dict`` is the unguarded metric.  While
    locked, only ``arm == "B0"``/``scope == "b0_parity"`` is accepted and the
    score must hash to the stored B0 vector for that series.
    """

    def __init__(
        self,
        raw_evaluator: Callable[[str, np.ndarray], Mapping[str, object]],
        lock: EvaluationLock,
        *,
        expected_b0_sha256: Mapping[str, str],
    ):
        self._raw = raw_evaluator
        self.lock = lock
        self.expected_b0_sha256 = dict(expected_b0_sha256)
        self.calls = 0

    def __call__(
        self, sid: str, score: np.ndarray, *, arm: str,
        scope: str = "phase1_selection",
    ) -> dict:
        self.lock.authorize(arm=arm, scope=scope)
        values = np.ascontiguousarray(np.asarray(score, dtype=np.float32))
        digest = score_sha256(values)
        if not self.lock.unlocked or arm == LOCKED_ARM:
            expected = self.expected_b0_sha256.get(str(sid))
            if arm == LOCKED_ARM and expected is not None and digest != expected:
                self.lock._deny(
                    arm, scope, "official_metric",
                    f"{sid}: B0 metric input does not match the stored B0 SHA-256",
                )
            if not self.lock.unlocked and expected is None:
                self.lock._deny(
                    arm, scope, "official_metric",
                    f"{sid}: no stored B0 digest authorizes this input",
                )
        self.calls += 1
        result = dict(self._raw(str(sid), values))
        self.lock.ledger.record(
            "official_metric", sid=str(sid), arm=str(arm), scope=str(scope),
            score_sha256=digest,
            metric_status=str(result.get("metric_status", "ok")),
            unlocked=self.lock.unlocked,
        )
        return result
