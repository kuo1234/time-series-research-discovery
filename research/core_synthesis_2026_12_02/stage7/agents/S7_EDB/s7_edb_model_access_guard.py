"""Reusable process-local guard for model code reading EDB custody data.

Import this module and start an audit before loading any model inputs. Python
``open`` audit events targeting the custody root are rejected; other requested
paths are returned as normalized absolute paths for a score receipt.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any


class CustodyOpenDenied(PermissionError):
    """A Python open attempt targeted the protected custody tree."""


class OpenAudit:
    def __init__(self, custody_root: Path):
        self.custody_root = custody_root.expanduser().resolve()
        self.open_file_paths: set[str] = set()
        self.denied_open_attempts = 0
        self.active = True

    def evidence(self) -> dict[str, Any]:
        if self.active:
            raise RuntimeError("stop the access audit before collecting evidence")
        return {
            "mechanism": "python.audit.open",
            "custody_access_guard_sha256": module_sha256(),
            "protected_custody_root_sha256": hashlib.sha256(
                str(self.custody_root).encode("utf-8")
            ).hexdigest(),
            "custody_open_denied_attempt_count": self.denied_open_attempts,
            "runtime_open_file_paths": sorted(self.open_file_paths),
        }


_ACTIVE_AUDITS: list[OpenAudit] = []
_HOOK_INSTALLED = False


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _path_from_audit_arg(value: object) -> Path | None:
    if not isinstance(value, (str, bytes, os.PathLike)):
        return None
    try:
        return Path(os.fsdecode(value)).expanduser().resolve()
    except (OSError, TypeError, ValueError):
        return None


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if event != "open" or not args or not _ACTIVE_AUDITS:
        return
    path = _path_from_audit_arg(args[0])
    if path is None:
        return
    for audit in tuple(_ACTIVE_AUDITS):
        if not audit.active:
            continue
        if _is_under(path, audit.custody_root):
            audit.denied_open_attempts += 1
            raise CustodyOpenDenied("open under the EDB custody root is denied")
        audit.open_file_paths.add(str(path))


def start_audit(custody_root: Path) -> OpenAudit:
    """Install the process-wide hook once and start a capture for this run."""
    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit_hook)
        _HOOK_INSTALLED = True
    audit = OpenAudit(custody_root)
    _ACTIVE_AUDITS.append(audit)
    return audit


def stop_audit(audit: OpenAudit) -> None:
    """Stop collecting for one run; Python audit hooks themselves are permanent."""
    if not audit.active or audit not in _ACTIVE_AUDITS:
        raise RuntimeError("access audit is not active")
    audit.active = False
    _ACTIVE_AUDITS.remove(audit)
