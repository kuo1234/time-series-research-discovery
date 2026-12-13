"""Process-local guard for model code reading EDB custody data.

The production score entrypoint installs this hook before importing the frozen
scorer or loading model inputs. It runs scoring in one Python process and denies
child-process creation while the audit is active; paths in public evidence are
role-relative tokens, never host absolute paths.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


class CustodyOpenDenied(PermissionError):
    """A Python open attempt targeted the protected custody tree."""


class SubprocessDenied(PermissionError):
    """A scoring process attempted to escape the single-process audit boundary."""


class OpenAudit:
    def __init__(
        self,
        custody_root: Path,
        *,
        path_roots: Mapping[str, Path] | None = None,
        private_absolute_path_log: Path | None = None,
    ):
        self.custody_root = custody_root.expanduser().resolve()
        self.path_roots = {
            str(role): Path(root).expanduser().resolve()
            for role, root in (path_roots or {}).items()
        }
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", role) for role in self.path_roots):
            raise ValueError("path-root roles must be short safe identifiers")
        canonical_roots = list(self.path_roots.values())
        if any(
            root == self.custody_root or root.is_relative_to(self.custody_root)
            for root in canonical_roots
        ):
            raise ValueError("audited model path roots must be outside custody")
        self.private_absolute_path_log = (
            private_absolute_path_log.expanduser().resolve()
            if private_absolute_path_log is not None
            else None
        )
        if self.private_absolute_path_log is not None and (
            self.private_absolute_path_log == self.custody_root
            or self.private_absolute_path_log.is_relative_to(self.custody_root)
        ):
            raise ValueError("private absolute-path log must be outside custody")
        self.open_file_paths: set[str] = set()
        self.private_absolute_paths: set[str] = set()
        self.denied_open_attempts = 0
        self.denied_subprocess_attempts = 0
        self.started_at_utc = _now_utc()
        self.stopped_at_utc: str | None = None
        self.active = True

    def _path_token(self, path: Path) -> str:
        roots = sorted(
            self.path_roots.items(),
            key=lambda item: (-len(str(item[1])), item[0]),
        )
        for role, root in roots:
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
            if ".." in relative.parts:
                raise ValueError("resolved audit path unexpectedly contains traversal")
            return f"{role}:{relative.as_posix()}"
        digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
        return f"external-sha256:{digest}"

    def evidence(self) -> dict[str, Any]:
        if self.active:
            raise RuntimeError("stop the access audit before collecting evidence")
        private_log_bytes = "".join(
            f"{path}\n" for path in sorted(self.private_absolute_paths)
        ).encode("utf-8")
        return {
            "mechanism": "python.audit.open",
            "custody_access_guard_sha256": module_sha256(),
            "protected_custody_root_sha256": hashlib.sha256(
                str(self.custody_root).encode("utf-8")
            ).hexdigest(),
            "custody_open_denied_attempt_count": self.denied_open_attempts,
            "subprocess_denied_attempt_count": self.denied_subprocess_attempts,
            "audited_process_count": 1,
            "process_evidence": [
                {
                    "pid": os.getpid(),
                    "started_at_utc": self.started_at_utc,
                    "stopped_at_utc": self.stopped_at_utc,
                }
            ],
            "runtime_open_path_tokens": sorted(self.open_file_paths),
            "private_absolute_path_log_sha256": hashlib.sha256(
                private_log_bytes
            ).hexdigest(),
        }


_ACTIVE_AUDITS: list[OpenAudit] = []
_HOOK_INSTALLED = False
_HOOK_INSTALLED_AT_UTC: str | None = None
_PROCESS_CREATION_EVENTS = {
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.spawn",
    "os.fork",
    "os.posix_spawn",
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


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
    return path == root or path.is_relative_to(root)


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if not _ACTIVE_AUDITS:
        return
    if event in _PROCESS_CREATION_EVENTS:
        for audit in tuple(_ACTIVE_AUDITS):
            if audit.active:
                audit.denied_subprocess_attempts += 1
        raise SubprocessDenied(
            "scoring must remain in one audited Python process; child processes are denied"
        )
    if event != "open" or not args:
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
        audit.private_absolute_paths.add(str(path))
        audit.open_file_paths.add(audit._path_token(path))


def start_audit(
    custody_root: Path,
    *,
    path_roots: Mapping[str, Path] | None = None,
    private_absolute_path_log: Path | None = None,
) -> OpenAudit:
    """Install the process-wide hook once and start one process-local capture."""
    global _HOOK_INSTALLED, _HOOK_INSTALLED_AT_UTC
    audit = OpenAudit(
        custody_root,
        path_roots=path_roots,
        private_absolute_path_log=private_absolute_path_log,
    )
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit_hook)
        _HOOK_INSTALLED = True
        _HOOK_INSTALLED_AT_UTC = _now_utc()
    audit.started_at_utc = _HOOK_INSTALLED_AT_UTC or audit.started_at_utc
    _ACTIVE_AUDITS.append(audit)
    return audit


def audit_is_active() -> bool:
    """Return whether at least one process-local model-access audit is active."""
    return any(audit.active for audit in _ACTIVE_AUDITS)


def stop_audit(audit: OpenAudit) -> None:
    """Stop one capture and persist its private absolute-path log, if requested."""
    if not audit.active or audit not in _ACTIVE_AUDITS:
        raise RuntimeError("access audit is not active")
    audit.active = False
    audit.stopped_at_utc = _now_utc()
    _ACTIVE_AUDITS.remove(audit)
    if audit.private_absolute_path_log is not None:
        destination = audit.private_absolute_path_log
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = "".join(
            f"{path}\n" for path in sorted(audit.private_absolute_paths)
        )
        descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        try:
            os.write(descriptor, payload.encode("utf-8"))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
