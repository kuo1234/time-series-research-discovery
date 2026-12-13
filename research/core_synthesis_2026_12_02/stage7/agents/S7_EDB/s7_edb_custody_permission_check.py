#!/usr/bin/env python3
"""Measure model-identity read access to a custody annotation directory.

The check records only access outcomes and hashes; it never writes directory
entry names, annotation bytes, or record identifiers to its receipt.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import pwd
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "S7_EDB_CUSTODY_BOUNDARY_V1"
CANARY_RELATIVE_PATH = "private/s7_edb_canary_v1.bin"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _acl_bytes(directory: Path, info: os.stat_result) -> bytes:
    metadata = {
        "mode": stat.S_IMODE(info.st_mode),
        "uid": info.st_uid,
        "gid": info.st_gid,
    }
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["ls", "-lde", str(directory)],
                check=True,
                capture_output=True,
                text=True,
            )
            metadata["platform_acl_sha256"] = _sha256(
                result.stdout.encode("utf-8", errors="replace")
            )
        except (OSError, subprocess.CalledProcessError):
            metadata["platform_acl_sha256"] = "UNAVAILABLE"
    return json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()


def run_check(
    annotation_directory: Path,
    custody_root: Path,
    canary_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    directory = annotation_directory.resolve()
    custody = custody_root.expanduser().resolve()
    canary = canary_path.resolve()
    try:
        canary_relative = canary.relative_to(custody).as_posix()
    except ValueError as exc:
        raise ValueError("canary file must be inside the custody root") from exc
    if canary_relative != CANARY_RELATIVE_PATH:
        raise ValueError("canary file does not match the fixed custody canary")
    if not directory.is_relative_to(custody):
        raise ValueError("annotation directory is outside the custody root")
    if not canary.is_file() or canary.suffix.lower() == ".atr":
        raise ValueError("canary must be an existing non-annotation file")
    info = directory.stat()
    same_identity = os.getuid() == info.st_uid
    open_errno = None
    list_errno = None
    canary_errno = None
    opened = False
    listed = False
    canary_read_succeeded = False
    canary_bytes_read = 0
    canary_digest = None
    descriptor = None
    try:
        descriptor = os.open(directory, os.O_RDONLY)
        opened = True
        try:
            # Entry names are intentionally discarded at the access-check boundary.
            os.listdir(descriptor)
            listed = True
        except OSError as exc:
            list_errno = errno.errorcode.get(exc.errno, "UNKNOWN")
    except OSError as exc:
        open_errno = errno.errorcode.get(exc.errno, "UNKNOWN")
    finally:
        if descriptor is not None:
            os.close(descriptor)

    try:
        with canary.open("rb") as stream:
            canary_bytes = stream.read()
        canary_bytes_read = len(canary_bytes)
        if not canary_bytes:
            raise ValueError("canary file must not be empty")
        canary_digest = _sha256(canary_bytes)
        canary_read_succeeded = True
    except OSError as exc:
        canary_errno = errno.errorcode.get(exc.errno, "UNKNOWN")

    directory_denied = (
        open_errno in {"EACCES", "EPERM"}
        or list_errno in {"EACCES", "EPERM"}
    )
    canary_denied = canary_errno in {"EACCES", "EPERM"}
    if same_identity:
        status = "SAME_IDENTITY_DISCLOSED"
    elif directory_denied and canary_denied:
        status = "VERIFIED"
    else:
        status = "ACCESS_NOT_DENIED"
    try:
        username = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        username = "UNKNOWN"
    receipt = {
        "schema_version": SCHEMA,
        "status": status,
        "annotation_directory_read_denied_to_model": directory_denied,
        "canary_read_succeeded": canary_read_succeeded,
        "canary_read_errno": canary_errno,
        "canary_bytes_read": canary_bytes_read,
        "canary_sha256": canary_digest,
        "canary_relative_path": CANARY_RELATIVE_PATH,
        "canary_path_sha256": _sha256(str(canary).encode("utf-8")),
        "custody_root_path_sha256": _sha256(str(custody).encode("utf-8")),
        "performed_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "model_identity_uid": os.getuid(),
        "model_identity_name": username,
        "annotation_directory_owner_uid": info.st_uid,
        "same_account_or_agent": same_identity,
        "same_identity_disclosed": True,
        "same_identity_compensating_controls_verified": None,
        "directory_open_succeeded": opened,
        "directory_list_succeeded": listed,
        "directory_open_errno": open_errno,
        "directory_list_errno": list_errno,
        "permission_test_command_sha256": _sha256(
            b"open(annotation_directory,O_RDONLY);listdir(fd);open(canary,'rb');read"
        ),
        "permission_test_tool_sha256": _sha256(Path(__file__).read_bytes()),
        "annotation_directory_path_sha256": _sha256(
            str(directory).encode("utf-8")
        ),
        "annotation_directory_acl_sha256": _sha256(_acl_bytes(directory, info)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(output_path, 0o600)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-directory", type=Path, required=True)
    parser.add_argument("--custody-root", type=Path, required=True)
    parser.add_argument("--canary-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = run_check(
        args.annotation_directory,
        args.custody_root,
        args.canary_file,
        args.output,
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "annotation_directory_read_denied_to_model": receipt[
                    "annotation_directory_read_denied_to_model"
                ],
                "canary_read_succeeded": receipt["canary_read_succeeded"],
                "same_account_or_agent": receipt["same_account_or_agent"],
            },
            sort_keys=True,
        )
    )
    return (
        0
        if receipt["status"] in {"VERIFIED", "SAME_IDENTITY_DISCLOSED"}
        and receipt["canary_read_succeeded"]
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
