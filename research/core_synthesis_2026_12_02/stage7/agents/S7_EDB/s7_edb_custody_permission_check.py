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


def run_check(annotation_directory: Path, output_path: Path) -> dict[str, Any]:
    directory = annotation_directory.resolve()
    info = directory.stat()
    same_identity = os.getuid() == info.st_uid
    open_errno = None
    list_errno = None
    opened = False
    listed = False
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

    denied = open_errno in {"EACCES", "EPERM"} or list_errno in {"EACCES", "EPERM"}
    if denied:
        status = "VERIFIED"
    elif same_identity:
        status = "SAME_IDENTITY_LIMITATION"
    else:
        status = "ACCESS_NOT_DENIED"
    try:
        username = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        username = "UNKNOWN"
    receipt = {
        "schema_version": SCHEMA,
        "status": status,
        "annotation_directory_read_denied_to_model": denied,
        "performed_at_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "model_identity_uid": os.getuid(),
        "model_identity_name": username,
        "annotation_directory_owner_uid": info.st_uid,
        "same_account_or_agent": same_identity,
        "same_identity_disclosed": True,
        "same_identity_compensating_controls_verified": False,
        "directory_open_succeeded": opened,
        "directory_list_succeeded": listed,
        "directory_open_errno": open_errno,
        "directory_list_errno": list_errno,
        "permission_test_command_sha256": _sha256(
            b"open(annotation_directory,O_RDONLY);listdir(fd);discard_names"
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = run_check(args.annotation_directory, args.output)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "annotation_directory_read_denied_to_model": receipt[
                    "annotation_directory_read_denied_to_model"
                ],
                "same_account_or_agent": receipt["same_account_or_agent"],
            },
            sort_keys=True,
        )
    )
    return 0 if receipt["status"] == "VERIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
