#!/usr/bin/env python3
"""Create/verify a per-file SHA-256 receipt for the approved W2-R store copy.

Run ``source-manifest`` on ``kuo`` against the single approved source tree,
copy only the enumerated files, then run ``verify-staged`` on the lab host.
When using the approved W2-R store in place, ``verify-source-store`` records
read-only SHA-256 evidence without staging another copy. No mode writes under
the source or feature-store roots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path, PurePosixPath

APPROVED_SOURCE = "kuo:~/HDD/S6_W2R_RUN_20261210"
APPROVED_SOURCE_BASENAME = "S6_W2R_RUN_20261210"
STORE_ARRAY_FILES = {
    "e_features.float32",
    "window_starts.int32",
    "valid_windows.uint8",
    "selection_reference_index.int16",
    "selection_argmax_patch_index.uint8",
    "selection_distance.float32",
}


def _safe_relative(value: str) -> str:
    path = PurePosixPath(str(value))
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"unsafe staged-store relative path: {value!r}")
    return path.as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _store_file_inventory(store_root: Path) -> tuple[list[str], dict]:
    index_path = store_root / "index.json"
    index = json.loads(index_path.read_text())
    token_file = str(
        index.get(
            "token_file",
            "pcw_tokens.float16"
            if index.get("token_dtype") == "float16"
            else "pcw_tokens.float32",
        )
    )
    required = {
        "index.json",
        _safe_relative(token_file),
        *STORE_ARRAY_FILES,
        *(f"folds/fold_{fold}.json" for fold in range(1, 6)),
    }
    sequences = index.get("sequences")
    if not isinstance(sequences, dict) or not sequences:
        raise ValueError("W2-R store index lacks its sequence inventory")
    # The shared, read-only DiskBackedW2RStore constructor validates that every
    # referenced PCW state file exists, even when ALIGN calls load_pcw_state=False.
    for row in sequences.values():
        state_file = row.get("pcw_state_file")
        if state_file is not None:
            required.add(_safe_relative(str(state_file)))
    return sorted(required), index


def _write_new_json(path: Path, receipt: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite copy receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def create_source_manifest(
    *, source_root: Path, source_store: Path, output: Path
) -> dict:
    source_root = source_root.expanduser().resolve(strict=True)
    source_store = source_store.expanduser().resolve(strict=True)
    if (
        source_root.name != APPROVED_SOURCE_BASENAME
        or source_root.parent.name != "HDD"
        or not source_store.is_relative_to(source_root)
        or source_store == source_root
    ):
        raise ValueError(
            "source must be a store directory beneath the approved "
            "~/HDD/S6_W2R_RUN_20261210 tree"
        )
    output_resolved = output.expanduser().resolve()
    if output_resolved.is_relative_to(source_root):
        raise ValueError("source manifest output must not modify the read-only source tree")
    store_relative = source_store.relative_to(source_root).as_posix()
    relative_files, index = _store_file_inventory(source_store)
    rows = []
    for relative in relative_files:
        source_file = source_store / relative
        if not source_file.is_file() or not source_file.resolve().is_relative_to(source_store):
            raise FileNotFoundError(f"approved source store file is absent/unsafe: {relative}")
        rows.append(
            {
                "relative_path": relative,
                "source_sha256": _sha256(source_file),
                "bytes": int(source_file.stat().st_size),
            }
        )
    receipt = {
        "status": "PASS_S6_ALIGN_SOURCE_FILE_SHA256",
        "source": APPROVED_SOURCE,
        "source_store_relative": store_relative,
        "source_host": "kuo",
        "source_read_only": True,
        "source_index_sha256": _sha256(source_store / "index.json"),
        "source_token_dtype": index.get("token_dtype"),
        "files": rows,
        "file_count": len(rows),
        "created_unix": time.time(),
    }
    _write_new_json(output_resolved, receipt)
    return receipt


def verify_source_in_place(
    *, source_root: Path, source_store: Path, output: Path
) -> dict:
    """Verify the approved Kuo store directly without copying or modifying it."""
    source_root = source_root.expanduser().resolve(strict=True)
    source_store = source_store.expanduser().resolve(strict=True)
    output_resolved = output.expanduser().resolve()
    approved_root = (Path.home() / "HDD" / APPROVED_SOURCE_BASENAME).resolve(
        strict=True
    )
    if (
        source_root != approved_root
        or not source_store.is_relative_to(source_root)
        or source_store == source_root
        or output_resolved.is_relative_to(source_root)
    ):
        raise ValueError(
            "in-place verification is restricted to the approved read-only "
            "Kuo W2-R tree and an external receipt path"
        )
    relative_files, index = _store_file_inventory(source_store)
    if index.get("token_dtype") != "float16":
        raise ValueError("approved in-place S6_ALIGN store must be fp16")

    verified_rows = []
    for relative in relative_files:
        path = (source_store / relative).resolve(strict=True)
        if not path.is_relative_to(source_store) or not path.is_file():
            raise ValueError(f"approved W2-R source file is unsafe: {relative}")
        before = path.stat()
        digest = _sha256(path)
        after = path.stat()
        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            raise RuntimeError(
                f"{relative}: approved W2-R source changed during read-only verification"
            )
        verified_rows.append(
            {
                "relative_path": relative,
                "source_sha256": digest,
                "staged_sha256": digest,
                "bytes": int(after.st_size),
                "staged_mtime_ns": int(after.st_mtime_ns),
            }
        )
    receipt = {
        "status": "PASS_S6_ALIGN_SOURCE_COPY_SHA256",
        "verification_mode": "approved_source_in_place_read_only",
        "source": APPROVED_SOURCE,
        "source_read_only": True,
        "source_store_relative": source_store.relative_to(source_root).as_posix(),
        "staged_root": str(source_store),
        "source_index_sha256": _sha256(source_store / "index.json"),
        "source_token_dtype": index.get("token_dtype"),
        "files": verified_rows,
        "file_count": len(verified_rows),
        "verified_unix": time.time(),
        "verifier_host": socket.gethostname(),
    }
    _write_new_json(output_resolved, receipt)
    return receipt


def verify_staged_copy(
    *, manifest_path: Path, staged_store: Path, output: Path
) -> dict:
    manifest = json.loads(manifest_path.read_text())
    staged_store = staged_store.expanduser().resolve(strict=True)
    output_resolved = output.expanduser().resolve()
    if output_resolved.is_relative_to(staged_store):
        raise ValueError("staged receipt output must not modify the feature store")
    if (
        manifest.get("status") != "PASS_S6_ALIGN_SOURCE_FILE_SHA256"
        or manifest.get("source") != APPROVED_SOURCE
        or manifest.get("source_host") != "kuo"
        or manifest.get("source_read_only") is not True
    ):
        raise ValueError("source SHA manifest is not from the approved read-only tree")
    expected_paths, index = _store_file_inventory(staged_store)
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise ValueError("source SHA manifest lacks per-file rows")
    by_path = {}
    for row in entries:
        relative = _safe_relative(str(row.get("relative_path", "")))
        if relative in by_path:
            raise ValueError(f"duplicate source SHA manifest path: {relative}")
        by_path[relative] = row
    if set(by_path) != set(expected_paths):
        raise ValueError(
            "copied-file inventory must be exactly the required W2-R fp16 "
            "store, compact selection arrays, fold indexes, and loader-required "
            "PCW state files"
        )
    if manifest.get("source_token_dtype") != "float16":
        raise ValueError("approved source receipt does not describe an fp16 token store")
    if (
        int(manifest.get("file_count", -1)) != len(expected_paths)
        or manifest.get("source_index_sha256")
        != by_path["index.json"].get("source_sha256")
    ):
        raise ValueError("source SHA manifest summary disagrees with its file inventory")

    verified_rows = []
    for relative in expected_paths:
        source_row = by_path[relative]
        source_sha = str(source_row.get("source_sha256", ""))
        if len(source_sha) != 64 or any(
            character not in "0123456789abcdef" for character in source_sha.lower()
        ):
            raise ValueError(f"{relative}: malformed source SHA-256")
        staged_file = (staged_store / relative).resolve(strict=True)
        if not staged_file.is_relative_to(staged_store) or not staged_file.is_file():
            raise ValueError(f"{relative}: staged file is absent or escapes store")
        stat = staged_file.stat()
        staged_sha = _sha256(staged_file)
        if (
            staged_sha != source_sha
            or int(stat.st_size) != int(source_row.get("bytes", -1))
        ):
            raise ValueError(f"{relative}: staged copy differs from approved source")
        verified_rows.append(
            {
                "relative_path": relative,
                "source_sha256": source_sha,
                "staged_sha256": staged_sha,
                "bytes": int(stat.st_size),
                "staged_mtime_ns": int(stat.st_mtime_ns),
            }
        )
    if index.get("token_dtype") != "float16":
        raise ValueError("staged W2-R feature store is not fp16")
    staged_paths = {
        path.relative_to(staged_store).as_posix()
        for path in staged_store.rglob("*")
        if path.is_file()
    }
    if staged_paths != set(expected_paths):
        raise ValueError(
            "staged feature store contains missing or unapproved extra files"
        )
    receipt = {
        "status": "PASS_S6_ALIGN_SOURCE_COPY_SHA256",
        "verification_mode": "verified_staged_copy",
        "source": APPROVED_SOURCE,
        "source_read_only": True,
        "staged_root": str(staged_store),
        "source_manifest_sha256": _sha256(manifest_path),
        "files": verified_rows,
        "file_count": len(verified_rows),
        "verified_unix": time.time(),
        "verifier_host": socket.gethostname(),
    }
    _write_new_json(output_resolved, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    source = subparsers.add_parser("source-manifest")
    source.add_argument("--source-root", type=Path, required=True)
    source.add_argument("--source-store", type=Path, required=True)
    source.add_argument("--output", type=Path, required=True)
    direct = subparsers.add_parser("verify-source-store")
    direct.add_argument("--source-root", type=Path, required=True)
    direct.add_argument("--source-store", type=Path, required=True)
    direct.add_argument("--output", type=Path, required=True)
    staged = subparsers.add_parser("verify-staged")
    staged.add_argument("--manifest", type=Path, required=True)
    staged.add_argument("--staged-store", type=Path, required=True)
    staged.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "source-manifest":
        approved_root = (Path.home() / "HDD" / APPROVED_SOURCE_BASENAME).resolve(
            strict=True
        )
        requested_root = args.source_root.expanduser().resolve(strict=True)
        if requested_root != approved_root:
            raise ValueError(
                "source-manifest CLI is restricted to "
                f"{Path.home() / 'HDD' / APPROVED_SOURCE_BASENAME}"
            )
        result = create_source_manifest(
            source_root=args.source_root,
            source_store=args.source_store,
            output=args.output,
        )
    elif args.command == "verify-source-store":
        approved_root = (Path.home() / "HDD" / APPROVED_SOURCE_BASENAME).resolve(
            strict=True
        )
        requested_root = args.source_root.expanduser().resolve(strict=True)
        if requested_root != approved_root:
            raise ValueError(
                "verify-source-store is restricted to "
                f"{Path.home() / 'HDD' / APPROVED_SOURCE_BASENAME}"
            )
        result = verify_source_in_place(
            source_root=args.source_root,
            source_store=args.source_store,
            output=args.output,
        )
    else:
        result = verify_staged_copy(
            manifest_path=args.manifest,
            staged_store=args.staged_store,
            output=args.output,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
