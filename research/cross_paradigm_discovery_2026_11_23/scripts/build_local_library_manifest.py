#!/usr/bin/env python3
"""Build a metadata-only manifest for a local paper/reference directory.

The tool records names, relative paths, file sizes, SHA-256 hashes, and review
status. An optional companion CSV records selective document reading depth.
It never extracts archives, follows symbolic links, executes files, or makes
network requests. The generated inventory contains paths relative to the
supplied root, not the root's absolute path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import stat
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any


FIELDS = (
    "relative_path",
    "file_name",
    "extension",
    "asset_kind",
    "size_bytes",
    "sha256",
    "duplicate_count",
    "reading_status",
    "reading_depth",
    "review_source",
)

READING_LOG_FIELDS = ("relative_path", "reading_status", "reading_depth", "review_source")

MEDIA_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".mp4", ".mov", ".mp3", ".wav"}
DOCUMENT_EXTENSIONS = {".doc", ".docx", ".epub", ".html", ".md", ".txt", ".xmind"}


def _classify(name: str, extension: str) -> tuple[str, str]:
    if name == ".DS_Store":
        return "filesystem_metadata", "NON_PAPER_METADATA"
    if extension == ".crdownload":
        return "incomplete_download", "INCOMPLETE_DOWNLOAD_NOT_REVIEWED"
    if extension in MEDIA_EXTENSIONS:
        return "media", "NON_PAPER_MEDIA_NOT_REVIEWED"
    if extension == ".pdf":
        return "paper_pdf", "UNREAD"
    if extension in {".zip", ".7z", ".rar", ".tar", ".gz"}:
        return "archive", "ARCHIVE_NOT_INSPECTED"
    if extension == ".py":
        return "code_sample", "SOURCE_CODE_NOT_EXECUTED"
    if extension in DOCUMENT_EXTENSIONS:
        return "document_or_notes", "UNREAD_METADATA_ONLY"
    return "other_file", "UNCLASSIFIED_NOT_READ"


def _sha256(path: Path, expected_stat: os.stat_result) -> str:
    """Hash one regular file without opening a symlink or special file."""
    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    # Avoid blocking if an entry changes to a FIFO between lstat and open.
    flags |= getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        opened_stat = os.fstat(descriptor)
        if not stat.S_ISREG(opened_stat.st_mode):
            raise OSError("entry is no longer a regular file")
        if (opened_stat.st_dev, opened_stat.st_ino) != (
            expected_stat.st_dev,
            expected_stat.st_ino,
        ):
            raise OSError("entry changed while the manifest was being built")

        digest = hashlib.sha256()
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def _record(path: Path, relative_path: str, entry_stat: os.stat_result, is_symlink: bool) -> dict[str, Any]:
    name = path.name
    extension = path.suffix.lower()
    asset_kind, reading_status = _classify(name, extension)
    sha256 = ""

    if is_symlink:
        asset_kind = "symlink"
        reading_status = "SYMLINK_NOT_FOLLOWED"
    elif not stat.S_ISREG(entry_stat.st_mode):
        asset_kind = "special_entry"
        reading_status = "NOT_A_REGULAR_FILE"
    else:
        try:
            sha256 = _sha256(path, entry_stat)
        except OSError:
            reading_status = "HASH_ERROR_NOT_READ"

    return {
        "relative_path": PurePosixPath(relative_path).as_posix(),
        "file_name": name,
        "extension": extension or ("<dotfile>" if name.startswith(".") else "<no_extension>"),
        "asset_kind": asset_kind,
        "size_bytes": entry_stat.st_size,
        "sha256": sha256,
        "duplicate_count": 1,
        "reading_status": reading_status,
        "reading_depth": "",
        "review_source": "",
    }


def _walk(root: Path) -> list[dict[str, Any]]:
    """Walk directories deterministically and never recurse through symlinks."""
    records: list[dict[str, Any]] = []

    def visit(directory: Path, relative_directory: PurePosixPath) -> None:
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda item: (item.name.casefold(), item.name))
        except OSError as exc:
            raise RuntimeError(f"cannot scan directory {relative_directory.as_posix() or '.'}: {exc}") from exc

        for entry in entries:
            relative = relative_directory / entry.name
            path = directory / entry.name
            try:
                is_symlink = entry.is_symlink()
                entry_stat = entry.stat(follow_symlinks=False)
                if not is_symlink and stat.S_ISDIR(entry_stat.st_mode):
                    visit(path, relative)
                    continue
                records.append(_record(path, relative.as_posix(), entry_stat, is_symlink))
            except OSError:
                # Preserve a row for a raced/unreadable directory entry without
                # following it or trying to infer metadata from its contents.
                records.append(
                    {
                        "relative_path": PurePosixPath(relative.as_posix()).as_posix(),
                        "file_name": entry.name,
                        "extension": Path(entry.name).suffix.lower() or "<no_extension>",
                        "asset_kind": "unreadable_entry",
                        "size_bytes": "",
                        "sha256": "",
                        "duplicate_count": 1,
                        "reading_status": "STAT_ERROR_NOT_READ",
                    }
                )

    visit(root, PurePosixPath())
    records.sort(key=lambda record: (record["relative_path"].casefold(), record["relative_path"]))
    return records


def _mark_duplicates(records: list[dict[str, Any]]) -> tuple[int, int]:
    counts = Counter(record["sha256"] for record in records if record["sha256"])
    for record in records:
        if record["sha256"]:
            record["duplicate_count"] = counts[record["sha256"]]
    groups = sum(count > 1 for count in counts.values())
    extra_copies = sum(count - 1 for count in counts.values() if count > 1)
    return groups, extra_copies


def _apply_reading_log(records: list[dict[str, Any]], reading_log: Path | None) -> None:
    if reading_log is None:
        return
    if not reading_log.is_file():
        raise FileNotFoundError(f"reading log is not a file: {reading_log}")

    by_path = {record["relative_path"]: record for record in records}
    applied_paths: set[str] = set()
    with reading_log.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != READING_LOG_FIELDS:
            raise ValueError(
                f"reading log must have these columns in order: {', '.join(READING_LOG_FIELDS)}"
            )
        for row in reader:
            relative_path = (row.get("relative_path") or "").strip()
            normalized = PurePosixPath(relative_path)
            if (
                not relative_path
                or normalized.is_absolute()
                or ".." in normalized.parts
                or normalized.as_posix() != relative_path
            ):
                raise ValueError(f"reading log has an invalid relative path: {relative_path!r}")
            if relative_path in applied_paths:
                raise ValueError(f"reading log repeats a path: {relative_path}")
            if relative_path not in by_path:
                raise ValueError(f"reading log path is absent from the current inventory: {relative_path}")

            reading_status = (row.get("reading_status") or "").strip()
            reading_depth = (row.get("reading_depth") or "").strip()
            review_source = (row.get("review_source") or "").strip()
            if not reading_status or not reading_depth or not review_source:
                raise ValueError(f"reading log row is missing review metadata: {relative_path}")

            record = by_path[relative_path]
            record["reading_status"] = reading_status
            record["reading_depth"] = reading_depth
            record["review_source"] = review_source
            applied_paths.add(relative_path)


def _write_csv(output: Path, records: list[dict[str, Any]], root: Path) -> None:
    output_absolute = Path(os.path.abspath(output))
    if output_absolute == root or root in output_absolute.parents:
        raise ValueError("--output must be outside --root to keep reruns deterministic")
    output.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(output, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="", closefd=False) as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def build_manifest(
    root: Path,
    output: Path,
    reading_log: Path | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("--root must be a directory")
    output = output.expanduser()
    records = _walk(root)
    duplicate_groups, extra_copies = _mark_duplicates(records)
    if reading_log is None:
        default_log = output.parent / "local_library_reading_log.csv"
        reading_log = default_log if default_log.is_file() else None
    else:
        reading_log = reading_log.expanduser()
    _apply_reading_log(records, reading_log)
    _write_csv(output, records, root)
    return records, duplicate_groups, extra_copies


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="local reference directory to inventory")
    parser.add_argument("--output", type=Path, required=True, help="CSV destination outside --root")
    parser.add_argument(
        "--reading-log",
        type=Path,
        help="optional review-status CSV; defaults to local_library_reading_log.csv beside --output",
    )
    args = parser.parse_args(argv)

    try:
        records, duplicate_groups, extra_copies = build_manifest(args.root, args.output, args.reading_log)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    kinds = Counter(record["asset_kind"] for record in records)
    statuses = Counter(record["reading_status"] for record in records)
    print(f"Entries inventoried: {len(records)}")
    print(f"SHA-256 duplicate groups: {duplicate_groups} ({extra_copies} extra copies)")
    print(f"Asset kinds: {dict(sorted(kinds.items()))}")
    print(f"Reading statuses: {dict(sorted(statuses.items()))}")
    reviewed = sum(bool(record["review_source"]) for record in records)
    print(f"Rows with review-log evidence: {reviewed}")
    print("Content extraction, archive extraction, source-code execution, and network access: none")
    print("Manifest path omitted; CSV paths are relative to --root.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
