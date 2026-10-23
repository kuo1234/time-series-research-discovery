#!/usr/bin/env python3
"""Acquire the two pinned SWaT files from Kaggle without automatic retries."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


FILES = {
    "SWaT_Dataset_Normal_v1.xlsx": 130_566_907,
    "SWaT_Dataset_Attack_v0.xlsx": 116_016_616,
}
DATASET = "yeeeaten/swat-a1"
VERSION = 1
TRANSFER_LIMIT = 512 * 1024 * 1024
DISK_LIMIT = 2 * 1024 * 1024 * 1024
TIMEOUT_SECONDS = 60
CHUNK_SIZE = 1024 * 1024
ENDPOINT = "https://www.kaggle.com/api/v1/datasets/download"


def _write_ledger(path, ledger):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _stream(response, destination, ledger, ledger_path):
    size = 0
    with destination.open("xb") as out:
        while True:
            remaining = TRANSFER_LIMIT - ledger["transferred_bytes"]
            if remaining <= 0:
                if response.headers.get("Content-Length") == str(size):
                    break
                raise RuntimeError("512 MiB total transfer limit reached")
            block = response.read(min(CHUNK_SIZE, remaining))
            if not block:
                break
            size += len(block)
            ledger["transferred_bytes"] += len(block)
            if size > DISK_LIMIT:
                raise RuntimeError("2 GiB disk limit reached")
            out.write(block)
            ledger["files"][ledger["active_file"]]["response_bytes"] = size
            _write_ledger(ledger_path, ledger)
    return size


def _copy_xlsx(source, output, expected_size):
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as src, output.open("xb") as dst:
        while block := src.read(CHUNK_SIZE):
            size += len(block)
            if size > expected_size or size > DISK_LIMIT:
                raise RuntimeError("decompressed file exceeds its pinned size")
            dst.write(block)
            digest.update(block)
    if size != expected_size:
        raise RuntimeError(f"decompressed size {size} != expected {expected_size}")
    return size, digest.hexdigest()


def acquire(out_dir):
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        raise ValueError("--out must be an absolute path")
    # A new destination makes every invocation a fresh, auditable attempt.
    out_dir.mkdir(parents=True, exist_ok=False)
    ledger_path = out_dir / "acquisition-ledger.json"
    ledger = {
        "dataset": DATASET,
        "dataset_version": VERSION,
        "url_host": urlparse(ENDPOINT).hostname,
        "transfer_limit_bytes": TRANSFER_LIMIT,
        "transferred_bytes": 0,
        "files": {},
        "status": "in_progress",
    }
    _write_ledger(ledger_path, ledger)
    try:
        for filename, expected_size in FILES.items():
            ledger["active_file"] = filename
            ledger["files"][filename] = {"expected_bytes": expected_size}
            _write_ledger(ledger_path, ledger)
            url = f"{ENDPOINT}/{quote(DATASET, safe='/')}/{quote(filename)}?datasetVersionNumber={VERSION}"
            request = Request(url, headers={"User-Agent": "swat-source-acquisition/1.0"})
            try:
                response = urlopen(request, timeout=TIMEOUT_SECONDS)
            except (HTTPError, URLError, TimeoutError) as exc:
                ledger["files"][filename]["error"] = str(exc)
                raise RuntimeError(f"single request failed for {filename}: {exc}") from exc
            with response:
                headers = response.headers
                ledger["files"][filename]["response_headers"] = {
                    key: headers.get(key) for key in ("Content-Type", "Content-Length", "Content-Disposition")
                    if headers.get(key) is not None
                }
                ledger["files"][filename]["http_status"] = response.status
                _write_ledger(ledger_path, ledger)
                part = out_dir / (filename + ".response.part")
                response_size = _stream(response, part, ledger, ledger_path)
            if sum(FILES.values()) + ledger["transferred_bytes"] > DISK_LIMIT:
                raise RuntimeError("2 GiB disk limit would be exceeded")

            output = out_dir / filename
            try:
                with ZipFile(part) as archive:
                    names = [n for n in archive.namelist() if not n.endswith("/")]
                    # An XLSX is itself a ZIP; a Kaggle package ZIP wraps the XLSX.
                    if "[Content_Types].xml" in names:
                        file_size, sha256 = _copy_xlsx(part, output, expected_size)
                    else:
                        matches = [n for n in names if Path(n).name == filename]
                        if len(matches) != 1:
                            raise RuntimeError(f"response ZIP must contain exactly one {filename}")
                        info = archive.getinfo(matches[0])
                        if info.file_size != expected_size:
                            raise RuntimeError(f"ZIP member size {info.file_size} != expected {expected_size}")
                        digest = hashlib.sha256()
                        size = 0
                        with archive.open(info) as src, output.open("xb") as dst:
                            while block := src.read(CHUNK_SIZE):
                                size += len(block)
                                if size > expected_size:
                                    raise RuntimeError("ZIP member exceeds pinned size")
                                dst.write(block)
                                digest.update(block)
                        if size != expected_size:
                            raise RuntimeError(f"ZIP member size {size} != expected {expected_size}")
                        file_size, sha256 = size, digest.hexdigest()
            except BadZipFile as exc:
                raise RuntimeError(f"response for {filename} is not an XLSX or ZIP") from exc
            if file_size != expected_size:
                raise RuntimeError(f"file size {file_size} != expected {expected_size}")
            (out_dir / (filename + ".response.part")).unlink()
            ledger["files"][filename].update({
                "file_bytes": file_size,
                "sha256": sha256,
                "response_bytes": response_size,
                "status": "complete",
            })
            _write_ledger(ledger_path, ledger)
        ledger.pop("active_file", None)
        ledger["status"] = "complete"
        _write_ledger(ledger_path, ledger)
    except Exception as exc:
        ledger["status"] = "failed"
        ledger["error"] = str(exc)
        _write_ledger(ledger_path, ledger)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="new absolute output directory")
    args = parser.parse_args()
    acquire(args.out)


if __name__ == "__main__":
    main()
