#!/usr/bin/env python3
"""Delete only the original W2-R float32 token bank after a passing diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path


EXPECTED_DIAGNOSTIC_STATUS = "PASS_FP16_VS_FLOAT32_SCORE_DIAGNOSTIC"
EXPECTED_CONVERSION_STATUS = "PASS_FLOAT16_TOKEN_STORE_CONVERSION"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _mapped_by_process(path: Path) -> list[int]:
    target = str(path.resolve())
    mapped = []
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            maps = (entry / "maps").read_text(errors="replace")
        except OSError:
            continue
        if target in maps:
            mapped.append(int(entry.name))
    return mapped


def cleanup_after_diagnostic(
    *,
    run_root: Path,
    minimum_diagnostic_mtime: float,
    wait: bool,
    timeout_seconds: float,
    poll_seconds: float,
) -> dict:
    run_root = run_root.resolve()
    feature_store = run_root / "feature_store"
    diagnostic_path = (
        run_root / "training" / "fp16_float32_precision_diagnostic.json"
    )
    conversion_path = run_root / "feature_store_fp16_conversion.json"
    index_path = feature_store / "index.json"
    cleanup_receipt_path = (
        run_root / "training" / "float32_token_cleanup_receipt.json"
    )
    deadline = time.monotonic() + timeout_seconds

    while not diagnostic_path.is_file():
        if not wait:
            raise FileNotFoundError(diagnostic_path)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"diagnostic did not appear: {diagnostic_path}")
        time.sleep(poll_seconds)

    if diagnostic_path.stat().st_mtime < minimum_diagnostic_mtime:
        raise ValueError("diagnostic predates this cleanup watcher; refusing deletion")

    diagnostic = json.loads(diagnostic_path.read_text())
    conversion = json.loads(conversion_path.read_text())
    index = json.loads(index_path.read_text())
    if (
        diagnostic.get("status") != EXPECTED_DIAGNOSTIC_STATUS
        or diagnostic.get("training_recipe_changed") is not False
        or conversion.get("status") != EXPECTED_CONVERSION_STATUS
        or index.get("token_dtype") != "float16"
        or index.get("token_file") != "pcw_tokens.float16"
    ):
        raise ValueError("precision diagnostic or active float16 store did not pass")

    source = Path(str(index.get("source_float32_token_file", ""))).resolve()
    expected_source = (feature_store / "pcw_tokens.float32").resolve()
    active_float16 = (feature_store / str(index["token_file"])).resolve()
    if (
        source != expected_source
        or Path(str(conversion.get("source_token_file", ""))).resolve() != source
        or Path(str(diagnostic.get("float32_token_file", ""))).resolve() != source
        or Path(str(conversion.get("converted_token_file", ""))).resolve()
        != active_float16
        or Path(str(diagnostic.get("float16_token_file", ""))).resolve()
        != active_float16
        or not active_float16.is_file()
    ):
        raise ValueError("diagnostic and conversion receipts do not bind expected files")

    if (
        not source.is_file()
        or source.stat().st_size
        != int(conversion.get("source_token_file_bytes", -1))
        or source.stat().st_size
        != int(diagnostic.get("float32_token_file_bytes", -1))
        or diagnostic.get("float32_token_file_sha256_from_conversion_receipt")
        != conversion.get("source_float32_token_sha256")
        or diagnostic.get("float16_token_file_sha256_from_conversion_receipt")
        != conversion.get("converted_token_file_sha256")
        or diagnostic.get("conversion_receipt_sha256") != _sha256_file(conversion_path)
    ):
        raise ValueError("float32/float16 file identity or diagnostic binding failed")

    mapped = _mapped_by_process(source)
    if mapped:
        raise RuntimeError(
            f"float32 token bank is still mmaped by process(es) {mapped}; refusing deletion"
        )

    byte_count = source.stat().st_size
    disk_before = shutil.disk_usage(source.parent)
    source.unlink()
    directory_fd = os.open(source.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    if source.exists():
        raise OSError("float32 token file remains after unlink")
    disk_after = shutil.disk_usage(source.parent)
    receipt = {
        "status": "PASS_FLOAT32_TOKEN_FILE_REMOVED_AFTER_DIAGNOSTIC",
        "diagnostic": str(diagnostic_path),
        "diagnostic_sha256": _sha256_file(diagnostic_path),
        "diagnostic_status": diagnostic["status"],
        "conversion_receipt": str(conversion_path),
        "conversion_receipt_sha256": _sha256_file(conversion_path),
        "removed_file": str(source),
        "removed_file_bytes": byte_count,
        "removed_file_sha256_from_conversion_receipt": conversion[
            "source_float32_token_sha256"
        ],
        "active_float16_file": str(active_float16),
        "active_float16_file_bytes": active_float16.stat().st_size,
        "active_float16_file_sha256_from_conversion_receipt": conversion[
            "converted_token_file_sha256"
        ],
        "remaining_failed_attempt_sidecar_preserved": (
            feature_store / "pcw_tokens.float16.failed_attempt1.tmp"
        ).is_file(),
        "free_bytes_before": disk_before.free,
        "free_bytes_after": disk_after.free,
        "observed_unix": time.time(),
    }
    _atomic_json(cleanup_receipt_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--timeout-hours", type=float, default=36.0)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.timeout_hours <= 0 or args.poll_seconds <= 0:
        raise ValueError("watch timeout and poll interval must be positive")
    result = cleanup_after_diagnostic(
        run_root=args.run_root,
        minimum_diagnostic_mtime=time.time(),
        wait=args.wait,
        timeout_seconds=args.timeout_hours * 3600,
        poll_seconds=args.poll_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
