#!/usr/bin/env python3
"""Render and SHA-verify selected S4 PNG caches in a CPU-only process pool."""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import multiprocessing
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def partition_ids(ids: list[str], workers: int) -> list[list[str]]:
    if workers < 1:
        raise ValueError("workers must be positive")
    if len(set(ids)) != len(ids):
        raise ValueError("ID list contains duplicates")
    return [ids[index::workers] for index in range(workers) if ids[index::workers]]


def _run_shard(
    worker_index: int,
    ids: list[str],
    cache_dir: str,
    renderer_dir: str,
    expected_host: str,
) -> dict:
    # This process owns one disjoint shard and initializes the pinned renderer
    # once, rather than importing torch and the S4 harness for every ID.
    sys.path.insert(0, renderer_dir)
    from s7_p2_render_cache import main as render_main

    output = io.StringIO()
    error = None
    return_code = 1
    argv = [
        "--ids",
        *ids,
        "--cache-dir",
        cache_dir,
        "--expected-host",
        expected_host,
    ]
    try:
        with contextlib.redirect_stdout(output):
            return_code = int(render_main(argv))
    except Exception as exc:  # capture each shard's failed ID and keep peers running
        error = f"{type(exc).__name__}: {exc}"
    return {
        "worker": worker_index,
        "ids": ids,
        "return_code": return_code,
        "error": error,
        "stdout": output.getvalue(),
    }


def _read_ids(path: Path) -> list[str]:
    ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not ids:
        raise ValueError(f"{path}: ID list is empty")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: ID list contains duplicates")
    return ids


def _parse_worker_output(result: dict) -> list[dict]:
    entries = []
    for line in result["stdout"].splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get("status") == "render_cache_ready":
            entries.append(item)
    return entries


def _write_receipt(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite cache batch receipt: {path}")
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        staged = Path(stream.name)
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument(
        "--renderer-dir",
        type=Path,
        default=(
            Path.home()
            / "core2612/S7_P2_A2_render_helper_20261211"
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expected-host", default="spark-3994")
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    ids = _read_ids(args.ids_file)
    shards = partition_ids(ids, min(args.workers, len(ids)))
    renderer_script = args.renderer_dir / "s7_p2_render_cache.py"
    if not renderer_script.is_file():
        raise FileNotFoundError(f"renderer helper is missing: {renderer_script}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for variable in (
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[variable] = "" if variable == "CUDA_VISIBLE_DEVICES" else "1"

    results = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=len(shards),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = {
            pool.submit(
                _run_shard,
                index,
                shard,
                str(args.cache_dir),
                str(args.renderer_dir.resolve()),
                args.expected_host,
            ): index
            for index, shard in enumerate(shards)
        }
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({
                    "worker": index,
                    "ids": shards[index],
                    "return_code": 1,
                    "error": f"{type(exc).__name__}: {exc}",
                    "stdout": "",
                })

    results.sort(key=lambda result: result["worker"])
    entries = [
        entry
        for result in results
        for entry in _parse_worker_output(result)
    ]
    entry_ids = [str(entry.get("id", "")) for entry in entries]
    duplicate_entries = sorted({
        series_id for series_id in entry_ids if entry_ids.count(series_id) > 1
    })
    successful_ids = set(entry_ids)
    missing_ids = [series_id for series_id in ids if series_id not in successful_ids]
    worker_failures = []
    for result in results:
        if result["return_code"] == 0 and result["error"] is None:
            continue
        error_text = result["error"] or result["stdout"]
        failed_id = next(
            (series_id for series_id in result["ids"] if series_id in error_text),
            None,
        )
        worker_failures.append({
            "worker": result["worker"],
            "failed_id": failed_id,
            "error": result["error"],
        })

    complete = (
        not worker_failures
        and not missing_ids
        and not duplicate_entries
        and len(entries) == len(ids)
    )
    receipt = {
        "schema": "s7-p2-arm64-render-cache-pool-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete" if complete else "failed",
        "render_host": args.expected_host,
        "render_arch": "aarch64",
        "cuda_visible_devices": "",
        "workers": len(shards),
        "threads_per_worker": {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        "n_requested": len(ids),
        "n_succeeded": len(successful_ids),
        "n_missing": len(missing_ids),
        "requested_ids": ids,
        "entries": sorted(entries, key=lambda item: str(item.get("id", ""))),
        "worker_failures": worker_failures,
        "missing_ids": missing_ids,
        "duplicate_entries": duplicate_entries,
    }
    _write_receipt(args.receipt, receipt)

    for failure in worker_failures:
        print(json.dumps({"record_type": "worker_failure", **failure}, sort_keys=True))
    if missing_ids:
        print(json.dumps({
            "record_type": "missing_ids",
            "ids": missing_ids,
        }, sort_keys=True))
    print(json.dumps({
        "record_type": "cache_pool_summary",
        "status": receipt["status"],
        "n_requested": len(ids),
        "n_succeeded": len(successful_ids),
        "n_missing": len(missing_ids),
        "n_workers": len(shards),
        "receipt": str(args.receipt),
    }, sort_keys=True), flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
