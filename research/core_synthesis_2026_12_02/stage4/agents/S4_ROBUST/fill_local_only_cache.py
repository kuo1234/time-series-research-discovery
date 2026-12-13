#!/usr/bin/env python3
"""Fill only the explicitly authorized E20 local-only token cache entries."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402

PURPOSE = "E20 local-only series remote cache fill"
AUTHORIZED_SERIES = 41
FORWARD_CAP = 18_000
LAYER = 12
EXPECTED_CACHE = Path.home() / "core2612/S4_MAIN/lab_remote/cache"
EXPECTED_LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
LIST_FILE = HERE / "e20_local_only_series.csv"
META_FILE = HERE / "e20_list.csv"
MANIFEST_FILE = HERE / "local_only_cache_fill_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_slot() -> Path:
    lock = Path(os.environ.get("S4_GPU_LOCK", ""))
    if lock.name not in ("gpu_slot4.lock", "gpu_slot5.lock") or not lock.is_dir():
        raise SystemExit("CUDA cache fill requires an acquired S4_LEDGER slot4/5 lock.")
    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise SystemExit("S4LAB_DEVICE must be cuda for the authorized cache fill.")
    count = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    if sum(bool(line.strip()) for line in count.splitlines()) >= 6:
        raise SystemExit("CUDA refused: six or more compute processes are already running.")
    mem = subprocess.check_output(["free", "-g"], text=True)
    available = int(mem.splitlines()[1].split()[6])
    if available < 20:
        raise SystemExit(f"CUDA refused: only {available} GiB available RAM.")
    if lab.CACHE.resolve() != EXPECTED_CACHE.resolve():
        raise SystemExit(f"Refusing unexpected cache path: {lab.CACHE}")
    if lab.LEDGER.resolve() != EXPECTED_LEDGER.resolve():
        raise SystemExit(f"Refusing unexpected ledger path: {lab.LEDGER}")
    if '"agent": "S4_ROBUST"' not in Path(lab.__file__).read_text():
        raise SystemExit("lab.py is not configured to ledger cache-fill forwards as S4_ROBUST.")
    return lock


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def cache_path(imgs: np.ndarray) -> Path:
    key = lab._sha(imgs)[:24] + f"_{LAYER}"
    return lab.CACHE / f"tok_{key}.npz"


def validate_cache(path: Path, n_windows: int) -> None:
    with np.load(path) as data:
        if "L12" not in data.files:
            raise SystemExit(f"Existing cache lacks L12: {path}")
        if data["L12"].shape != (n_windows, 225, 896):
            raise SystemExit(f"Existing cache has wrong shape: {path}: {data['L12'].shape}")


def main() -> int:
    verify_slot()
    allowed_rows = load_csv(LIST_FILE)
    names = [r["series"] for r in allowed_rows]
    if len(names) != AUTHORIZED_SERIES or len(set(names)) != AUTHORIZED_SERIES:
        raise SystemExit(f"Expected {AUTHORIZED_SERIES} unique authorized names, got {len(names)}")

    metadata = {r["name"]: r for r in load_csv(META_FILE)}
    if not set(names).issubset(metadata):
        raise SystemExit("Whitelist contains a series absent from the DEV-A E20 metadata list.")

    if not lab.LEDGER.is_file():
        raise SystemExit(f"Expected shared ledger does not exist: {lab.LEDGER}")
    ledger_offset = lab.LEDGER.stat().st_size
    prior_forward_records = []
    with lab.LEDGER.open("r") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("agent") == "S4_ROBUST" and record.get("purpose") == PURPOSE:
                prior_forward_records.append(record)
    prior_forwards = sum(int(r.get("n_forward", 0)) for r in prior_forward_records)
    if prior_forwards > FORWARD_CAP:
        raise SystemExit(
            f"Prior authorized ledger forwards already exceed cap: "
            f"{prior_forwards}>{FORWARD_CAP}"
        )
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.08)
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    encoded_forwards = 0
    existing = 0
    encoded = []
    cache_records = []
    verified_cache_files = []

    for index, name in enumerate(names, 1):
        row = metadata[name]
        x, _, _ = lab.load_tsbad(name)
        if parse_bool(row.get("crop", "false")):
            x = x[:40_000]
        z = lab.own(x)
        starts = lab.starts_of(len(x), 240, 60)
        imgs = np.stack([lab.draw(z[s:s + 240]) for s in starts]).astype(np.uint8)
        path = cache_path(imgs)

        if path.exists():
            validate_cache(path, len(imgs))
            existing += 1
            verified_cache_files.append({
                "series": name,
                "n_windows": len(imgs),
                "cache_file": path.name,
                "cache_sha256": sha256_file(path),
            })
            print(f"[{index}/{len(names)}] CACHE_HIT {name} n_windows={len(imgs)}", flush=True)
            continue

        if prior_forwards + encoded_forwards + len(imgs) > FORWARD_CAP:
            raise SystemExit(
                f"Forward cap would be exceeded at {name}: "
                f"{prior_forwards}+{encoded_forwards}+{len(imgs)}>{FORWARD_CAP}"
            )

        input_sha = lab._sha(imgs)
        result = lab.tokens(imgs, layers=(LAYER,), tag=PURPOSE)
        if not path.exists():
            raise SystemExit(f"lab.tokens returned without writing expected cache: {path}")
        if result[LAYER].shape != (len(imgs), 225, 896):
            raise SystemExit(f"Encoder returned wrong shape for {name}: {result[LAYER].shape}")
        validate_cache(path, len(imgs))

        encoded_forwards += len(imgs)
        encoded.append(name)
        cache_records.append({
            "series": name,
            "n_forward": len(imgs),
            "inputs_sha256": input_sha,
            "cache_file": path.name,
            "cache_sha256": sha256_file(path),
        })
        verified_cache_files.append({
            "series": name,
            "n_windows": len(imgs),
            "cache_file": path.name,
            "cache_sha256": sha256_file(path),
        })
        print(
            f"[{index}/{len(names)}] ENCODED {name} n_forward={len(imgs)} "
            f"cumulative={encoded_forwards}/{FORWARD_CAP}",
            flush=True,
        )
        del result, imgs, z, x

    with lab.LEDGER.open("rb") as f:
        f.seek(ledger_offset)
        ledger_lines = f.read().decode("utf-8").splitlines()
    ledger_rows = [
        json.loads(line) for line in ledger_lines if line.strip()
    ]
    ledger_rows = [
        r for r in ledger_rows
        if r.get("agent") == "S4_ROBUST" and r.get("purpose") == PURPOSE
    ]
    expected_ledger = {
        r["inputs_sha256"][:16]: r["n_forward"] for r in cache_records
    }
    observed_ledger = {
        r["inputs_sha256"]: int(r["n_forward"]) for r in ledger_rows
    }
    if expected_ledger != observed_ledger:
        raise SystemExit(
            "Cache-fill ledger verification failed: "
            f"expected {expected_ledger}, observed {observed_ledger}"
        )

    manifest = {
        "agent": "S4_ROBUST",
        "purpose": PURPOSE,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cuda",
        "slot_lock": str(os.environ["S4_GPU_LOCK"]),
        "authorized_series": len(names),
        "existing_cache_series": existing,
        "encoded_series": len(encoded),
        "encoded_names": encoded,
        "n_forward": encoded_forwards,
        "prior_authorized_forwards": prior_forwards,
        "cumulative_authorized_forwards": prior_forwards + encoded_forwards,
        "forward_cap": FORWARD_CAP,
        "cache_dir": str(lab.CACHE),
        "whitelist_sha256": sha256_file(LIST_FILE),
        "metadata_sha256": sha256_file(META_FILE),
        "cache_records": cache_records,
        "verified_cache_files": verified_cache_files,
        "ledger_records_verified": len(ledger_rows),
        "elapsed_s": round(time.time() - t0, 3),
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"cache_fill_done existing={existing} encoded_series={len(encoded)} "
        f"n_forward={encoded_forwards}/{FORWARD_CAP} elapsed_s={manifest['elapsed_s']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
