#!/usr/bin/env python3
"""Reuse exact-raw-duplicate UCR scores under their TSB-AD-U IDs.

No labels are read. This is a score-artifact alias only; it performs no model
forward and refuses normalized-only matches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

REMOTE_LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
LOCAL_PENDING = Path.home() / "core2612/S4_BENCH/out/ledger_local_pending.jsonl"


def key(sid: str) -> str:
    return hashlib.sha256(sid.encode()).hexdigest()[:24]


def npz_path(root: Path, sid: str) -> Path:
    return root / key(sid) / "vit4ts.npz"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_versions() -> dict[str, str]:
    result = {}
    for name in ("numpy", "pandas"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not-installed"
    return result


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def alias_scores(
    manifest: pd.DataFrame,
    vit_dir: Path,
    overwrite: bool = False,
    eva_only: bool = False,
    non_eva_only: bool = False,
    remote_ledger: Path = REMOTE_LEDGER,
    local_pending: Path = LOCAL_PENDING,
) -> list[dict]:
    if eva_only and non_eva_only:
        raise ValueError("eva_only and non_eva_only are mutually exclusive")
    frame = manifest[manifest.dataset.eq("TSB-AD-U")].copy()
    if eva_only:
        frame = frame[frame.eva_member.astype(bool)]
    elif non_eva_only:
        frame = frame[~frame.eva_member.astype(bool)]
    frame["ucr_archive_match"] = frame["ucr_archive_match"].fillna("").astype(str)
    frame = frame[frame.ucr_archive_match.ne("")]
    aliases = []
    for row in frame.itertuples(index=False):
        started = time.perf_counter()
        source_ids = [sid for sid in str(row.ucr_archive_match).split("|") if sid]
        if row.ucr_match_type != "raw_sha256":
            raise ValueError(
                f"refusing non-raw duplicate alias: {row.id} -> {row.ucr_archive_match}"
            )
        available_sources = [(sid, npz_path(vit_dir, sid))
                             for sid in source_ids if npz_path(vit_dir, sid).is_file()]
        if not available_sources:
            raise FileNotFoundError(
                f"no scored UCR source artifact for {row.id}: {source_ids}"
            )
        source_id, source_path = available_sources[0]
        target_path = npz_path(vit_dir, row.id)
        if target_path.exists() and not overwrite:
            aliases.append({"id": row.id, "source_id": source_id, "status": "already_exists"})
            continue
        with np.load(source_path, allow_pickle=False) as z:
            arrays = {name: z[name] for name in z.files}
        meta = json.loads(str(arrays["meta_json"].item()))
        if meta.get("raw_sha256") != row.sha256:
            raise ValueError(
                f"raw SHA mismatch for {row.id}: manifest={row.sha256}, "
                f"source-output={meta.get('raw_sha256')}"
            )
        source_forwards = int(meta.get("forward_count", 0))
        source_gpu_seconds = float(meta.get("gpu_seconds", 0.0))
        meta.update({
            "id": row.id,
            "dataset": "TSB-AD-U",
            "source_file": row.source_file,
            "z_sha256": row.z_sha256,
            "forward_count": 0,
            "gpu_seconds": 0.0,
            "diagnostics_alias_source_id": source_id,
            "score_alias": {
                "source_id": source_id,
                "match_type": "raw_sha256",
                "shared_raw_sha256": row.sha256,
                "alias_forward_count": 0,
                "source_forward_count": source_forwards,
                "source_gpu_seconds": source_gpu_seconds,
                "alias_code_sha256": file_sha256(Path(__file__).resolve()),
            },
        })
        arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".alias-", suffix=".npz", dir=target_path.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            np.savez_compressed(tmp_path, **arrays)
            os.replace(tmp_path, target_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        result = {
            "id": row.id,
            "source_id": source_id,
            "raw_sha256": row.sha256,
            "status": "aliased",
            "output_sha256": file_sha256(target_path),
        }
        ledger = {
            "agent": "S4_BENCH",
            "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": f"stage4-score-alias:{row.id}",
            "n_forward": 0,
            "gpu_seconds": 0.0,
            "device": "CPU score-artifact alias",
            "code_sha256": file_sha256(Path(__file__).resolve()),
            "inputs_sha256": str(row.sha256),
            "status": "ok",
            "source_id": source_id,
            "output_sha256": result["output_sha256"],
            "elapsed_seconds": time.perf_counter() - started,
        }
        append_jsonl(remote_ledger, ledger)
        append_jsonl(local_pending, ledger)
        aliases.append(result)
    return aliases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=Path.home() / "core2612/S4_BENCH/data/dev_series_v1.csv")
    ap.add_argument("--vit-dir", type=Path,
                    default=Path.home() / "core2612/S4_BENCH/out/vit4ts")
    ap.add_argument("--overwrite", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--eva-only", action="store_true",
                       help="alias only matched TSB-AD-U Eva members")
    group.add_argument("--non-eva-only", action="store_true",
                       help="alias only matched non-Eva TSB-AD-U members")
    args = ap.parse_args()
    manifest = pd.read_csv(
        args.manifest,
        usecols=[
            "id", "dataset", "source_file", "sha256", "z_sha256",
            "eva_member", "ucr_archive_match", "ucr_match_type",
        ],
    )
    aliases = alias_scores(
        manifest, args.vit_dir, overwrite=args.overwrite,
        eva_only=args.eva_only, non_eva_only=args.non_eva_only,
    )
    summary = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": file_sha256(args.manifest),
        "package_versions": package_versions(),
        "n_pairs": len(aliases),
        "n_aliased": sum(a["status"] == "aliased" for a in aliases),
        "n_already_exists": sum(a["status"] == "already_exists" for a in aliases),
        "aliases": aliases,
    }
    out = args.vit_dir / "alias_manifest.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "aliases"}, sort_keys=True))


if __name__ == "__main__":
    main()
