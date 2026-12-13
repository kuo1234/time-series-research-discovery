#!/usr/bin/env python3
"""Prepare the 41 INCART-P/INCART-E_or_S4noPos records after the initial S set.

Only numeric_npz and the frozen metadata cohort are read. Label and eligibility
columns, sealed paths, and eligible_records.csv are never opened.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HOME = Path.home()
ROOT = HOME / "core2612/S5_P4"
RESULTS = ROOT / "results"
INPUTS = ROOT / "inputs"
S4_CODE = HOME / "core2612/S4_MAIN/lab_remote/code"
S4_DATA = HOME / "core2612/S4_DATA/confirm_incart_v1"
NUMERIC_DIR = S4_DATA / "numeric_npz"
PATIENT_MAP = S4_DATA / "metadata/patient_map.csv"
COHORT_CSV = INPUTS / "incart_s5_cohorts_v1.csv"
COHORT_SHA256 = "28f7dc593a425fdf1299466d9c3fb48835273277953af1397b308b85034f3ff6"
DECISION_PATH = RESULTS / "decision.json"
TOKEN_CACHE = ROOT / "external/token_cache"
OUT = ROOT / "external/INCART-remaining"
GRID_OUT = OUT / "grids"
SCORE_OUT = OUT / "zero_shot_scores"
PRIOR_MANIFEST = ROOT / "external/INCART-S/label_free_manifest.csv"
PRIOR_SUMMARY = RESULTS / "incart_s_label_free_prepare.json"
PURPOSE = "S5_P4_INCART_REMAINDER_LABEL_FREE"
LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"

sys.path.insert(0, str(S4_CODE))
import lab  # noqa: E402
from e20_equal_count import dist_stats  # noqa: E402
from e8_pw_design import pw  # noqa: E402

W, STRIDE, R = 240, 60, 400
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
ALLOWED_NPZ_KEYS = {"x", "record_id", "patient_id", "fs", "train_end"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def ledger_entries(purpose: str) -> list[dict]:
    if not LEDGER.is_file():
        return []
    entries = []
    with LEDGER.open() as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("purpose") == purpose:
                entries.append(item)
    return entries


def normalize_patient(value) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value).strip()


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")


def make_e21_features(record_id: str, raw: np.ndarray) -> tuple[dict, dict, Path]:
    normalized = lab.own(raw)
    images, starts = lab.render(normalized, W=W, S=STRIDE, px=240)
    token_path = TOKEN_CACHE / f"tok_{lab._sha(images)[:24]}_12.npz"
    if token_path.exists():
        raise RuntimeError(f"{record_id}: token cache unexpectedly exists; refusing a duplicate forward")
    tokens = lab.tokens(images, layers=(12,), tag="S5_P4_INCART_REMAINDER_LABEL_FREE")[12].astype(np.float32)
    if tokens.shape != (len(starts), 225, 896) or not np.isfinite(tokens).all():
        raise RuntimeError(f"{record_id}: invalid layer-12 token tensor")
    n = len(starts)
    ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
    allowed = np.abs(starts[:, None] - starts[ref][None, :]) >= W
    grids: dict[str, np.ndarray] = {
        "starts": starts.astype(np.int32),
        "c": allowed.sum(1).astype(np.int32),
    }
    scores = {}
    pcw_tokens = pw(tokens, 0.1)
    for space, features in (("RAW", tokens), ("PCW", pcw_tokens)):
        stats = dist_stats(features, features[ref], allowed)
        for stat in ("k3", "x30"):
            arm = f"{space}_{stat}"
            grid = np.asarray(stats[stat], dtype=np.float32)
            if grid.shape != (n, 225) or not np.isfinite(grid).all():
                raise RuntimeError(f"{record_id}/{arm}: invalid grid")
            stored = grid.astype(np.float16)
            grids[arm] = stored
            scores[arm] = lab.readout(stored, starts, len(raw), W).astype(np.float32)
    return grids, scores, token_path


def run() -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("INCART remainder encoding requires the shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") in (None, "", "/nonexistent/no_encode_allowed.pt"):
        raise RuntimeError("Registered encoder checkpoint is required for new forwards")
    torch.cuda.set_per_process_memory_fraction(0.08)
    if json.loads(DECISION_PATH.read_text()).get("status") != "PASS_DEV_SCREEN":
        raise RuntimeError("P4 development gate is not PASS")
    if sha256_file(COHORT_CSV) != COHORT_SHA256:
        raise RuntimeError("Frozen INCART cohort SHA-256 mismatch")
    prior = json.loads(PRIOR_SUMMARY.read_text())
    if prior.get("status") != "PASS_LABEL_FREE_ONLY" or prior.get("n_records") != 34:
        raise RuntimeError("Initial INCART-S subset is not complete")
    if sha256_file(PRIOR_MANIFEST) != prior["manifest_sha256"]:
        raise RuntimeError("Initial INCART-S manifest hash mismatch")
    started_marker = RESULTS / "incart_remaining_prepare_started.json"
    summary_path = RESULTS / "incart_remaining_prepare.json"
    manifest_path = OUT / "label_free_manifest.csv"
    if started_marker.exists() or summary_path.exists() or manifest_path.exists():
        raise RuntimeError("INCART remainder preparation already started; refusing a rerun")
    if ledger_entries(PURPOSE):
        raise RuntimeError("INCART remainder encoder ledger already contains this run tag")

    # Only the cohort tag and patient identity are read from the frozen CSV.
    cohort = pd.read_csv(COHORT_CSV, usecols=["record_id", "patient_id", "cohort"])
    cohort["record_id"] = cohort.record_id.astype(str)
    cohort["patient_id"] = cohort.patient_id.map(normalize_patient)
    cohort = cohort.sort_values("record_id", kind="stable").reset_index(drop=True)
    prior_df = pd.read_csv(PRIOR_MANIFEST, usecols=["record_id"])
    remaining = cohort[~cohort.record_id.isin(prior_df.record_id.astype(str))].copy()
    if len(cohort) != 75 or cohort.record_id.nunique() != 75:
        raise RuntimeError("Frozen INCART cohort must cover 75 unique records")
    if len(remaining) != 41:
        raise RuntimeError(f"Expected 41 INCART-P/E_or_S4noPos rows after INCART-S, got {len(remaining)}")

    patient_map = pd.read_csv(PATIENT_MAP, usecols=["record_id", "patient_id"])
    patient_map["record_id"] = patient_map.record_id.astype(str)
    patient_map["patient_id"] = patient_map.patient_id.map(normalize_patient)
    merged = remaining.merge(patient_map, on="record_id", suffixes=("_cohort", "_source"), validate="one_to_one")
    if len(merged) != 41 or not merged.patient_id_cohort.eq(merged.patient_id_source).all():
        raise RuntimeError("INCART remainder patient IDs differ from numeric metadata")

    OUT.mkdir(parents=True, exist_ok=True)
    GRID_OUT.mkdir(parents=True, exist_ok=True)
    SCORE_OUT.mkdir(parents=True, exist_ok=True)
    TOKEN_CACHE.mkdir(parents=True, exist_ok=True)
    lab.CACHE = TOKEN_CACHE
    write_json(started_marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decision_sha256": sha256_file(DECISION_PATH),
        "cohort_sha256": sha256_file(COHORT_CSV),
        "prior_incarts_manifest_sha256": sha256_file(PRIOR_MANIFEST),
        "scope": "remaining INCART-P and INCART-E_or_S4noPos; numeric x and metadata only",
        "labels_read": False,
        "ledger_purpose": PURPOSE,
        "code_sha256": sha256_file(Path(__file__)),
    })

    rows = []
    forwards = 0
    torch.cuda.synchronize()
    started = time.perf_counter()
    for i, row in enumerate(remaining.itertuples(index=False), 1):
        record_id, patient_id = str(row.record_id), str(row.patient_id)
        input_path = NUMERIC_DIR / f"{record_id}.npz"
        with np.load(input_path, allow_pickle=False) as archive:
            keys = set(archive.files)
            if not keys.issubset(ALLOWED_NPZ_KEYS) or "x" not in keys:
                raise RuntimeError(f"{record_id}: unexpected numeric NPZ schema")
            raw = np.asarray(archive["x"], dtype=np.float64)
            source_record = str(np.asarray(archive["record_id"]).item())
            source_patient = normalize_patient(np.asarray(archive["patient_id"]).item())
            fs = float(np.asarray(archive["fs"]).item())
            train_end = int(np.asarray(archive["train_end"]).item())
        if source_record != record_id or source_patient != patient_id:
            raise RuntimeError(f"{record_id}: record/patient identity mismatch")
        if fs != 257.0 or train_end != 15_420 or len(raw) < 40_000:
            raise RuntimeError(f"{record_id}: violates registered numeric-only ECG contract")
        raw = raw[:40_000]
        if raw.shape != (40_000,) or not np.isfinite(raw).all():
            raise RuntimeError(f"{record_id}: invalid 40,000-point numeric signal")
        # An isolated cache means this is necessarily a new registered encoder forward.
        grids, scores, token_path = make_e21_features(record_id, raw)
        forwards += int(len(grids["starts"]))
        stem = safe_stem(record_id)
        grid_path = GRID_OUT / f"{stem}.npz"
        score_path = SCORE_OUT / f"{stem}.npz"
        np.savez_compressed(grid_path, **grids)
        np.savez_compressed(score_path, **scores)
        rows.append({
            "record_id": record_id,
            "patient_id": patient_id,
            "cohort": str(row.cohort),
            "T": int(len(raw)),
            "n_windows": int(len(grids["starts"])),
            "n_references": int(min(len(grids["starts"]), R)),
            "grid_path": str(grid_path),
            "grid_sha256": sha256_file(grid_path),
            "zero_shot_score_path": str(score_path),
            "zero_shot_score_sha256": sha256_file(score_path),
            "numeric_npz_sha256": sha256_file(input_path),
            "token_cache_sha256": sha256_file(token_path),
            "label_fields_read": False,
        })
        if i % 5 == 0 or i == len(remaining):
            print(f"INCART remaining label-free encode/grid {i}/{len(remaining)}", flush=True)
    torch.cuda.synchronize()
    elapsed_stage_seconds = time.perf_counter() - started
    encoder_ledger = ledger_entries(PURPOSE)
    if sum(int(e.get("n_forward", 0)) for e in encoder_ledger) != forwards:
        raise RuntimeError("INCART remainder forward count differs from encoder ledger")
    gpu_seconds = float(sum(float(e.get("gpu_seconds", 0.0)) for e in encoder_ledger))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    result = {
        "status": "PASS_LABEL_FREE_ONLY",
        "n_records": int(len(manifest)),
        "n_patients": int(manifest.patient_id.nunique()),
        "subcohort_counts": {str(k): int(v) for k, v in manifest.cohort.value_counts().sort_index().items()},
        "new_encoder_forwards": forwards,
        "gpu_seconds": gpu_seconds,
        "elapsed_stage_seconds": elapsed_stage_seconds,
        "device": "cuda",
        "labels_read": False,
        "sealed_or_label_paths_accessed": False,
        "eligibility_metadata_read": False,
        "zero_shot_scores_only": True,
        "metrics_or_model_training": False,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "code_sha256": sha256_file(Path(__file__)),
        "decision_sha256": sha256_file(DECISION_PATH),
        "cohort_sha256": sha256_file(COHORT_CSV),
        "per_record_artifacts": rows,
    }
    write_json(summary_path, result)
    print(json.dumps({
        "status": result["status"],
        "n_records": result["n_records"],
        "subcohort_counts": result["subcohort_counts"],
        "new_encoder_forwards": forwards,
        "gpu_seconds": gpu_seconds,
        "labels_read": False,
        "manifest_sha256": result["manifest_sha256"],
    }, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run()
