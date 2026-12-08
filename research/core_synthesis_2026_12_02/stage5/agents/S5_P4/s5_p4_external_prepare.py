#!/usr/bin/env python3
"""INCART-S label-free S5-P4 input preparation.

This stage is intentionally separated from DEV OOF evaluation. It uses the
frozen metadata cohort and numeric NPZ files only; it never opens labels,
annotations, sealed paths, or ``unsealed/eligible_records.csv``.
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
EXTERNAL = ROOT / "external/INCART-S"
GRID_OUT = EXTERNAL / "grids"
SCORE_OUT = EXTERNAL / "zero_shot_scores"
TOKEN_CACHE = ROOT / "external/token_cache"

S4_CODE = HOME / "core2612/S4_MAIN/lab_remote/code"
S4_DATA = HOME / "core2612/S4_DATA/confirm_incart_v1"
NUMERIC_DIR = S4_DATA / "numeric_npz"
PATIENT_MAP = S4_DATA / "metadata/patient_map.csv"
COHORT_CSV = INPUTS / "incart_s5_cohorts_v1.csv"
COHORT_SHA256 = "28f7dc593a425fdf1299466d9c3fb48835273277953af1397b308b85034f3ff6"
DECISION_PATH = RESULTS / "decision.json"

for path in (S4_CODE,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import lab  # noqa: E402
from e20_equal_count import dist_stats  # noqa: E402
from e8_pw_design import pw  # noqa: E402

W, STRIDE = 240, 60
R = 400
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
ALLOWED_NPZ_KEYS = {"x", "record_id", "patient_id", "fs", "train_end"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def safe_stem(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return clean or hashlib.sha256(str(value).encode()).hexdigest()[:16]


def normalize_patient(value) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value).strip()


def require_gate_and_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not DECISION_PATH.is_file():
        raise RuntimeError("P4 development-screen decision is missing")
    decision = json.loads(DECISION_PATH.read_text())
    if decision.get("status") != "PASS_DEV_SCREEN":
        raise RuntimeError("INCART-S label-free preparation requires PASS_DEV_SCREEN")
    if decision.get("external_data_or_labels_accessed") is not False:
        raise RuntimeError("P4 decision does not attest to a label-free development gate")
    if sha256_file(COHORT_CSV) != COHORT_SHA256:
        raise RuntimeError("Frozen INCART-S cohort SHA-256 mismatch")
    # Deliberately do not parse eligibility, exclusion, or label-status columns.
    cohort = pd.read_csv(COHORT_CSV, usecols=["record_id", "patient_id", "cohort"])
    selected = cohort.loc[cohort.cohort.eq("INCART-S"), ["record_id", "patient_id"]].copy()
    selected["record_id"] = selected.record_id.astype(str)
    selected["patient_id"] = selected.patient_id.map(normalize_patient)
    selected = selected.sort_values("record_id", kind="stable").reset_index(drop=True)
    if len(selected) != 34 or selected.record_id.nunique() != 34 or selected.patient_id.nunique() != 15:
        raise RuntimeError("Frozen INCART-S cohort must contain 34 records from 15 patients")
    patient_map = pd.read_csv(PATIENT_MAP, usecols=["record_id", "patient_id"])
    patient_map["record_id"] = patient_map.record_id.astype(str)
    patient_map["patient_id"] = patient_map.patient_id.map(normalize_patient)
    mapped = selected.merge(patient_map, on="record_id", suffixes=("_cohort", "_source"), validate="one_to_one")
    if len(mapped) != 34 or not mapped.patient_id_cohort.eq(mapped.patient_id_source).all():
        raise RuntimeError("Frozen cohort patient IDs differ from the allowed numeric metadata map")
    return selected, mapped


def run() -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("INCART-S encoding/grid preparation requires the shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") in (None, "", "/nonexistent/no_encode_allowed.pt"):
        raise RuntimeError("A registered encoder checkpoint is required for new external forwards")
    torch.cuda.set_per_process_memory_fraction(0.08)
    selected, mapped = require_gate_and_inputs()
    start_marker = RESULTS / "incart_s_label_free_prepare_started.json"
    summary_path = RESULTS / "incart_s_label_free_prepare.json"
    if start_marker.exists() or summary_path.exists():
        raise RuntimeError("INCART-S label-free preparation already started; refusing a rerun")
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    GRID_OUT.mkdir(parents=True, exist_ok=True)
    SCORE_OUT.mkdir(parents=True, exist_ok=True)
    TOKEN_CACHE.mkdir(parents=True, exist_ok=True)
    # Force a fresh token forward in an isolated cache, independent of prior
    # Stage-4/5 caches; the lab token function records each forward in ledger.
    lab.CACHE = TOKEN_CACHE
    write_json(start_marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decision_sha256": sha256_file(DECISION_PATH),
        "cohort_sha256": sha256_file(COHORT_CSV),
        "scope": "INCART-S only; numeric_npz x and allowed patient metadata; no label fields",
        "code_sha256": sha256_file(Path(__file__)),
    })

    rows = []
    forward_count = 0
    for i, row in enumerate(selected.itertuples(index=False), 1):
        record_id = str(row.record_id)
        patient_id = str(row.patient_id)
        input_path = NUMERIC_DIR / f"{record_id}.npz"
        if not input_path.is_file():
            raise RuntimeError(f"Missing allowlisted INCART numeric NPZ: {input_path}")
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
            raise RuntimeError(f"{record_id}: cohort/source metadata identity mismatch")
        if fs != 257.0 or train_end != 15_420 or len(raw) < 40_000:
            raise RuntimeError(f"{record_id}: violates the registered INCART numeric contract")
        raw = raw[:40_000]
        if raw.shape != (40_000,) or not np.isfinite(raw).all():
            raise RuntimeError(f"{record_id}: invalid label-free 40,000-point waveform")

        normalized = lab.own(raw)
        images, starts = lab.render(normalized, W=W, S=STRIDE, px=240)
        token_path = TOKEN_CACHE / f"tok_{lab._sha(images)[:24]}_12.npz"
        if token_path.exists():
            raise RuntimeError(f"{record_id}: isolated external token cache unexpectedly contains this input")
        tokens = lab.tokens(images, layers=(12,), tag="S5_P4_INCART_S_LABEL_FREE")[12].astype(np.float32)
        if tokens.shape != (len(starts), 225, 896) or not np.isfinite(tokens).all():
            raise RuntimeError(f"{record_id}: invalid new layer-12 token tensor")
        forward_count += len(images)

        n = len(starts)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        allowed = np.abs(starts[:, None] - starts[ref][None, :]) >= W
        arrays: dict[str, np.ndarray] = {
            "starts": starts.astype(np.int32),
            "c": allowed.sum(axis=1).astype(np.int32),
        }
        point_scores = {}
        raw_tokens = tokens
        pcw_tokens = pw(raw_tokens, 0.1)
        for space, features in (("RAW", raw_tokens), ("PCW", pcw_tokens)):
            stats = dist_stats(features, features[ref], allowed)
            for stat in ("k3", "x30"):
                arm = f"{space}_{stat}"
                grid = np.asarray(stats[stat], dtype=np.float32)
                if grid.shape != (n, 225) or not np.isfinite(grid).all():
                    raise RuntimeError(f"{record_id}/{arm}: invalid E21-style grid")
                stored_grid = grid.astype(np.float16)
                arrays[arm] = stored_grid
                point_scores[arm] = lab.readout(stored_grid, starts, len(raw), W).astype(np.float32)
        grid_path = GRID_OUT / f"{record_id}.npz"
        score_path = SCORE_OUT / f"{record_id}.npz"
        np.savez_compressed(grid_path, **arrays)
        np.savez_compressed(score_path, **point_scores)
        rows.append({
            "record_id": record_id,
            "patient_id": patient_id,
            "cohort": "INCART-S",
            "T": int(len(raw)),
            "n_windows": n,
            "n_references": int(len(ref)),
            "grid_path": str(grid_path),
            "grid_sha256": sha256_file(grid_path),
            "zero_shot_score_path": str(score_path),
            "zero_shot_score_sha256": sha256_file(score_path),
            "numeric_npz_sha256": sha256_file(input_path),
            "token_cache_sha256": sha256_file(token_path),
            "label_fields_read": False,
        })
        if i % 5 == 0 or i == len(selected):
            print(f"INCART-S label-free encode/grid {i}/{len(selected)}", flush=True)

    manifest = pd.DataFrame(rows)
    if len(manifest) != 34 or manifest.record_id.nunique() != 34:
        raise RuntimeError("INCART-S label-free output manifest is incomplete")
    manifest_path = EXTERNAL / "label_free_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    result = {
        "status": "PASS_LABEL_FREE_ONLY",
        "cohort": "INCART-S",
        "cohort_source_sha256": COHORT_SHA256,
        "n_records": int(len(manifest)),
        "n_patients": int(manifest.patient_id.nunique()),
        "crop_points": 40_000,
        "sampling_rate_hz": 257,
        "window_points": W,
        "stride_points": STRIDE,
        "reference_cap": R,
        "arms": list(ARMS),
        "new_encoder_forwards": int(forward_count),
        "device": "cuda",
        "external_labels_read": False,
        "sealed_or_label_paths_accessed": False,
        "eligibility_metadata_read": False,
        "zero_shot_scores_only": True,
        "OOF_or_external_metrics_computed": False,
        "EGRv2_retrained": False,
        "router_final_fit": False,
        "score_freeze_performed": False,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "code_sha256": sha256_file(Path(__file__)),
        "decision_sha256": sha256_file(DECISION_PATH),
        "cohort_copy_sha256": sha256_file(COHORT_CSV),
        "per_record_grid_and_score_hashes": rows,
    }
    write_json(summary_path, result)
    print(json.dumps({
        "status": result["status"],
        "cohort": result["cohort"],
        "n_records": result["n_records"],
        "n_patients": result["n_patients"],
        "new_encoder_forwards": result["new_encoder_forwards"],
        "external_labels_read": False,
        "manifest_sha256": result["manifest_sha256"],
    }, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run()
