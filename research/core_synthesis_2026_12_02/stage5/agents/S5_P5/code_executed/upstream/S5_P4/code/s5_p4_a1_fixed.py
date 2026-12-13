#!/usr/bin/env python3
"""Compute missing Stage-4 FIXED scores label-free for the frozen P4 scope."""
from __future__ import annotations

import hashlib
import gc
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HOME = Path.home()
ROOT = HOME / "core2612/S5_P4"
A1_ROOT = ROOT / "A1"
A1_RESULTS = A1_ROOT / "results"
S4_CODE_BASE = HOME / "core2612/S4_BENCH/code"
S4_CODE = S4_CODE_BASE / "harness"
UPSTREAM_SRC = S4_CODE_BASE / "upstream/src"
S4_SCRIPT = S4_CODE / "s4_vit4ts.py"
WEIGHTS = HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
INCART_MANIFEST = ROOT / "external/INCART/label_free_manifest.csv"
MCM_MANIFEST = ROOT / "external/MCM/label_free_manifest.csv"
MCM_MAP = HOME / "core2612/S4_DATA/confirm_v1/unsealed_mcm/mcm_domain_map.csv"
MCM_PREP_CODE = ROOT / "code/s5_p4_mcm_prepare.py"
LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"
INCART_NUMERIC = HOME / "core2612/S4_DATA/confirm_incart_v1/numeric_npz"
MCM_ROOT = HOME / "core2612/S4_DATA/confirm_v1"
EXPECTED_UPSTREAM = "0be0fc5"
METHOD = "FIXED"
FAILED_ATTEMPT_AUDIT = A1_RESULTS / "fixed_failed_attempt.json"
FAILED_ATTEMPT_CORRECTION = A1_RESULTS / "fixed_failed_attempt_correction.json"
FIXED_MANIFEST = A1_RESULTS / "fixed_scores_manifest.csv"
FIXED_SUMMARY = A1_RESULTS / "fixed_scores_summary.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, np.asarray(value, dtype=np.float32), allow_pickle=False)
    os.replace(tmp, path)


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")


def load_mcm_parser():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "s5_p4_mcm_prepare", MCM_PREP_CODE
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the registered MCM numeric-only parser")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "code"))
    spec.loader.exec_module(module)
    return module


def load_external_rows() -> list[dict]:
    if not INCART_MANIFEST.is_file() or not MCM_MANIFEST.is_file():
        raise RuntimeError("A1 FIXED requires the completed label-free external manifests")
    incart = pd.read_csv(INCART_MANIFEST, usecols=[
        "record_id", "patient_id", "cohort", "T", "numeric_npz_sha256",
    ])
    if len(incart) != 75 or incart.record_id.astype(str).nunique() != 75:
        raise RuntimeError("A1 FIXED requires all 75 frozen INCART records")
    mcm = pd.read_csv(MCM_MANIFEST, usecols=[
        "series_id", "domain", "group_id", "point_count", "status", "values_sha256",
    ])
    mcm = mcm[mcm.status.astype(str).eq("prepared")].copy()
    if len(mcm) != 55 or mcm.series_id.astype(str).nunique() != 55:
        raise RuntimeError("A1 FIXED requires exactly 55 prepared MCM sequences")
    mapping = pd.read_csv(MCM_MAP, usecols=[
        "series_id", "domain", "group_id", "values_path", "point_count",
    ])
    mapping["series_id"] = mapping.series_id.astype(str)
    mcm["series_id"] = mcm.series_id.astype(str)
    mcm = mcm.merge(
        mapping, on=["series_id", "domain", "group_id", "point_count"],
        validate="one_to_one",
    )
    rows = []
    for row in incart.itertuples(index=False):
        rows.append({
            "dataset": "INCART",
            "record_id": str(row.record_id),
            "cohort": str(row.cohort),
            "patient_id": str(int(row.patient_id)),
            "domain": "",
            "length": int(row.T),
            "source_sha256": str(row.numeric_npz_sha256),
        })
    for row in mcm.itertuples(index=False):
        rows.append({
            "dataset": "MCM",
            "record_id": str(row.series_id),
            "cohort": "",
            "patient_id": "",
            "domain": str(row.domain),
            "length": int(row.point_count),
            "source_sha256": str(row.values_sha256),
            "values_path": str(row.values_path),
        })
    if len(rows) != 130:
        raise RuntimeError("A1 FIXED candidate inventory is not 75 INCART + 55 MCM")
    return rows


def load_signal(row: dict, mcm_parser) -> tuple[np.ndarray, Path]:
    if row["dataset"] == "INCART":
        path = INCART_NUMERIC / f"{row['record_id']}.npz"
        if not path.is_file() or sha256_file(path) != row["source_sha256"]:
            raise RuntimeError(f"{row['record_id']}: INCART numeric input hash mismatch")
        allowed = {"x", "record_id", "patient_id", "fs", "train_end"}
        with np.load(path, allow_pickle=False) as archive:
            if not set(archive.files).issubset(allowed) or "x" not in archive.files:
                raise RuntimeError(f"{row['record_id']}: unexpected numeric-only INCART schema")
            values = np.asarray(archive["x"], dtype=np.float64)
            if (
                str(np.asarray(archive["record_id"]).item()) != row["record_id"]
                or str(int(np.asarray(archive["patient_id"]).item())) != row["patient_id"]
                or float(np.asarray(archive["fs"]).item()) != 257.0
                or int(np.asarray(archive["train_end"]).item()) != 15_420
            ):
                raise RuntimeError(f"{row['record_id']}: numeric-only INCART metadata mismatch")
        values = values[:40_000]
    else:
        path = mcm_parser.safe_mcm_values_path(row["values_path"])
        if sha256_file(path) != row["source_sha256"]:
            raise RuntimeError(f"{row['record_id']}: MCM numeric input hash mismatch")
        values = mcm_parser.read_mcm_values(path, row["length"])
    if (
        values.ndim != 1
        or len(values) != (40_000 if row["dataset"] == "INCART" else row["length"])
        or not np.isfinite(values).all()
        or len(values) < 240
    ):
        raise RuntimeError(f"{row['record_id']}: invalid label-free FIXED signal")
    return values, path


def init_stage4():
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stage-4 FIXED computation requires the shared CUDA slot")
    if not WEIGHTS.is_file():
        raise RuntimeError("Pinned Stage-4 encoder checkpoint is missing")
    torch.cuda.set_per_process_memory_fraction(0.08)
    sys.path.insert(0, str(S4_CODE))
    import s4_vit4ts as s4

    if sha256_file(WEIGHTS) != s4.WEIGHTS_SHA256:
        raise RuntimeError("Pinned Stage-4 encoder checkpoint SHA-256 mismatch")
    mu, clip_ad, preprocess, draw_image, upstream_head = s4.load_source(
        UPSTREAM_SRC, EXPECTED_UPSTREAM
    )
    import open_clip

    create_model_and_transforms = open_clip.create_model_and_transforms

    def create_pinned(model_name, *args, **kwargs):
        if model_name == "ViT-B-16-plus-240" and kwargs.get("pretrained") == "laion400m_e31":
            kwargs["pretrained"] = str(WEIGHTS)
        return create_model_and_transforms(model_name, *args, **kwargs)

    open_clip.create_model_and_transforms = create_pinned
    model = clip_ad(
        model_name="ViT-B-16-plus-240",
        device=torch.device("cuda"),
        image_size=(240, 240),
    )
    model.eval()
    return s4, mu, model, preprocess, draw_image, upstream_head


def append_ledger(row: dict) -> None:
    entry = {
        "agent": "S5_P4",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "S5_P4_A1_FIXED_LABEL_FREE",
        "n_forward": int(row["n_windows"]),
        "gpu_seconds": round(float(row["gpu_seconds"]), 3),
        "device": torch.cuda.get_device_name(0),
        "code_sha256": row["code_sha256"][:16],
        "inputs_sha256": row["source_sha256"][:16],
        "status": "ok",
        "model": "Stage-4 FIXED",
        "dataset": row["dataset"],
        "record_id": row["record_id"],
        "n_windows": int(row["n_windows"]),
    }
    with LEDGER.open("a") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")


def validate_failed_attempt_correction(
    summary: dict | None = None,
) -> tuple[dict, dict] | None:
    """Validate the audited correction to the interrupted I01 forward count."""
    if not FAILED_ATTEMPT_CORRECTION.is_file():
        return None
    failed = json.loads(FAILED_ATTEMPT_AUDIT.read_text())
    correction = json.loads(FAILED_ATTEMPT_CORRECTION.read_text())
    if (
        failed.get("status") != "FAILED_AFTER_ENCODER_BEFORE_SCORE"
        or failed.get("n_encoder_images") != 664
        or failed.get("external_labels_read") is not False
        or failed.get("score_artifact_written") is not False
        or correction.get("status") != "CORRECTED_FAILED_ATTEMPT_FORWARD_COUNT"
        or correction.get("source_audit_sha256") != sha256_file(FAILED_ATTEMPT_AUDIT)
        or correction.get("record_id") != failed.get("record_id")
        or correction.get("reported_n_encoder_images") != 664
        or correction.get("corrected_n_encoder_images") != 663
        or correction.get("gpu_seconds_measured") is not False
        or correction.get("external_labels_read") is not False
        or correction.get("score_artifact_written") is not False
    ):
        raise RuntimeError("A1 FIXED interrupted-attempt correction audit is invalid")
    frame = pd.read_csv(FIXED_MANIFEST)
    first_rows = frame[
        frame.dataset.astype(str).eq("INCART")
        & frame.record_id.astype(str).eq(str(failed["record_id"]))
    ]
    if (
        len(first_rows) != 1
        or int(first_rows.iloc[0].n_windows) != 663
        or str(first_rows.iloc[0].source_sha256) != correction.get("input_sha256")
        or str(first_rows.iloc[0].code_sha256)
        != correction.get("successful_retry_code_sha256")
    ):
        raise RuntimeError("A1 FIXED correction does not match the successful I01 retry")
    ledger_lines = LEDGER.read_text().splitlines()
    matching_lines = []
    for line in ledger_lines:
        if not line.strip():
            continue
        entry = json.loads(line)
        if (
            entry.get("purpose") == "S5_P4_A1_FIXED_LABEL_FREE"
            and entry.get("dataset") == "INCART"
            and entry.get("record_id") == failed["record_id"]
        ):
            matching_lines.append((line, entry))
    if len(matching_lines) != 1:
        raise RuntimeError("A1 FIXED correction requires exactly one successful I01 ledger row")
    ledger_line, ledger_entry = matching_lines[0]
    if (
        hashlib.sha256((ledger_line + "\n").encode()).hexdigest()
        != correction.get("successful_retry_ledger_row_sha256")
        or ledger_entry.get("n_forward") != 663
        or ledger_entry.get("n_windows") != 663
        or ledger_entry.get("inputs_sha256")
        != correction.get("input_sha256", "")[:16]
        or ledger_entry.get("code_sha256")
        != correction.get("successful_retry_code_sha256", "")[:16]
    ):
        raise RuntimeError("A1 FIXED correction is not supported by the I01 retry ledger row")
    if summary is not None and (
        summary.get("resumed_after_interrupted_attempt") is not True
        or summary.get("prior_failed_attempt_encoder_forwards") != 663
        or summary.get("new_encoder_forwards")
        != int(summary.get("successful_score_encoder_forwards", -1)) + 663
        or summary.get("gpu_seconds_excludes_unmeasured_failed_attempt") is not True
        or summary.get("prior_failed_attempt_audit", {}).get("sha256")
        != sha256_file(FAILED_ATTEMPT_AUDIT)
        or summary.get("prior_failed_attempt_correction", {}).get("sha256")
        != sha256_file(FAILED_ATTEMPT_CORRECTION)
    ):
        raise RuntimeError("A1 FIXED summary does not reflect the corrected forward count")
    return failed, correction


def correct_interrupted_attempt_forward_count() -> dict:
    """Correct the audited manifest-derived estimate using the successful retry."""
    if not FIXED_SUMMARY.is_file() or not FIXED_MANIFEST.is_file():
        raise RuntimeError("A1 FIXED manifest and summary must be complete before correction")
    summary = json.loads(FIXED_SUMMARY.read_text())
    if FAILED_ATTEMPT_CORRECTION.exists():
        failed, correction = validate_failed_attempt_correction()
        if failed is None or correction is None:
            raise RuntimeError("A1 FIXED correction audit could not be loaded")
        correction_sha = sha256_file(FAILED_ATTEMPT_CORRECTION)
        summary["prior_failed_attempt_encoder_forwards"] = 663
        summary["new_encoder_forwards"] = int(
            summary["successful_score_encoder_forwards"] + 663
        )
        summary["prior_failed_attempt_correction"] = {
            "path": str(FAILED_ATTEMPT_CORRECTION),
            "sha256": correction_sha,
            "reported_n_encoder_images": 664,
            "corrected_n_encoder_images": 663,
            "gpu_seconds_measured": False,
        }
        summary["forward_count_correction_code_sha256"] = sha256_file(Path(__file__))
        write_json(FIXED_SUMMARY, summary)
        validate_failed_attempt_correction(summary)
        return summary
    failed = json.loads(FAILED_ATTEMPT_AUDIT.read_text())
    frame = pd.read_csv(FIXED_MANIFEST)
    first_rows = frame[
        frame.dataset.astype(str).eq("INCART")
        & frame.record_id.astype(str).eq(str(failed["record_id"]))
    ]
    if (
        summary.get("status") != "PASS_LABEL_FREE_FIXED"
        or summary.get("resumed_after_interrupted_attempt") is not True
        or failed.get("status") != "FAILED_AFTER_ENCODER_BEFORE_SCORE"
        or failed.get("n_encoder_images") != 664
        or len(frame) != 130
        or len(first_rows) != 1
        or int(first_rows.iloc[0].n_windows) != 663
        or summary.get("prior_failed_attempt_encoder_forwards") != 664
    ):
        raise RuntimeError("A1 FIXED output does not match the expected interrupted I01 attempt")
    successful_retry = first_rows.iloc[0].to_dict()
    input_sha = str(successful_retry["source_sha256"])
    retry_code_sha = str(successful_retry["code_sha256"])
    ledger_matches = []
    for line in LEDGER.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if (
            entry.get("purpose") == "S5_P4_A1_FIXED_LABEL_FREE"
            and entry.get("dataset") == "INCART"
            and entry.get("record_id") == failed["record_id"]
            and entry.get("inputs_sha256") == input_sha[:16]
            and entry.get("code_sha256") == retry_code_sha[:16]
        ):
            ledger_matches.append((line, entry))
    if (
        len(ledger_matches) != 1
        or ledger_matches[0][1].get("n_forward") != 663
        or ledger_matches[0][1].get("n_windows") != 663
    ):
        raise RuntimeError("Successful I01 retry does not confirm the Stage-4 forward count")
    ledger_line, _ = ledger_matches[0]
    correction = {
        "status": "CORRECTED_FAILED_ATTEMPT_FORWARD_COUNT",
        "record_id": str(failed["record_id"]),
        "source_audit_sha256": sha256_file(FAILED_ATTEMPT_AUDIT),
        "reported_n_encoder_images": 664,
        "reported_count_source": "INCART label-free preparation manifest n_windows; not the Stage-4 renderer's actual image count",
        "corrected_n_encoder_images": 663,
        "correction_basis": (
            "The failed attempt used the same frozen I01 numeric input and Stage-4 "
            "renderer/encoder path as the successful retry. The retry manifest and "
            "shared Stage-4 ledger independently record 663 rendered windows/"
            "encoder forwards; the failed attempt stopped only at score_m0 after "
            "encoding and wrote no score artifact."
        ),
        "input_sha256": input_sha,
        "successful_retry_code_sha256": retry_code_sha,
        "successful_retry_ledger_row_sha256": hashlib.sha256(
            (ledger_line + "\n").encode()
        ).hexdigest(),
        "gpu_seconds_measured": False,
        "external_labels_read": False,
        "score_artifact_written": False,
    }
    write_json(FAILED_ATTEMPT_CORRECTION, correction)
    correction_sha = sha256_file(FAILED_ATTEMPT_CORRECTION)
    summary["prior_failed_attempt_encoder_forwards"] = 663
    summary["new_encoder_forwards"] = int(
        summary["successful_score_encoder_forwards"] + 663
    )
    summary["prior_failed_attempt_correction"] = {
        "path": str(FAILED_ATTEMPT_CORRECTION),
        "sha256": correction_sha,
        "reported_n_encoder_images": 664,
        "corrected_n_encoder_images": 663,
        "gpu_seconds_measured": False,
    }
    summary["forward_count_correction_code_sha256"] = sha256_file(Path(__file__))
    write_json(FIXED_SUMMARY, summary)
    validate_failed_attempt_correction(summary)
    return summary


def run() -> dict:
    rows = load_external_rows()
    out = A1_ROOT / "fixed_scores"
    manifest_path = FIXED_MANIFEST
    summary_path = FIXED_SUMMARY
    start_path = A1_RESULTS / "fixed_started.json"
    failed_attempt_path = FAILED_ATTEMPT_AUDIT
    resumed_after_interrupted_attempt = start_path.exists()
    failed_attempt = None
    if resumed_after_interrupted_attempt:
        start = json.loads(start_path.read_text())
        if not failed_attempt_path.is_file():
            raise RuntimeError("A1 FIXED restart requires a complete prior-attempt audit")
        failed_attempt = json.loads(failed_attempt_path.read_text())
        if (
            start.get("scope")
            != "label-free Stage-4 FIXED scores for INCART 75 and MCM 55"
            or start.get("incart_manifest_sha256") != sha256_file(INCART_MANIFEST)
            or start.get("mcm_manifest_sha256") != sha256_file(MCM_MANIFEST)
            or start.get("s4_code_sha256") != sha256_file(S4_SCRIPT)
            or start.get("weights_sha256") != sha256_file(WEIGHTS)
            or start.get("external_labels_read") is not False
            or failed_attempt.get("status") != "FAILED_AFTER_ENCODER_BEFORE_SCORE"
            or failed_attempt.get("record_id") != rows[0]["record_id"]
            or failed_attempt.get("n_encoder_images") != 664
            or failed_attempt.get("score_artifact_written") is not False
            or failed_attempt.get("external_labels_read") is not False
        ):
            raise RuntimeError("A1 FIXED interrupted-run marker differs from frozen inputs")
        if (
            manifest_path.exists()
            or summary_path.exists()
            or (out.exists() and any(out.rglob("*.npy")))
            or A1_RESULTS.joinpath("fixed_resume_started.json").exists()
        ):
            raise RuntimeError("A1 FIXED has partial outputs; refusing an unsafe restart")
    if out.exists() and any(out.rglob("*.npy")):
        raise RuntimeError("A1 FIXED score files already exist; refusing overwrite")
    if manifest_path.exists() or summary_path.exists():
        raise RuntimeError("A1 FIXED manifest already exists; refusing overwrite")
    A1_RESULTS.mkdir(parents=True, exist_ok=True)
    (A1_ROOT / "tmp").mkdir(parents=True, exist_ok=True)
    if resumed_after_interrupted_attempt:
        write_json(A1_RESULTS / "fixed_resume_started.json", {
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "prior_started_utc": start["started_utc"],
            "reason": "first attempt forwarded I01's 664 images, then stopped on a Stage-4 harness keyword mismatch; no score artifacts were written and GPU seconds were not measured",
            "failed_attempt_audit_sha256": sha256_file(failed_attempt_path),
            "external_labels_read": False,
        })
    else:
        write_json(start_path, {
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scope": "label-free Stage-4 FIXED scores for INCART 75 and MCM 55",
            "incart_manifest_sha256": sha256_file(INCART_MANIFEST),
            "mcm_manifest_sha256": sha256_file(MCM_MANIFEST),
            "s4_code_sha256": sha256_file(S4_SCRIPT),
            "weights_sha256": sha256_file(WEIGHTS),
            "external_labels_read": False,
        })
    mcm_parser = load_mcm_parser()
    s4, mu, model, preprocess, draw_image, upstream_head = init_stage4()
    manifest = []
    for i, row in enumerate(rows, 1):
        safe = safe_stem(row["record_id"])
        score_path = out / row["dataset"] / f"{safe}.npy"
        if score_path.exists():
            raise RuntimeError(f"{row['record_id']}: FIXED score output already exists")
        values, input_path = load_signal(row, mcm_parser)
        length = len(values)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(
            prefix="s5p4-a1-fixed-",
            dir=str(A1_ROOT / "tmp"),
        ) as temp_dir:
            scratch = Path(temp_dir)
            z, images = s4.render_views(
                values, preprocess, draw_image, 0.1, scratch / "render"
            )
            if not len(images):
                raise RuntimeError(f"{row['record_id']}: no Stage-4 FIXED windows")
            starts = np.arange(0, len(z) - s4.W + 1, s4.STEP, dtype=np.int64)
            if len(starts) != len(images):
                raise RuntimeError(f"{row['record_id']}: Stage-4 renderer window mismatch")
            tokens, masks = s4.encode(
                model, images, batch_size=16, token_dir=scratch / "tokens"
            )
            m0 = s4.score_m0(
                mu, tokens, masks, row["record_id"], 16,
                device="cuda",
            )
            vectors = np.asarray(m0["score_views"]["FIXED"], dtype=np.float32)
            stitched = s4.stitch_vectors(vectors, starts, length)
            score = np.asarray(
                s4.align_upstream(mu, stitched, length, len(starts)),
                dtype=np.float32,
            )
            if score.shape != (length,) or not np.isfinite(score).all():
                raise RuntimeError(f"{row['record_id']}: invalid Stage-4 FIXED output")
            del tokens, masks, m0, vectors, images
        seconds = time.perf_counter() - started
        s4_score = {
            **row,
            "score_path": str(score_path),
            "score_length": int(length),
            "n_windows": int(len(starts)),
            "finite": bool(np.isfinite(score).all()),
            "gpu_seconds": float(seconds),
            "code_sha256": sha256_file(Path(__file__)),
        }
        atomic_npy(score_path, score)
        s4_score["score_sha256"] = sha256_file(score_path)
        append_ledger(s4_score)
        manifest.append(s4_score)
        del score, values
        gc.collect()
        torch.cuda.empty_cache()
        if i % 10 == 0 or i == len(rows):
            print(f"A1 Stage-4 FIXED label-free {i}/{len(rows)}", flush=True)
    frame = pd.DataFrame(manifest)
    frame.to_csv(manifest_path, index=False)
    if len(frame) != 130 or frame.duplicated(["dataset", "record_id"]).any():
        raise RuntimeError("Stage-4 FIXED manifest must cover 130 unique external records")
    summary = {
        "status": "PASS_LABEL_FREE_FIXED",
        "n_incart": int(frame.dataset.eq("INCART").sum()),
        "n_mcm": int(frame.dataset.eq("MCM").sum()),
        "n_records": int(len(frame)),
        "all_finite": bool(frame.finite.all()),
        "upstream_commit": upstream_head,
        "stage4_scorer": str(S4_SCRIPT),
        "stage4_scorer_sha256": sha256_file(S4_SCRIPT),
        "upstream_source_hash": s4.source_sha(UPSTREAM_SRC),
        "weights_sha256": sha256_file(WEIGHTS),
        "renderer_contract": "Stage-4 render_views marker_size=0.1; preprocess_time_series; fixed-only score_m0; stitch_vectors then align_upstream",
        "new_encoder_forwards": int(
            frame.n_windows.sum()
            + (
                failed_attempt["n_encoder_images"]
                if failed_attempt is not None
                else 0
            )
        ),
        "successful_score_encoder_forwards": int(frame.n_windows.sum()),
        "prior_failed_attempt_encoder_forwards": int(
            failed_attempt["n_encoder_images"]
            if failed_attempt is not None
            else 0
        ),
        "gpu_seconds": float(frame.gpu_seconds.sum()),
        "gpu_seconds_excludes_unmeasured_failed_attempt": bool(
            failed_attempt is not None
        ),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "external_labels_read": False,
        "external_metrics_computed": False,
        "code_sha256": sha256_file(Path(__file__)),
        "resumed_after_interrupted_attempt": resumed_after_interrupted_attempt,
        "prior_failed_attempt_audit": (
            {
                "path": str(failed_attempt_path),
                "sha256": sha256_file(failed_attempt_path),
                "n_encoder_images": int(failed_attempt["n_encoder_images"]),
                "gpu_seconds_measured": False,
            }
            if failed_attempt is not None
            else None
        ),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    if sys.argv[1:] == ["correct-failed-attempt-forward-count"]:
        print(json.dumps(correct_interrupted_attempt_forward_count(), indent=2))
    elif sys.argv[1:]:
        raise SystemExit("usage: s5_p4_a1_fixed.py [correct-failed-attempt-forward-count]")
    else:
        run()
