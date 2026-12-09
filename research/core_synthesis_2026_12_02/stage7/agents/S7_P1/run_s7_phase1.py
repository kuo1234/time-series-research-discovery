#!/usr/bin/env python3
"""End-to-end Stage 7 Phase 1 runner.

This runner is intentionally gated by an explicit --execute-selection flag.
The Stage 7 B0 endpoint parity check must pass before it can score candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

import s7_p1 as s7


VISUAL_REFERENCES = (None, *s7.R_CANDIDATES)
VISUAL_CONFIGS = tuple(
    (reference, use_t7)
    for reference in VISUAL_REFERENCES
    for use_t7 in (False, True)
)
SENSITIVITY_SPEC = {
    "R1a_gap": (480, 960),
    "R1b_block_width": (480, 960, 1920),
    "R2_exclusion_fraction": (0.05, 0.20),
    "T7_pool_k": (1, 5),
    "H_fusion_weight": (0.3, 0.7),
}


def _sid_key(series_id: str) -> str:
    return hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]


def _score_digest(score: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(score, dtype=np.float32))
    return hashlib.sha256(values.view(np.uint8)).hexdigest()


def _score_tag(reference: str | None, use_t7: bool) -> str:
    return f"{reference or 'B0'}__T7{int(bool(use_t7))}"


def _score_path(cache_dir: Path, sid: str, tag: str) -> Path:
    return cache_dir / _sid_key(sid) / f"{tag}.npy"


def _save_score(cache_dir: Path, sid: str, tag: str, score: np.ndarray) -> Path:
    path = _score_path(cache_dir, sid, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(score, dtype=np.float32)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    mapped = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.float32, shape=values.shape
    )
    mapped[:] = values
    mapped.flush()
    del mapped
    os.replace(tmp, path)
    return path


def _load_score(cache_dir: Path, sid: str, tag: str) -> np.ndarray:
    path = _score_path(cache_dir, sid, tag)
    if not path.is_file():
        raise FileNotFoundError(f"{sid}: missing preflight score {tag}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _load_expert(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _metric_arm_name(reference: str | None, use_t7: bool) -> str:
    return f"visual:{_score_tag(reference, use_t7)}"


def _load_period_acf(lab_path: Path, cache_dir: Path):
    """Import the preregistered period estimator without using its token cache."""
    os.environ["S4LAB_CACHE"] = str(cache_dir / "lab_import_cache")
    spec = importlib.util.spec_from_file_location("s7_readonly_lab", lab_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import lab source at {lab_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.period_acf


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_parity(path: Path, records: list[dict], token_cache: Path, expected_inputs: dict) -> dict:
    result = json.loads(path.read_text())
    if result.get("status") != "passed":
        raise RuntimeError("S7 B0 endpoint parity has not passed")
    expected_ids = {str(row["id"]) for row in records}
    if int(result.get("n_compared_ids", -1)) != len(expected_ids):
        raise RuntimeError(
            "S7 B0 parity cohort size mismatch: "
            f"expected {len(expected_ids)}, got {result.get('n_compared_ids')}"
        )
    if int(result.get("n_over_tolerance", -1)) != 0:
        raise RuntimeError("S7 B0 parity contains over-tolerance IDs")
    if int(result.get("n_pending_ids", -1)) != 0:
        raise RuntimeError("S7 B0 parity has pending IDs")
    if float(result.get("tolerance", float("inf"))) > 1e-6:
        raise RuntimeError("S7 B0 parity tolerance exceeds 1e-6")
    max_diff = float(result.get("max_absolute_difference", float("inf")))
    if not np.isfinite(max_diff) or max_diff > 1e-6:
        raise RuntimeError("S7 B0 parity max difference exceeds 1e-6")
    rows = result.get("per_series_B0_only")
    if not isinstance(rows, list):
        raise RuntimeError("S7 B0 parity lacks per-series results")
    by_id = {str(row.get("id")): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != expected_ids:
        raise RuntimeError("S7 B0 parity per-series IDs do not match the cohort")
    if result.get("input_sha256") != expected_inputs:
        raise RuntimeError("S7 B0 parity input SHA-256 fingerprint is stale")
    for sid, row in by_id.items():
        if row.get("status") != "ok":
            raise RuntimeError(f"{sid}: parity row is not marked successful")
        both_undefined = bool(row.get("both_undefined"))
        if not both_undefined:
            try:
                row_diff = float(row["absolute_difference"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"{sid}: invalid per-series parity difference") from exc
            if not np.isfinite(row_diff) or row_diff > 1e-6:
                raise RuntimeError(f"{sid}: per-series parity exceeds 1e-6")
        meta_path = s7.stage7_token_path(token_cache, sid).with_name("meta.json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"{sid}: missing current Stage 7 token metadata")
        meta = json.loads(meta_path.read_text())
        if (
            row.get("token_sha256") != meta.get("token_sha256")
            or row.get("image_sha256") != meta.get("image_sha256")
        ):
            raise RuntimeError(f"{sid}: parity row is stale relative to token cache")
        status = str(row.get("metric_status", ""))
        if both_undefined:
            if status != "undefined_no_positive_events":
                raise RuntimeError(
                    f"{sid}: undefined parity row is not an official zero-event status"
                )
        elif status != "ok":
            raise RuntimeError(f"{sid}: non-ok official metric status in parity")
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _existing_eva_baselines(
    official_table: Path, eva_ids: set[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """Reuse S4_BENCH's official per-series rows for the §5 legacy baselines."""
    frame = pd.read_csv(official_table, dtype={"id": str})
    if not {"id", "method", "VUS-PR"}.issubset(frame.columns):
        raise ValueError("S4 per-series table lacks id/method/VUS-PR")
    aliases = {
        "B0_PCW_x30": ("PCW_x30", "B0_PCW_x30"),
        "RAW_x30": ("RAW_x30", "AP_x30_ovl_PONLY"),
        "PCW_k3": ("PCW_k3", "AP_k3_ovl_PCW_PONLY"),
        "MatrixProfile": ("MatrixProfile",),
        "Sub_PCA": ("Sub_PCA",),
        "discord_multiscale": ("discord_multiscale",),
        "NUM_knn1_m4": ("NUM_knn1_m4",),
    }
    output: dict[str, dict[str, dict[str, float]]] = {}
    for method, names in aliases.items():
        selected = frame[
            frame["method"].astype(str).isin(names)
            & frame["id"].astype(str).isin(eva_ids)
        ]
        by_id = {
            str(row["id"]): {"VUS-PR": float(row["VUS-PR"])}
            for _, row in selected.iterrows()
        }
        if by_id:
            output[method] = by_id
    return output


def _full_eva_reference(
    manifest: Path, groups: Path,
) -> tuple[set[str], dict[str, str]]:
    """Return all official Eva-350 IDs and their source groups, including exclusions."""
    dev = pd.read_csv(manifest, dtype={"id": str})
    eva = dev[
        dev["dataset"].eq("TSB-AD-U") & dev["eva_member"].astype(bool)
    ].copy()
    eva["source_file"] = eva["source_file"].map(
        lambda value: Path(str(value)).name
    )
    group_frame = pd.read_csv(
        groups, usecols=["series_id", "dataset", "group_id"]
    )
    group_frame["series_id"] = group_frame["series_id"].map(
        lambda value: Path(str(value)).name
    )
    lookup = {
        (str(row.dataset), str(row.series_id)): str(row.group_id)
        for row in group_frame.itertuples(index=False)
    }
    group_by_id = {
        str(row.id): lookup.get((str(row.dataset), str(row.source_file)), "")
        for row in eva.itertuples(index=False)
    }
    if (
        len(eva) != 350
        or len(group_by_id) != 350
        or any(not group for group in group_by_id.values())
    ):
        raise ValueError("expected 350 Eva IDs with complete source-group mappings")
    return set(group_by_id), group_by_id


def run(args) -> dict:
    raise PermissionError(
        "S7-A3 locks candidate metrics, selection, and evaluation until R10; "
        "only check_s7_b0_parity.py may compute official metrics"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--token-cache", type=Path, required=True)
    parser.add_argument("--s4-vit-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path)
    parser.add_argument("--official-per-series", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--lab-path", type=Path, required=True)
    parser.add_argument("--hydra-repo", type=Path)
    parser.add_argument("--parity-json", type=Path, required=True)
    parser.add_argument("--score-cache", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--execute-selection",
        action="store_true",
        help="explicit authorization to run candidate preflight/selection/evaluation",
    )
    args = parser.parse_args()
    if not args.execute_selection:
        parser.error(
            "runner is inert unless --execute-selection is explicitly supplied"
        )
    for name in (
        "manifest", "groups", "lineage", "data_dir", "s4_vit_dir",
        "official_per_series", "harness_dir", "lab_path", "parity_json",
        "metrics_dir",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve(strict=True))
    if args.s4_artifact_manifest is None:
        args.s4_artifact_manifest = default_s4_artifact_manifest_path(
            args.s4_vit_dir
        )
    args.s4_artifact_manifest = args.s4_artifact_manifest.expanduser().resolve(
        strict=True
    )
    for name in (
        "token_cache", "score_cache", "scratch_dir", "output_dir",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.hydra_repo is not None:
        args.hydra_repo = args.hydra_repo.expanduser().resolve(strict=True)
    args.started_at = time.perf_counter()
    output = run(args)
    print(json.dumps({
        key: value for key, value in output.items()
        if key not in {"fail_closed_excluded_ids", "failed_score_diagnostics"}
    }, sort_keys=True, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
