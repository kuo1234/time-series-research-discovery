#!/usr/bin/env python3
"""Label-free C1 parity: float32 E21 k3/x30 grids vs frozen float16 grids."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rr_features import e21_k3_x30_grids, fit_pcw_transform, apply_pcw_transform

HOME = Path.home()
CORE = HOME / "core2612"
P4_ROOT = CORE / "S5_P4"
S4_CODE = CORE / "S4_MAIN/lab_remote/code"
C1_CSV = P4_ROOT / "checks/fidelity_selected_series.csv"
E21_CSV = S4_CODE / "e21_list.csv"
GRID_DIR = S4_CODE / "e21a_out/grids"
CACHE_DIR = CORE / "S4_MAIN/lab_remote/cache"
OUT_DIR = CORE / "S5_P5/results/rr_parity_c1"
FIDELITY_POSITIONS = (0, 52, 104, 156, 208, 260, 312, 364, 416, 468)
EXPECTED_EXPERTS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
MAX_PATCH_ABS_DIFF = 2e-3
MIN_POINT_SPEARMAN = 0.999
NO_ENCODE_SENTINEL = "/nonexistent/p5_parity_encode_forbidden.pt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def validate_environment(device: str) -> None:
    if os.environ.get("S4LAB_DEVICE") != device:
        raise RuntimeError(f"S4LAB_DEVICE must be set to {device}")
    if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("Encoder weights must be pointed at the no-encode sentinel")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.set_device(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        if free_bytes < 20 * 1024**3:
            raise RuntimeError(
                f"Shared GPU slot requires >=20 GiB free; found {free_bytes / 1024**3:.2f} GiB"
            )
        torch.cuda.set_per_process_memory_fraction(0.08, device=0)
        if torch.cuda.get_device_properties(0).name is None:
            raise RuntimeError("Could not identify shared GPU slot 0")
    elif device != "cpu":
        raise ValueError(f"Unsupported device {device}")


def import_lab():
    if str(S4_CODE) not in sys.path:
        sys.path.insert(0, str(S4_CODE))
    import lab

    return lab


def c1_selection() -> pd.DataFrame:
    if not C1_CSV.is_file() or not E21_CSV.is_file():
        raise FileNotFoundError("P4 C1 selection or E21 metadata is missing")
    selected = pd.read_csv(
        C1_CSV,
        usecols=["name", "split", "crop", "sorted_position0"],
        dtype={"name": str, "split": str},
    )
    expected_columns = {"name", "split", "crop", "sorted_position0"}
    if not expected_columns.issubset(selected.columns):
        raise RuntimeError("P4 C1 selection schema mismatch")
    e21 = pd.read_csv(
        E21_CSV,
        usecols=["name", "split", "crop"],
        dtype={"name": str, "split": str},
    ).sort_values("name", kind="stable").reset_index(drop=True)
    expected = e21.iloc[list(FIDELITY_POSITIONS)][["name", "split", "crop"]].copy()
    expected["sorted_position0"] = list(FIDELITY_POSITIONS)
    expected["crop"] = expected["crop"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    actual = selected[["name", "split", "crop", "sorted_position0"]].copy()
    actual["crop"] = actual["crop"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    actual["sorted_position0"] = actual["sorted_position0"].astype(int)
    if not actual.reset_index(drop=True).equals(expected.reset_index(drop=True)):
        raise RuntimeError("P4 C1 selection differs from its registered E21 rule")
    if len(actual) != 10 or actual["name"].nunique() != 10:
        raise RuntimeError("P4 C1 parity requires exactly 10 unique series")
    return selected


def data_only_series(name: str, crop: bool, lab) -> np.ndarray:
    """Read only the Data field; do not touch Label or any label-derived file."""
    path = lab.DATA / f"{name}.csv"
    frame = pd.read_csv(path, usecols=["Data"])
    values = frame["Data"].to_numpy(dtype=np.float64)
    if crop:
        values = values[:40_000]
    if values.ndim != 1 or len(values) < 240 or not np.isfinite(values).all():
        raise RuntimeError(f"{name}: invalid Data-only signal for parity")
    return values


def cached_layer12_tokens(images: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(images)
    image_sha = hashlib.sha256(contiguous.view(np.uint8)).hexdigest()[:24]
    cache_path = CACHE_DIR / f"tok_{image_sha}_12.npz"
    if not cache_path.is_file():
        raise RuntimeError(
            f"Layer-12 cache miss for {image_sha}; encoder invocation is forbidden"
        )
    with np.load(cache_path, allow_pickle=False) as cache:
        if "L12" not in cache:
            raise RuntimeError(f"{cache_path}: missing L12 cache array")
        tokens = np.asarray(cache["L12"])
    if tokens.dtype != np.float16 or tokens.shape != (len(images), 225, 896):
        raise RuntimeError(f"{cache_path}: unexpected cached token shape/dtype")
    if not np.isfinite(tokens).all():
        raise RuntimeError(f"{cache_path}: nonfinite cached token array")
    return tokens.astype(np.float32)


def sequence_tokens(name: str, crop: bool, lab):
    values = data_only_series(name, crop, lab)
    starts = lab.starts_of(len(values), 240, 60).astype(np.int64)
    normalized = lab.own(values)
    images = np.stack(
        [lab.draw(normalized[int(start) : int(start) + 240]) for start in starts]
    ).astype(np.uint8)
    tokens = cached_layer12_tokens(images)
    return values, starts, tokens


def compare_grid(
    name: str,
    geometry: str,
    statistic: str,
    new_grid: np.ndarray,
    reference_grid: np.ndarray,
    starts: np.ndarray,
    sequence_length: int,
    lab,
) -> tuple[dict, list[dict]]:
    new = np.asarray(new_grid, dtype=np.float32)
    reference = np.asarray(reference_grid, dtype=np.float16).astype(np.float32)
    if new.shape != reference.shape or new.shape != (len(starts), 225):
        raise RuntimeError(f"{name}/{geometry}_{statistic}: grid shape mismatch")
    finite_new = np.isfinite(new)
    finite_reference = np.isfinite(reference)
    if not np.array_equal(finite_new, finite_reference):
        raise RuntimeError(f"{name}/{geometry}_{statistic}: finite mask mismatch")
    patch_rows = []
    patch_maxima = np.zeros(225, dtype=np.float64)
    for patch in range(225):
        valid = finite_new[:, patch]
        if valid.any():
            patch_maxima[patch] = float(
                np.max(np.abs(new[valid, patch] - reference[valid, patch]))
            )
        else:
            patch_maxima[patch] = 0.0
        patch_rows.append(
            {
                "series": name,
                "geometry": geometry,
                "statistic": statistic,
                "patch_index": patch,
                "max_abs_difference": patch_maxima[patch],
                "within_2e-3": bool(patch_maxima[patch] <= MAX_PATCH_ABS_DIFF),
            }
        )
    new_score = np.asarray(lab.readout(new, starts, sequence_length, 240), dtype=np.float64)
    reference_score = np.asarray(
        lab.readout(reference, starts, sequence_length, 240), dtype=np.float64
    )
    if (
        new_score.shape != reference_score.shape
        or not np.isfinite(new_score).all()
        or not np.isfinite(reference_score).all()
    ):
        raise RuntimeError(f"{name}/{geometry}_{statistic}: invalid lab readout")
    rho = float(spearmanr(new_score, reference_score).statistic)
    summary = {
        "series": name,
        "geometry": geometry,
        "statistic": statistic,
        "n_windows": int(len(starts)),
        "n_points": int(len(new_score)),
        "max_patch_abs_difference": float(patch_maxima.max()),
        "point_score_spearman": rho,
        "patch_tolerance_pass": bool(patch_maxima.max() <= MAX_PATCH_ABS_DIFF),
        "spearman_pass": bool(np.isfinite(rho) and rho >= MIN_POINT_SPEARMAN),
    }
    return summary, patch_rows


def run_parity(device: str) -> dict:
    validate_environment(device)
    lab = import_lab()
    selected = c1_selection()
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    marker = {
        "status": "STARTED_LABEL_FREE_C1_PARITY",
        "device": device,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "external_data_accessed": False,
        "label_fields_or_arrays_read": False,
        "purity_checks_performed": False,
        "encoder_invocations_allowed": False,
        "layer12_cache_only": True,
        "selected_series": selected["name"].astype(str).tolist(),
        "c1_selection_sha256": sha256_file(C1_CSV),
        "e21_metadata_sha256": sha256_file(E21_CSV),
        "device": device,
    }
    write_json(OUT_DIR / "execution_started.json", marker)

    summaries: list[dict] = []
    patches: list[dict] = []
    for row in selected.itertuples(index=False):
        name, split = str(row.name), str(row.split)
        if split not in ("DEV-A", "DEV-B"):
            raise RuntimeError(f"{name}: C1 row outside development data")
        values, starts, raw_tokens = sequence_tokens(name, bool(row.crop), lab)
        geometry_arrays = {
            "RAW": raw_tokens,
            "PCW": apply_pcw_transform(
                raw_tokens, fit_pcw_transform(raw_tokens, shrinkage=0.1)
            ),
        }
        e21_path = GRID_DIR / f"{name}.npz"
        if not e21_path.is_file():
            raise FileNotFoundError(f"Missing E21-A1 float16 grid: {e21_path}")
        with np.load(e21_path, allow_pickle=False) as grids:
            missing = set(EXPECTED_EXPERTS) - set(grids.files)
            if missing:
                raise RuntimeError(f"{name}: E21 grid missing {sorted(missing)}")
            for geometry in ("RAW", "PCW"):
                computed = e21_k3_x30_grids(
                    geometry_arrays[geometry],
                    starts,
                    device=device,
                    batch_windows=2,
                )
                for statistic in ("k3", "x30"):
                    key = f"{geometry}_{statistic}"
                    summary, patch_rows = compare_grid(
                        name=name,
                        geometry=geometry,
                        statistic=statistic,
                        new_grid=computed[statistic],
                        reference_grid=grids[key],
                        starts=starts,
                        sequence_length=len(values),
                        lab=lab,
                    )
                    summary.update({"split": split, "crop": bool(row.crop)})
                    summaries.append(summary)
                    patches.extend(patch_rows)
        if device == "cuda":
            import torch

            torch.cuda.synchronize(0)
        print(
            json.dumps(
                {
                    "series": name,
                    "split": split,
                    "windows": len(starts),
                    "comparisons_completed": len(summaries),
                    "labels_read": False,
                }
            ),
            flush=True,
        )

    summary_frame = pd.DataFrame(summaries)
    patch_frame = pd.DataFrame(patches)
    summary_frame.to_csv(OUT_DIR / "parity_summary.csv", index=False)
    patch_frame.to_csv(OUT_DIR / "parity_patch_max.csv", index=False)
    passed = bool(
        len(summary_frame) == 40
        and summary_frame["patch_tolerance_pass"].all()
        and summary_frame["spearman_pass"].all()
        and len(patch_frame) == 40 * 225
        and patch_frame["within_2e-3"].all()
    )
    result = {
        "status": "PASS_C1_RR_PARITY" if passed else "FAIL_C1_RR_PARITY",
        "n_series": int(selected["name"].nunique()),
        "n_grid_comparisons": int(len(summary_frame)),
        "n_patch_checks": int(len(patch_frame)),
        "max_patch_abs_difference": float(
            summary_frame["max_patch_abs_difference"].max()
        ),
        "minimum_point_score_spearman": float(
            summary_frame["point_score_spearman"].min()
        ),
        "patch_tolerance": MAX_PATCH_ABS_DIFF,
        "spearman_threshold": MIN_POINT_SPEARMAN,
        "labels_read": False,
        "purity_checks_performed": False,
        "external_data_accessed": False,
        "encoder_invocations": 0,
        "device": device,
        "parity_summary_sha256": sha256_file(OUT_DIR / "parity_summary.csv"),
        "parity_patch_max_sha256": sha256_file(OUT_DIR / "parity_patch_max.csv"),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(OUT_DIR / "parity_result.json", result)
    if not passed:
        raise RuntimeError(
            "P5 parity failed. Stop here; do not change the registered tolerances."
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    print(json.dumps(run_parity(args.device), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
