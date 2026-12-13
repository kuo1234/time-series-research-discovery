#!/usr/bin/env python3
"""S5-P4: faithful novelty experts, merged DEV-A/DEV-B OOF screen.

The remote workflow is deliberately staged:
    checks -> fidelity -> prepare -> train --fold 1..5 -> evaluate

The external label-free stage lives in a separate script and is authorized
only by a PASS decision from ``evaluate``. This file never opens external data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HOME = Path.home()
ROOT = HOME / "core2612/S5_P4"
INPUTS = ROOT / "inputs"
STORE = ROOT / "store"
CHECKS = ROOT / "checks"
POINTS = ROOT / "points"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

P1_STORE = HOME / "core2612/S5_P1/store"
P3_STORE = HOME / "core2612/S5_P3/store/DEV-B"
P2_ROOT = HOME / "core2612/S5_P2"
P2_CODE_DIR = P2_ROOT / "code"
P3_ROOT = HOME / "core2612/S5_P3"
P3_CODE_DIR = P3_ROOT / "code"
S4_CODE = HOME / "core2612/S4_MAIN/lab_remote/code"
GRID_DIR = S4_CODE / "e21a_out/grids"
E21_CSV = S4_CODE / "e21_list.csv"
P2_E21_CSV = P2_ROOT / "inputs/e21_list.csv"
FOLD_CSV = P2_ROOT / "inputs/dev_a_kfold_groups_v1.csv"
LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"

for path in (P2_CODE_DIR, P3_CODE_DIR, S4_CODE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import lab  # noqa: E402
import s5_p2 as p2  # noqa: E402
import s5_p3 as p3  # noqa: E402

W, STRIDE, COL_POINTS = 240, 60, 16
N_COLS, D_TOKEN = 15, 896
SEED = 20261208
BOOT_SEED = 202712080401
N_BOOT = 10_000
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
STRATA = ("ALL", "UCR", "MULTI", "NONUCR")
FIDELITY_POSITIONS = (0, 52, 104, 156, 208, 260, 312, 364, 416, 468)
EXPECTED_E21_SHA256 = "ec3acb127cc1356d0c3b803a7586ac37b26f5ba213a70cfd2f1dc6344b046ff0"
NO_ENCODE_SENTINEL = "/nonexistent/no_encode_allowed.pt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require_cpu_cache_only() -> None:
    if os.environ.get("S4LAB_DEVICE") != "cpu":
        raise RuntimeError("S5-P4 checks, fidelity, preparation, and evaluation require S4LAB_DEVICE=cpu")
    if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("S4LAB_WEIGHTS must fail closed; P4 development must not encode")
    if torch.cuda.is_available():
        raise RuntimeError("CUDA must be hidden for P4 CPU stages")


def listed_items() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the frozen E21 list and attach the preregistered five-fold map."""
    if sha256_file(E21_CSV) != EXPECTED_E21_SHA256:
        raise RuntimeError("S4 E21 list hash differs from the checked P4 input")
    if sha256_file(P2_E21_CSV) != EXPECTED_E21_SHA256:
        raise RuntimeError("P2's copied E21 list differs from the S4 source list")
    items = pd.read_csv(E21_CSV)
    required = {"name", "group", "stratum", "crop", "split"}
    if len(items) != 523 or not required.issubset(items.columns) or items.name.nunique() != 523:
        raise RuntimeError(f"Expected 523 unique E21 rows with {sorted(required)}")
    if items.split.value_counts().to_dict() != {"DEV-A": 289, "DEV-B": 234}:
        raise RuntimeError("E21 split counts differ from the P4 preregistration")
    if not set(items.stratum.astype(str)).issubset({"UCR", "MULTI", "NONUCR"}):
        raise RuntimeError("Unexpected E21 stratum")

    folds = pd.read_csv(FOLD_CSV)
    if not {"group_id", "fold_id"}.issubset(folds.columns) or folds.group_id.duplicated().any():
        raise RuntimeError("Unexpected or duplicate DEV-A group-fold map")
    fold_map = dict(zip(folds.group_id.astype(str), folds.fold_id.astype(int)))
    items = items.copy()
    items["name"] = items.name.astype(str)
    items["group"] = items.group.astype(str)
    items["split"] = items.split.astype(str)
    items["stratum"] = items.stratum.astype(str)
    items["crop"] = items.crop.astype(bool)

    is_a = items.split.eq("DEV-A")
    missing_a = sorted(set(items.loc[is_a, "group"]) - set(fold_map))
    if missing_a:
        raise RuntimeError(f"DEV-A groups are absent from the frozen fold map: {missing_a[:5]}")
    items.loc[is_a, "fold"] = items.loc[is_a, "group"].map(fold_map)
    items.loc[~is_a, "fold"] = items.loc[~is_a, "group"].map(
        lambda group: (int(hashlib.sha256(f"{group}|S5P4|20261208".encode()).hexdigest()[:8], 16) % 5) + 1
    )
    items["fold"] = items.fold.astype(int)
    if set(items.fold) != {1, 2, 3, 4, 5}:
        raise RuntimeError("Combined P4 folds do not cover all five registered folds")
    if items.group.nunique() != 391:
        raise RuntimeError(f"Expected 391 merged source groups, got {items.group.nunique()}")
    if set(items.loc[is_a, "group"]) & set(items.loc[~is_a, "group"]):
        raise RuntimeError("A source group crosses the DEV-A/DEV-B split")

    a_index = pd.read_csv(P1_STORE / "sequence_index.csv").set_index("series")
    b_index = pd.read_csv(P3_STORE / "sequence_index.csv").set_index("series")
    if set(a_index.index.astype(str)) != set(items.loc[is_a, "name"]):
        raise RuntimeError("P1 sequence index does not exactly cover the 289 E21 DEV-A rows")
    if set(b_index.index.astype(str)) != set(items.loc[~is_a, "name"]):
        raise RuntimeError("P3 label-free index does not exactly cover the 234 E21 DEV-B rows")

    rows = []
    for row in items.itertuples(index=False):
        source_index = a_index if row.split == "DEV-A" else b_index
        source = source_index.loc[row.name]
        T, n = int(source["T"]), int(source["n_windows"])
        if T < W or n < 1:
            raise RuntimeError(f"{row.name}: invalid label-free geometry T={T}, n_windows={n}")
        if row.split == "DEV-B" and bool(source["crop"]) != bool(row.crop):
            raise RuntimeError(f"{row.name}: E21 crop flag differs from P3 label-free metadata")
        source_store = P1_STORE if row.split == "DEV-A" else P3_STORE
        starts_path = source_store / f"{row.name}.starts.npy"
        mean_path = source_store / f"{row.name}.mean.npy"
        novelty_path = source_store / f"{row.name}.novelty.npy"
        grid_path = GRID_DIR / f"{row.name}.npz"
        for path in (starts_path, mean_path, novelty_path, grid_path):
            if not path.is_file():
                raise RuntimeError(f"Missing registered label-free input: {path}")
        starts = np.load(starts_path, mmap_mode="r")
        if len(starts) != n or not np.array_equal(starts, lab.starts_of(T, W, STRIDE)):
            raise RuntimeError(f"{row.name}: stored window geometry differs from E21")
        rows.append({
            "series": row.name,
            "group": row.group,
            "stratum": row.stratum,
            "split": row.split,
            "crop": bool(row.crop),
            "fold": int(row.fold),
            "T": T,
            "n_windows": n,
            "mean_path": str(mean_path),
            "novelty_path": str(novelty_path),
            "starts_path": str(starts_path),
            "grid_path": str(grid_path),
        })
    index = pd.DataFrame(rows).sort_values(["split", "series"], kind="stable").reset_index(drop=True)
    if index.groupby("group").fold.nunique().max() != 1:
        raise RuntimeError("A global source group crosses P4 folds")
    return items, index, folds


def c1_selected(items: pd.DataFrame) -> pd.DataFrame:
    ordered = items.sort_values("name", kind="stable").reset_index(drop=True)
    selected = ordered.iloc[list(FIDELITY_POSITIONS)].copy()
    if len(ordered) != 523 or len(selected) != 10:
        raise RuntimeError("C1 selection must use exactly 10 positions from 523 E21 rows")
    selected["sorted_position0"] = list(FIDELITY_POSITIONS)
    return selected


def read_dev_label(name: str, split: str, crop: bool, expected_length: int) -> np.ndarray:
    if split == "DEV-A":
        labels = np.asarray(np.load(P1_STORE / f"{name}.labels.npy"), dtype=np.int8)
    elif split == "DEV-B":
        # DEV-B is an exposed development split. Read only its Label column.
        labels = pd.read_csv(lab.DATA / f"{name}.csv", usecols=["Label"])["Label"].to_numpy(dtype=np.int8)
        if crop:
            labels = labels[:40_000]
    else:
        raise ValueError(split)
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all() or len(labels) != expected_length:
        raise RuntimeError(f"{name}: invalid development label vector or length")
    return labels


def window_soft_targets(labels: np.ndarray, starts: np.ndarray) -> np.ndarray:
    offsets = np.arange(W, dtype=np.int64)
    windows = np.asarray(labels, dtype=np.float32)[np.asarray(starts, dtype=np.int64)[:, None] + offsets[None, :]]
    targets = windows.reshape(len(starts), N_COLS, COL_POINTS).mean(axis=2)
    if targets.shape != (len(starts), N_COLS) or not np.isfinite(targets).all():
        raise RuntimeError("Invalid P4 soft-BCE target geometry")
    return targets.astype(np.float32)


def faithful_expert(score: np.ndarray, name: str, arm: str) -> np.ndarray:
    values = np.asarray(score, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise RuntimeError(f"{name}/{arm}: invalid lab.readout point series")
    low, high = float(values.min()), float(values.max())
    if not high > low:
        raise RuntimeError(f"{name}/{arm}: constant lab.readout has no registered min-max transform")
    scaled = (values - low) / (high - low)
    clipped = np.clip(scaled, 1e-4, 1.0 - 1e-4)
    logits = np.log(clipped) - np.log1p(-clipped)
    if not np.isfinite(logits).all():
        raise RuntimeError(f"{name}/{arm}: nonfinite faithful novelty logits")
    return logits.astype(np.float32)


def one_hot_point_score(expert_logits: np.ndarray, expert_index: int) -> np.ndarray:
    """Apply the registered five-way one-hot gate at every time point."""
    experts = np.asarray(expert_logits, dtype=np.float64)
    if experts.ndim != 2 or experts.shape[1] != 4 or expert_index not in range(4):
        raise ValueError("Expected [T,4] novelty expert logits and expert index 0..3")
    gate = np.zeros((len(experts), 5), dtype=np.float64)
    gate[:, expert_index] = 1.0
    logits = np.sum(gate[:, :4] * experts, axis=1)
    # Stable sigmoid; the appearance expert has exactly zero gate weight.
    return 1.0 / (1.0 + np.exp(-logits))


def run_checks() -> dict:
    require_cpu_cache_only()
    items, index, folds = listed_items()
    selected = c1_selected(items)
    CHECKS.mkdir(parents=True, exist_ok=True)
    selected[["name", "group", "stratum", "split", "crop", "fold", "sorted_position0"]].to_csv(
        CHECKS / "fidelity_selected_series.csv", index=False
    )
    index[["series", "group", "stratum", "split", "crop", "fold", "T", "n_windows"]].to_csv(
        CHECKS / "combined_fold_manifest.csv", index=False
    )
    fold_counts = (
        index[["fold", "group"]].drop_duplicates().groupby("fold").size().astype(int).to_dict()
    )
    result = {
        "status": "PASS",
        "scope": "523-row E21 identity, cached label-free inputs, C1 sampling and fold-manifest checks; no labels or OOF metrics read",
        "e21_source": str(E21_CSV),
        "e21_sha256": sha256_file(E21_CSV),
        "n_series": int(len(index)),
        "n_dev_a": int(index.split.eq("DEV-A").sum()),
        "n_dev_b": int(index.split.eq("DEV-B").sum()),
        "n_source_groups": int(index.group.nunique()),
        "groups_per_fold": {str(k): int(v) for k, v in sorted(fold_counts.items())},
        "dev_a_fold_source_sha256": sha256_file(FOLD_CSV),
        "dev_b_fold_rule": "(sha256(group_id|S5P4|20261208) first 8 hex mod 5)+1",
        "c1_positions_0based": list(FIDELITY_POSITIONS),
        "c1_selected_series": selected.name.tolist(),
        "cached_grids_present": int(index.grid_path.map(lambda p: Path(p).is_file()).sum()),
        "labels_read": False,
        "oof_metrics_read": False,
        "code_sha256": sha256_file(Path(__file__)),
    }
    if result["cached_grids_present"] != 523:
        raise RuntimeError("Not all 523 E21 grids are present")
    write_json(CHECKS / "preflight.json", result)
    write_json(CHECKS / "code_contract.json", {
        "code_path": str(Path(__file__).resolve()),
        "code_sha256": result["code_sha256"],
        "e21_sha256": result["e21_sha256"],
        "prereg_commit": "14ef283234289b7be8a643d25bb05caf5b9ce59c",
    })
    print(json.dumps(result, indent=2), flush=True)
    return result


def require_checks() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = CHECKS / "preflight.json"
    contract_path = CHECKS / "code_contract.json"
    if not path.is_file() or json.loads(path.read_text()).get("status") != "PASS":
        raise RuntimeError("P4 preflight must pass before fidelity or preparation")
    if not contract_path.is_file():
        raise RuntimeError("P4 source-code contract is missing")
    contract = json.loads(contract_path.read_text())
    if contract.get("code_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("P4 code changed after preflight; refusing to continue")
    _, index, _ = listed_items()
    return c1_selected(
        pd.read_csv(E21_CSV).assign(
            name=lambda d: d.name.astype(str),
            group=lambda d: d.group.astype(str),
            stratum=lambda d: d.stratum.astype(str),
            split=lambda d: d.split.astype(str),
            crop=lambda d: d.crop.astype(bool),
        )
    ), index


def run_fidelity() -> dict:
    require_cpu_cache_only()
    selected, _ = require_checks()
    marker = RESULTS / "fidelity_started.json"
    summary_path = RESULTS / "fidelity_summary.json"
    if marker.exists() or summary_path.exists():
        raise RuntimeError("P4 fidelity has already started; refusing a second look")
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_series_sha256": sha256_file(CHECKS / "fidelity_selected_series.csv"),
        "code_sha256": sha256_file(Path(__file__)),
    })
    p1_index = pd.read_csv(P1_STORE / "sequence_index.csv").set_index("series")
    p3_index = pd.read_csv(P3_STORE / "sequence_index.csv").set_index("series")
    comparisons = []
    for row in selected.itertuples(index=False):
        name, split = str(row.name), str(row.split)
        seq_index = p1_index if split == "DEV-A" else p3_index
        meta = seq_index.loc[name]
        T, n = int(meta["T"]), int(meta["n_windows"])
        starts_path = (P1_STORE if split == "DEV-A" else P3_STORE) / f"{name}.starts.npy"
        starts = np.asarray(np.load(starts_path), dtype=np.int32)
        if len(starts) != n:
            raise RuntimeError(f"{name}: window count mismatch during C1 fidelity check")
        labels = read_dev_label(name, split, bool(row.crop), T)
        expert_logits = []
        readout_scores = []
        with np.load(GRID_DIR / f"{name}.npz") as grids:
            for arm in ARMS:
                grid = grids[arm]
                if grid.dtype != np.float16:
                    raise RuntimeError(f"{name}/{arm}: shared E21 grid is not float16")
                score = lab.readout(grid, starts, T, W)
                readout_scores.append(np.asarray(score, dtype=np.float64))
                expert_logits.append(faithful_expert(score, name, arm))
        z = np.stack(expert_logits, axis=1)
        for expert_index, arm in enumerate(ARMS):
            baseline_vus = float(lab.vus_pr(readout_scores[expert_index], labels, sw=100))
            onehot_score = one_hot_point_score(z, expert_index)
            onehot_vus = float(lab.vus_pr(onehot_score, labels, sw=100))
            delta = onehot_vus - baseline_vus
            comparisons.append({
                "series": name,
                "split": split,
                "arm": arm,
                "lab_readout_VUS_PR": baseline_vus,
                "onehot_VUS_PR": onehot_vus,
                "signed_difference": delta,
                "absolute_difference": abs(delta),
                "within_1e-6": abs(delta) <= 1e-6,
            })
    frame = pd.DataFrame(comparisons)
    if len(frame) != 40:
        raise RuntimeError(f"C1 requires 40 expert comparisons; found {len(frame)}")
    status = "PASS" if bool(frame["within_1e-6"].all()) else "FAIL"
    frame.to_csv(RESULTS / "fidelity_comparisons.csv", index=False)
    summary = {
        "status": status,
        "selection_rule": "S4 e21_list sorted by name, 0-based positions 0,52,104,156,208,260,312,364,416,468",
        "selected_series": selected.name.tolist(),
        "n_series": 10,
        "n_expert_comparisons": 40,
        "experts": list(ARMS),
        "metric": "lab VUS-PR, sw=100",
        "tolerance": 1e-6,
        "n_over_tolerance": int((~frame["within_1e-6"]).sum()),
        "max_absolute_difference": float(frame.absolute_difference.max()),
        "labels_read": "only 10 preregistered DEV-A/DEV-B development series",
        "oof_metrics_read": False,
        "code_sha256": sha256_file(Path(__file__)),
        "comparisons_sha256": sha256_file(RESULTS / "fidelity_comparisons.csv"),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    if status != "PASS":
        raise RuntimeError("P4 fidelity gate failed; stop without preparing OOF data")
    return summary


def require_fidelity() -> None:
    _, _ = require_checks()
    path = RESULTS / "fidelity_summary.json"
    if not path.is_file():
        raise RuntimeError("P4 fidelity has not been completed")
    summary = json.loads(path.read_text())
    if summary.get("status") != "PASS" or int(summary.get("n_expert_comparisons", -1)) != 40:
        raise RuntimeError("P4 fidelity gate did not pass; OOF preparation is forbidden")
    if summary.get("code_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("P4 code changed after fidelity")


def point_paths(name: str) -> tuple[Path, Path, Path, Path]:
    return (
        STORE / "labels" / f"{name}.npy",
        STORE / "targets" / f"{name}.npy",
        STORE / "point_experts" / f"{name}.npy",
        STORE / "point_baselines" / f"{name}.npy",
    )


def prepare() -> dict:
    require_cpu_cache_only()
    require_fidelity()
    index_path = STORE / "sequence_index.csv"
    summary_path = RESULTS / "prepare_summary.json"
    if index_path.exists() or summary_path.exists():
        raise RuntimeError("P4 preparation has already started; refusing a rerun")
    _, index, _ = listed_items()
    for path in (
        STORE / "labels", STORE / "targets", STORE / "point_experts",
        STORE / "point_baselines", STORE / "context", RESULTS,
    ):
        path.mkdir(parents=True, exist_ok=True)
    p1_index = pd.read_csv(P1_STORE / "sequence_index.csv").set_index("series")
    p3_index = pd.read_csv(P3_STORE / "sequence_index.csv").set_index("series")
    provenance = []
    for seq_i, row in enumerate(index.itertuples(index=False), 1):
        name, split = str(row.series), str(row.split)
        seq_index = p1_index if split == "DEV-A" else p3_index
        meta = seq_index.loc[name]
        n, T = int(row.n_windows), int(row.T)
        labels = read_dev_label(name, split, bool(row.crop), T)
        starts = np.asarray(np.load(row.starts_path), dtype=np.int32)
        target = window_soft_targets(labels, starts)
        if split == "DEV-A":
            p1_target = np.asarray(np.load(P1_STORE / f"{name}.targets.npy"), dtype=np.float32)
            if p1_target.shape != target.shape or not np.array_equal(p1_target, target):
                raise RuntimeError(f"{name}: P1 soft targets differ from the registered P4 geometry")
        mean = np.load(row.mean_path, mmap_mode="r")
        novelty = np.load(row.novelty_path, mmap_mode="r")
        if mean.shape != (n, N_COLS, D_TOKEN) or novelty.shape != (n, N_COLS, 8):
            raise RuntimeError(f"{name}: invalid cached M3 or novelty feature shapes")

        expert_arrays, baseline_arrays, grid_maxima = [], [], []
        with np.load(row.grid_path) as grids:
            if not set(ARMS).issubset(grids.files):
                raise RuntimeError(f"{name}: E21 grid is missing a preregistered arm")
            for arm in ARMS:
                grid = grids[arm]
                if grid.dtype != np.float16 or grid.size != n * 225:
                    raise RuntimeError(f"{name}/{arm}: invalid shared float16 E21 grid")
                grid32 = np.asarray(grid, dtype=np.float32).reshape(n, 15, 15)
                grid_maxima.append(grid32.max(axis=1))
                baseline = np.asarray(lab.readout(grid, starts, T, W), dtype=np.float32)
                baseline_arrays.append(baseline)
                expert_arrays.append(faithful_expert(baseline, name, arm))
        expert = np.stack(expert_arrays, axis=1).astype(np.float32)
        baselines = np.stack(baseline_arrays, axis=1).astype(np.float32)
        context = p2.grid_context_stats(grid_maxima)
        if expert.shape != (T, 4) or baselines.shape != (T, 4):
            raise RuntimeError(f"{name}: invalid faithful point-expert geometry")
        label_path, target_path, expert_path, baseline_path = point_paths(name)
        np.save(label_path, labels, allow_pickle=False)
        np.save(target_path, target, allow_pickle=False)
        np.save(expert_path, expert, allow_pickle=False)
        np.save(baseline_path, baselines, allow_pickle=False)
        np.save(STORE / "context" / f"{name}.npy", context, allow_pickle=False)
        provenance.append({
            "series": name,
            "split": split,
            "group": str(row.group),
            "fold": int(row.fold),
            "T": T,
            "n_windows": n,
            "labels_sha256": sha256_file(label_path),
            "targets_sha256": sha256_file(target_path),
            "point_experts_sha256": sha256_file(expert_path),
            "point_baselines_sha256": sha256_file(baseline_path),
            "grid_sha256": sha256_file(Path(row.grid_path)),
            "mean_sha256": sha256_file(Path(row.mean_path)),
            "novelty_sha256": sha256_file(Path(row.novelty_path)),
            "starts_sha256": sha256_file(Path(row.starts_path)),
        })
        if seq_i % 25 == 0 or seq_i == len(index):
            print(f"P4 label/feature preparation {seq_i}/{len(index)}", flush=True)
    index = index.copy()
    index["label_path"] = [str(point_paths(name)[0]) for name in index.series]
    index["target_path"] = [str(point_paths(name)[1]) for name in index.series]
    index["expert_path"] = [str(point_paths(name)[2]) for name in index.series]
    index["baseline_path"] = [str(point_paths(name)[3]) for name in index.series]
    index["context_path"] = [str(STORE / "context" / f"{name}.npy") for name in index.series]
    index.to_csv(index_path, index=False)
    pd.DataFrame(provenance).to_csv(CHECKS / "prepared_input_sha256.csv", index=False)
    result = {
        "status": "PASS",
        "n_series": int(len(index)),
        "n_source_groups": int(index.group.nunique()),
        "n_dev_a": int(index.split.eq("DEV-A").sum()),
        "n_dev_b": int(index.split.eq("DEV-B").sum()),
        "novelty_experts": "E21-A1 float16 grid -> lab.readout -> per-series min-max -> clip[1e-4,1-1e-4] -> logit",
        "appearance_expert": "P2 M3 architecture; learned column logits expanded over 16 points",
        "targets": "P1/P2-compatible mean of 16 point labels per window column (soft-BCE)",
        "dev_b_label_access": "Label column only, for preregistered merged development training",
        "external_data_or_labels_accessed": False,
        "new_encode_forwards": 0,
        "code_sha256": sha256_file(Path(__file__)),
        "sequence_index_sha256": sha256_file(index_path),
        "input_provenance_sha256": sha256_file(CHECKS / "prepared_input_sha256.csv"),
    }
    write_json(summary_path, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def require_prepared() -> pd.DataFrame:
    require_fidelity()
    contract = json.loads((CHECKS / "code_contract.json").read_text())
    if contract.get("code_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("P4 scoring source changed after preflight")
    prep_path = RESULTS / "prepare_summary.json"
    index_path = STORE / "sequence_index.csv"
    if not prep_path.is_file() or not index_path.is_file():
        raise RuntimeError("P4 merged feature preparation is incomplete")
    prep = json.loads(prep_path.read_text())
    if prep.get("status") != "PASS" or prep.get("code_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("P4 preparation status or source hash is invalid")
    index = pd.read_csv(index_path)
    if len(index) != 523 or index.series.nunique() != 523 or index.group.nunique() != 391:
        raise RuntimeError("P4 prepared sequence index is incomplete")
    return index


class EGRv2(p2.EGRModel):
    """P2 M5 trunk and five-way gate with pointwise faithful novelty experts."""

    def __init__(self):
        super().__init__("M5")

    def forward(
        self,
        token: torch.Tensor,
        novelty8: torch.Tensor,
        point_expert_logits: torch.Tensor,
        sequence_stats: torch.Tensor,
        sequence_hidden_mean: torch.Tensor,
        return_gate: bool = False,
    ):
        hidden = self.encode_features(token)
        x = hidden + self.position
        for layer in self.layers:
            x = layer(x)
        appearance = self.appearance_head(x).squeeze(-1)
        ctx32 = self.context_proj(sequence_hidden_mean)
        ctx44 = torch.cat((sequence_stats, ctx32), dim=-1)
        ctx44 = ctx44[:, None, :].expand(-1, N_COLS, -1)
        gate_logits = self.gate(torch.cat((hidden, novelty8, ctx44), dim=-1))
        weights = torch.softmax(gate_logits, dim=-1)
        point_weights = weights.repeat_interleave(COL_POINTS, dim=1)
        appearance_points = appearance.repeat_interleave(COL_POINTS, dim=1)
        point_logits = (
            point_weights[:, :, :4] * point_expert_logits
        ).sum(dim=-1) + point_weights[:, :, 4] * appearance_points
        return (point_logits, weights) if return_gate else point_logits


def run_synthetic_checks() -> dict:
    model = EGRv2().eval()
    batch = 2
    with torch.no_grad():
        logits, gates = model(
            torch.randn(batch, 15, 896),
            torch.randn(batch, 15, 8),
            torch.randn(batch, 240, 4),
            torch.randn(batch, 12),
            torch.randn(batch, 128),
            return_gate=True,
        )
    if logits.shape != (batch, 240) or gates.shape != (batch, 15, 5):
        raise AssertionError(f"Unexpected EGR-v2 shapes: {logits.shape}, {gates.shape}")
    if not torch.isfinite(logits).all() or not torch.allclose(
        gates.sum(dim=-1), torch.ones(batch, 15), atol=1e-6
    ):
        raise AssertionError("EGR-v2 shape/softmax fixture failed")
    sample = np.array([[-2.0, 1.0, 0.5, 3.0], [1.0, -1.0, 4.0, 0.0]])
    for arm in range(4):
        score = one_hot_point_score(sample, arm)
        z = sample[:, arm]
        expected = 1 / (1 + np.exp(-z))
        if not np.array_equal(score, expected):
            raise AssertionError("One-hot expert bypass fixture failed")
    return {
        "status": "PASS",
        "scope": "synthetic CPU shapes, five-way gate, and one-hot pointwise expert fixtures; no labels or OOF metrics",
        "egrv2_logits_shape": list(logits.shape),
        "gate_shape": list(gates.shape),
        "softmax_sum": "PASS",
        "onehot_bypass": "PASS",
        "gpu_used": False,
        "oof_metrics_read": False,
    }


class P4Store:
    def __init__(self, index: pd.DataFrame):
        self.meta = index.set_index("series")
        self.cache: dict[tuple[str, str], np.ndarray] = {}

    def array(self, name: str, column: str) -> np.ndarray:
        key = (name, column)
        if key not in self.cache:
            self.cache[key] = np.load(Path(self.meta.loc[name, column]), mmap_mode="r")
        return self.cache[key]

    def batch(self, refs: list[tuple[str, int]]) -> tuple[torch.Tensor, ...]:
        names = [name for name, _ in refs]
        indexes = [int(i) for _, i in refs]
        xb = np.stack([
            np.asarray(self.array(name, "mean_path")[idx], dtype=np.float32)
            for name, idx in refs
        ])
        nb = np.stack([
            np.asarray(self.array(name, "novelty_path")[idx], dtype=np.float32)
            for name, idx in refs
        ])
        targets = np.stack([
            np.asarray(self.array(name, "target_path")[idx], dtype=np.float32)
            for name, idx in refs
        ])
        contexts = np.stack([
            np.asarray(self.array(name, "context_path"), dtype=np.float32)
            for name in names
        ])
        point_experts = []
        for name, idx in refs:
            start = int(self.array(name, "starts_path")[idx])
            stop = start + W
            values = np.asarray(self.array(name, "expert_path")[start:stop], dtype=np.float32)
            if values.shape != (W, 4):
                raise RuntimeError(f"{name}: point expert window has invalid shape {values.shape}")
            point_experts.append(values)
        return (
            torch.from_numpy(xb),
            torch.from_numpy(nb),
            torch.from_numpy(np.stack(point_experts)),
            torch.from_numpy(targets),
            torch.from_numpy(contexts),
        )


def refresh_sequence_means(
    model: EGRv2, names: list[str], store: P4Store, device: str
) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    result = {}
    with torch.no_grad():
        for name in names:
            values = store.array(name, "mean_path")
            total = torch.zeros(128, dtype=torch.float64, device=device)
            count = 0
            for start in range(0, len(values), 256):
                xb = torch.from_numpy(np.asarray(values[start:start + 256], dtype=np.float32)).to(device)
                h = model.encode_features(xb)
                total += h.double().sum(dim=(0, 1))
                count += int(h.shape[0] * h.shape[1])
            result[name] = (total / max(count, 1)).float().cpu().numpy()
    model.train(was_training)
    return result


def p4_refs(index: pd.DataFrame, heldout_fold: int | None) -> dict[str, list[tuple[str, int]]]:
    refs: dict[str, list[tuple[str, int]]] = {}
    for row in index.itertuples(index=False):
        if heldout_fold is not None and int(row.fold) == heldout_fold:
            continue
        refs.setdefault(str(row.group), []).extend(
            (str(row.series), i) for i in range(int(row.n_windows))
        )
    return refs


def p4_pos_weight(index: pd.DataFrame, fold: int | None, store: P4Store) -> float:
    data = index if fold is None else index[index.fold.ne(fold)]
    per_group = []
    for group, block in data.groupby("group", sort=True):
        per_series = [
            float(np.asarray(store.array(str(name), "target_path"), dtype=np.float64).mean())
            for name in block.series.astype(str)
        ]
        per_group.append(float(np.mean(per_series)))
    prevalence = float(np.mean(per_group))
    return min(50.0, (1.0 - prevalence) / prevalence) if prevalence > 0 else 50.0


def train_model(index: pd.DataFrame, fold: int | None, epochs: int = 10) -> tuple[EGRv2, dict]:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Registered P4 training requires the shared CUDA slot")
    torch.cuda.set_per_process_memory_fraction(0.08)
    p2.set_seed(SEED)
    refs = p4_refs(index, fold)
    if not refs:
        raise RuntimeError("P4 has no training source groups")
    store = P4Store(index)
    pweight = p4_pos_weight(index, fold, store)
    model = EGRv2().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(SEED)
    train_names = sorted({name for pool in refs.values() for name, _ in pool})
    steps_per_epoch = math.ceil(sum(256 for _ in refs) / 256)
    epoch_losses, total_steps = [], 0
    torch.cuda.synchronize()
    started = time.perf_counter()
    for epoch in range(epochs):
        context_means = refresh_sequence_means(model, train_names, store, "cuda")
        samples, weights = p2.sample_group_epoch(refs, rng)
        weighted_loss = 0.0
        model.train()
        for batch_start in range(0, len(samples), 256):
            batch_refs = samples[batch_start:batch_start + 256]
            batch_weights = weights[batch_start:batch_start + 256]
            xb, nb, eb, targets, contexts = store.batch(batch_refs)
            hb = np.stack([context_means[name] for name, _ in batch_refs]).astype(np.float32)
            xb, nb, eb = xb.cuda(), nb.cuda(), eb.cuda()
            contexts = contexts.cuda()
            hb_t = torch.from_numpy(hb).cuda()
            targets = targets.cuda()
            point_logits = model(xb, nb, eb, contexts, hb_t)
            column_logits = point_logits.reshape(-1, N_COLS, COL_POINTS).mean(dim=-1)
            row_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                column_logits,
                targets,
                pos_weight=torch.tensor(float(pweight), device="cuda"),
                reduction="none",
            ).mean(dim=1)
            batch_weight = torch.as_tensor(batch_weights, dtype=torch.float32, device="cuda")
            loss = torch.sum(row_loss * batch_weight) * float(steps_per_epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite P4 loss in fold={fold} epoch={epoch+1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            weighted_loss += float(torch.sum(row_loss.detach() * batch_weight).item())
            total_steps += 1
        epoch_losses.append(weighted_loss)
        print(
            f"P4 EGR-v2 fold={fold} epoch={epoch+1}/{epochs} "
            f"steps={total_steps} weighted_loss={weighted_loss:.8f}",
            flush=True,
        )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    info = {
        "fold": fold,
        "epochs": epochs,
        "seed": SEED,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-2,
        "batch_size": 256,
        "windows_per_group_epoch": 256,
        "sampling": "equal source-group sampling; no type balancing",
        "positive_weight": pweight,
        "epoch_weighted_losses": epoch_losses,
        "steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "training_groups": len(refs),
        "training_series": len(train_names),
        "training_draws_per_epoch": len(samples),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_gpu_seconds": seconds,
        "device": "cuda",
    }
    return model, info


def score_one(model: EGRv2, row, store: P4Store) -> np.ndarray:
    name = str(row.series)
    values = store.array(name, "mean_path")
    novelty = store.array(name, "novelty_path")
    experts = store.array(name, "expert_path")
    starts = np.asarray(store.array(name, "starts_path"), dtype=np.int32)
    context = np.asarray(np.load(store.meta.loc[name, "context_path"]), dtype=np.float32)
    context_mean = refresh_sequence_means(model, [name], store, "cuda")[name]
    out = np.zeros(int(row.T), dtype=np.float64)
    count = np.zeros(int(row.T), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for batch_start in range(0, len(starts), 64):
            batch_stop = min(len(starts), batch_start + 64)
            xb = torch.from_numpy(np.asarray(values[batch_start:batch_stop], dtype=np.float32)).cuda()
            nb = torch.from_numpy(np.asarray(novelty[batch_start:batch_stop], dtype=np.float32)).cuda()
            z_windows = np.stack([
                np.asarray(experts[int(start):int(start) + W], dtype=np.float32)
                for start in starts[batch_start:batch_stop]
            ])
            eb = torch.from_numpy(z_windows).cuda()
            n_batch = batch_stop - batch_start
            sb = torch.from_numpy(np.repeat(context[None, :], n_batch, axis=0)).cuda()
            hb = torch.from_numpy(np.repeat(context_mean[None, :], n_batch, axis=0)).cuda()
            point_score = torch.sigmoid(model(xb, nb, eb, sb, hb)).float().cpu().numpy()
            for start, scores in zip(starts[batch_start:batch_stop], point_score):
                start = int(start)
                out[start:start + W] += scores.astype(np.float64)
                count[start:start + W] += 1.0
    if np.any(count == 0):
        raise RuntimeError(f"{name}: EGR-v2 score stitching left uncovered points")
    out /= count
    if not np.isfinite(out).all():
        raise RuntimeError(f"{name}: nonfinite EGR-v2 OOF score")
    return out.astype(np.float32)


def train_one_fold(fold: int) -> dict:
    if fold not in range(1, 6):
        raise ValueError("P4 fold must be 1..5")
    index = require_prepared()
    check = run_synthetic_checks()
    write_json(CHECKS / "model_unit_checks.json", check)
    ckpt = CHECKPOINTS / f"EGRv2_fold{fold}.pt"
    summary_path = RESULTS / f"train_fold{fold}.json"
    if ckpt.exists() or summary_path.exists():
        raise RuntimeError(f"Fold {fold} has already started; refusing a rerun")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    point_dir = POINTS / "EGRv2"
    point_dir.mkdir(parents=True, exist_ok=True)
    model, info = train_model(index, fold)
    torch.save({"state_dict": model.cpu().state_dict(), "training": info}, ckpt)
    model.cuda()
    store = P4Store(index)
    heldout = index[index.fold.eq(fold)]
    torch.cuda.synchronize()
    score_started = time.perf_counter()
    for row in heldout.itertuples(index=False):
        score = score_one(model, row, store)
        np.save(point_dir / f"{row.series}.npy", score, allow_pickle=False)
    torch.cuda.synchronize()
    score_seconds = time.perf_counter() - score_started
    info.update({
        "status": "PASS",
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "oof_series": int(len(heldout)),
        "oof_point_score_sha256": {
            str(name): sha256_file(point_dir / f"{name}.npy")
            for name in heldout.series
        },
        "prediction_gpu_seconds": score_seconds,
        "gpu_seconds_total": float(info["training_gpu_seconds"] + score_seconds),
        "code_sha256": sha256_file(Path(__file__)),
        "prepared_index_sha256": sha256_file(STORE / "sequence_index.csv"),
    })
    write_json(summary_path, info)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as handle:
        handle.write(json.dumps({
            "agent": "S5_P4",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "purpose": f"EGRv2_merged_oof_fold{fold}",
            "n_forward": 0,
            "gpu_seconds": round(info["gpu_seconds_total"], 3),
            "training_gpu_seconds": round(info["training_gpu_seconds"], 3),
            "prediction_gpu_seconds": round(score_seconds, 3),
            "device": "cuda",
            "code_sha256": info["code_sha256"][:16],
            "inputs_sha256": info["prepared_index_sha256"][:16],
            "status": "ok",
            "model": "EGR-v2",
            "fold": fold,
            "epochs": info["epochs"],
            "training_steps": info["steps"],
            "trainable_params": info["trainable_params"],
            "training_groups": info["training_groups"],
            "data_draws_per_epoch": info["training_draws_per_epoch"],
            "batch_size": info["batch_size"],
            "positive_weight": info["positive_weight"],
            "epoch_losses": info["epoch_weighted_losses"],
            "n_oof_series": info["oof_series"],
            "checkpoint_sha256": info["checkpoint_sha256"],
        }, sort_keys=True) + "\n")
    print(json.dumps({
        "fold": fold,
        "status": info["status"],
        "training_gpu_seconds": info["training_gpu_seconds"],
        "prediction_gpu_seconds": score_seconds,
        "oof_series": info["oof_series"],
        "checkpoint_sha256": info["checkpoint_sha256"],
    }, indent=2), flush=True)
    if info["gpu_seconds_total"] > 3600:
        raise RuntimeError("P4 fold exceeded the one-hour GPU allocation; stop")
    return info


def make_router_features(index: pd.DataFrame, metric_df: pd.DataFrame) -> pd.DataFrame:
    metric_by_name = metric_df.set_index("series")
    rows = []
    for row in index.itertuples(index=False):
        name = str(row.series)
        context = np.asarray(np.load(row.context_path), dtype=np.float32)
        egr = np.asarray(np.load(POINTS / "EGRv2" / f"{name}.npy", mmap_mode="r"), dtype=np.float32)
        baseline = np.asarray(np.load(row.baseline_path, mmap_mode="r"), dtype=np.float32)[:, ARMS.index("PCW_k3")]
        features = p3.router_features(int(row.T), int(row.n_windows), context, egr, baseline)
        target = int(
            float(metric_by_name.loc[name, "EGRv2_VUS_PR"])
            > float(metric_by_name.loc[name, "PCW_k3_VUS_PR"])
        )
        rows.append({
            "series": name,
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "split": str(row.split),
            "router_target_EGR_better": target,
            **{key: float(value) for key, value in zip(p3.FEATURE_NAMES, features)},
        })
    result = pd.DataFrame(rows)
    matrix = result[list(p3.FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if matrix.shape != (523, 21) or not np.isfinite(matrix).all():
        raise RuntimeError("P4 R4 label-free feature matrix must be finite [523,21]")
    return result


def fit_router_oof(features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = features[list(p3.FEATURE_NAMES)].to_numpy(dtype=np.float64)
    target = features.router_target_EGR_better.to_numpy(dtype=np.int64)
    groups = features.group.astype(str).to_numpy()
    folds = features.fold.to_numpy(dtype=np.int64)
    group_sizes = pd.Series(groups).value_counts().to_dict()
    weights = np.asarray([1.0 / group_sizes[group] for group in groups], dtype=np.float64)
    probabilities = np.full(len(features), np.nan, dtype=np.float64)
    manifests = []
    for fold in range(1, 6):
        train = folds != fold
        valid = folds == fold
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x[train])
        x_valid = scaler.transform(x[valid])
        if len(np.unique(target[train])) != 2:
            raise RuntimeError(f"R4 fold {fold}: training targets do not contain both choices")
        classifier = LogisticRegression(C=1.0, penalty="l2", class_weight="balanced")
        classifier.fit(x_train, target[train], sample_weight=weights[train])
        probabilities[valid] = classifier.predict_proba(x_valid)[:, 1]
        manifests.append({
            "fold": fold,
            "train_sequences": int(train.sum()),
            "validation_sequences": int(valid.sum()),
            "train_groups": int(pd.Series(groups[train]).nunique()),
            "validation_groups": int(pd.Series(groups[valid]).nunique()),
            "target_counts": {
                "PCW_k3_selected": int((target[train] == 0).sum()),
                "EGRv2_selected": int((target[train] == 1).sum()),
            },
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coefficient": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
            "n_iter": classifier.n_iter_.tolist(),
        })
    if not np.isfinite(probabilities).all():
        raise RuntimeError("R4 OOF probabilities are incomplete")
    predictions = features[["series", "group", "fold", "stratum", "split", "router_target_EGR_better"]].copy()
    predictions["router_oof_probability_EGRv2"] = probabilities
    predictions["router_oof_select_EGRv2"] = (probabilities >= 0.5).astype(int)
    predictions["router_oof_choice"] = np.where(
        probabilities >= 0.5, "EGRv2", "PCW_k3"
    )
    manifest = {
        "status": "OOF_ROUTER_FIT",
        "feature_count": 21,
        "feature_names": list(p3.FEATURE_NAMES),
        "folds": manifests,
        "target_counts": {
            "PCW_k3_selected": int((target == 0).sum()),
            "EGRv2_selected": int((target == 1).sum()),
        },
        "sample_weight": "1 / number of merged OOF series in global source group",
        "standardization": "StandardScaler fit independently on each training fold",
        "classifier": "LogisticRegression(L2,C=1.0,class_weight=balanced)",
        "threshold": 0.5,
    }
    return predictions, manifest


def grouped_difference(df: pd.DataFrame, method_a: str, method_b: str, stratum: str) -> pd.Series:
    subset = df if stratum == "ALL" else df[df.stratum.eq(stratum)]
    grouped = subset.groupby("group", sort=True)[[method_a, method_b]].mean().dropna()
    return grouped[method_a] - grouped[method_b]


def evaluate() -> dict:
    require_cpu_cache_only()
    index = require_prepared()
    for fold in range(1, 6):
        summary_path = RESULTS / f"train_fold{fold}.json"
        if not summary_path.is_file() or json.loads(summary_path.read_text()).get("status") != "PASS":
            raise RuntimeError(f"Missing completed P4 OOF fold {fold}")
    point_dir = POINTS / "EGRv2"
    if any(not (point_dir / f"{name}.npy").is_file() for name in index.series.astype(str)):
        raise RuntimeError("P4 EGR-v2 OOF point scores are incomplete")
    if (RESULTS / "decision.json").exists():
        raise RuntimeError("P4 development gate has already been evaluated; refusing a second look")
    evaluation_marker = RESULTS / "evaluation_started.json"
    if evaluation_marker.exists():
        raise RuntimeError("P4 OOF metric evaluation has already started; refusing a second look")
    write_json(evaluation_marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": sha256_file(Path(__file__)),
        "prepared_index_sha256": sha256_file(STORE / "sequence_index.csv"),
        "all_five_oof_folds_complete": True,
        "external_data_or_labels_accessed": False,
    })

    metric_rows = []
    for i, row in enumerate(index.itertuples(index=False), 1):
        name = str(row.series)
        labels = np.asarray(np.load(row.label_path, mmap_mode="r"), dtype=np.int8)
        egr = np.asarray(np.load(point_dir / f"{name}.npy", mmap_mode="r"), dtype=np.float32)
        baseline = np.asarray(np.load(row.baseline_path, mmap_mode="r"), dtype=np.float32)
        if len(labels) != int(row.T) or len(egr) != len(labels) or baseline.shape != (len(labels), 4):
            raise RuntimeError(f"{name}: P4 OOF metric inputs have inconsistent lengths")
        if labels.sum() == 0:
            raise RuntimeError(f"{name}: VUS-PR undefined for a zero-positive development series")
        values = {
            "EGRv2": float(lab.vus_pr(egr, labels, sw=100)),
            **{
                arm: float(lab.vus_pr(baseline[:, arm_i], labels, sw=100))
                for arm_i, arm in enumerate(ARMS)
            },
        }
        if not np.isfinite(list(values.values())).all():
            raise RuntimeError(f"{name}: nonfinite development VUS-PR")
        metric_rows.append({
            "series": name,
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "split": str(row.split),
            **{f"{key}_VUS_PR": value for key, value in values.items()},
        })
        if i % 50 == 0 or i == len(index):
            print(f"P4 OOF metric scoring {i}/{len(index)}", flush=True)
    metrics = pd.DataFrame(metric_rows)
    metrics_path = RESULTS / "OOF_PER_SERIES_METRICS.csv"
    metrics.to_csv(metrics_path, index=False)

    features = make_router_features(index, metrics)
    features_path = RESULTS / "R4_OOF_FEATURES.csv"
    features.to_csv(features_path, index=False)
    predictions, router_manifest = fit_router_oof(features)
    predictions_path = RESULTS / "R4_OOF_PREDICTIONS.csv"
    predictions.to_csv(predictions_path, index=False)
    pred_by_name = predictions.set_index("series")
    routed_dir = POINTS / "R4"
    routed_dir.mkdir(parents=True, exist_ok=True)
    routed_metrics = []
    for row in index.itertuples(index=False):
        name = str(row.series)
        choice = str(pred_by_name.loc[name, "router_oof_choice"])
        if choice == "EGRv2":
            score = np.load(point_dir / f"{name}.npy", mmap_mode="r")
        else:
            score = np.load(row.baseline_path, mmap_mode="r")[:, ARMS.index("PCW_k3")]
        np.save(routed_dir / f"{name}.npy", np.asarray(score, dtype=np.float32), allow_pickle=False)
        metric_row = metrics.loc[metrics.series.eq(name)].iloc[0]
        label = np.load(row.label_path, mmap_mode="r")
        routed_metrics.append({
            "series": name,
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "split": str(row.split),
            "R4_choice": choice,
            "EGRv2_VUS_PR": float(metric_row.EGRv2_VUS_PR),
            "R4_VUS_PR": float(lab.vus_pr(score, label, sw=100)),
            "RAW_k3_VUS_PR": float(metric_row.RAW_k3_VUS_PR),
            "PCW_k3_VUS_PR": float(metric_row.PCW_k3_VUS_PR),
            "PCW_x30_VUS_PR": float(metric_row.PCW_x30_VUS_PR),
        })
    routed = pd.DataFrame(routed_metrics)
    routed_path = RESULTS / "R4_OOF_PER_SERIES_METRICS.csv"
    routed.to_csv(routed_path, index=False)

    all_diffs = []
    rng = np.random.default_rng(BOOT_SEED)
    for stratum in STRATA:
        diffs = grouped_difference(routed, "R4_VUS_PR", "PCW_x30_VUS_PR", stratum)
        if diffs.empty:
            raise RuntimeError(f"No groups in preregistered stratum {stratum}")
        vals = diffs.to_numpy(dtype=np.float64)
        boot = vals[rng.integers(0, len(vals), size=(N_BOOT, len(vals)))].mean(axis=1)
        all_diffs.append({
            "contrast": "R4-PCW_x30",
            "stratum": stratum,
            "groups": int(len(vals)),
            "difference": float(vals.mean()),
            "ci_low_2_5": float(np.percentile(boot, 2.5)),
            "ci_high_97_5": float(np.percentile(boot, 97.5)),
            "bootstrap_replicates": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
        })
    bootstrap = pd.DataFrame(all_diffs)
    bootstrap.to_csv(RESULTS / "R4_GROUP_BOOTSTRAP.csv", index=False)

    group_summary = []
    for stratum in STRATA:
        subset = routed if stratum == "ALL" else routed[routed.stratum.eq(stratum)]
        for method in ("EGRv2_VUS_PR", "R4_VUS_PR", "RAW_k3_VUS_PR", "PCW_k3_VUS_PR", "PCW_x30_VUS_PR"):
            group_means = subset.groupby("group", sort=True)[method].mean()
            if len(group_means):
                group_summary.append({
                    "stratum": stratum,
                    "method": method.removesuffix("_VUS_PR"),
                    "groups": int(len(group_means)),
                    "mean_group_VUS_PR": float(group_means.mean()),
                })
    pd.DataFrame(group_summary).to_csv(RESULTS / "GROUPED_METHOD_SUMMARY.csv", index=False)

    main = bootstrap.loc[bootstrap.stratum.eq("ALL")].iloc[0]
    guards = {
        stratum: float(bootstrap.loc[bootstrap.stratum.eq(stratum), "difference"].iloc[0])
        for stratum in ("UCR", "MULTI", "NONUCR")
    }
    passed = (
        float(main.difference) >= 0.03
        and float(main.ci_low_2_5) > 0.0
        and all(value >= -0.05 for value in guards.values())
    )
    extra = {
        "R4_minus_RAW_k3_ALL": float(grouped_difference(routed, "R4_VUS_PR", "RAW_k3_VUS_PR", "ALL").mean()),
        "R4_minus_PCW_k3_UCR": float(grouped_difference(routed, "R4_VUS_PR", "PCW_k3_VUS_PR", "UCR").mean()),
    }
    decision = {
        "status": "PASS_DEV_SCREEN" if passed else "DEV_SCREEN_FAIL",
        "primary_contrast": "R4-PCW_x30",
        "primary_difference": float(main.difference),
        "primary_95pct_group_bootstrap_CI": [float(main.ci_low_2_5), float(main.ci_high_97_5)],
        "stratum_differences_R4_minus_PCW_x30": guards,
        "required_conditions": {
            "point_estimate_ge_0.03": bool(float(main.difference) >= 0.03),
            "ci_lower_gt_0": bool(float(main.ci_low_2_5) > 0.0),
            "all_strata_ge_minus_0.05": bool(all(value >= -0.05 for value in guards.values())),
        },
        "additional_contrasts": extra,
        "bootstrap_replicates": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "n_series": int(len(routed)),
        "n_source_groups": int(routed.group.nunique()),
        "development_only": True,
        "external_data_or_labels_accessed": False,
        "full_data_retraining_performed": False,
        "final_router_fit_performed": False,
        "code_sha256": sha256_file(Path(__file__)),
        "router_oof_manifest": router_manifest,
        "artifact_sha256": {
            "per_series_metrics": sha256_file(metrics_path),
            "router_features": sha256_file(features_path),
            "router_predictions": sha256_file(predictions_path),
            "routed_metrics": sha256_file(routed_path),
            "bootstrap": sha256_file(RESULTS / "R4_GROUP_BOOTSTRAP.csv"),
        },
    }
    write_json(RESULTS / "decision.json", decision)
    print(json.dumps(decision, indent=2), flush=True)
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("checks", "fidelity", "prepare", "unit-checks", "train", "evaluate"))
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    if args.mode == "checks":
        run_checks()
    elif args.mode == "fidelity":
        run_fidelity()
    elif args.mode == "prepare":
        prepare()
    elif args.mode == "unit-checks":
        result = run_synthetic_checks()
        write_json(CHECKS / "model_unit_checks.json", result)
        print(json.dumps(result, indent=2), flush=True)
    elif args.mode == "train":
        if args.fold not in range(1, 6):
            parser.error("train requires --fold 1..5")
        train_one_fold(args.fold)
    elif args.mode == "evaluate":
        evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
