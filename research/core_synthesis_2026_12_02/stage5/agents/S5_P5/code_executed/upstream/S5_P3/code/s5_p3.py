#!/usr/bin/env python3
"""S5-P3 preregistered D1-D4 diagnostics and sequence-level routing.

All D1-D4 computations are CPU-only and DEV-A-only. Large point arrays are
written under ~/core2612/S5_P3 on kuo, never into the repository delivery tree.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HOME = Path.home()
ROOT = HOME / "core2612/S5_P3"
RESULTS = ROOT / "results"
CHECKS = ROOT / "checks"
POINTS = ROOT / "points"
STORE = ROOT / "store"
CHECKPOINTS = ROOT / "checkpoints"
P2_ROOT = HOME / "core2612/S5_P2"
P2_CODE = P2_ROOT / "code/s5_p2.py"
P2_CODE_DIR = P2_CODE.parent
P2_METRICS = P2_ROOT / "results/S5_P2_PER_SERIES_OOF_METRICS.csv"
P2_M5_POINTS = P2_ROOT / "points/M5"
P1_ROOT = HOME / "core2612/S5_P1"
P1_STORE = P1_ROOT / "store"
P1_RESULTS = P1_ROOT / "results"
S4_CODE = HOME / "core2612/S4_MAIN/lab_remote/code"
GRID_DIR = S4_CODE / "e21a_out/grids"
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
STRATA = ("ALL", "UCR", "MULTI", "NONUCR", "UCR_SHORT", "UCR_LONG", "MULTI_SHORT", "MULTI_LONG")
BOOT_SEED = 202712080301
N_BOOT = 10_000
EXPECTED_P2_SHA256 = "93bcc1402adafd072b75a11deb2e2f567d0dae6518e00d14b11495bd9def8103"
P3_PREREG_COMMIT = "b2f10626368f15566cab2d051df2a8f81a134786"
P3_PREREG_SHA256 = "2a27a4d356d9869756b56b00cdf21be156cf00442c99912394defeef452efa2f"
NO_ENCODE_SENTINEL = "/nonexistent/no_encode_allowed.pt"
PROTO_DEVB_GROUPS = {"G6d6389bc3b33", "G79bab158ebeb", "G7f61bb3c10e6", "Gc47be4b1840e"}

if str(P2_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(P2_CODE_DIR))
if str(S4_CODE) not in sys.path:
    sys.path.insert(0, str(S4_CODE))
import s5_p2 as p2  # noqa: E402

lab = p2.lab

FEATURE_NAMES = (
    "log_T",
    "n_windows",
    "RAW_k3_grid_mean",
    "RAW_k3_grid_std",
    "RAW_k3_grid_skew",
    "RAW_x30_grid_mean",
    "RAW_x30_grid_std",
    "RAW_x30_grid_skew",
    "PCW_k3_grid_mean",
    "PCW_k3_grid_std",
    "PCW_k3_grid_skew",
    "PCW_x30_grid_mean",
    "PCW_x30_grid_std",
    "PCW_x30_grid_skew",
    "M5_score_std",
    "M5_score_skew",
    "M5_top1pct_mean_over_median",
    "PCW_k3_score_std",
    "PCW_k3_score_skew",
    "PCW_k3_top1pct_mean_over_median",
    "M5_PCW_k3_spearman",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require_cpu_and_cache_only():
    if os.environ.get("S4LAB_DEVICE") != "cpu":
        raise RuntimeError("S5-P3 D1-D4 must run with S4LAB_DEVICE=cpu")
    if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("S4LAB_WEIGHTS must fail closed; new encodes are forbidden")
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible; hide GPUs for CPU-only S5-P3 D1-D4")
    if sha256_file(P2_CODE) != EXPECTED_P2_SHA256:
        raise RuntimeError("P2 source differs from the registered expert-conversion source")


def require_devb_gate():
    decision_path = RESULTS / "decision.json"
    if not decision_path.is_file():
        raise RuntimeError("D3 DEV-A decision is missing; DEV-B is forbidden")
    decision = json.loads(decision_path.read_text())
    if decision.get("status") != "PASS_DEV_A_SCREEN" or not decision.get("devb_authorized"):
        raise RuntimeError("D3 DEV-A screen did not pass; DEV-B is forbidden")
    if sha256_file(P2_CODE) != EXPECTED_P2_SHA256:
        raise RuntimeError("P2 training/scoring source changed since registration")
    return decision


def load_dev_a():
    items = p2.items_and_folds()
    index = pd.read_csv(P1_STORE / "sequence_index.csv")
    if len(items) != 289 or items.name.nunique() != 289:
        raise RuntimeError("P3 is restricted to the 289 DEV-A E20 sequences")
    if len(index) != 289 or set(index.series.astype(str)) != set(items.name.astype(str)):
        raise RuntimeError("P1 sequence index does not exactly cover DEV-A")
    p2_metrics = pd.read_csv(P2_METRICS)
    p2_m5 = p2_metrics[p2_metrics.method.eq("M5")].copy()
    if len(p2_m5) != 289 or p2_m5.series.nunique() != 289:
        raise RuntimeError("P2 M5 OOF metrics must cover exactly 289 DEV-A sequences")
    if not np.isfinite(p2_m5.VUS_PR.to_numpy(dtype=float)).all():
        raise RuntimeError("Nonfinite P2 M5 OOF VUS-PR")
    p2_m5 = p2_m5.set_index("series")
    if set(p2_m5.index.astype(str)) != set(items.name.astype(str)):
        raise RuntimeError("P2 M5 OOF identities differ from DEV-A")
    index = index.set_index("series")
    items = items.copy()
    items["name"] = items.name.astype(str)
    items["group"] = items.group.astype(str)
    items["fold"] = items.fold.astype(int)
    if items.groupby("group").fold.nunique().max() != 1:
        raise RuntimeError("A global source group crosses folds")
    if set(items.fold) != {1, 2, 3, 4, 5}:
        raise RuntimeError("Expected the fixed five-fold DEV-A map")
    return items, index, p2_m5


def stitch_p2_columns(column_scores: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    """Exact P2 point_scores stitching: sigmoid columns, repeat 16, average overlaps."""
    columns = np.asarray(column_scores, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    if columns.ndim != 2 or columns.shape[1] != p2.N_COLS:
        raise ValueError(f"Expected [n_windows,15] P2 column scores, got {columns.shape}")
    if len(starts) != len(columns):
        raise ValueError("Window starts do not match the number of score windows")
    score = np.zeros(int(length), dtype=np.float64)
    count = np.zeros(int(length), dtype=np.float64)
    for start, probabilities in zip(starts, columns):
        start = int(start)
        if start < 0 or start + p2.W > length:
            raise ValueError("P2 window falls outside the point score length")
        score[start : start + p2.W] += np.repeat(probabilities.astype(np.float64), p2.COL_POINTS)
        count[start : start + p2.W] += 1.0
    if np.any(count == 0):
        raise RuntimeError("P2 stitching left uncovered time points")
    score /= count
    if not np.isfinite(score).all():
        raise RuntimeError("P2 stitching produced nonfinite points")
    return score.astype(np.float32)


def expert_point_scores(grid_arm: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    """P2 expert path: max over grid rows -> P2 rank-logit -> fp16 -> sigmoid -> stitch."""
    source = np.asarray(grid_arm)
    if source.dtype != np.float16:
        raise RuntimeError(f"Expected cached float16 grid, got {source.dtype}")
    n_windows = len(starts)
    grid = np.asarray(source, dtype=np.float32).reshape(n_windows, 15, 15)
    maxima = grid.max(axis=1)
    # Direct reuse of P2's registered transform; the fp16 round-trip matches
    # P2's stored expert tensor before point_scores casts it back to float32.
    logits_fp16 = p2.rank_logits_per_column(maxima).astype(np.float16)
    logits = torch.from_numpy(logits_fp16.astype(np.float32))
    with torch.no_grad():
        columns = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
    return stitch_p2_columns(columns, starts, length)


def rank01_p1(scores: np.ndarray) -> np.ndarray:
    """P1 rank01 exactly: average ties, map endpoints to [0,1], store fp16."""
    from scipy.stats import rankdata

    values = np.asarray(scores, dtype=np.float32)
    flat = values.reshape(-1)
    if flat.size <= 1:
        return np.zeros_like(values, dtype=np.float16)
    rank = rankdata(flat, method="average")
    return ((rank - 1.0) / (flat.size - 1.0)).reshape(values.shape).astype(np.float16)


def fixed_rank_fusion(m5_score: np.ndarray, pcwk3_score: np.ndarray) -> np.ndarray:
    if np.shape(m5_score) != np.shape(pcwk3_score):
        raise ValueError("D4 score lengths differ")
    a = rank01_p1(m5_score).astype(np.float32)
    b = rank01_p1(pcwk3_score).astype(np.float32)
    return ((a + b) * 0.5).astype(np.float32)


def score_stats(values: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Score features require a nonempty finite array")
    mean = float(x.mean())
    std = float(x.std(ddof=0))
    skew = float(np.mean(((x - mean) / std) ** 3)) if std > 0 else 0.0
    top_n = max(1, int(math.ceil(0.01 * x.size)))
    top = np.partition(x, x.size - top_n)[-top_n:]
    ratio = float(top.mean() / max(abs(float(np.median(x))), 1e-12))
    if not np.isfinite([std, skew, ratio]).all():
        raise ValueError("Nonfinite score-derived feature")
    return std, skew, ratio


def router_features(length: int, n_windows: int, grid_stats: np.ndarray,
                    m5_score: np.ndarray, pcwk3_score: np.ndarray) -> np.ndarray:
    from scipy.stats import spearmanr

    if np.shape(m5_score) != np.shape(pcwk3_score) or len(m5_score) != length:
        raise ValueError("Router point-score shape mismatch")
    m5_stats = score_stats(m5_score)
    pcw_stats = score_stats(pcwk3_score)
    corr = float(spearmanr(m5_score, pcwk3_score).statistic)
    # Constant-score Spearman is undefined; zero is the neutral label-free fallback.
    if not np.isfinite(corr):
        corr = 0.0
    values = np.asarray(
        [math.log(length), float(n_windows), *np.asarray(grid_stats, dtype=float),
         *m5_stats, *pcw_stats, corr],
        dtype=np.float64,
    )
    if values.shape != (21,) or not np.isfinite(values).all():
        raise RuntimeError(f"Expected 21 finite registered features, got {values.shape}")
    return values


def run_synthetic_checks():
    # Confirm this path literally delegates to the P2 rank/logit function.
    fixture = np.array([[0, 4], [1, 4], [1, 2]], dtype=np.float32)
    p2_logits = p2.rank_logits_per_column(fixture)
    p = np.array([[1 / 6, 2 / 3], [2 / 3, 2 / 3], [2 / 3, 1 / 6]])
    expected = np.log(p / (1.0 - p)).astype(np.float32).astype(np.float16)
    if not np.allclose(p2_logits.astype(np.float16), expected, atol=1e-6):
        raise AssertionError("P2 rank/logit implementation differs from its registered fixture")
    actual = p2.rank_logits_per_column(fixture).astype(np.float16)
    if not np.array_equal(actual, expected):
        raise AssertionError("P2 rank/logit helper reuse failed")
    columns = np.linspace(0.05, 0.95, p2.N_COLS, dtype=np.float32)[None, :]
    stitched = stitch_p2_columns(columns, np.array([0]), 240)
    if stitched.shape != (240,) or not np.allclose(stitched.reshape(15, 16)[:, 0], columns[0]):
        raise AssertionError("P2 column expansion/stitch fixture failed")
    a = np.array([3.0, 1.0, 1.0, 2.0], dtype=np.float32)
    b = np.array([1.0, 4.0, 3.0, 2.0], dtype=np.float32)
    fusion = fixed_rank_fusion(a, b)
    if fusion.shape != a.shape or not np.isfinite(fusion).all():
        raise AssertionError("D4 rank fusion fixture failed")
    features = router_features(len(a), 1, np.arange(12), a, b)
    if features.shape != (21,) or not np.isfinite(features).all():
        raise AssertionError("D3 feature fixture failed")
    cropped_labels = normalize_devb_labels(
        np.zeros(40_005, dtype=np.int8), crop=True, expected_length=40_000
    )
    if cropped_labels.shape != (40_000,):
        raise AssertionError("DEV-B crop label-length fixture failed")
    return {
        "status": "PASS",
        "scope": "synthetic CPU fixtures; no DEV-A labels or OOF outcome metrics",
        "p2_rank_logits_reused": True,
        "p2_stitch_shape": list(stitched.shape),
        "d4_rank_fusion": "PASS",
        "d3_feature_count": int(features.size),
        "devb_crop_label_fixture": "PASS (synthetic labels only)",
        "device": "cpu",
        "new_encode_forwards": 0,
    }


def preflight():
    require_cpu_and_cache_only()
    items, index, p2_m5 = load_dev_a()
    missing = []
    for row in items.itertuples(index=False):
        for path in (
            GRID_DIR / f"{row.name}.npz",
            P2_M5_POINTS / f"{row.name}.npy",
            P1_STORE / f"{row.name}.labels.npy",
            P1_STORE / f"{row.name}.starts.npy",
        ):
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise RuntimeError(f"Missing registered DEV-A inputs, examples: {missing[:5]}")
    probe = items.iloc[0]
    with np.load(GRID_DIR / f"{probe['name']}.npz") as grid:
        for arm in ARMS:
            if grid[arm].dtype != np.float16:
                raise RuntimeError(f"{probe['name']}:{arm} cache is not float16")
    for row in items.itertuples(index=False):
        n_windows = int(index.loc[row.name, "n_windows"])
        labels = np.load(P1_STORE / f"{row.name}.labels.npy", mmap_mode="r")
        starts = np.load(P1_STORE / f"{row.name}.starts.npy", mmap_mode="r")
        m5 = np.load(P2_M5_POINTS / f"{row.name}.npy", mmap_mode="r")
        if len(labels) != int(index.loc[row.name, "T"]) or len(m5) != len(labels):
            raise RuntimeError(f"{row.name}: P1/P2 sequence length mismatch")
        if len(starts) != n_windows or len(starts) < 1:
            raise RuntimeError(f"{row.name}: invalid window index")
    if set(p2_m5.index.astype(str)) != set(items.name.astype(str)):
        raise RuntimeError("P2 M5 OOF metrics do not cover DEV-A")
    return {
        "status": "PASS",
        "scope": "DEV-A inputs only; label-free input schema checks; no DEV-B access",
        "n_dev_a_series": len(items),
        "n_global_source_groups": int(items.group.nunique()),
        "n_p2_m5_oof_metrics": len(p2_m5),
        "n_cached_float16_grids": len(items),
        "n_p2_m5_point_arrays": len(items),
        "device": "cpu",
        "new_encode_forwards": 0,
    }


def read_label_dev_a(name: str) -> np.ndarray:
    label = np.asarray(np.load(P1_STORE / f"{name}.labels.npy"), dtype=np.int8)
    if label.ndim != 1 or not len(label) or not np.isin(label, (0, 1)).all():
        raise RuntimeError(f"Invalid DEV-A label array: {name}")
    return label


def save_npz(path: Path, values: dict[str, np.ndarray]):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)


def run_d1_and_features():
    require_cpu_and_cache_only()
    items, index, p2_m5 = load_dev_a()
    p2_metrics = pd.read_csv(P2_METRICS)
    p2_m5_meta = p2_metrics[p2_metrics.method.eq("M5")].set_index("series")
    lab_dir = POINTS / "D1_lab_readout"
    expert_dir = POINTS / "D1_p2_expert"
    d1_rows, feature_rows, provenance_rows = [], [], []

    for seq_i, row in enumerate(items.itertuples(index=False), 1):
        name = str(row.name)
        label = read_label_dev_a(name)
        idx = index.loc[name]
        length = len(label)
        if length != int(idx["T"]):
            raise RuntimeError(f"{name}: label length differs from the P1 index")
        starts = np.asarray(np.load(P1_STORE / f"{name}.starts.npy"), dtype=np.int32)
        with np.load(GRID_DIR / f"{name}.npz") as grids:
            baseline_scores, expert_scores = {}, {}
            maxima = []
            for arm in ARMS:
                cached_grid = grids[arm]
                if cached_grid.dtype != np.float16:
                    raise RuntimeError(f"{name}/{arm}: expected the shared float16 grid")
                grid32 = np.asarray(cached_grid, dtype=np.float32).reshape(len(starts), 15, 15)
                maxima.append(grid32.max(axis=1))
                # Same loaded float16 grid object is passed to lab readout.
                baseline_scores[arm] = lab.readout(cached_grid, starts, length, p2.W)
                expert_scores[arm] = expert_point_scores(cached_grid, starts, length)
            sequence_stats = p2.grid_context_stats(maxima)

        if not all(np.isfinite(v).all() for v in (*baseline_scores.values(), *expert_scores.values())):
            raise RuntimeError(f"{name}: nonfinite D1 point scores")
        save_npz(lab_dir / f"{name}.npz", baseline_scores)
        save_npz(expert_dir / f"{name}.npz", expert_scores)
        d1 = {
            "series": name,
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "event_length_half": str(p2_m5_meta.loc[name, "event_length_half"]),
            "T": length,
            "n_windows": len(starts),
        }
        for arm in ARMS:
            d1[f"lab_{arm}_VUS_PR"] = float(lab.vus_pr(baseline_scores[arm], label, sw=100))
            d1[f"expert_{arm}_VUS_PR"] = float(lab.vus_pr(expert_scores[arm], label, sw=100))
            d1[f"expert_minus_lab_{arm}_VUS_PR"] = (
                d1[f"expert_{arm}_VUS_PR"] - d1[f"lab_{arm}_VUS_PR"]
            )
        d1_rows.append(d1)

        m5_score_path = P2_M5_POINTS / f"{name}.npy"
        m5_score = np.asarray(np.load(m5_score_path, mmap_mode="r"), dtype=np.float32)
        pcwk3_score = np.asarray(baseline_scores["PCW_k3"], dtype=np.float32)
        features = router_features(length, len(starts), sequence_stats, m5_score, pcwk3_score)
        feature_row = {
            "series": name,
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "event_length_half": str(p2_m5_meta.loc[name, "event_length_half"]),
            "T": length,
            "n_windows": len(starts),
            "M5_VUS_PR_P2_OOF": float(p2_m5.loc[name, "VUS_PR"]),
            "lab_PCW_k3_VUS_PR": d1["lab_PCW_k3_VUS_PR"],
            "router_target_M5_better": int(
                float(p2_m5.loc[name, "VUS_PR"]) > d1["lab_PCW_k3_VUS_PR"]
            ),
            **{key: float(value) for key, value in zip(FEATURE_NAMES, features)},
        }
        feature_rows.append(feature_row)
        provenance_rows.append({
            "series": name,
            "grid_sha256": sha256_file(GRID_DIR / f"{name}.npz"),
            "P2_M5_OOF_point_sha256": sha256_file(m5_score_path),
            "P1_DEV_A_label_sha256": sha256_file(P1_STORE / f"{name}.labels.npy"),
        })
        if seq_i % 25 == 0 or seq_i == len(items):
            print(f"D1/features {seq_i}/{len(items)}", flush=True)

    d1_df = pd.DataFrame(d1_rows)
    features_df = pd.DataFrame(feature_rows)
    if len(d1_df) != 289 or len(features_df) != 289:
        raise RuntimeError("D1 or feature table is incomplete")
    features = features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if features.shape != (289, 21) or not np.isfinite(features).all():
        raise RuntimeError("D3 feature matrix must be finite [289,21]")
    d1_df.to_csv(RESULTS / "D1_PER_SERIES.csv", index=False)
    features_df.to_csv(RESULTS / "D3_FEATURES.csv", index=False)
    pd.DataFrame(provenance_rows).to_csv(CHECKS / "dev_a_large_input_sha256.csv", index=False)
    d1_summary = []
    for arm in ARMS:
        for subset_name in STRATA:
            subset = d1_df if subset_name == "ALL" else (
                d1_df[d1_df.stratum.eq(subset_name)]
                if subset_name in ("UCR", "MULTI", "NONUCR")
                else d1_df[
                    d1_df.stratum.eq(subset_name.rsplit("_", 1)[0])
                    & d1_df.event_length_half.eq(subset_name.rsplit("_", 1)[1])
                ]
            )
            by_group = subset.groupby("group", sort=True)[
                [f"lab_{arm}_VUS_PR", f"expert_{arm}_VUS_PR", f"expert_minus_lab_{arm}_VUS_PR"]
            ].mean()
            if len(by_group):
                d1_summary.append({
                    "expert": arm,
                    "stratum": subset_name,
                    "groups": len(by_group),
                    "lab_readout_group_mean_VUS_PR": float(by_group[f"lab_{arm}_VUS_PR"].mean()),
                    "P2_expert_group_mean_VUS_PR": float(by_group[f"expert_{arm}_VUS_PR"].mean()),
                    "expert_minus_lab_group_mean_VUS_PR": float(
                        by_group[f"expert_minus_lab_{arm}_VUS_PR"].mean()
                    ),
                })
    pd.DataFrame(d1_summary).to_csv(RESULTS / "D1_SUMMARY.csv", index=False)
    return d1_df, features_df, pd.DataFrame(d1_summary)


def build_d2(features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = features_df.copy()
    df["PCW_k3_VUS_PR"] = df.lab_PCW_k3_VUS_PR.astype(float)
    df["M5_VUS_PR"] = df.M5_VUS_PR_P2_OOF.astype(float)
    df["oracle_choice"] = np.where(df.M5_VUS_PR > df.PCW_k3_VUS_PR, "M5", "PCW_k3")
    df["oracle_VUS_PR"] = np.maximum(df.M5_VUS_PR, df.PCW_k3_VUS_PR)
    out = df[[
        "series", "group", "fold", "stratum", "event_length_half",
        "M5_VUS_PR", "PCW_k3_VUS_PR", "oracle_VUS_PR", "oracle_choice",
    ]].copy()
    out.to_csv(RESULTS / "D2_ORACLE_PER_SERIES.csv", index=False)
    summary = []
    for subset_name in STRATA:
        subset = out if subset_name == "ALL" else (
            out[out.stratum.eq(subset_name)]
            if subset_name in ("UCR", "MULTI", "NONUCR")
            else out[
                out.stratum.eq(subset_name.rsplit("_", 1)[0])
                & out.event_length_half.eq(subset_name.rsplit("_", 1)[1])
            ]
        )
        grouped = subset.groupby("group", sort=True)[
            ["M5_VUS_PR", "PCW_k3_VUS_PR", "oracle_VUS_PR"]
        ].mean()
        if not len(grouped):
            continue
        m5 = float(grouped.M5_VUS_PR.mean())
        pcw = float(grouped.PCW_k3_VUS_PR.mean())
        oracle = float(grouped.oracle_VUS_PR.mean())
        best_name, best_mean = ("M5", m5) if m5 > pcw else ("PCW_k3", pcw)
        summary.append({
            "stratum": subset_name,
            "groups": len(grouped),
            "M5_group_mean_VUS_PR": m5,
            "PCW_k3_group_mean_VUS_PR": pcw,
            "oracle_group_mean_VUS_PR": oracle,
            "best_fixed_method": best_name,
            "best_fixed_group_mean_VUS_PR": best_mean,
            "oracle_minus_M5": oracle - m5,
            "oracle_minus_PCW_k3": oracle - pcw,
            "D2_oracle_gap_over_best_fixed": oracle - best_mean,
        })
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(RESULTS / "D2_ORACLE_SUMMARY.csv", index=False)
    return out, summary_df


def fit_router_oof(features_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    feature_matrix = features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    target = features_df.router_target_M5_better.to_numpy(dtype=np.int64)
    groups = features_df.group.astype(str).to_numpy()
    folds = features_df.fold.to_numpy(dtype=np.int64)
    group_sizes = pd.Series(groups).value_counts().to_dict()
    sample_weight = np.asarray([1.0 / group_sizes[g] for g in groups], dtype=np.float64)
    probabilities = np.full(len(features_df), np.nan, dtype=np.float64)
    fold_manifests = []

    for fold in (1, 2, 3, 4, 5):
        train_mask = folds != fold
        valid_mask = folds == fold
        scaler = StandardScaler()
        x_train = scaler.fit_transform(feature_matrix[train_mask])
        x_valid = scaler.transform(feature_matrix[valid_mask])
        classifier = LogisticRegression(C=1.0, penalty="l2", class_weight="balanced")
        classifier.fit(
            x_train,
            target[train_mask],
            sample_weight=sample_weight[train_mask],
        )
        probabilities[valid_mask] = classifier.predict_proba(x_valid)[:, 1]
        fold_manifests.append({
            "fold": fold,
            "train_sequences": int(train_mask.sum()),
            "validation_sequences": int(valid_mask.sum()),
            "training_target_counts": {
                "pcw_k3_selected": int((target[train_mask] == 0).sum()),
                "m5_selected": int((target[train_mask] == 1).sum()),
            },
            "training_groups": int(pd.Series(groups[train_mask]).nunique()),
            "validation_groups": int(pd.Series(groups[valid_mask]).nunique()),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coefficient": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
            "n_iter": classifier.n_iter_.tolist(),
        })
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Router OOF probabilities incomplete")
    selected = probabilities >= 0.5
    predictions = features_df[[
        "series", "group", "fold", "stratum", "event_length_half",
        "router_target_M5_better", "M5_VUS_PR_P2_OOF", "lab_PCW_k3_VUS_PR",
    ]].copy()
    predictions["router_oof_probability_M5"] = probabilities
    predictions["router_oof_select_M5"] = selected.astype(int)
    predictions["router_oof_choice"] = np.where(selected, "M5", "PCW_k3")
    # Record sequence-level target only from DEV-A labels; it is not a feature.
    predictions.to_csv(RESULTS / "D3_ROUTER_OOF_PER_SERIES.csv", index=False)
    auc_unweighted = float(roc_auc_score(target, probabilities))
    auc_group_weighted = float(roc_auc_score(target, probabilities, sample_weight=sample_weight))
    manifest = {
        "status": "OOF_ROUTER_FIT",
        "feature_count": int(feature_matrix.shape[1]),
        "feature_names": list(FEATURE_NAMES),
        "folds": fold_manifests,
        "target_counts": {
            "pcw_k3_selected": int((target == 0).sum()),
            "m5_selected": int((target == 1).sum()),
        },
        "auc_sequence_unweighted": auc_unweighted,
        "auc_group_weighted": auc_group_weighted,
        "sample_weight": "1 / number of DEV-A sequences in global source group",
        "feature_standardization": "StandardScaler fit independently on each training fold only",
        "classifier": "sklearn LogisticRegression(penalty=l2,C=1.0,class_weight=balanced)",
        "threshold": 0.5,
        "dev_b_accessed": False,
    }
    write_json(RESULTS / "D3_ROUTER_OOF_FIT.json", manifest)
    return predictions, manifest


def load_saved_points(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as values:
        return {key: np.asarray(values[key], dtype=np.float32) for key in values.files}


def score_routed_and_fusion(features_df: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    pred_by_name = predictions.set_index("series")
    rows = []
    routed_dir = POINTS / "D3_router_R"
    fusion_dir = POINTS / "D4_rank_fusion"
    for seq_i, row in enumerate(features_df.itertuples(index=False), 1):
        name = str(row.series)
        label = read_label_dev_a(name)
        baseline = load_saved_points(POINTS / "D1_lab_readout" / f"{name}.npz")
        m5 = np.asarray(np.load(P2_M5_POINTS / f"{name}.npy", mmap_mode="r"), dtype=np.float32)
        choice = str(pred_by_name.loc[name, "router_oof_choice"])
        routed = m5 if choice == "M5" else baseline["PCW_k3"]
        fusion = fixed_rank_fusion(m5, baseline["PCW_k3"])
        if len(routed) != len(label) or len(fusion) != len(label):
            raise RuntimeError(f"{name}: route/fusion/label length mismatch")
        save_npz(routed_dir / f"{name}.npz", {"R": routed})
        save_npz(fusion_dir / f"{name}.npz", {"D4": fusion})
        rows.append({
            "series": name,
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "event_length_half": str(row.event_length_half),
            "M5_VUS_PR": float(row.M5_VUS_PR_P2_OOF),
            "PCW_k3_VUS_PR": float(row.lab_PCW_k3_VUS_PR),
            "PCW_x30_VUS_PR": float(lab.vus_pr(baseline["PCW_x30"], label, sw=100)),
            "RAW_k3_VUS_PR": float(lab.vus_pr(baseline["RAW_k3"], label, sw=100)),
            "R_VUS_PR": float(lab.vus_pr(routed, label, sw=100)),
            "D4_VUS_PR": float(lab.vus_pr(fusion, label, sw=100)),
            "router_oof_probability_M5": float(pred_by_name.loc[name, "router_oof_probability_M5"]),
            "router_oof_choice": choice,
        })
        if seq_i % 25 == 0 or seq_i == len(features_df):
            print(f"D3/D4 scoring {seq_i}/{len(features_df)}", flush=True)
    result = pd.DataFrame(rows)
    if len(result) != 289 or not np.isfinite(
        result[["M5_VUS_PR", "PCW_k3_VUS_PR", "PCW_x30_VUS_PR", "RAW_k3_VUS_PR", "R_VUS_PR", "D4_VUS_PR"]]
    ).all().all():
        raise RuntimeError("D3/D4 per-series metrics incomplete or nonfinite")
    result.to_csv(RESULTS / "D3_D4_PER_SERIES.csv", index=False)
    return result


def subset_for(df: pd.DataFrame, subset_name: str) -> pd.DataFrame:
    if subset_name == "ALL":
        return df
    if subset_name in ("UCR", "MULTI", "NONUCR"):
        return df[df.stratum.eq(subset_name)]
    stratum, half = subset_name.rsplit("_", 1)
    return df[df.stratum.eq(stratum) & df.event_length_half.eq(half)]


def paired_group_bootstrap(df: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        ("R-PCW_x30", "R_VUS_PR", "PCW_x30_VUS_PR"),
        ("R-PCW_k3", "R_VUS_PR", "PCW_k3_VUS_PR"),
        ("R-M5", "R_VUS_PR", "M5_VUS_PR"),
        ("R-RAW_k3", "R_VUS_PR", "RAW_k3_VUS_PR"),
        ("D4-PCW_x30", "D4_VUS_PR", "PCW_x30_VUS_PR"),
        ("D4-PCW_k3", "D4_VUS_PR", "PCW_k3_VUS_PR"),
        ("D4-M5", "D4_VUS_PR", "M5_VUS_PR"),
        ("D4-RAW_k3", "D4_VUS_PR", "RAW_k3_VUS_PR"),
    )
    rng = np.random.default_rng(BOOT_SEED)
    output = []
    for contrast, method_a, method_b in comparisons:
        for subset_name in STRATA:
            subset = subset_for(df, subset_name)
            group_means = subset.groupby("group", sort=True)[[method_a, method_b]].mean().dropna()
            diff = (group_means[method_a] - group_means[method_b]).to_numpy(dtype=np.float64)
            if not len(diff):
                continue
            samples = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
            boot = diff[samples].mean(axis=1)
            output.append({
                "contrast": contrast,
                "stratum": subset_name,
                "metric": "VUS_PR",
                "groups": len(diff),
                "A_mean_group": float(group_means[method_a].mean()),
                "B_mean_group": float(group_means[method_b].mean()),
                "difference": float(diff.mean()),
                "ci_low_2_5": float(np.percentile(boot, 2.5)),
                "ci_high_97_5": float(np.percentile(boot, 97.5)),
                "n_positive_groups": int((diff > 0).sum()),
                "n_negative_groups": int((diff < 0).sum()),
                "bootstrap_replicates": N_BOOT,
                "bootstrap_seed": BOOT_SEED,
            })
    result = pd.DataFrame(output)
    result.to_csv(RESULTS / "D3_D4_GROUP_BOOTSTRAP.csv", index=False)
    return result


def grouped_method_summary(df: pd.DataFrame, methods: dict[str, str]) -> pd.DataFrame:
    output = []
    for subset_name in STRATA:
        subset = subset_for(df, subset_name)
        for method_name, column in methods.items():
            groups = subset.groupby("group", sort=True)[column].mean()
            if len(groups):
                output.append({
                    "method": method_name,
                    "stratum": subset_name,
                    "groups": len(groups),
                    "mean_group_VUS_PR": float(groups.mean()),
                })
    result = pd.DataFrame(output)
    result.to_csv(RESULTS / "D3_D4_METHOD_SUMMARY.csv", index=False)
    return result


def route_selection_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset_name in STRATA:
        subset = subset_for(predictions, subset_name)
        by_group = subset.assign(selected=subset.router_oof_select_M5.astype(float)).groupby(
            "group", sort=True
        ).selected.mean()
        if len(subset):
            rows.append({
                "stratum": subset_name,
                "groups": len(by_group),
                "sequences": len(subset),
                "n_sequences_select_M5": int(subset.router_oof_select_M5.sum()),
                "sequence_fraction_select_M5": float(subset.router_oof_select_M5.mean()),
                "group_weighted_fraction_select_M5": float(by_group.mean()),
            })
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "D3_ROUTER_SELECTION_BY_STRATUM.csv", index=False)
    return result


def oracle_recovery_summary(d3d4: pd.DataFrame, d2_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset_name in STRATA:
        subset = subset_for(d3d4, subset_name)
        grouped = subset.groupby("group", sort=True)[["R_VUS_PR"]].mean()
        oracle_row = d2_summary[d2_summary.stratum.eq(subset_name)]
        if not len(grouped) or len(oracle_row) != 1:
            continue
        oracle_row = oracle_row.iloc[0]
        gap = float(oracle_row.D2_oracle_gap_over_best_fixed)
        recovered = float(grouped.R_VUS_PR.mean() - oracle_row.best_fixed_group_mean_VUS_PR)
        rows.append({
            "stratum": subset_name,
            "groups": len(grouped),
            "best_fixed_method": oracle_row.best_fixed_method,
            "best_fixed_group_mean_VUS_PR": float(oracle_row.best_fixed_group_mean_VUS_PR),
            "D2_oracle_group_mean_VUS_PR": float(oracle_row.oracle_group_mean_VUS_PR),
            "D2_oracle_gap_over_best_fixed": gap,
            "D3_R_group_mean_VUS_PR": float(grouped.R_VUS_PR.mean()),
            "D3_R_gain_over_best_fixed": recovered,
            "D2_oracle_gap_recovery_fraction": recovered / gap if gap > 1e-12 else math.nan,
        })
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "D3_ORACLE_GAP_RECOVERY.csv", index=False)
    return result


def decide_d3_screen(bootstrap: pd.DataFrame) -> dict:
    primary = bootstrap[
        bootstrap.contrast.eq("R-PCW_x30")
        & bootstrap.stratum.eq("ALL")
        & bootstrap.metric.eq("VUS_PR")
    ]
    guards = bootstrap[
        bootstrap.contrast.eq("R-PCW_x30")
        & bootstrap.stratum.isin(("UCR", "MULTI", "NONUCR"))
        & bootstrap.metric.eq("VUS_PR")
    ]
    if len(primary) != 1 or len(guards) != 3:
        raise RuntimeError("Missing D3 primary contrast or stratum guards")
    p = primary.iloc[0]
    passed = (
        float(p.difference) >= 0.03
        and float(p.ci_low_2_5) > 0
        and bool((guards.difference >= -0.05).all())
    )
    result = {
        "status": "PASS_DEV_A_SCREEN" if passed else "STOP_AFTER_DEV_A",
        "primary_contrast": "R-PCW_x30",
        "primary_VUS_PR_difference": float(p.difference),
        "primary_95pct_CI": [float(p.ci_low_2_5), float(p.ci_high_97_5)],
        "stratum_point_differences": {
            str(r.stratum): float(r.difference) for r in guards.itertuples(index=False)
        },
        "all_stratum_point_differences_at_least_minus_0_05": bool(
            (guards.difference >= -0.05).all()
        ),
        "devb_authorized": passed,
        "criterion_source": "PREREG_S5_P3.md §D3 DEV-A filter",
        "dev_b_labels_read": False,
        "dev_b_training_or_scoring_run": False,
    }
    write_json(RESULTS / "decision.json", result)
    return result


def artifact_manifests(items: pd.DataFrame):
    large_files = sorted(p for p in POINTS.rglob("*") if p.is_file())
    manifest_path = RESULTS / "large_artifacts_sha256.txt"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w") as handle:
        for path in large_files:
            handle.write(f"{sha256_file(path)}  {path.relative_to(ROOT)}\n")
    summary = {}
    for path in large_files:
        rel = path.relative_to(ROOT).as_posix()
        first = rel.split("/", 2)[1] if "/" in rel else rel
        info = summary.setdefault(first, {"files": 0, "bytes": 0})
        info["files"] += 1
        info["bytes"] += path.stat().st_size
    return summary, manifest_path


def fit_final_router_dev_a() -> dict:
    """Fit the preregistered final router on all DEV-A, only after D3 passes."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    require_devb_gate()
    features_df = pd.read_csv(RESULTS / "D3_FEATURES.csv")
    x = features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y = features_df.router_target_M5_better.to_numpy(dtype=np.int64)
    groups = features_df.group.astype(str).to_numpy()
    group_sizes = pd.Series(groups).value_counts().to_dict()
    weights = np.asarray([1.0 / group_sizes[group] for group in groups], dtype=np.float64)
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(C=1.0, penalty="l2", class_weight="balanced")
    classifier.fit(scaler.transform(x), y, sample_weight=weights)
    result = {
        "feature_names": list(FEATURE_NAMES),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficient": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "n_iter": classifier.n_iter_.tolist(),
        "n_dev_a_sequences": len(features_df),
        "n_dev_a_groups": int(features_df.group.nunique()),
        "training_sample_weight": "1 / number of DEV-A sequences in global source group",
        "classifier": "sklearn LogisticRegression(penalty=l2,C=1.0,class_weight=balanced)",
        "threshold": 0.5,
        "fit_scope": "all DEV-A only",
    }
    write_json(RESULTS / "router_final_dev_a.json", result)
    result["sha256"] = sha256_file(RESULTS / "router_final_dev_a.json")
    return result


def train_devb_m5():
    """The single permitted DEV-B-stage model fit: P2-config M5 on all DEV-A."""
    require_devb_gate()
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Full-DEV-A M5 fit requires the registered shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("Encoder weights must remain unavailable; new encodes are forbidden")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    marker = RESULTS / "devb_m5_training_started.json"
    checkpoint_path = CHECKPOINTS / "M5_DEV-A_all.pt"
    if marker.exists() or checkpoint_path.exists():
        raise RuntimeError("The one-time full-DEV-A M5 fit has already started or completed")
    code_sha = sha256_file(Path(__file__))
    write_json(marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scoring_code_sha256": code_sha,
        "purpose": "the only full-DEV-A M5 fit for the conditional DEV-B validation",
    })
    router = fit_final_router_dev_a()
    items, _, _ = load_dev_a()
    model, info = p2.train_model(
        items, fold=None, model_name="M5", epochs=10, purpose="S5_P3_devb_full_fit_M5"
    )
    torch.save({"state_dict": model.cpu().state_dict(), "training": info}, checkpoint_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    frozen = {
        "status": "M5_AND_ROUTER_FROZEN_BEFORE_DEV_B_LABEL_ACCESS",
        "pre_dev_b_code_correction": (
            "Crop DEV-B labels to 40000 points for E21 crop=true series and verify "
            "label length against label-free sequence metadata; discovered in static "
            "review before D1-D4 results and applied before any DEV-B label access."
        ),
        "dev_a_decision_sha256": sha256_file(RESULTS / "decision.json"),
        "scoring_code_path": str(Path(__file__)),
        "scoring_code_sha256": code_sha,
        "p2_training_code_sha256": sha256_file(P2_CODE),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "router_path": str(RESULTS / "router_final_dev_a.json"),
        "router_sha256": router["sha256"],
        "training_summary": info,
        "dev_b_labels_read": False,
    }
    write_json(RESULTS / "devb_frozen_model.json", frozen)
    write_json(RESULTS / "train_devb_M5.json", info)
    p2.LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with p2.LEDGER.open("a") as ledger:
        ledger.write(json.dumps({
                "agent": "S5_P3",
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "purpose": "devb_full_fit_M5",
                "n_forward": 0,
                "gpu_seconds": round(float(info["training_gpu_seconds"]), 3),
                "training_gpu_seconds": round(float(info["training_gpu_seconds"]), 3),
                "device": "cuda",
                "code_sha256": code_sha[:16],
                "inputs_sha256": sha256_file(P2_ROOT / "inputs/e20_list.csv")[:16],
                "status": "ok",
                "model": "M5",
                "epochs": 10,
                "training_steps": int(info["steps"]),
                "training_units": int(info["sampling_units"]),
                "data_draws": int(info["data_draws"]),
                "trainable_params": int(info["trainable_params"]),
                "checkpoint_sha256": checkpoint_sha,
                "new_encode_forwards": 0,
        }, sort_keys=True) + "\n")
    print(json.dumps(frozen, indent=2), flush=True)


def devb_label_free_metadata() -> pd.DataFrame:
    """Select split identity and the explicit label-free manifest columns only."""
    e21 = pd.read_csv(
        P2_ROOT / "inputs/e21_list.csv",
        usecols=["name", "group", "stratum", "crop", "split"],
    )
    items = e21[e21.split.eq("DEV-B")].copy()
    if len(items) != 234 or items.name.nunique() != 234:
        raise RuntimeError(f"Expected 234 DEV-B rows from the registered E21 list, got {len(items)}")
    metadata = pd.read_csv(
        P2_ROOT / "inputs/devb_label_free_metadata.csv",
        usecols=["id", "T", "train_end"],
    )
    metadata["name"] = metadata.id.astype(str).str.removeprefix("TSBADU::")
    items = items.merge(metadata[["name", "T", "train_end"]], on="name", validate="one_to_one")
    if len(items) != 234 or items[["T", "train_end"]].isna().any().any():
        raise RuntimeError("Incomplete label-free DEV-B metadata")
    items["T"] = items["T"].astype(int)
    items["train_end"] = items.train_end.astype(int)
    items["crop"] = items.crop.astype(bool)
    if not set(items.stratum).issubset({"UCR", "MULTI", "NONUCR"}):
        raise RuntimeError("Unexpected DEV-B stratum")
    return items


def p1_rank_novelty_features(grids: dict, n_windows: int) -> np.ndarray:
    """P1/P2-compatible rank01 eight novelty inputs, without labels."""
    from scipy.stats import rankdata

    values = []
    for arm in ARMS:
        grid = np.asarray(grids[arm], dtype=np.float32).reshape(n_windows, 15, 15)
        values.extend((grid.mean(axis=1), grid.max(axis=1)))
    ranked = []
    for feature in values:
        flat = feature.reshape(-1)
        if flat.size <= 1:
            ranked.append(np.zeros_like(feature, dtype=np.float16))
        else:
            ranks = rankdata(flat, method="average")
            ranked.append(((ranks - 1.0) / (flat.size - 1.0)).reshape(feature.shape).astype(np.float16))
    return np.stack(ranked, axis=-1).astype(np.float16)


def prepare_devb_label_free():
    """Cache-only DEV-B prep; this function never opens the Label column."""
    require_devb_gate()
    frozen_path = RESULTS / "devb_frozen_model.json"
    if not frozen_path.is_file():
        raise RuntimeError("Freeze the full-DEV-A M5 and router before DEV-B preparation")
    frozen = json.loads(frozen_path.read_text())
    if sha256_file(Path(__file__)) != frozen["scoring_code_sha256"]:
        raise RuntimeError("Scoring code changed after the model/router freeze")
    if sha256_file(frozen["checkpoint_path"]) != frozen["checkpoint_sha256"]:
        raise RuntimeError("Frozen full-DEV-A M5 checkpoint hash mismatch")
    if sha256_file(frozen["router_path"]) != frozen["router_sha256"]:
        raise RuntimeError("Frozen DEV-A router hash mismatch")
    if os.environ.get("S4LAB_DEVICE") != "cpu" or os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("DEV-B feature preparation must be cache-only CPU work")
    STORE.mkdir(parents=True, exist_ok=True)
    split_dir = STORE / "DEV-B"
    split_dir.mkdir(parents=True, exist_ok=True)
    index_path = split_dir / "sequence_index.csv"
    if index_path.exists() or (RESULTS / "devb_label_free_prepare.json").exists():
        raise RuntimeError("DEV-B label-free preparation has already started; refusing a rerun")

    items = devb_label_free_metadata()
    rows = []
    token_cache_sha = {}
    grid_sha = {}
    for i, row in enumerate(items.itertuples(index=False), 1):
        name = str(row.name)
        raw = p2.read_series_values_only(name, bool(row.crop))
        if len(raw) != (min(int(row.T), 40000) if row.crop else int(row.T)):
            raise RuntimeError(f"{name}: raw Data length differs from label-free metadata")
        normalized = lab.own(raw)
        images, starts = lab.render(normalized, W=p2.W, S=p2.STRIDE, px=240)
        token_cache_path = lab.CACHE / f"tok_{lab._sha(images)[:24]}_12.npz"
        if not token_cache_path.is_file():
            raise RuntimeError(f"Token cache miss; encoding is forbidden: {name}")
        tokens = lab.tokens(images, layers=(12,), tag="S5_P3_DEV_B_CACHE_ONLY")[12]
        if tokens.shape != (len(starts), 225, 896):
            raise RuntimeError(f"{name}: invalid cached token shape {tokens.shape}")
        mean = np.asarray(tokens, dtype=np.float32).reshape(-1, 15, 15, 896).mean(axis=1).astype(np.float16)
        np.save(split_dir / f"{name}.mean.npy", mean, allow_pickle=False)
        grid_path = GRID_DIR / f"{name}.npz"
        if not grid_path.is_file():
            raise RuntimeError(f"Missing cached float16 E21 grid: {name}")
        with np.load(grid_path) as grids:
            for arm in ARMS:
                if grids[arm].dtype != np.float16:
                    raise RuntimeError(f"{name}/{arm}: expected shared float16 grid")
            maxima, experts = [], []
            for arm in ARMS:
                grid = np.asarray(grids[arm], dtype=np.float32).reshape(len(starts), 15, 15)
                maximum = grid.max(axis=1)
                maxima.append(maximum)
                experts.append(p2.rank_logits_per_column(maximum))
            expert_array = np.stack(experts, axis=-1).astype(np.float16)
            context = p2.grid_context_stats(maxima)
            novelty = p1_rank_novelty_features(grids, len(starts))
            grid_sha[name] = sha256_file(grid_path)
        np.save(split_dir / f"{name}.experts.npy", expert_array, allow_pickle=False)
        np.save(split_dir / f"{name}.context.npy", context, allow_pickle=False)
        np.save(split_dir / f"{name}.novelty.npy", novelty, allow_pickle=False)
        np.save(split_dir / f"{name}.starts.npy", starts.astype(np.int32), allow_pickle=False)
        token_cache_sha[name] = sha256_file(token_cache_path)
        rows.append({
            "series": name,
            "group": str(row.group),
            "stratum": str(row.stratum),
            "crop": bool(row.crop),
            "T": len(raw),
            "train_end": min(int(row.train_end), len(raw)),
            "n_windows": len(starts),
            "token_cache_sha256": token_cache_sha[name],
            "grid_sha256": grid_sha[name],
        })
        if i % 25 == 0 or i == len(items):
            print(f"DEV-B label-free cache prep {i}/{len(items)}", flush=True)
    sequence_index = pd.DataFrame(rows)
    sequence_index.to_csv(index_path, index=False)
    prep = {
        "status": "PASS_LABEL_FREE_ONLY",
        "n_series": len(sequence_index),
        "n_groups": int(sequence_index.group.nunique()),
        "manifest_columns_selected": ["id", "T", "train_end"],
        "E21_columns_selected": ["name", "group", "stratum", "crop", "split"],
        "raw_series_column_selected": "Data",
        "label_columns_selected": [],
        "new_encode_forwards": 0,
        "device": "cpu",
        "frozen_scoring_code_sha256": frozen["scoring_code_sha256"],
        "token_cache_sha256_by_series": token_cache_sha,
        "grid_sha256_by_series": grid_sha,
    }
    write_json(RESULTS / "devb_label_free_prepare.json", prep)
    print(json.dumps({
        "status": prep["status"],
        "n_series": prep["n_series"],
        "n_groups": prep["n_groups"],
        "new_encode_forwards": 0,
        "labels_read": False,
    }, indent=2), flush=True)


def score_one_m5_cuda(model, row, store) -> np.ndarray:
    name = str(row.series)
    mean = np.load(STORE / "DEV-B" / f"{name}.mean.npy", mmap_mode="r")
    novelty = np.load(STORE / "DEV-B" / f"{name}.novelty.npy", mmap_mode="r")
    experts = np.load(STORE / "DEV-B" / f"{name}.experts.npy", mmap_mode="r")
    stats = np.load(STORE / "DEV-B" / f"{name}.context.npy")
    context = p2.refresh_context_means(model, [name], store, "cuda", split="DEV-B")
    columns = []
    with torch.no_grad():
        for start in range(0, len(mean), 128):
            stop = min(len(mean), start + 128)
            xb = torch.from_numpy(np.asarray(mean[start:stop], dtype=np.float32)).cuda()
            nb = torch.from_numpy(np.asarray(novelty[start:stop], dtype=np.float32)).cuda()
            eb = torch.from_numpy(np.asarray(experts[start:stop], dtype=np.float32)).cuda()
            sb = torch.from_numpy(np.repeat(stats[None, :], stop - start, axis=0)).cuda()
            hb = torch.from_numpy(np.repeat(context[name][None, :], stop - start, axis=0)).cuda()
            logits = model(xb, nb, eb, sb, hb)
            columns.append(torch.sigmoid(logits).float().cpu().numpy())
    col = np.concatenate(columns, axis=0)
    starts = np.load(STORE / "DEV-B" / f"{name}.starts.npy")
    return stitch_p2_columns(col, starts, int(row.T))


def score_devb_frozen():
    require_devb_gate()
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Frozen DEV-B M5 scoring requires the shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("Encoder weights must remain unavailable during DEV-B scoring")
    frozen_path = RESULTS / "devb_frozen_model.json"
    prep_path = RESULTS / "devb_label_free_prepare.json"
    if not frozen_path.is_file() or not prep_path.is_file():
        raise RuntimeError("Freeze models and prepare label-free inputs before scoring")
    frozen = json.loads(frozen_path.read_text())
    prep = json.loads(prep_path.read_text())
    if prep.get("status") != "PASS_LABEL_FREE_ONLY" or prep.get("label_columns_selected") != []:
        raise RuntimeError("DEV-B preparation is not verified label-free")
    if sha256_file(Path(__file__)) != frozen["scoring_code_sha256"]:
        raise RuntimeError("DEV-B scoring code differs from frozen script")
    if sha256_file(frozen["checkpoint_path"]) != frozen["checkpoint_sha256"]:
        raise RuntimeError("Frozen M5 checkpoint hash mismatch")
    if sha256_file(frozen["router_path"]) != frozen["router_sha256"]:
        raise RuntimeError("Frozen router hash mismatch")
    start_marker = RESULTS / "devb_scoring_started.json"
    freeze_path = RESULTS / "devb_scores_frozen.json"
    if start_marker.exists() or freeze_path.exists():
        raise RuntimeError("One-time DEV-B scoring has already started or completed")
    write_json(start_marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": sha256_file(Path(__file__)),
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "router_sha256": frozen["router_sha256"],
        "labels_read": False,
    })

    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.cuda.synchronize()
    started = time.perf_counter()
    checkpoint = torch.load(frozen["checkpoint_path"], map_location="cpu", weights_only=False)
    model = p2.EGRModel("M5")
    model.load_state_dict(checkpoint["state_dict"])
    model = model.cuda().eval()
    # Point P2's generic cache accessor at this P3-only DEV-B cache for the
    # existing sequence-context helper; do not write into S5_P2.
    prior_store = p2.STORE
    p2.STORE = STORE
    store = p2.ArrayStore()
    router = json.loads(Path(frozen["router_path"]).read_text())
    scale_mean = np.asarray(router["scaler_mean"], dtype=np.float64)
    scale = np.asarray(router["scaler_scale"], dtype=np.float64)
    coef = np.asarray(router["coefficient"], dtype=np.float64)
    intercept = float(router["intercept"])
    if any(x.shape != (21,) for x in (scale_mean, scale, coef)):
        raise RuntimeError("Frozen final router has an invalid shape")
    index = pd.read_csv(STORE / "DEV-B/sequence_index.csv")
    rows = []
    devb_r_dir = POINTS / "DEV-B_R"
    devb_pcwx_dir = POINTS / "DEV-B_PCW_x30"
    devb_m5_dir = POINTS / "DEV-B_M5"
    devb_pcwk_dir = POINTS / "DEV-B_PCW_k3"
    for i, row in enumerate(index.itertuples(index=False), 1):
        name = str(row.series)
        grid_path = GRID_DIR / f"{name}.npz"
        with np.load(grid_path) as grids:
            stats_list = []
            pcwk = lab.readout(grids["PCW_k3"], np.load(STORE / "DEV-B" / f"{name}.starts.npy"),
                               int(row.T), p2.W)
            pcwx = lab.readout(grids["PCW_x30"], np.load(STORE / "DEV-B" / f"{name}.starts.npy"),
                               int(row.T), p2.W)
            maxima = [
                np.asarray(grids[arm], dtype=np.float32).reshape(int(row.n_windows), 15, 15).max(axis=1)
                for arm in ARMS
            ]
            stats_list = p2.grid_context_stats(maxima)
        m5 = score_one_m5_cuda(model, row, store)
        x = router_features(int(row.T), int(row.n_windows), stats_list, m5, pcwk)
        logit = float(np.dot((x - scale_mean) / scale, coef) + intercept)
        probability = float(1.0 / (1.0 + math.exp(-max(min(logit, 709.0), -709.0))))
        chosen = "M5" if probability >= 0.5 else "PCW_k3"
        routed = m5 if chosen == "M5" else pcwk
        for directory, key, values in (
            (devb_r_dir, "R", routed),
            (devb_pcwx_dir, "PCW_x30", pcwx),
            (devb_m5_dir, "M5", m5),
            (devb_pcwk_dir, "PCW_k3", pcwk),
        ):
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / f"{name}.npy", np.asarray(values, dtype=np.float32), allow_pickle=False)
        rows.append({
            "series": name,
            "group": str(row.group),
            "stratum": str(row.stratum),
            "T": int(row.T),
            "n_windows": int(row.n_windows),
            "router_probability_M5": probability,
            "router_choice": chosen,
        })
        if i % 25 == 0 or i == len(index):
            print(f"frozen DEV-B scoring {i}/{len(index)}", flush=True)
    p2.STORE = prior_store
    torch.cuda.synchronize()
    score_seconds = time.perf_counter() - started
    score_frame = pd.DataFrame(rows)
    if len(score_frame) != 234 or score_frame.series.nunique() != 234:
        raise RuntimeError("Frozen DEV-B score set is incomplete")
    score_csv = RESULTS / "DEV_B_UNLABELED_SCORES.csv"
    score_frame.to_csv(score_csv, index=False)
    score_files = sorted(
        path for directory in (devb_r_dir, devb_pcwx_dir, devb_m5_dir, devb_pcwk_dir)
        for path in directory.glob("*.npy")
    )
    if len(score_files) != 4 * 234:
        raise RuntimeError(f"Expected 936 frozen DEV-B score arrays; got {len(score_files)}")
    checksum_file = RESULTS / "DEV_B_SCORES_SHA256.txt"
    with checksum_file.open("w") as handle:
        for path in score_files:
            handle.write(f"{sha256_file(path)}  {path.relative_to(ROOT)}\n")
    checksum_file_sha = sha256_file(checksum_file)
    frozen_scores = {
        "status": "DEV_B_SCORES_FROZEN_BEFORE_LABEL_ACCESS",
        "n_series": len(score_frame),
        "scoring_code_sha256": sha256_file(Path(__file__)),
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "router_sha256": frozen["router_sha256"],
        "unlabeled_score_csv_sha256": sha256_file(score_csv),
        "score_array_checksum_manifest": str(checksum_file),
        "score_array_checksum_manifest_sha256": checksum_file_sha,
        "score_array_count": len(score_files),
        "score_gpu_seconds": score_seconds,
        "new_encode_forwards": 0,
        "labels_read": False,
    }
    write_json(freeze_path, frozen_scores)
    with p2.LEDGER.open("a") as ledger:
        ledger.write(json.dumps({
            "agent": "S5_P3",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "purpose": "devb_frozen_M5_router_scoring",
            "n_forward": 0,
            "gpu_seconds": round(score_seconds, 3),
            "device": "cuda",
            "code_sha256": frozen_scores["scoring_code_sha256"][:16],
            "inputs_sha256": frozen_scores["checkpoint_sha256"][:16],
            "status": "ok",
            "model": "M5+frozen_router",
            "scored_series": 234,
            "scoring_batches": int(sum(math.ceil(int(x) / 128) for x in index.n_windows)),
            "new_encode_forwards": 0,
        }, sort_keys=True) + "\n")
    print(json.dumps(frozen_scores, indent=2), flush=True)


def normalize_devb_labels(
    labels: np.ndarray, *, crop: bool = False, expected_length: int | None = None
) -> np.ndarray:
    """Apply the P2/P1 crop contract and validate against label-free metadata."""
    labels = np.asarray(labels, dtype=np.int8)
    if crop:
        labels = labels[:40000]
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise RuntimeError("Invalid DEV-B label array")
    if expected_length is not None and len(labels) != int(expected_length):
        raise RuntimeError("DEV-B label length differs from label-free metadata")
    return labels


def read_devb_labels_after_freeze(
    name: str, *, crop: bool = False, expected_length: int | None = None
) -> np.ndarray:
    """This is the only P3 function that opens DEV-B's Label column."""
    labels = pd.read_csv(lab.DATA / f"{name}.csv", usecols=["Label"])["Label"].to_numpy(dtype=np.int8)
    return normalize_devb_labels(labels, crop=crop, expected_length=expected_length)


def evaluate_devb_after_freeze():
    require_devb_gate()
    frozen_scores_path = RESULTS / "devb_scores_frozen.json"
    if not frozen_scores_path.is_file():
        raise RuntimeError("DEV-B point scores are not frozen; labels remain forbidden")
    frozen = json.loads(frozen_scores_path.read_text())
    if frozen.get("status") != "DEV_B_SCORES_FROZEN_BEFORE_LABEL_ACCESS":
        raise RuntimeError("Invalid DEV-B score-freeze status")
    if frozen.get("labels_read") is not False or frozen.get("new_encode_forwards") != 0:
        raise RuntimeError("DEV-B score-freeze policy checks failed")
    if sha256_file(Path(__file__)) != frozen["scoring_code_sha256"]:
        raise RuntimeError("DEV-B evaluation code differs from the frozen scoring script")
    checksum_file = Path(frozen["score_array_checksum_manifest"])
    if sha256_file(checksum_file) != frozen["score_array_checksum_manifest_sha256"]:
        raise RuntimeError("DEV-B score checksum manifest changed after freeze")
    for line in checksum_file.read_text().splitlines():
        digest, rel = line.split(None, 1)
        path = ROOT / rel.strip()
        if sha256_file(path) != digest:
            raise RuntimeError(f"Frozen DEV-B score changed: {rel}")
    start_marker = RESULTS / "devb_label_evaluation_started.json"
    if start_marker.exists() or (RESULTS / "DEV_B_GROUP_BOOTSTRAP.csv").exists():
        raise RuntimeError("DEV-B label evaluation has already started; refusing a second look")
    write_json(start_marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "score_freeze_manifest_sha256": sha256_file(frozen_scores_path),
        "scoring_code_sha256": frozen["scoring_code_sha256"],
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "router_sha256": frozen["router_sha256"],
    })
    index = pd.read_csv(STORE / "DEV-B/sequence_index.csv")
    score_dirs = {
        "R": POINTS / "DEV-B_R",
        "PCW_x30": POINTS / "DEV-B_PCW_x30",
    }
    rows = []
    for i, row in enumerate(index.itertuples(index=False), 1):
        label = read_devb_labels_after_freeze(
            str(row.series), crop=bool(row.crop), expected_length=int(row.T)
        )
        score_r = np.load(score_dirs["R"] / f"{row.series}.npy")
        score_x = np.load(score_dirs["PCW_x30"] / f"{row.series}.npy")
        if len(label) != len(score_r) or len(label) != len(score_x):
            raise RuntimeError(f"{row.series}: frozen score and DEV-B label lengths differ")
        rows.append({
            "series": str(row.series),
            "group": str(row.group),
            "stratum": str(row.stratum),
            "event_length_half": "NA",
            "R_VUS_PR": float(lab.vus_pr(score_r, label, sw=100)),
            "PCW_x30_VUS_PR": float(lab.vus_pr(score_x, label, sw=100)),
        })
        if i % 25 == 0 or i == len(index):
            print(f"DEV-B label evaluation {i}/{len(index)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "DEV_B_PER_SERIES_METRICS.csv", index=False)
    rng = np.random.default_rng(BOOT_SEED)
    output = []
    for exclusion, data in (
        ("ALL_DEV_B", df),
        ("EXCLUDE_PROTO4", df[~df.group.isin(PROTO_DEVB_GROUPS)]),
    ):
        for stratum in ("ALL", "UCR", "MULTI", "NONUCR"):
            subset = data if stratum == "ALL" else data[data.stratum.eq(stratum)]
            grouped = subset.groupby("group", sort=True)[["R_VUS_PR", "PCW_x30_VUS_PR"]].mean().dropna()
            diff = (grouped.R_VUS_PR - grouped.PCW_x30_VUS_PR).to_numpy(dtype=np.float64)
            if not len(diff):
                continue
            boot = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
            output.append({
                "scope": exclusion,
                "stratum": stratum,
                "groups": len(diff),
                "R_mean_group_VUS_PR": float(grouped.R_VUS_PR.mean()),
                "PCW_x30_mean_group_VUS_PR": float(grouped.PCW_x30_VUS_PR.mean()),
                "difference": float(diff.mean()),
                "ci_low_2_5": float(np.percentile(boot, 2.5)),
                "ci_high_97_5": float(np.percentile(boot, 97.5)),
                "bootstrap_replicates": N_BOOT,
                "bootstrap_seed": BOOT_SEED,
            })
    boot_df = pd.DataFrame(output)
    boot_df.to_csv(RESULTS / "DEV_B_GROUP_BOOTSTRAP.csv", index=False)
    main = boot_df[(boot_df.scope.eq("ALL_DEV_B")) & boot_df.stratum.eq("ALL")]
    guards = boot_df[
        boot_df.scope.eq("ALL_DEV_B") & boot_df.stratum.isin(("UCR", "MULTI", "NONUCR"))
    ]
    passed = (
        len(main) == 1 and float(main.iloc[0].ci_low_2_5) > 0
        and len(guards) == 3 and bool((guards.difference >= -0.05).all())
    )
    result = {
        "status": "DEV_B_PASS" if passed else "DEV_B_FAIL",
        "primary_contrast": "R-PCW_x30",
        "primary_difference": float(main.iloc[0].difference),
        "primary_95pct_CI": [float(main.iloc[0].ci_low_2_5), float(main.iloc[0].ci_high_97_5)],
        "stratum_point_differences": {
            str(r.stratum): float(r.difference) for r in guards.itertuples(index=False)
        },
        "proto_groups_excluded_sensitivity_reported": sorted(PROTO_DEVB_GROUPS),
        "score_freeze_manifest_sha256": sha256_file(frozen_scores_path),
        "labels_read_after_freeze": True,
        "new_encode_forwards": 0,
    }
    write_json(RESULTS / "devb_decision.json", result)
    print(json.dumps(result, indent=2), flush=True)


def run_all_dev_a():
    cpu_checks = run_synthetic_checks()
    write_json(CHECKS / "unit_checks.json", cpu_checks)
    input_check = preflight()
    write_json(CHECKS / "input_preflight.json", input_check)
    d1, features, d1_summary = run_d1_and_features()
    d2, d2_summary = build_d2(features)
    predictions, router_fit = fit_router_oof(features)
    selection = route_selection_summary(predictions)
    d3d4 = score_routed_and_fusion(features, predictions)
    bootstrap = paired_group_bootstrap(d3d4)
    method_summary = grouped_method_summary(
        d3d4,
        {
            "M5": "M5_VUS_PR",
            "PCW_k3": "PCW_k3_VUS_PR",
            "PCW_x30": "PCW_x30_VUS_PR",
            "RAW_k3": "RAW_k3_VUS_PR",
            "R": "R_VUS_PR",
            "D4_rank_fusion": "D4_VUS_PR",
        },
    )
    recovery = oracle_recovery_summary(d3d4, d2_summary)
    decision = decide_d3_screen(bootstrap)
    metrics = P2_METRICS
    provenance = {
        "prereg_commit": P3_PREREG_COMMIT,
        "prereg_sha256": P3_PREREG_SHA256,
        "p3_code_sha256": sha256_file(Path(__file__)),
        "p2_code_sha256": sha256_file(P2_CODE),
        "p2_code_expected_sha256": EXPECTED_P2_SHA256,
        "p2_m5_metrics_sha256": sha256_file(metrics),
        "p2_fold_map_sha256": sha256_file(P2_ROOT / "inputs/dev_a_kfold_groups_v1.csv"),
        "p2_dev_a_event_metadata_sha256": sha256_file(P2_ROOT / "inputs/dev_a_event_lengths.csv"),
        "p2_e20_list_sha256": sha256_file(P2_ROOT / "inputs/e20_list.csv"),
        "p2_event_length_split_sha256": sha256_file(P2_ROOT / "results/event_length_split.json"),
        "p1_sequence_index_sha256": sha256_file(P1_STORE / "sequence_index.csv"),
        "lab_source_sha256": sha256_file(S4_CODE / "lab.py"),
        "dev_a_per_series_large_input_sha256_csv": "checks/dev_a_large_input_sha256.csv",
        "d1_points_root": str(POINTS / "D1_p2_expert"),
        "lab_readout_points_root": str(POINTS / "D1_lab_readout"),
        "d3_router_points_root": str(POINTS / "D3_router_R"),
        "d4_fusion_points_root": str(POINTS / "D4_rank_fusion"),
        "dev_b_labels_read": False,
        "dev_b_training_or_scoring_run": False,
    }
    write_json(CHECKS / "input_provenance.json", provenance)
    artifact_summary, checksum_path = artifact_manifests(p2.items_and_folds())
    final = {
        "status": "PASS_D1_D4_DEV_A_COMPLETE",
        "scope": "D1-D4 DEV-A only; no DEV-B labels, training, or scoring",
        "decision": decision,
        "D1": {
            "series": len(d1),
            "summary_rows": len(d1_summary),
            "PCW_k3_expert_minus_lab_UCR_group_mean": float(
                d1_summary[
                    d1_summary.expert.eq("PCW_k3") & d1_summary.stratum.eq("UCR")
                ].expert_minus_lab_group_mean_VUS_PR.iloc[0]
            ),
            "interpretation_threshold": -0.05,
            "interpretation": (
                "P2 expert transform loses at least 0.05 UCR VUS-PR"
                if float(d1_summary[
                    d1_summary.expert.eq("PCW_k3") & d1_summary.stratum.eq("UCR")
                ].expert_minus_lab_group_mean_VUS_PR.iloc[0]) <= -0.05
                else "P2 expert transform does not lose at least 0.05 UCR VUS-PR"
            ),
        },
        "D2": {"series": len(d2), "summary_rows": len(d2_summary)},
        "D3": {
            "router_oof_auc_sequence_unweighted": router_fit["auc_sequence_unweighted"],
            "router_oof_auc_group_weighted": router_fit["auc_group_weighted"],
            "feature_count": router_fit["feature_count"],
            "selection_summary_rows": len(selection),
            "oracle_gap_recovery_rows": len(recovery),
        },
        "D4": {"series": len(d3d4)},
        "group_bootstrap": {"replicates": N_BOOT, "seed": BOOT_SEED},
        "large_artifacts_remote": {
            "root": str(ROOT / "points"),
            "sha256_manifest": str(checksum_path),
            "by_subdirectory": artifact_summary,
        },
        "new_encode_forwards": 0,
        "cpu_only": True,
    }
    write_json(CHECKS / "final_integrity.json", final)
    print(json.dumps(final, indent=2), flush=True)
    return final


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "checks", "preflight", "run",
            "train-devb-m5", "prepare-devb", "score-devb", "evaluate-devb",
        ),
    )
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKS.mkdir(parents=True, exist_ok=True)
    POINTS.mkdir(parents=True, exist_ok=True)
    if args.command in ("checks", "preflight", "run"):
        require_cpu_and_cache_only()
    elif args.command in ("train-devb-m5", "score-devb"):
        require_devb_gate()
    elif args.command in ("prepare-devb", "evaluate-devb"):
        require_devb_gate()
        if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
            raise RuntimeError("Encoder weights must remain unavailable")
    if args.command == "checks":
        print(json.dumps(run_synthetic_checks(), indent=2), flush=True)
    elif args.command == "preflight":
        result = preflight()
        write_json(CHECKS / "input_preflight.json", result)
        print(json.dumps(result, indent=2), flush=True)
    elif args.command == "run":
        run_all_dev_a()
    elif args.command == "train-devb-m5":
        train_devb_m5()
    elif args.command == "prepare-devb":
        prepare_devb_label_free()
    elif args.command == "score-devb":
        score_devb_frozen()
    else:
        evaluate_devb_after_freeze()


if __name__ == "__main__":
    main()
