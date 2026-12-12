#!/usr/bin/env python3
"""Reproducible S5-P1 training/evaluation pipeline; run on kuo only.

Modes are deliberately separated so the registered checks complete before any
OOF metrics can be produced or viewed:
  checks -> prepare -> smoke -> train (one fold/model per invocation) -> evaluate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path.home() / "core2612/S5_P1"
CODE = Path.home() / "core2612/S4_MAIN/lab_remote/code"
INPUTS = ROOT / "inputs"
STORE = ROOT / "store"
POINTS = ROOT / "points"
CHECKS = ROOT / "checks"
RESULTS = ROOT / "results"
FOLD_CSV = INPUTS / "dev_a_kfold_groups_v1.csv"
EVENT_CSV = INPUTS / "dev_a_event_lengths.csv"
LIST_CSV = CODE / "e20_list.csv"
GRID_DIR = CODE / "e21a_out/grids"
ROWS_DIR = CODE / "e21a_out/rows"
LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
W, STRIDE, COL_POINTS = 240, 60, 16
N_COLS, N_ROWS, D_TOKEN = 15, 15, 896
SEED = 20261208
BOOT_SEED = 202712080101
MODELS = ("M1", "M2", "M3", "M4")
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")

for p in (STORE, POINTS, CHECKS, RESULTS):
    p.mkdir(parents=True, exist_ok=True)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
import lab  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def items_and_folds():
    items = pd.read_csv(LIST_CSV)
    folds = pd.read_csv(FOLD_CSV)
    event = pd.read_csv(EVENT_CSV)
    if len(items) != 289 or items["name"].nunique() != 289:
        raise RuntimeError(f"Expected the registered 289 rows, got {len(items)}")
    if not {"name", "group", "stratum", "crop"}.issubset(items.columns):
        raise RuntimeError("Unexpected E20 list schema")
    if not {"group_id", "fold_id"}.issubset(folds.columns):
        raise RuntimeError("Unexpected fold map schema")
    g2f = dict(zip(folds.group_id.astype(str), folds.fold_id.astype(int)))
    items["group"] = items["group"].astype(str)
    items["fold"] = items["group"].map(g2f)
    if items["fold"].isna().any() or items["fold"].astype(int).nunique() < 5:
        raise RuntimeError("Fold map does not cover all E20 DEV-A rows")
    items["fold"] = items["fold"].astype(int)
    if len(items) != 289 or items["group"].nunique() != 222:
        raise RuntimeError(f"DEV-A selection mismatch: {len(items)} rows/{items['group'].nunique()} groups")
    if not set(items["stratum"]).issubset({"UCR", "MULTI", "NONUCR"}):
        raise RuntimeError(f"Unexpected strata: {sorted(set(items['stratum']))}")
    event["name"] = event["name"].astype(str)
    if set(event["name"]) != set(items["name"]):
        raise RuntimeError("Event-length manifest must contain exactly the 289 registered series")
    items = items.merge(event[["name", "event_count", "event_len_median"]], on="name", how="left", validate="one_to_one")
    if items["event_len_median"].isna().any():
        raise RuntimeError("Missing manifest event-length median")
    return items


def window_starts(T: int) -> np.ndarray:
    return lab.starts_of(T, W, STRIDE)


def load_registered_series(name: str, crop: bool):
    x, y, train_end = lab.load_tsbad(name)
    if bool(crop):
        x, y = x[:40000], y[:40000]
        train_end = min(int(train_end), 40000)
    return x, y, train_end


def make_soft_targets(y: np.ndarray, starts: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    offsets = np.arange(N_COLS, dtype=np.int64) * COL_POINTS
    windows = y[starts[:, None, None] + offsets[None, :, None] + np.arange(COL_POINTS)[None, None, :]]
    return windows.mean(axis=2, dtype=np.float32)


def check_geometry_and_targets(items: pd.DataFrame):
    out = []
    # Boundary fixture covers the first point, exact column edges, and final
    # point of a tail window, independently of the real sequences.
    fixture = np.zeros(503, dtype=np.uint8)
    fixture[[0, 15, 16, 31, 32, 239, 263, 502]] = 1
    fixture_starts = window_starts(len(fixture))
    fixture_t = make_soft_targets(fixture, fixture_starts)
    expected = np.array(
        [[fixture[s + 16 * j:s + 16 * (j + 1)].mean() for j in range(15)] for s in fixture_starts],
        dtype=np.float32,
    )
    if not np.array_equal(fixture_t, expected) or fixture_starts[-1] != len(fixture) - W:
        raise AssertionError("Geometry/soft-target fixture failed")
    for row in items.itertuples(index=False):
        x, y, _ = load_registered_series(row.name, row.crop)
        T = len(y)
        if T < W:
            raise RuntimeError(f"{row.name}: sequence shorter than registered 240-point window")
        st = window_starts(T)
        base_starts = list(range(0, max(T - W, 0) + 1, STRIDE))
        expected_n = len(base_starts) + int(base_starts[-1] + W < T)
        if len(st) != expected_n:
            raise AssertionError(f"{row.name}: window count mismatch")
        if st[-1] != T - W:
            raise AssertionError(f"{row.name}: final tail window is not T-240")
        if np.any(st < 0) or np.any(st + W > T):
            raise AssertionError(f"{row.name}: window outside sequence")
        soft = make_soft_targets(y, st)
        direct = np.stack(
            [[np.mean(y[s + 16 * j:s + 16 * (j + 1)]) for j in range(15)] for s in st]
        ).astype(np.float32)
        if not np.array_equal(soft, direct):
            raise AssertionError(f"{row.name}: soft target does not match point labels")
        if soft.shape != (len(st), 15) or np.any((soft < 0) | (soft > 1)):
            raise AssertionError(f"{row.name}: invalid soft target matrix")
        out.append(
            {
                "series": row.name,
                "T": T,
                "n_windows": len(st),
                "last_start": int(st[-1]),
                "tail_is_T_minus_240": bool(st[-1] == T - W),
                "column_mapping": "j -> s+16*j .. s+16*j+15",
                "soft_target_test": "PASS",
            }
        )
    pd.DataFrame(out).to_csv(CHECKS / "geometry_soft_target_checks.csv", index=False)
    summary = {
        "status": "PASS",
        "n_series": len(out),
        "n_windows_total": int(sum(r["n_windows"] for r in out)),
        "all_tail_windows_T_minus_240": all(r["tail_is_T_minus_240"] for r in out),
        "mapping": "column j maps to original points s+16j through s+16j+15, inclusive",
        "soft_target": "mean of the 16 point labels in each column",
        "boundary_fixture": "PASS; covers first point, column boundaries, and final tail-window point",
    }
    (CHECKS / "geometry_soft_target_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def check_3a_float32_pipeline():
    """Rerun the exact E21-A1 distance/readout path on the preregistered 10 rows."""
    expected_weights = "/nonexistent/no_encode_allowed.pt"
    if os.environ.get("S4LAB_WEIGHTS") != expected_weights:
        raise RuntimeError("S4LAB_WEIGHTS must be nonexistent to fail closed on cache misses")
    if lab.CACHE.resolve() != (Path.home() / "core2612/S4_MAIN/lab_remote/cache").resolve():
        raise RuntimeError(f"Unexpected token cache path: {lab.CACHE}")
    from multiprocessing import get_context
    from e20_equal_count import dist_stats
    from e8_pw_design import pw

    listed = pd.read_csv(LIST_CSV).sort_values("name", kind="stable").reset_index(drop=True)
    selected = listed.iloc[::29].copy()
    if len(listed) != 289 or len(selected) != 10:
        raise RuntimeError(f"3a selection mismatch: list={len(listed)}, selected={len(selected)}")
    selected["sorted_position0"] = np.arange(len(listed), dtype=np.int64)[::29]
    selected.to_csv(CHECKS / "check3a_selected_series.csv", index=False)

    tasks = []
    for row in selected.itertuples(index=False):
        x, y, _ = load_registered_series(row.name, row.crop)
        T = len(x)
        starts = lab.starts_of(T, W, STRIDE)
        z = lab.own(x)
        # Match E21-A1's render path exactly (240-point slices; no interpolation).
        imgs = np.stack([lab.draw(z[s:s + W]) for s in starts]).astype(np.uint8)
        token = lab.tokens(imgs, layers=(12,), tag="S5_P1_CHECK3A")[12].astype(np.float32)
        n = len(starts)
        ref = (
            np.arange(n)
            if n <= 400
            else np.unique(np.linspace(0, n - 1, 400).round().astype(int))
        )
        starts_q = np.asarray(starts)
        allowed = np.abs(starts_q[:, None] - starts_q[ref][None, :]) >= W
        for space, features in (("RAW", token), ("PCW", pw(token, 0.1))):
            stats = dist_stats(features, features[ref], allowed)
            for stat_name, arm in (("k3", f"{space}_k3"), ("x30", f"{space}_x30")):
                score = lab.readout(stats[stat_name], starts_q, T, W)
                tasks.append((row.name, arm, score, np.asarray(y, dtype=np.int8)))

    # Keep VUS on spawn workers (at most three); the parent only builds E21 features.
    with get_context("spawn").Pool(processes=3) as pool:
        recalculated = pool.map(_metric_worker, tasks, chunksize=1)
    rows = []
    for name, arm, vus, aucpr in recalculated:
        saved = json.loads((ROWS_DIR / f"{name}.json").read_text())
        if saved.get("series") != name or saved.get("status") != "ok":
            raise RuntimeError(f"{name}: missing/invalid E21-A1 row")
        for metric, value in (("VUS_PR", vus), ("AUC_PR", aucpr)):
            registered = float(saved[f"{arm}|{metric}"])
            delta = float(value - registered)
            rows.append(
                {
                    "series": name,
                    "arm": arm,
                    "metric": metric,
                    "recomputed_float32": float(value),
                    "registered_row": registered,
                    "signed_difference": delta,
                    "absolute_difference": abs(delta),
                    "within_1e-4": abs(delta) <= 1e-4,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(CHECKS / "check3a_float32_pipeline_comparison.csv", index=False)
    summary = {
        "status": "PASS" if bool(df["within_1e-4"].all()) else "FAIL",
        "selection_rule": "e20_list sorted by name, zero-based rows 0,29,...,261",
        "selected_series": selected["name"].tolist(),
        "n_series": len(selected),
        "n_comparisons": len(df),
        "arms": list(ARMS),
        "metrics": ["VUS_PR", "AUC_PR"],
        "max_absolute_difference": float(df["absolute_difference"].max()),
        "n_over_tolerance": int((~df["within_1e-4"]).sum()),
        "tolerance": 1e-4,
        "token_dtype_for_rerun": "float32 (from cached layer-12 token)",
        "new_encode_forwards": 0,
        "workers": 3,
    }
    (CHECKS / "check3a_float32_pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _metric_worker(task):
    name, arm, score, label = task
    result = lab.metrics(score, label)
    return name, arm, float(result["VUS_PR"]), float(result["AUC_PR"])


def summarize_3b_float16_deltas():
    """Summarize the already-computed all-series float16-grid vs rows differences."""
    source = CHECKS / "baseline_vus_parity.csv"
    if not source.exists():
        raise RuntimeError(f"Missing previously computed 3b input: {source}")
    df = pd.read_csv(source)
    if len(df) != 289 * 4:
        raise RuntimeError(f"Expected 1,156 previous float16 comparisons, got {len(df)}")
    df["signed_difference"] = df["recomputed_VUS_PR"] - df["registered_VUS_PR"]
    df["absolute_difference"] = df["signed_difference"].abs()
    df.to_csv(CHECKS / "check3b_float16_grid_row_differences.csv", index=False)
    rows = []
    for arm in ARMS:
        d = df[df.arm == arm]
        signed = d["signed_difference"]
        absolute = d["absolute_difference"]
        rows.append(
            {
                "arm": arm,
                "n_series": len(d),
                "mean_signed_difference": float(signed.mean()),
                "median_signed_difference": float(signed.median()),
                "q25_signed_difference": float(signed.quantile(0.25)),
                "q75_signed_difference": float(signed.quantile(0.75)),
                "n_positive_difference": int((signed > 0).sum()),
                "n_negative_difference": int((signed < 0).sum()),
                "median_absolute_difference": float(absolute.median()),
                "q95_absolute_difference": float(absolute.quantile(0.95)),
                "max_absolute_difference": float(absolute.max()),
                "n_within_1e-6_descriptive_only": int((absolute <= 1e-6).sum()),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(CHECKS / "check3b_float16_delta_distribution.csv", index=False)
    summary = {
        "status": "REPORTED_NO_THRESHOLD",
        "n_series": int(df.series.nunique()),
        "n_series_arm_comparisons": len(df),
        "metric": "VUS_PR",
        "threshold_applied": False,
        "arms": result.to_dict("records"),
        "overall_median_absolute_difference": float(df.absolute_difference.median()),
        "overall_maximum_absolute_difference": float(df.absolute_difference.max()),
    }
    (CHECKS / "check3b_float16_delta_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def assert_prereq_pass(require_smoke=False):
    p = CHECKS / "pre_oof_checks_summary.json"
    if not p.exists():
        raise RuntimeError("No completed preregistered pre-OOF checks")
    summary = json.loads(p.read_text())
    if summary.get("status") != "PASS" or summary.get("3a_float32_pipeline", {}).get("status") != "PASS":
        raise RuntimeError("3a/geometry pre-OOF gate has not passed")
    if require_smoke:
        smoke = CHECKS / "one_epoch_smoke.json"
        if not smoke.exists() or json.loads(smoke.read_text()).get("status") != "PASS":
            raise RuntimeError("One-epoch smoke test has not passed")


def rank01(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=np.float32)
    flat = x.reshape(-1)
    if flat.size <= 1:
        return np.zeros_like(x, dtype=np.float16)
    r = rankdata(flat, method="average")
    return ((r - 1.0) / (flat.size - 1.0)).reshape(x.shape).astype(np.float16)


def novelty_features(grid_file: Path, n_windows: int) -> np.ndarray:
    z = np.load(grid_file)
    feat = []
    for arm in ARMS:
        g = np.asarray(z[arm], dtype=np.float32).reshape(n_windows, 15, 15)
        feat.extend([g.mean(axis=1), g.max(axis=1)])
    # Each of the eight channels is rank-standardized separately within this series.
    return np.stack([rank01(f) for f in feat], axis=-1).astype(np.float16)


def prepare(items: pd.DataFrame):
    assert_prereq_pass()
    expected_weights = "/nonexistent/no_encode_allowed.pt"
    if os.environ.get("S4LAB_WEIGHTS") != expected_weights:
        raise RuntimeError("S4LAB_WEIGHTS must be /nonexistent/no_encode_allowed.pt to fail closed on cache misses")
    if lab.CACHE.resolve() != (Path.home() / "core2612/S4_MAIN/lab_remote/cache").resolve():
        raise RuntimeError(f"Unexpected token cache path: {lab.CACHE}")
    rows = []
    for i, row in enumerate(items.itertuples(index=False), 1):
        x, y, train_end = load_registered_series(row.name, row.crop)
        z = lab.own(x)
        imgs, starts = lab.render(z, W=W, S=STRIDE, px=240)
        targets = make_soft_targets(y, starts)
        # This call first renders and hashes the images, then reads the remote cache.
        # The nonexistent weight path guarantees cache misses cannot encode.
        token = lab.tokens(imgs, layers=(12,), tag="S5_P1_CACHE_ONLY")[12]
        if token.shape != (len(starts), 225, 896) or not np.isfinite(token).all():
            raise RuntimeError(f"{row.name}: invalid cached layer-12 tokens {token.shape}")
        grid_file = GRID_DIR / f"{row.name}.npz"
        nz = novelty_features(grid_file, len(starts))
        token_path = STORE / f"{row.name}.tokens.npy"
        mean_path = STORE / f"{row.name}.mean.npy"
        labels_path = STORE / f"{row.name}.labels.npy"
        target_path = STORE / f"{row.name}.targets.npy"
        starts_path = STORE / f"{row.name}.starts.npy"
        nov_path = STORE / f"{row.name}.novelty.npy"
        np.save(token_path, np.asarray(token, dtype=np.float16), allow_pickle=False)
        mean = np.asarray(token, dtype=np.float32).reshape(-1, 15, 15, 896).mean(axis=1).astype(np.float16)
        np.save(mean_path, mean, allow_pickle=False)
        np.save(labels_path, np.asarray(y, dtype=np.uint8), allow_pickle=False)
        np.save(target_path, targets.astype(np.float16), allow_pickle=False)
        np.save(starts_path, starts.astype(np.int32), allow_pickle=False)
        np.save(nov_path, nz, allow_pickle=False)
        rows.append(
            {
                "series": row.name,
                "group": row.group,
                "fold": int(row.fold),
                "stratum": row.stratum,
                "T": int(len(y)),
                "n_windows": int(len(starts)),
                "train_end": int(train_end),
                "event_count_manifest": int(row.event_count),
                "event_len_median_manifest": float(row.event_len_median),
                "token_shape": list(token.shape),
                "token_cache_sha256": hashlib.sha256(np.ascontiguousarray(token).view(np.uint8)).hexdigest(),
            }
        )
        if i % 20 == 0 or i == len(items):
            print(f"prepared cached features {i}/{len(items)}", flush=True)
    pd.DataFrame(rows).to_csv(STORE / "sequence_index.csv", index=False)
    summary = {
        "status": "PASS",
        "series": len(rows),
        "windows": int(sum(r["n_windows"] for r in rows)),
        "token_source": "remote cache hit after render; S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt",
        "new_encode_forwards": 0,
    }
    (CHECKS / "cache_prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_window_refs(items: pd.DataFrame, only_fold: int | None = None, train=True):
    """Group -> windows; train=True excludes the outer test fold."""
    refs: dict[str, list[tuple[str, int]]] = {}
    fold = only_fold
    index = pd.read_csv(STORE / "sequence_index.csv")
    gfold = dict(zip(items.group, items.fold))
    for row in index.itertuples(index=False):
        if fold is not None and ((int(gfold[row.group]) == fold) == train):
            continue
        refs.setdefault(str(row.group), []).extend((str(row.series), j) for j in range(int(row.n_windows)))
    return refs


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class Model(torch.nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        if name == "M1":
            self.norm = torch.nn.LayerNorm(896)
            self.proj = torch.nn.Linear(896, 128)
            self.head = torch.nn.Linear(128, 1)
        elif name == "M2":
            self.query = torch.nn.Parameter(torch.empty(896))
            self.normal = torch.nn.Parameter(torch.empty(896))
            self.anomaly = torch.nn.Parameter(torch.empty(896))
            self.log_temperature = torch.nn.Parameter(torch.zeros(()))
            torch.nn.init.normal_(self.query, std=0.02)
            torch.nn.init.normal_(self.normal, std=0.02)
            torch.nn.init.normal_(self.anomaly, std=0.02)
        elif name in ("M3", "M4"):
            self.norm = torch.nn.LayerNorm(896)
            self.proj = torch.nn.Linear(896, 128)
            self.feature_dim = 128 if name == "M3" else 136
            self.position = torch.nn.Parameter(torch.empty(1, 15, self.feature_dim))
            torch.nn.init.normal_(self.position, std=0.02)
            self.layers = torch.nn.ModuleList(
                [
                    torch.nn.TransformerEncoderLayer(
                        d_model=self.feature_dim,
                        nhead=4,
                        dim_feedforward=4 * self.feature_dim,
                        dropout=0.1,
                        activation="relu",
                        batch_first=True,
                    )
                    for _ in range(2)
                ]
            )
            self.head = torch.nn.Linear(self.feature_dim, 1)
        else:
            raise ValueError(name)

    def forward(self, token, novelty=None):
        if self.name == "M2":
            # token: [B, row_y, col_t, D]. Pool the 15 y-patches independently per column.
            q = torch.nn.functional.normalize(self.query, dim=0)
            att = torch.einsum("byxd,d->byx", token, q) / math.sqrt(896.0)
            weights = torch.softmax(att, dim=1)
            pooled = torch.einsum("byx,byxd->bxd", weights, token)
            normal = torch.nn.functional.normalize(self.normal, dim=0)
            anomaly = torch.nn.functional.normalize(self.anomaly, dim=0)
            p = torch.nn.functional.normalize(pooled, dim=-1)
            tau = torch.exp(self.log_temperature)
            return tau * ((p * anomaly).sum(-1) - (p * normal).sum(-1))
        # token for M1/M3/M4 is [B, column_t, D], already y-averaged.
        x = torch.relu(self.proj(self.norm(token)))
        if self.name == "M1":
            return self.head(x).squeeze(-1)
        if self.name == "M4":
            if novelty is None:
                raise RuntimeError("M4 requires the eight novelty features")
            x = torch.cat([x, novelty], dim=-1)
        x = x + self.position
        for layer in self.layers:
            x = layer(x)
        return self.head(x).squeeze(-1)


class ArrayStore:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.maps = {}

    def get(self, name: str):
        if name not in self.maps:
            if self.model_name == "M2":
                path = STORE / f"{name}.tokens.npy"
            else:
                path = STORE / f"{name}.mean.npy"
            self.maps[name] = np.load(path, mmap_mode="r")
        return self.maps[name]

    def novelty(self, name: str):
        key = (name, "novelty")
        if key not in self.maps:
            self.maps[key] = np.load(STORE / f"{name}.novelty.npy", mmap_mode="r")
        return self.maps[key]

    def batch(self, batch_refs):
        x = np.stack([self.get(name)[idx] for name, idx in batch_refs])
        if self.model_name == "M2":
            x = x.reshape(-1, 15, 15, 896)
        else:
            x = x.reshape(-1, 15, 896)
        if self.model_name == "M4":
            n = np.stack([self.novelty(name)[idx] for name, idx in batch_refs])
            return torch.from_numpy(x.copy()).float(), torch.from_numpy(n.copy()).float()
        return torch.from_numpy(x.copy()).float(), None


def sample_group_epoch(refs: dict[str, list[tuple[str, int]]], rng: np.random.Generator):
    selected = []
    per_group = {}
    for group in sorted(refs):
        pool = refs[group]
        if not pool:
            continue
        n = 256
        replace = len(pool) < n
        picks = rng.choice(len(pool), size=n, replace=replace)
        arr = [pool[int(i)] for i in picks]
        selected.extend(arr)
        per_group[group] = len(arr)
    rng.shuffle(selected)
    return selected, per_group


def labels_for_refs(batch_refs):
    ys = []
    cache = {}
    for name, idx in batch_refs:
        if name not in cache:
            cache[name] = np.load(STORE / f"{name}.targets.npy", mmap_mode="r")
        ys.append(cache[name][idx])
    return torch.from_numpy(np.asarray(ys, dtype=np.float32))


def fold_pos_weight(items: pd.DataFrame, fold: int):
    """Soft-positive ratio; equal source-group contribution, matching the registered group balancing."""
    index = pd.read_csv(STORE / "sequence_index.csv")
    test_groups = set(items.loc[items.fold == fold, "group"].astype(str))
    train_groups = sorted(set(items.group.astype(str)) - test_groups)
    gmean = []
    for group in train_groups:
        series = index[index.group.astype(str) == group]
        sums, counts = 0.0, 0
        for row in series.itertuples(index=False):
            t = np.load(STORE / f"{row.series}.targets.npy", mmap_mode="r")
            sums += float(np.asarray(t, dtype=np.float64).sum())
            counts += int(t.size)
        if counts:
            gmean.append(sums / counts)
    p = float(np.mean(gmean))
    return min(50.0, (1.0 - p) / p) if p > 0 else 50.0


def param_count(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def model_batch_loss(model, store, refs, pos_weight, device, model_name):
    xb, nb = store.batch(refs)
    xb = xb.to(device)
    if nb is not None:
        nb = nb.to(device)
    yb = labels_for_refs(refs).to(device)
    logits = model(xb, nb)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits, yb, pos_weight=torch.tensor(float(pos_weight), device=device)
    )


def train_model(items: pd.DataFrame, fold: int, model_name: str, epochs: int, purpose="oof"):
    device = os.environ.get("S4LAB_DEVICE", "cuda")
    if device != "cuda":
        raise RuntimeError("Registered training must run on the queued CUDA slot")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_per_process_memory_fraction(0.08)
    set_seed(SEED)
    refs = build_window_refs(items, only_fold=fold, train=True)
    if not refs:
        raise RuntimeError(f"Fold {fold}: no training references")
    total_groups = len(refs)
    steps_per_epoch = total_groups  # exactly 256 draws per group, batch size 256
    pos_weight = fold_pos_weight(items, fold)
    model = Model(model_name).to(device)
    params = param_count(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    store = ArrayStore(model_name)
    rng = np.random.default_rng(SEED)
    total_steps = 0
    losses = []
    t0 = time.perf_counter()
    torch.cuda.synchronize()
    for epoch in range(epochs):
        model.train()
        samples, group_counts = sample_group_epoch(refs, rng)
        if len(samples) != total_groups * 256 or set(group_counts.values()) != {256}:
            raise AssertionError("Epoch sampling must use exactly 256 draws per training group")
        epoch_loss = 0.0
        for i in range(0, len(samples), 256):
            batch_refs = samples[i:i + 256]
            optimizer.zero_grad(set_to_none=True)
            loss = model_batch_loss(model, store, batch_refs, pos_weight, device, model_name)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"NaN/Inf loss at fold={fold} model={model_name} epoch={epoch+1}")
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item()) * len(batch_refs)
            total_steps += 1
        losses.append(epoch_loss / len(samples))
        print(
            f"{purpose} fold={fold} model={model_name} epoch={epoch+1}/{epochs} "
            f"steps={total_steps} loss={losses[-1]:.7f}",
            flush=True,
        )
    torch.cuda.synchronize()
    gpu_seconds = time.perf_counter() - t0
    return model, {
        "fold": fold,
        "model": model_name,
        "purpose": purpose,
        "epochs": epochs,
        "steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "training_gpu_seconds": gpu_seconds,
        "trainable_params": params,
        "training_groups": total_groups,
        "data_draws": total_groups * 256 * epochs,
        "pos_weight": pos_weight,
        "losses": losses,
    }


def run_smoke(items: pd.DataFrame):
    """One exact-configuration training epoch, no OOF scoring."""
    assert_prereq_pass()
    fold, model_name = 1, "M4"
    device = "cuda"
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Smoke test requires a valid queued CUDA slot")
    torch.cuda.set_per_process_memory_fraction(0.08)
    set_seed(SEED)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    refs = build_window_refs(items, only_fold=fold, train=True)
    pos_weight = fold_pos_weight(items, fold)
    model = Model(model_name).to(device)
    store = ArrayStore(model_name)
    rng = np.random.default_rng(SEED)
    samples, _ = sample_group_epoch(refs, rng)
    probe = samples[:256]
    model.eval()
    with torch.no_grad():
        initial = float(model_batch_loss(model, store, probe, pos_weight, device, model_name).item())
    # Use the exact one-epoch sampler and optimizer settings from the registered fit.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    epoch_losses = []
    for i in range(0, len(samples), 256):
        batch = samples[i:i + 256]
        optimizer.zero_grad(set_to_none=True)
        loss = model_batch_loss(model, store, batch, pos_weight, device, model_name)
        if not torch.isfinite(loss):
            raise FloatingPointError("Smoke test encountered NaN/Inf loss")
        loss.backward()
        optimizer.step()
        epoch_losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        final = float(model_batch_loss(model, store, probe, pos_weight, device, model_name).item())
    passed = math.isfinite(initial) and math.isfinite(final) and final < initial
    torch.cuda.synchronize()
    smoke_gpu_seconds = time.perf_counter() - t0
    result = {
        "status": "PASS" if passed else "FAIL",
        "fold": fold,
        "model": model_name,
        "epochs": 1,
        "steps": len(epoch_losses),
        "pos_weight": pos_weight,
        "initial_fixed_training_batch_loss": initial,
        "final_same_batch_loss": final,
        "loss_decreased": final < initial,
        "all_step_losses_finite": bool(np.isfinite(epoch_losses).all()),
        "trainable_params": param_count(model),
        "training_groups": len(refs),
        "per_group_draws": 256,
        "gpu_seconds": smoke_gpu_seconds,
    }
    (CHECKS / "one_epoch_smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    ledger_row = {
        "agent": "S5_P1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "smoke_M4_fold1",
        "n_forward": 0,
        "gpu_seconds": round(smoke_gpu_seconds, 3),
        "device": "cuda",
        "code_sha256": sha256_file(Path(__file__))[:16],
        "inputs_sha256": sha256_file(FOLD_CSV)[:16],
        "status": result["status"].lower(),
        "fold": fold,
        "model": model_name,
        "epochs": 1,
        "training_steps": len(epoch_losses),
        "trainable_params": param_count(model),
        "training_groups": len(refs),
        "data_draws": len(refs) * 256,
        "pos_weight": pos_weight,
        "initial_probe_loss": initial,
        "final_probe_loss": final,
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(ledger_row, sort_keys=True) + "\n")
    if not passed:
        raise RuntimeError(f"Smoke check failed: {result}")
    print(json.dumps(result, indent=2), flush=True)
    return result


@torch.no_grad()
def predict(model, items: pd.DataFrame, fold: int, model_name: str):
    device = "cuda"
    model.eval()
    store = ArrayStore(model_name)
    test_items = items[items.fold == fold]
    out = []
    for row in test_items.itertuples(index=False):
        n = int(pd.read_csv(STORE / "sequence_index.csv").set_index("series").loc[row.name, "n_windows"])
        chunks = []
        for start in range(0, n, 128):
            ix = [(row.name, j) for j in range(start, min(n, start + 128))]
            xb, nb = store.batch(ix)
            logits = model(xb.to(device), None if nb is None else nb.to(device))
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())
        col = np.concatenate(chunks, axis=0)
        labels = np.load(STORE / f"{row.name}.labels.npy", mmap_mode="r")
        starts = np.load(STORE / f"{row.name}.starts.npy", mmap_mode="r")
        score = np.zeros(len(labels), dtype=np.float64)
        count = np.zeros(len(labels), dtype=np.float64)
        for st, p in zip(starts, col):
            score[int(st):int(st) + W] += np.repeat(p.astype(np.float64), COL_POINTS)
            count[int(st):int(st) + W] += 1
        if np.any(count == 0):
            raise RuntimeError(f"{row.name}: some original points were not covered by stitched windows")
        score /= count
        target = POINTS / model_name
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / f"{row.name}.npy", score.astype(np.float32), allow_pickle=False)
        out.append({"series": row.name, "fold": fold, "model": model_name, "T": len(score), "n_windows": n})
    return out


def train_one(items: pd.DataFrame, fold: int, model_name: str):
    assert_prereq_pass(require_smoke=True)
    model, info = train_model(items, fold, model_name, epochs=10, purpose="oof")
    torch.cuda.synchronize()
    pred_start = time.perf_counter()
    outputs = predict(model, items, fold, model_name)
    torch.cuda.synchronize()
    prediction_gpu_seconds = time.perf_counter() - pred_start
    info["prediction_gpu_seconds"] = prediction_gpu_seconds
    info["gpu_seconds_total"] = info["training_gpu_seconds"] + prediction_gpu_seconds
    ledger_row = {
        "agent": "S5_P1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": f"oof_{model_name}_fold{fold}",
        "n_forward": 0,
        "gpu_seconds": round(info["gpu_seconds_total"], 3),
        "training_gpu_seconds": round(info["training_gpu_seconds"], 3),
        "prediction_gpu_seconds": round(prediction_gpu_seconds, 3),
        "device": "cuda",
        "code_sha256": sha256_file(Path(__file__))[:16],
        "inputs_sha256": sha256_file(FOLD_CSV)[:16],
        "status": "ok",
        "fold": fold,
        "model": model_name,
        "epochs": info["epochs"],
        "training_steps": info["steps"],
        "trainable_params": info["trainable_params"],
        "training_groups": info["training_groups"],
        "data_draws": info["data_draws"],
        "data_unique_window_cap_per_group_epoch": 256,
        "batch_size": 256,
        "pos_weight": info["pos_weight"],
        "epoch_losses": info["losses"],
        "n_oof_series": len(outputs),
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(ledger_row, sort_keys=True) + "\n")
    (RESULTS / f"train_fold{fold}_{model_name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({"training": info, "predictions": len(outputs)}, indent=2), flush=True)


def eval_task(task):
    """Spawn worker entry: compute only metrics after all OOF score files exist."""
    name, arm, score, label = task
    if arm in ARMS:
        vus = float(lab.vus_pr(score, label, sw=100))
        from sklearn.metrics import average_precision_score

        aucpr = float(average_precision_score(label, score))
    else:
        vus = float(lab.vus_pr(score, label, sw=100))
        from sklearn.metrics import average_precision_score

        aucpr = float(average_precision_score(label, score))
    return name, arm, vus, aucpr


def operation_point(score: np.ndarray, label: np.ndarray, train_end: int):
    train_end = min(int(train_end), len(label))
    normal_prefix = np.asarray(label[:train_end]) == 0
    if not normal_prefix.any():
        return math.nan, math.nan, 0
    threshold = float(np.quantile(np.asarray(score[:train_end])[normal_prefix], 0.995))
    pred = np.asarray(score) >= threshold
    normal = np.asarray(label) == 0
    far = float((pred & normal).sum() / max(1, normal.sum()))
    events = []
    padded = np.r_[0, np.asarray(label, dtype=np.int8), 0]
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    for a, b in zip(starts, ends):
        events.append(bool(pred[a:b].any()))
    return threshold, far, (float(np.mean(events)) if events else math.nan)


def evaluate(items: pd.DataFrame):
    index = pd.read_csv(STORE / "sequence_index.csv").set_index("series")
    tasks = []
    source = {}
    # Build tasks for the four zero-training baselines and four OOF models.
    for row in items.itertuples(index=False):
        label = np.load(STORE / f"{row.name}.labels.npy").astype(np.int8)
        starts = np.load(STORE / f"{row.name}.starts.npy")
        grid = np.load(GRID_DIR / f"{row.name}.npz")
        saved = json.loads((ROWS_DIR / f"{row.name}.json").read_text())
        for arm in ARMS:
            score = lab.readout(grid[arm], starts, len(label), W)
            source[(row.name, arm)] = score
            tasks.append((row.name, arm, score, label))
        for model_name in MODELS:
            f = POINTS / model_name / f"{row.name}.npy"
            if not f.exists():
                raise RuntimeError(f"Missing OOF point scores: {f}")
            score = np.load(f).astype(np.float64)
            if score.shape != label.shape or not np.isfinite(score).all():
                raise RuntimeError(f"Invalid OOF scores for {row.name}/{model_name}")
            source[(row.name, model_name)] = score
            tasks.append((row.name, model_name, score, label))
    from multiprocessing import get_context

    with get_context("spawn").Pool(processes=3) as pool:
        metric_rows = pool.map(eval_task, tasks, chunksize=1)
    metric_map = {(name, arm): (vus, aucpr) for name, arm, vus, aucpr in metric_rows}
    rows = []
    for row in items.itertuples(index=False):
        label = np.load(STORE / f"{row.name}.labels.npy").astype(np.int8)
        train_end = int(index.loc[row.name, "train_end"])
        common = {
            "series": row.name,
            "group": row.group,
            "fold": int(row.fold),
            "stratum": row.stratum,
            "T": len(label),
            "event_count_manifest": int(row.event_count),
            "event_len_median_manifest": float(row.event_len_median),
        }
        for arm in (*ARMS, *MODELS):
            score = source[(row.name, arm)]
            threshold, far, event_recall = operation_point(score, label, train_end)
            vus, aucpr = metric_map[(row.name, arm)]
            rows.append(
                {
                    **common,
                    "method": arm,
                    "VUS_PR": vus,
                    "AUC_PR": aucpr,
                    "normal_prefix_q99_5": threshold,
                    "point_FAR": far,
                    "event_recall": event_recall,
                    "n_events": int(row.event_count),
                    "normal_prefix_length": train_end,
                }
            )
    df = pd.DataFrame(rows)
    # Split event lengths at within-stratum median, using the registered manifest field.
    df["event_length_half"] = "NA"
    for stratum in ("UCR", "MULTI"):
        ss = items[items.stratum == stratum]
        cut = float(ss["event_len_median"].median())
        mask = df["stratum"] == stratum
        df.loc[mask, "event_length_half"] = np.where(
            df.loc[mask, "event_len_median_manifest"] <= cut, "SHORT", "LONG"
        )
    df.to_csv(RESULTS / "S5_P1_PER_SERIES_OOF_METRICS.csv", index=False)
    (RESULTS / "event_length_split.json").write_text(
        json.dumps(
            {
                stratum: float(items.loc[items.stratum == stratum, "event_len_median"].median())
                for stratum in ("UCR", "MULTI")
            },
            indent=2,
        )
        + "\n"
    )
    if not df["VUS_PR"].map(np.isfinite).all() or not df["AUC_PR"].map(np.isfinite).all():
        raise RuntimeError("Nonfinite per-series metrics")
    boot = bootstrap(df)
    primary = boot[
        (boot.contrast == "M4-PCW_x30")
        & (boot.stratum == "ALL")
        & (boot.metric == "VUS_PR")
    ]
    if len(primary) != 1:
        raise RuntimeError("Missing unique preregistered primary contrast")
    primary = primary.iloc[0]
    guard = boot[
        (boot.contrast == "M4-PCW_x30")
        & (boot.stratum.isin(["UCR", "MULTI", "NONUCR"]))
        & (boot.metric == "VUS_PR")
    ]
    no_stratum_harm = len(guard) == 3 and bool((guard.ci_high_97_5 >= 0).all())
    if primary.difference >= 0.03 and primary.ci_low_2_5 > 0 and no_stratum_harm:
        decision = "進入 S5-P2"
    elif primary.difference > 0:
        decision = "只保留機制分析，不升級"
    else:
        decision = "停止此讀出路線，報告負結果"
    decision_row = {
        "primary_contrast": "M4-PCW_x30",
        "metric": "VUS_PR",
        "difference": float(primary.difference),
        "ci_low_2_5": float(primary.ci_low_2_5),
        "ci_high_97_5": float(primary.ci_high_97_5),
        "no_UCR_MULTI_NONUCR_ci_upper_below_zero": no_stratum_harm,
        "decision": decision,
        "criterion_source": "PREREG_S5_P1.md §評估",
    }
    (RESULTS / "decision.json").write_text(json.dumps(decision_row, indent=2) + "\n")
    print(f"Wrote {len(df)} per-series method rows and bootstrap summary", flush=True)


def bootstrap(df: pd.DataFrame):
    comparisons = [
        ("M4-PCW_x30", "M4", "PCW_x30"),
        ("M1-PCW_x30", "M1", "PCW_x30"),
        ("M3-M1", "M3", "M1"),
        ("M2-M1", "M2", "M1"),
        ("M4-M3", "M4", "M3"),
    ]
    strata = [
        ("ALL", None),
        ("UCR", "UCR"),
        ("MULTI", "MULTI"),
        ("NONUCR", "NONUCR"),
        ("UCR_SHORT", ("UCR", "SHORT")),
        ("UCR_LONG", ("UCR", "LONG")),
        ("MULTI_SHORT", ("MULTI", "SHORT")),
        ("MULTI_LONG", ("MULTI", "LONG")),
    ]
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for contrast, a, b in comparisons:
        for subset_name, subset in strata:
            d = df
            if subset is None:
                pass
            elif isinstance(subset, tuple):
                d = d[(d.stratum == subset[0]) & (d.event_length_half == subset[1])]
            else:
                d = d[d.stratum == subset]
            for metric in ("VUS_PR", "AUC_PR"):
                am = d[d.method == a].groupby("group", sort=True)[metric].mean()
                bm = d[d.method == b].groupby("group", sort=True)[metric].mean()
                joint = pd.concat([am.rename("a"), bm.rename("b")], axis=1).dropna()
                diff = (joint.a - joint.b).to_numpy(dtype=np.float64)
                if len(diff) == 0:
                    continue
                indices = rng.integers(0, len(diff), size=(10000, len(diff)))
                boot = diff[indices].mean(axis=1)
                out.append(
                    {
                        "contrast": contrast,
                        "stratum": subset_name,
                        "metric": metric,
                        "groups": len(diff),
                        "A_mean_group": float(joint.a.mean()),
                        "B_mean_group": float(joint.b.mean()),
                        "difference": float(diff.mean()),
                        "ci_low_2_5": float(np.percentile(boot, 2.5)),
                        "ci_high_97_5": float(np.percentile(boot, 97.5)),
                        "n_positive_groups": int((diff > 0).sum()),
                        "n_negative_groups": int((diff < 0).sum()),
                        "bootstrap_replicates": 10000,
                        "bootstrap_seed": BOOT_SEED,
                    }
                )
    result = pd.DataFrame(out)
    result.to_csv(RESULTS / "S5_P1_GROUP_BOOTSTRAP.csv", index=False)
    return result


def check_all(items: pd.DataFrame):
    geometry_path = CHECKS / "geometry_soft_target_summary.json"
    if not geometry_path.exists():
        raise RuntimeError("Missing previously passed geometry/soft-target check")
    geometry = json.loads(geometry_path.read_text())
    if geometry.get("status") != "PASS" or geometry.get("n_series") != 289:
        raise RuntimeError("Existing geometry/soft-target gate is not PASS")
    threea = check_3a_float32_pipeline()
    threeb = summarize_3b_float16_deltas()
    status = "PASS" if threea["status"] == "PASS" else "FAIL"
    summary = {
        "status": status,
        "geometry_and_soft_targets": geometry,
        "3a_float32_pipeline": threea,
        "3b_float16_grid_delta_distribution": threeb,
    }
    (CHECKS / "pre_oof_checks_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if status != "PASS":
        raise RuntimeError(
            "3a float32 E21-A1 pipeline consistency failed; stop before smoke and training "
            f"(max abs delta={threea['max_absolute_difference']:.12g})"
        )
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("checks", "prepare", "smoke", "train", "evaluate"))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    items = items_and_folds()
    if args.mode == "checks":
        check_all(items)
    elif args.mode == "prepare":
        prepare(items)
    elif args.mode == "smoke":
        run_smoke(items)
    elif args.mode == "train":
        if args.fold not in (1, 2, 3, 4, 5) or args.model is None:
            parser.error("train requires --fold 1..5 and --model M1..M4")
        train_one(items, args.fold, args.model)
    elif args.mode == "evaluate":
        assert_prereq_pass(require_smoke=True)
        evaluate(items)


if __name__ == "__main__":
    main()
