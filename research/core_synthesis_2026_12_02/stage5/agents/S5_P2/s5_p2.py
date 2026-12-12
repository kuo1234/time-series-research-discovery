#!/usr/bin/env python3
"""S5-P2 preregistered EGR experiment. GPU work runs on kuo only.

The stages are deliberately gated:
  checks -> prepare -> smoke -> train -> evaluate
  (only if the DEV-A screen passes) train_devb -> prepare_devb ->
  score_devb -> evaluate_devb

DEV-B labels are not opened by any mode before evaluate_devb.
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

ROOT = Path.home() / "core2612/S5_P2"
INPUTS = ROOT / "inputs"
STORE = ROOT / "store"
CHECKS = ROOT / "checks"
POINTS = ROOT / "points"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
P1_ROOT = Path.home() / "core2612/S5_P1"
P1_STORE = P1_ROOT / "store"
P1_POINTS = P1_ROOT / "points"
P1_RESULTS = P1_ROOT / "results"
CODE = Path.home() / "core2612/S4_MAIN/lab_remote/code"
GRID_DIR = CODE / "e21a_out/grids"
ROWS_DIR = CODE / "e21a_out/rows"
E20_CSV = INPUTS / "e20_list.csv"
E21_CSV = INPUTS / "e21_list.csv"
FOLD_CSV = INPUTS / "dev_a_kfold_groups_v1.csv"
EVENT_CSV = INPUTS / "dev_a_event_lengths.csv"
DEV_B_METADATA_CSV = INPUTS / "devb_label_free_metadata.csv"
LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
W, STRIDE, COL_POINTS = 240, 60, 16
N_COLS, D_TOKEN = 15, 896
SEED = 20261208
BOOT_SEED = 202712080201
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
EXPERT_ARMS = ARMS
MODELS = ("M5", "M5b", "M6")
METHODS = (*ARMS, "M4", *MODELS)
ENCODER_WEIGHTS_SENTINEL = "/nonexistent/no_encode_allowed.pt"

for directory in (STORE, CHECKS, POINTS, RESULTS, CHECKPOINTS):
    directory.mkdir(parents=True, exist_ok=True)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
import lab  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def items_and_folds() -> pd.DataFrame:
    items = pd.read_csv(E20_CSV)
    folds = pd.read_csv(FOLD_CSV)
    # This is the 289-row DEV-A-only derivative built from
    # stage4/data_manifests/dev_series_v1.csv. Never load DEV-B event fields.
    event = pd.read_csv(EVENT_CSV)
    if len(items) != 289 or items["name"].nunique() != 289:
        raise RuntimeError(f"Expected 289 E20 DEV-A sequences, got {len(items)}")
    if not {"name", "group", "stratum", "crop"}.issubset(items.columns):
        raise RuntimeError("Unexpected E20 list schema")
    if not {"group_id", "fold_id"}.issubset(folds.columns):
        raise RuntimeError("Unexpected group-fold schema")
    if not {"name", "event_count", "event_len_median"}.issubset(event.columns):
        raise RuntimeError("Unexpected DEV-A-only event-count manifest schema")
    if event["name"].duplicated().any() or len(event) != 289:
        raise RuntimeError("DEV-A-only event manifest must contain exactly 289 unique series")
    items = items.merge(event, on="name", how="left", validate="one_to_one")
    if items[["event_count", "event_len_median"]].isna().any().any():
        raise RuntimeError("Missing DEV-A event metadata")
    items["event_count"] = items["event_count"].astype(int)
    items["event_type"] = np.where(items.event_count.eq(1), "single", "multi")
    g2f = dict(zip(folds.group_id.astype(str), folds.fold_id.astype(int)))
    items["group"] = items["group"].astype(str)
    items["fold"] = items.group.map(g2f)
    if items.fold.isna().any() or set(items.fold.astype(int)) != {1, 2, 3, 4, 5}:
        raise RuntimeError("Fold map does not cover all DEV-A groups")
    items["fold"] = items.fold.astype(int)
    if items.group.nunique() != 222:
        raise RuntimeError(f"Expected 222 global source groups, got {items.group.nunique()}")
    if not set(items.stratum).issubset({"UCR", "MULTI", "NONUCR"}):
        raise RuntimeError(f"Unexpected strata: {sorted(set(items.stratum))}")
    return items


def pair_table(items: pd.DataFrame) -> pd.DataFrame:
    return items[["group", "event_type"]].drop_duplicates().sort_values(
        ["event_type", "group"], kind="stable"
    ).reset_index(drop=True)


def rank_logits_per_column(grid_max: np.ndarray) -> np.ndarray:
    """Rank each of 15 columns over this sequence's windows, then logit.

    rankdata's ranks are one-based. Subtracting one gives ranks 0..n-1, so
    (rank + .5)/n is strictly inside (0,1); ties use average ranks.
    """
    from scipy.stats import rankdata

    values = np.asarray(grid_max, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(f"Expected [n_windows,n_columns] grid maxima; got {values.shape}")
    ranks = np.stack(
        [rankdata(values[:, c], method="average") - 1.0 for c in range(values.shape[1])],
        axis=1,
    )
    p = (ranks + 0.5) / float(values.shape[0])
    return np.log(p / (1.0 - p)).astype(np.float32)


def grid_context_stats(grid_max_by_arm: list[np.ndarray]) -> np.ndarray:
    """Twelve label-free sequence statistics: mean/std/skew for each arm."""
    out = []
    for values in grid_max_by_arm:
        x = np.asarray(values, dtype=np.float64).reshape(-1)
        mean = float(x.mean())
        std = float(x.std(ddof=0))
        skew = float(np.mean(((x - mean) / std) ** 3)) if std > 0 else 0.0
        out.extend((mean, std, skew))
    result = np.asarray(out, dtype=np.float32)
    if result.shape != (12,) or not np.isfinite(result).all():
        raise ValueError("Invalid 12-dimensional sequence context")
    return result


class EGRModel(torch.nn.Module):
    """M5/M5b EGR: four fixed novelty logits, one learned M3 appearance expert."""

    def __init__(self, name: str):
        super().__init__()
        if name not in MODELS:
            raise ValueError(name)
        self.name = name
        self.is_egr = name in ("M5", "M5b")
        self.norm = torch.nn.LayerNorm(D_TOKEN)
        self.proj = torch.nn.Linear(D_TOKEN, 128)
        self.feature_dim = 128 if self.is_egr else 136
        self.position = torch.nn.Parameter(torch.empty(1, N_COLS, self.feature_dim))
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
        if self.is_egr:
            self.appearance_head = torch.nn.Linear(128, 1)
            self.context_proj = torch.nn.Linear(128, 32)
            self.gate = torch.nn.Sequential(
                torch.nn.Linear(128 + 8 + 44, 64),
                torch.nn.GELU(),
                torch.nn.Linear(64, 5),
            )
        else:
            # Exact S5-P1 M4 feature width and transformer/head structure.
            self.m4_head = torch.nn.Linear(136, 1)

    def encode_features(self, token: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.proj(self.norm(token)))

    def forward(
        self,
        token: torch.Tensor,
        novelty8: torch.Tensor,
        expert_logits: torch.Tensor | None = None,
        sequence_stats: torch.Tensor | None = None,
        sequence_hidden_mean: torch.Tensor | None = None,
        return_gate: bool = False,
    ):
        hidden = self.encode_features(token)
        if not self.is_egr:
            x = torch.cat((hidden, novelty8), dim=-1) + self.position
            for layer in self.layers:
                x = layer(x)
            logits = self.m4_head(x).squeeze(-1)
            return (logits, None) if return_gate else logits
        if expert_logits is None or sequence_stats is None or sequence_hidden_mean is None:
            raise RuntimeError("EGR forward requires fixed experts and sequence context")
        x = hidden + self.position
        for layer in self.layers:
            x = layer(x)
        appearance = self.appearance_head(x).squeeze(-1)
        ctx32 = self.context_proj(sequence_hidden_mean)
        ctx44 = torch.cat((sequence_stats, ctx32), dim=-1)
        ctx44 = ctx44[:, None, :].expand(-1, N_COLS, -1)
        gate_logits = self.gate(torch.cat((hidden, novelty8, ctx44), dim=-1))
        weights = torch.softmax(gate_logits, dim=-1)
        experts = torch.cat((expert_logits, appearance.unsqueeze(-1)), dim=-1)
        logits = torch.sum(weights * experts, dim=-1)
        return (logits, weights) if return_gate else logits


class ArrayStore:
    def __init__(self):
        self.maps: dict[str, np.ndarray] = {}

    def _load(self, name: str, suffix: str, base: Path = P1_STORE):
        key = f"{base}:{name}:{suffix}"
        if key not in self.maps:
            path = base / f"{name}.{suffix}.npy"
            self.maps[key] = np.load(path, mmap_mode="r")
        return self.maps[key]

    def mean(self, name: str):
        return self._load(name, "mean")

    def novelty(self, name: str):
        return self._load(name, "novelty")

    def experts(self, name: str, split="DEV-A"):
        base = STORE if split == "DEV-A" else STORE / split
        return self._load(name, "experts", base=base)

    def sequence_stats(self, name: str, split="DEV-A"):
        base = STORE if split == "DEV-A" else STORE / split
        return self._load(name, "context", base=base)

    def batch(self, batch_refs, context_means=None, model_name="M5", split="DEV-A"):
        names = [name for name, _ in batch_refs]
        idx = [int(i) for _, i in batch_refs]
        xb = np.stack([self.mean(name)[i] for name, i in batch_refs]).astype(np.float32)
        nb = np.stack([self.novelty(name)[i] for name, i in batch_refs]).astype(np.float32)
        if model_name == "M6":
            return torch.from_numpy(xb), torch.from_numpy(nb), None, None, None
        eb = np.stack([self.experts(name, split=split)[i] for name, i in batch_refs]).astype(np.float32)
        sb = np.stack([self.sequence_stats(name, split=split) for name in names]).astype(np.float32)
        hb = np.stack([context_means[name] for name in names]).astype(np.float32)
        return (
            torch.from_numpy(xb),
            torch.from_numpy(nb),
            torch.from_numpy(eb),
            torch.from_numpy(sb),
            torch.from_numpy(hb),
        )


def make_refs(items: pd.DataFrame, heldout_fold: int | None, mode: str):
    """Create global-group or (global group, event type) window pools."""
    index = pd.read_csv(P1_STORE / "sequence_index.csv")
    fold_by_group = dict(zip(items.group.astype(str), items.fold.astype(int)))
    type_by_series = dict(zip(items.name.astype(str), items.event_type.astype(str)))
    group_by_series = dict(zip(items.name.astype(str), items.group.astype(str)))
    refs: dict[str | tuple[str, str], list[tuple[str, int]]] = {}
    for row in index.itertuples(index=False):
        series = str(row.series)
        group = group_by_series[series]
        if heldout_fold is not None and fold_by_group[group] == heldout_fold:
            continue
        if mode == "group":
            key = group
        elif mode == "pair":
            key = (group, type_by_series[series])
        else:
            raise ValueError(mode)
        refs.setdefault(key, []).extend((series, j) for j in range(int(row.n_windows)))
    return refs


def sample_group_epoch(refs, rng: np.random.Generator):
    samples, weights = [], []
    groups = len(refs)
    if not groups:
        raise RuntimeError("No training groups")
    for key in sorted(refs):
        pool = refs[key]
        if not pool:
            continue
        picks = rng.choice(len(pool), size=256, replace=len(pool) < 256)
        samples.extend(pool[int(i)] for i in picks)
        weights.extend([1.0 / (groups * 256)] * 256)
    order = rng.permutation(len(samples))
    return [samples[int(i)] for i in order], np.asarray(weights, np.float32)[order]


def sample_pair_epoch(refs, rng: np.random.Generator):
    """Draw 256 windows per pair; aggregate loss weights sum to 50/50 by type."""
    counts = {
        regime: sum(1 for _, observed in refs if observed == regime)
        for regime in ("single", "multi")
    }
    if counts != {"single": 31, "multi": 192} and not all(counts.values()):
        raise RuntimeError(f"Fold has an empty regime class: {counts}")
    samples, weights = [], []
    for key in sorted(refs):
        group, regime = key
        pool = refs[key]
        if not pool:
            continue
        picks = rng.choice(len(pool), size=256, replace=len(pool) < 256)
        samples.extend(pool[int(i)] for i in picks)
        weights.extend([0.5 / (counts[regime] * 256)] * 256)
    order = rng.permutation(len(samples))
    return [samples[int(i)] for i in order], np.asarray(weights, np.float32)[order], counts


def targets_for_refs(batch_refs):
    ys = []
    cache = {}
    for name, idx in batch_refs:
        if name not in cache:
            cache[name] = np.load(P1_STORE / f"{name}.targets.npy", mmap_mode="r")
        ys.append(cache[name][idx])
    return torch.from_numpy(np.asarray(ys, dtype=np.float32))


def unit_mean_target(series_names: list[str]) -> float:
    sums, n = 0.0, 0
    for name in series_names:
        target = np.load(P1_STORE / f"{name}.targets.npy", mmap_mode="r")
        sums += float(np.asarray(target, dtype=np.float64).sum())
        n += int(target.size)
    return sums / n if n else 0.0


def pos_weight(items: pd.DataFrame, fold: int | None, balanced: bool) -> float:
    data = items if fold is None else items[items.fold != fold]
    means = []
    if balanced:
        pairs = data[["group", "event_type"]].drop_duplicates()
        per_type = {}
        for regime in ("single", "multi"):
            unit_means = []
            for row in pairs[pairs.event_type == regime].itertuples(index=False):
                names = data.loc[
                    data.group.eq(row.group) & data.event_type.eq(regime), "name"
                ].astype(str).tolist()
                unit_means.append(unit_mean_target(names))
            if unit_means:
                per_type[regime] = float(np.mean(unit_means))
        if set(per_type) != {"single", "multi"}:
            raise RuntimeError(f"Missing event type while computing positive weight: {per_type}")
        p = 0.5 * (per_type["single"] + per_type["multi"])
    else:
        for group in sorted(data.group.astype(str).unique()):
            names = data.loc[data.group.astype(str).eq(group), "name"].astype(str).tolist()
            means.append(unit_mean_target(names))
        p = float(np.mean(means))
    return min(50.0, (1.0 - p) / p) if p > 0 else 50.0


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def refresh_context_means(model, names, store, device, split="DEV-A"):
    """Exact mean of learned 128-D column features over every window/column.

    It is refreshed once per epoch without labels. The context projection itself
    remains trainable in the gate forward pass.
    """
    result = {}
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for name in names:
            values = (
                store.mean(name)
                if split == "DEV-A"
                else np.load(STORE / split / f"{name}.mean.npy", mmap_mode="r")
            )
            summed = torch.zeros(128, dtype=torch.float64, device=device)
            n = 0
            for start in range(0, len(values), 256):
                arr = np.asarray(values[start:start + 256], dtype=np.float32)
                xb = torch.from_numpy(arr).to(device)
                h = model.encode_features(xb)
                summed += h.double().sum(dim=(0, 1))
                n += int(h.shape[0] * h.shape[1])
            result[name] = (summed / max(n, 1)).float().cpu().numpy()
    model.train(was_training)
    return result


def model_batch_loss(
    model, store, refs, weights, steps_per_epoch, pw, device, model_name,
    context_means=None, split="DEV-A",
):
    xb, nb, eb, sb, hb = store.batch(
        refs, context_means=context_means, model_name=model_name, split=split
    )
    yb = targets_for_refs(refs).to(device)
    xb, nb = xb.to(device), nb.to(device)
    if model_name == "M6":
        logits = model(xb, nb)
    else:
        logits = model(
            xb, nb, eb.to(device), sb.to(device), hb.to(device)
        )
    row_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        yb,
        pos_weight=torch.tensor(float(pw), device=device),
        reduction="none",
    ).mean(dim=1)
    weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
    # Sampling weights sum to one over an epoch; multiplying by steps keeps
    # the per-update scale equal to the P1 batch-mean loss.
    return torch.sum(row_loss * weight) * float(steps_per_epoch)


def assert_checks_pass(require_smoke=False):
    path = CHECKS / "p2_unit_checks.json"
    if not path.exists() or json.loads(path.read_text()).get("status") != "PASS":
        raise RuntimeError("P2 unit checks must pass before feature preparation/training")
    if require_smoke:
        smoke = CHECKS / "one_epoch_smoke.json"
        if not smoke.exists() or json.loads(smoke.read_text()).get("status") != "PASS":
            raise RuntimeError("P2 one-epoch smoke must pass before formal training")


def run_unit_checks(items: pd.DataFrame):
    pairs = pair_table(items)
    actual = pairs.event_type.value_counts().to_dict()
    if actual != {"multi": 192, "single": 31}:
        raise AssertionError(f"C1 pair counts changed: {actual}")
    mixed = items[items.group.eq("G520d60c9514c")].groupby("event_type").name.nunique()
    if set(mixed.index) != {"single", "multi"}:
        raise AssertionError("C1 mixed group is not represented by both distinct type pairs")

    fixture = np.array([[0, 4], [1, 4], [1, 2]], dtype=np.float32)
    ranked = rank_logits_per_column(fixture)
    expected_p = np.array([[1 / 6, 2 / 3], [2 / 3, 2 / 3], [2 / 3, 1 / 6]])
    expected = np.log(expected_p / (1 - expected_p))
    if ranked.shape != (3, 2) or not np.allclose(ranked, expected, atol=1e-6):
        raise AssertionError("Per-sequence per-column rank/logit fixture failed")
    if not np.isfinite(ranked).all():
        raise AssertionError("Rank logits are nonfinite")

    # Verify actual full-DEV-A C1 importance weights, including exactly .5
    # mass for each type and equal mass for every (global group, type) pair.
    w = np.asarray(
        [0.5 / actual[row.event_type] for row in pairs.itertuples(index=False)],
        dtype=np.float64,
    )
    pair_mass = {
        row.event_type: float(w[pairs.event_type.to_numpy() == row.event_type].sum())
        for row in pairs.itertuples(index=False)
    }
    if not np.allclose([pair_mass["single"], pair_mass["multi"]], [0.5, 0.5]):
        raise AssertionError(f"C1 type weights are not 50/50: {pair_mass}")
    for regime in ("single", "multi"):
        block = w[pairs.event_type.to_numpy() == regime]
        if not np.allclose(block, np.full(len(block), 0.5 / actual[regime])):
            raise AssertionError(f"Unequal within-class pair weights for {regime}")

    # The model contract test is CPU-only and precedes all OOF scoring.
    model = EGRModel("M5").eval()
    batch = 2
    with torch.no_grad():
        logits, gates = model(
            torch.randn(batch, 15, 896),
            torch.randn(batch, 15, 8),
            torch.randn(batch, 15, 4),
            torch.randn(batch, 12),
            torch.randn(batch, 128),
            return_gate=True,
        )
    if logits.shape != (batch, 15) or gates.shape != (batch, 15, 5):
        raise AssertionError(f"Unexpected EGR shapes: {logits.shape}, {gates.shape}")
    if not torch.isfinite(logits).all() or not torch.isfinite(gates).all():
        raise AssertionError("EGR shape fixture produced nonfinite values")
    if not torch.allclose(gates.sum(dim=-1), torch.ones(batch, 15), atol=1e-6):
        raise AssertionError("Five-expert softmax gate does not sum to one")
    m6 = EGRModel("M6").eval()
    with torch.no_grad():
        m6_out = m6(torch.randn(batch, 15, 896), torch.randn(batch, 15, 8))
    if m6_out.shape != (batch, 15) or not torch.isfinite(m6_out).all():
        raise AssertionError("M6/M4-architecture shape fixture failed")

    result = {
        "status": "PASS",
        "scope": "DEV-A metadata and CPU synthetic model/rank/weight fixtures; no OOF metrics",
        "c1_pair_counts": actual,
        "n_global_groups": int(items.group.nunique()),
        "mixed_group": "G520d60c9514c",
        "mixed_group_pairs": ["single", "multi"],
        "type_total_weights": pair_mass,
        "within_type_pair_weights_equal": True,
        "rank_transform": "column-wise within-series; average ties; zero-based rank; (rank+0.5)/n; logit",
        "rank_fixture": "PASS",
        "egr_shapes": {"input": [batch, 15, 896], "logits": list(logits.shape), "gate": list(gates.shape)},
        "gate_softmax_sum": "PASS",
        "m6_m4_architecture_shape": list(m6_out.shape),
        "gpu_used": False,
        "oof_metrics_read": False,
    }
    write_json(CHECKS / "p2_unit_checks.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def prepare_dev_a(items: pd.DataFrame):
    assert_checks_pass()
    if os.environ.get("S4LAB_WEIGHTS") != ENCODER_WEIGHTS_SENTINEL:
        raise RuntimeError("S4LAB_WEIGHTS must fail closed; P2 may not encode")
    p1_index = pd.read_csv(P1_STORE / "sequence_index.csv").set_index("series")
    if len(p1_index) != 289 or set(p1_index.index.astype(str)) != set(items.name.astype(str)):
        raise RuntimeError("P1 feature index does not exactly cover DEV-A")
    rows = []
    for i, row in enumerate(items.itertuples(index=False), 1):
        n = int(p1_index.loc[row.name, "n_windows"])
        grid_path = GRID_DIR / f"{row.name}.npz"
        mean_path = P1_STORE / f"{row.name}.mean.npy"
        novelty_path = P1_STORE / f"{row.name}.novelty.npy"
        for path in (grid_path, mean_path, novelty_path,
                     P1_STORE / f"{row.name}.targets.npy",
                     P1_STORE / f"{row.name}.labels.npy",
                     P1_STORE / f"{row.name}.starts.npy"):
            if not path.exists():
                raise RuntimeError(f"Missing registered cached input: {path}")
        grids = np.load(grid_path)
        expert_columns, grid_max_by_arm = [], []
        for arm in EXPERT_ARMS:
            g = np.asarray(grids[arm], dtype=np.float32).reshape(n, 15, 15)
            maximum = g.max(axis=1)
            grid_max_by_arm.append(maximum)
            expert_columns.append(rank_logits_per_column(maximum))
        expert = np.stack(expert_columns, axis=-1).astype(np.float16)
        context = grid_context_stats(grid_max_by_arm)
        if expert.shape != (n, 15, 4) or not np.isfinite(expert).all():
            raise RuntimeError(f"{row.name}: invalid novelty experts {expert.shape}")
        np.save(STORE / f"{row.name}.experts.npy", expert, allow_pickle=False)
        np.save(STORE / f"{row.name}.context.npy", context, allow_pickle=False)
        rows.append(
            {
                "series": row.name,
                "group": row.group,
                "fold": int(row.fold),
                "stratum": row.stratum,
                "event_type": row.event_type,
                "event_count_manifest": int(row.event_count),
                "event_len_median_manifest": float(row.event_len_median),
                "n_windows": n,
                "expert_shape": list(expert.shape),
                "sequence_context_shape": list(context.shape),
                "grid_sha256": sha256_file(grid_path),
            }
        )
        if i % 25 == 0 or i == len(items):
            print(f"prepared P2 cached grid features {i}/{len(items)}", flush=True)
    pd.DataFrame(rows).to_csv(STORE / "sequence_index.csv", index=False)
    result = {
        "status": "PASS",
        "n_series": len(rows),
        "n_unique_source_groups": int(items.group.nunique()),
        "n_pair_units": pair_table(items).event_type.value_counts().to_dict(),
        "token_source": "P1 cached layer-12 y-mean features; no token encode",
        "novelty_source": "E21-A1 float16 grids; per-arm y-max then per-series/per-column rank logit",
        "new_encode_forwards": 0,
        "devb_labels_read": False,
    }
    write_json(CHECKS / "cache_prepare_summary.json", result)
    return result


def sample_for_epoch(refs, model_name, rng):
    if model_name == "M5":
        samples, weights = sample_group_epoch(refs, rng)
        return samples, weights, len(refs), {"global_group": len(refs)}
    samples, weights, counts = sample_pair_epoch(refs, rng)
    return samples, weights, len(refs), counts


def train_model(items, fold, model_name, epochs=10, purpose="oof"):
    device = os.environ.get("S4LAB_DEVICE", "cuda")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Registered P2 training requires the queued CUDA slot")
    torch.cuda.set_per_process_memory_fraction(0.08)
    set_seed(SEED)
    balanced = model_name in ("M5b", "M6")
    refs = make_refs(items, heldout_fold=fold, mode="pair" if balanced else "group")
    if model_name == "M5" and not refs:
        raise RuntimeError("No M5 global-group references")
    pweight = pos_weight(items, fold=fold, balanced=balanced)
    model = EGRModel(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    store = ArrayStore()
    rng = np.random.default_rng(SEED)
    train_names = sorted(set(name for pool in refs.values() for name, _ in pool))
    all_losses, total_steps = [], 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for epoch in range(epochs):
        context_means = (
            refresh_context_means(model, train_names, store, device)
            if model_name in ("M5", "M5b") else None
        )
        samples, sample_weights, steps, unit_counts = sample_for_epoch(refs, model_name, rng)
        if len(samples) != len(refs) * 256 or steps != len(refs):
            raise AssertionError("P2 sampler must cap each training unit at 256 draws")
        if model_name in ("M5b", "M6"):
            sampled = {}
            regime_by_series = dict(zip(items.name.astype(str), items.event_type.astype(str)))
            for ref, weight in zip(samples, sample_weights):
                series = ref[0]
                regime = regime_by_series[series]
                sampled[regime] = sampled.get(regime, 0.0) + float(weight)
            if not np.allclose([sampled["single"], sampled["multi"]], [0.5, 0.5], atol=1e-6):
                raise AssertionError(f"Epoch draw weights are not balanced: {sampled}")
        model.train()
        loss_sum = 0.0
        for start in range(0, len(samples), 256):
            refs_batch = samples[start:start + 256]
            weights_batch = sample_weights[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            loss = model_batch_loss(
                model, store, refs_batch, weights_batch, steps, pweight,
                device, model_name, context_means,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {purpose}/{fold}/{model_name}/{epoch+1}")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().item())
            total_steps += 1
        all_losses.append(loss_sum / steps)
        print(
            f"{purpose} fold={fold} model={model_name} epoch={epoch+1}/{epochs} "
            f"steps={total_steps} weighted_loss={all_losses[-1]:.7f}",
            flush=True,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    info = {
        "fold": fold,
        "model": model_name,
        "purpose": purpose,
        "epochs": epochs,
        "steps": total_steps,
        "steps_per_epoch": len(refs),
        "training_gpu_seconds": elapsed,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "sampling_units": len(refs),
        "sampling_unit_type_counts": unit_counts,
        "data_draws": len(refs) * 256 * epochs,
        "positive_weight": pweight,
        "epoch_weighted_losses": all_losses,
    }
    return model, info


def run_smoke(items):
    assert_checks_pass()
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Smoke requires an acquired CUDA slot")
    torch.cuda.set_per_process_memory_fraction(0.08)
    fold, model_name = 1, "M5b"
    set_seed(SEED)
    refs = make_refs(items, heldout_fold=fold, mode="pair")
    store = ArrayStore()
    rng = np.random.default_rng(SEED)
    samples, weights, counts = sample_pair_epoch(refs, rng)
    steps = len(refs)
    pweight = pos_weight(items, fold=fold, balanced=True)
    model = EGRModel(model_name).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    names = sorted(set(name for pool in refs.values() for name, _ in pool))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    context = refresh_context_means(model, names, store, "cuda")
    probe_refs, probe_weights = samples[:256], weights[:256]
    model.eval()
    with torch.no_grad():
        initial = float(model_batch_loss(
            model, store, probe_refs, probe_weights, steps, pweight,
            "cuda", model_name, context,
        ).item())
    model.train()
    losses = []
    for start in range(0, len(samples), 256):
        refs_batch = samples[start:start + 256]
        weights_batch = weights[start:start + 256]
        optimizer.zero_grad(set_to_none=True)
        loss = model_batch_loss(
            model, store, refs_batch, weights_batch, steps, pweight,
            "cuda", model_name, context,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("P2 smoke has nonfinite step loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
    context_after = refresh_context_means(model, names, store, "cuda")
    model.eval()
    with torch.no_grad():
        final = float(model_batch_loss(
            model, store, probe_refs, probe_weights, steps, pweight,
            "cuda", model_name, context_after,
        ).item())
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    passed = (
        math.isfinite(initial) and math.isfinite(final) and final < initial
        and np.isfinite(losses).all()
    )
    result = {
        "status": "PASS" if passed else "FAIL",
        "fold": fold,
        "model": model_name,
        "epochs": 1,
        "steps": len(losses),
        "pair_counts": counts,
        "class_sample_weights": {"single": 0.5, "multi": 0.5},
        "sample_cap_per_pair": 256,
        "positive_weight": pweight,
        "initial_fixed_weighted_batch_loss": initial,
        "final_same_batch_weighted_loss": final,
        "loss_decreased": final < initial,
        "all_step_losses_finite": bool(np.isfinite(losses).all()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_gpu_seconds": seconds,
    }
    write_json(CHECKS / "one_epoch_smoke.json", result)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({
            "agent": "S5_P2",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "purpose": "smoke_M5b_fold1",
            "n_forward": 0,
            "gpu_seconds": round(seconds, 3),
            "device": "cuda",
            "code_sha256": sha256_file(Path(__file__))[:16],
            "inputs_sha256": sha256_file(FOLD_CSV)[:16],
            "status": result["status"].lower(),
            "fold": fold,
            "model": model_name,
            "epochs": 1,
            "training_steps": len(losses),
            "trainable_params": result["trainable_params"],
            "training_units": len(refs),
            "data_draws": len(samples),
            "positive_weight": pweight,
            "initial_probe_loss": initial,
            "final_probe_loss": final,
        }, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if not passed:
        raise RuntimeError("Registered P2 smoke failed; stop before OOF training")
    return result


def point_scores(model, model_name, items, split, out_dir):
    device = "cuda"
    model.eval()
    store = ArrayStore()
    result_rows = []
    for row in items.itertuples(index=False):
        name = str(row.name)
        mean = store.mean(name) if split == "DEV-A" else np.load(STORE / split / f"{name}.mean.npy", mmap_mode="r")
        novelty = store.novelty(name) if split == "DEV-A" else np.load(STORE / split / f"{name}.novelty.npy", mmap_mode="r")
        experts = store.experts(name, split) if model_name in ("M5", "M5b") else None
        stats = store.sequence_stats(name, split) if model_name in ("M5", "M5b") else None
        n = len(mean)
        refs_for_context = [name]
        context_means = refresh_context_means(model, refs_for_context, store, device) if model_name in ("M5", "M5b") else None
        cols, gates = [], []
        with torch.no_grad():
            for start in range(0, n, 128):
                stop = min(n, start + 128)
                xb = torch.from_numpy(np.asarray(mean[start:stop], dtype=np.float32)).to(device)
                nb = torch.from_numpy(np.asarray(novelty[start:stop], dtype=np.float32)).to(device)
                if model_name == "M6":
                    logits = model(xb, nb)
                else:
                    eb = torch.from_numpy(np.asarray(experts[start:stop], dtype=np.float32)).to(device)
                    sb = torch.from_numpy(np.repeat(np.asarray(stats)[None, :], stop - start, axis=0)).to(device)
                    hb = torch.from_numpy(np.repeat(context_means[name][None, :], stop - start, axis=0)).to(device)
                    logits, gate = model(xb, nb, eb, sb, hb, return_gate=True)
                    gates.append(gate.float().cpu().numpy())
                cols.append(torch.sigmoid(logits).float().cpu().numpy())
        col_scores = np.concatenate(cols, axis=0)
        index_row = pd.read_csv(P1_STORE / "sequence_index.csv").set_index("series").loc[name]
        T = int(index_row["T"])
        starts = np.load(P1_STORE / f"{name}.starts.npy")
        score = np.zeros(T, dtype=np.float64)
        count = np.zeros(T, dtype=np.float64)
        for st, p in zip(starts, col_scores):
            score[int(st):int(st) + W] += np.repeat(p.astype(np.float64), COL_POINTS)
            count[int(st):int(st) + W] += 1
        if np.any(count == 0) or not np.isfinite(score).all():
            raise RuntimeError(f"{name}: invalid stitched point scores")
        score /= count
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"{name}.npy", score.astype(np.float32), allow_pickle=False)
        if gates:
            gate_arr = np.concatenate(gates, axis=0)
            mean_gate = gate_arr.mean(axis=(0, 1))
            result_rows.append({
                "series": name,
                "method": model_name,
                **{f"gate_{k}": float(v) for k, v in zip((*EXPERT_ARMS, "appearance"), mean_gate)},
            })
    return result_rows


def train_one(items, fold, model_name):
    assert_checks_pass(require_smoke=True)
    if fold not in (1, 2, 3, 4, 5) or model_name not in MODELS:
        raise ValueError("Invalid fold/model")
    model, info = train_model(items, fold, model_name, epochs=10, purpose="oof")
    ckpt = CHECKPOINTS / f"{model_name}_fold{fold}.pt"
    torch.save({"state_dict": model.cpu().state_dict(), "training": info}, ckpt)
    model.to("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    held_items = items[items.fold == fold]
    gate_rows = point_scores(model, model_name, held_items, "DEV-A", POINTS / model_name)
    torch.cuda.synchronize()
    prediction_seconds = time.perf_counter() - t0
    if gate_rows:
        gate_path = RESULTS / "gate_per_series.csv"
        old = pd.read_csv(gate_path) if gate_path.exists() else pd.DataFrame()
        new = pd.concat([old, pd.DataFrame(gate_rows)], ignore_index=True)
        new.drop_duplicates(["series", "method"], keep="last").to_csv(gate_path, index=False)
    info["checkpoint_sha256"] = sha256_file(ckpt)
    info["prediction_gpu_seconds"] = prediction_seconds
    info["gpu_seconds_total"] = info["training_gpu_seconds"] + prediction_seconds
    write_json(RESULTS / f"train_fold{fold}_{model_name}.json", info)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({
            "agent": "S5_P2",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "purpose": f"oof_{model_name}_fold{fold}",
            "n_forward": 0,
            "gpu_seconds": round(info["gpu_seconds_total"], 3),
            "training_gpu_seconds": round(info["training_gpu_seconds"], 3),
            "prediction_gpu_seconds": round(prediction_seconds, 3),
            "device": "cuda",
            "code_sha256": sha256_file(Path(__file__))[:16],
            "inputs_sha256": sha256_file(FOLD_CSV)[:16],
            "status": "ok",
            "fold": fold,
            "model": model_name,
            "epochs": 10,
            "training_steps": info["steps"],
            "trainable_params": info["trainable_params"],
            "training_units": info["sampling_units"],
            "data_draws": info["data_draws"],
            "data_unique_window_cap_per_unit_epoch": 256,
            "batch_size": 256,
            "positive_weight": info["positive_weight"],
            "epoch_losses": info["epoch_weighted_losses"],
            "n_oof_series": len(held_items),
            "checkpoint_sha256": info["checkpoint_sha256"],
        }, sort_keys=True) + "\n")
    print(json.dumps({"training": info, "oof_series": len(held_items)}, indent=2), flush=True)


def eval_worker(task):
    name, method, score, label = task
    vus = float(lab.vus_pr(score, label, sw=100))
    from sklearn.metrics import average_precision_score
    aucpr = float(average_precision_score(label, score))
    return name, method, vus, aucpr


def operation_point(score, label, train_end):
    train_end = min(int(train_end), len(label))
    normal_prefix = np.asarray(label[:train_end]) == 0
    if not normal_prefix.any():
        return math.nan, math.nan, math.nan
    threshold = float(np.quantile(np.asarray(score[:train_end])[normal_prefix], 0.995))
    pred = np.asarray(score) >= threshold
    normal = np.asarray(label) == 0
    far = float((pred & normal).sum() / max(1, normal.sum()))
    padded = np.r_[0, np.asarray(label, dtype=np.int8), 0]
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    recalls = [bool(pred[a:b].any()) for a, b in zip(starts, ends)]
    return threshold, far, float(np.mean(recalls)) if recalls else math.nan


def _event_halves(items):
    cuts = {
        stratum: float(items.loc[items.stratum == stratum, "event_len_median"].median())
        for stratum in ("UCR", "MULTI")
    }
    return cuts


def evaluate_dev_a(items):
    assert_checks_pass(require_smoke=True)
    for model in MODELS:
        for fold in (1, 2, 3, 4, 5):
            p = RESULTS / f"train_fold{fold}_{model}.json"
            if not p.exists() or json.loads(p.read_text()).get("epochs") != 10:
                raise RuntimeError(f"Missing completed OOF training summary {p}")
        for row in items.itertuples(index=False):
            if not (POINTS / model / f"{row.name}.npy").exists():
                raise RuntimeError(f"Missing OOF score {model}/{row.name}")

    p1 = pd.read_csv(P1_RESULTS / "S5_P1_PER_SERIES_OOF_METRICS.csv")
    baseline = p1[p1.method.isin((*ARMS, "M4"))].copy()
    metric_tasks = []
    score_map = {}
    for row in items.itertuples(index=False):
        label = np.load(P1_STORE / f"{row.name}.labels.npy").astype(np.int8)
        for model in MODELS:
            score = np.load(POINTS / model / f"{row.name}.npy").astype(np.float64)
            if score.shape != label.shape or not np.isfinite(score).all():
                raise RuntimeError(f"Invalid P2 OOF scores: {model}/{row.name}")
            score_map[(row.name, model)] = score
            metric_tasks.append((row.name, model, score, label))
    from multiprocessing import get_context
    with get_context("spawn").Pool(processes=3) as pool:
        metric_rows = pool.map(eval_worker, metric_tasks, chunksize=1)
    metric_map = {(name, method): (vus, auc) for name, method, vus, auc in metric_rows}
    index = pd.read_csv(P1_STORE / "sequence_index.csv").set_index("series")
    rows = []
    for method in MODELS:
        for row in items.itertuples(index=False):
            label = np.load(P1_STORE / f"{row.name}.labels.npy").astype(np.int8)
            score = score_map[(row.name, method)]
            threshold, far, recall = operation_point(
                score, label, int(index.loc[row.name, "train_end"])
            )
            vus, auc = metric_map[(row.name, method)]
            rows.append({
                "series": row.name,
                "group": row.group,
                "fold": int(row.fold),
                "stratum": row.stratum,
                "T": len(label),
                "event_count_manifest": int(row.event_count),
                "event_len_median_manifest": float(row.event_len_median),
                "method": method,
                "VUS_PR": vus,
                "AUC_PR": auc,
                "normal_prefix_q99_5": threshold,
                "point_FAR": far,
                "event_recall": recall,
                "n_events": int(row.event_count),
                "normal_prefix_length": int(index.loc[row.name, "train_end"]),
            })
    df = pd.concat([baseline, pd.DataFrame(rows)], ignore_index=True)
    cuts = _event_halves(items)
    df["event_length_half"] = "NA"
    for stratum, cut in cuts.items():
        mask = df.stratum.eq(stratum)
        df.loc[mask, "event_length_half"] = np.where(
            df.loc[mask, "event_len_median_manifest"] <= cut, "SHORT", "LONG"
        )
    if len(df) != 289 * len(METHODS) or not np.isfinite(df[["VUS_PR", "AUC_PR"]]).all().all():
        raise RuntimeError("P2 per-series metric completeness/finite check failed")
    df.to_csv(RESULTS / "S5_P2_PER_SERIES_OOF_METRICS.csv", index=False)
    write_json(RESULTS / "event_length_split.json", cuts)
    boot = bootstrap_dev_a(df)
    gate = pd.read_csv(RESULTS / "gate_per_series.csv")
    gate = gate.merge(items[["name", "group", "stratum"]], left_on="series", right_on="name", validate="many_to_one")
    gate_rows = []
    gate_cols = [f"gate_{name}" for name in (*EXPERT_ARMS, "appearance")]
    for method in ("M5", "M5b"):
        method_gate = gate[gate.method.eq(method)]
        for stratum in ("ALL", "UCR", "MULTI", "NONUCR"):
            subset = method_gate if stratum == "ALL" else method_gate[method_gate.stratum.eq(stratum)]
            group_mean = subset.groupby("group", sort=True)[gate_cols].mean()
            means = group_mean.mean(axis=0)
            gate_rows.append({
                "method": method,
                "stratum": stratum,
                "groups": len(group_mean),
                **{column: float(means[column]) for column in gate_cols},
            })
    gate_summary = pd.DataFrame(gate_rows)
    gate_summary.to_csv(RESULTS / "gate_mean_by_stratum.csv", index=False)
    op_rows = []
    for stratum in ("ALL", "UCR", "MULTI", "NONUCR", "UCR_SHORT", "UCR_LONG", "MULTI_SHORT", "MULTI_LONG"):
        subset = df if stratum == "ALL" else (
            df[df.stratum.eq(stratum)] if stratum in ("UCR", "MULTI", "NONUCR")
            else df[(df.stratum == stratum.split("_")[0]) & (df.event_length_half == stratum.split("_")[1])]
        )
        for method, d in subset.groupby("method"):
            group = d.groupby("group", sort=True)[["point_FAR", "event_recall"]].mean()
            op_rows.append({
                "stratum": stratum,
                "method": method,
                "groups": len(group),
                "point_FAR_group_mean": float(group.point_FAR.mean()),
                "point_FAR_group_median": float(group.point_FAR.median()),
                "event_recall_group_mean": float(group.event_recall.mean()),
                "event_recall_group_median": float(group.event_recall.median()),
            })
    pd.DataFrame(op_rows).to_csv(RESULTS / "operating_points_by_stratum.csv", index=False)
    primary = boot[
        (boot.contrast == "M5b-PCW_x30") &
        (boot.stratum == "ALL") &
        (boot.metric == "VUS_PR")
    ]
    guards = boot[
        (boot.contrast == "M5b-PCW_x30") &
        (boot.stratum.isin(["UCR", "MULTI", "NONUCR"])) &
        (boot.metric == "VUS_PR")
    ]
    if len(primary) != 1 or len(guards) != 3:
        raise RuntimeError("Missing P2 primary or stratum guard contrast")
    primary = primary.iloc[0]
    pass_screen = (
        float(primary.difference) >= 0.03
        and float(primary.ci_low_2_5) > 0
        and bool((guards.difference >= -0.05).all())
    )
    decision = {
        "status": "PASS_DEV_A_SCREEN" if pass_screen else "STOP_AFTER_DEV_A",
        "primary_contrast": "M5b-PCW_x30",
        "primary_VUS_PR_difference": float(primary.difference),
        "primary_95pct_CI": [float(primary.ci_low_2_5), float(primary.ci_high_97_5)],
        "stratum_point_differences": {
            row.stratum: float(row.difference)
            for row in guards.itertuples(index=False)
        },
        "all_stratum_point_differences_at_least_minus_0_05": bool((guards.difference >= -0.05).all()),
        "devb_authorized": pass_screen,
        "criterion_source": "PREREG_S5_P2.md §評估 plus committed clarification C1",
    }
    write_json(RESULTS / "decision.json", decision)
    print(json.dumps(decision, indent=2), flush=True)


def bootstrap_dev_a(df):
    comparisons = [
        ("M5b-PCW_x30", "M5b", "PCW_x30", ("ALL", "UCR", "MULTI", "NONUCR", "UCR_SHORT", "UCR_LONG", "MULTI_SHORT", "MULTI_LONG")),
        ("M5-M4", "M5", "M4", ("ALL", "UCR", "MULTI", "NONUCR", "UCR_SHORT", "UCR_LONG", "MULTI_SHORT", "MULTI_LONG")),
        ("M6-M4", "M6", "M4", ("ALL", "UCR", "MULTI", "NONUCR", "UCR_SHORT", "UCR_LONG", "MULTI_SHORT", "MULTI_LONG")),
        ("M5b-M6", "M5b", "M6", ("ALL", "UCR", "MULTI", "NONUCR", "UCR_SHORT", "UCR_LONG", "MULTI_SHORT", "MULTI_LONG")),
        ("M5b-M5", "M5b", "M5", ("ALL", "UCR", "MULTI", "NONUCR", "UCR_SHORT", "UCR_LONG", "MULTI_SHORT", "MULTI_LONG")),
        ("M5b-PCW_k3", "M5b", "PCW_k3", ("UCR",)),
        ("M5b-RAW_k3", "M5b", "RAW_k3", ("ALL",)),
    ]
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for contrast, a, b, subsets in comparisons:
        for subset_name in subsets:
            d = df
            if subset_name in ("UCR", "MULTI", "NONUCR"):
                d = d[d.stratum == subset_name]
            elif subset_name.endswith("_SHORT") or subset_name.endswith("_LONG"):
                st, half = subset_name.split("_")
                d = d[(d.stratum == st) & (d.event_length_half == half)]
            for metric in ("VUS_PR", "AUC_PR"):
                am = d[d.method == a].groupby("group", sort=True)[metric].mean()
                bm = d[d.method == b].groupby("group", sort=True)[metric].mean()
                joint = pd.concat([am.rename("a"), bm.rename("b")], axis=1).dropna()
                diff = (joint.a - joint.b).to_numpy(dtype=np.float64)
                if not len(diff):
                    continue
                indices = rng.integers(0, len(diff), size=(10000, len(diff)))
                boot = diff[indices].mean(axis=1)
                out.append({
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
                })
    result = pd.DataFrame(out)
    result.to_csv(RESULTS / "S5_P2_GROUP_BOOTSTRAP.csv", index=False)
    return result


def verify_dev_a_screen():
    path = RESULTS / "decision.json"
    if not path.exists() or json.loads(path.read_text()).get("status") != "PASS_DEV_A_SCREEN":
        raise RuntimeError("DEV-A screen did not pass; DEV-B is forbidden")


def train_devb(items):
    verify_dev_a_screen()
    assert_checks_pass(require_smoke=True)
    model, info = train_model(items, fold=None, model_name="M5b", epochs=10, purpose="devb_full_fit")
    ckpt = CHECKPOINTS / "M5b_DEV-A_all.pt"
    torch.save({"state_dict": model.cpu().state_dict(), "training": info}, ckpt)
    manifest = {
        "status": "MODEL_FROZEN_BEFORE_DEV_B_LABEL_EVALUATION",
        "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "scoring_code": str(Path(__file__)),
        "scoring_code_sha256": sha256_file(Path(__file__)),
        "training_data": "all 289 DEV-A sequences; (global group,event type) pair-balanced",
        "training_epochs": 10,
        "training_seed": SEED,
        "training_summary": info,
        "devb_labels_read": False,
    }
    write_json(RESULTS / "devb_frozen_model.json", manifest)
    write_json(RESULTS / "train_devb_M5b.json", info)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({
            "agent": "S5_P2",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "purpose": "devb_full_fit_M5b",
            "n_forward": 0,
            "gpu_seconds": round(info["training_gpu_seconds"], 3),
            "training_gpu_seconds": round(info["training_gpu_seconds"], 3),
            "device": "cuda",
            "code_sha256": manifest["scoring_code_sha256"][:16],
            "inputs_sha256": sha256_file(FOLD_CSV)[:16],
            "status": "ok",
            "model": "M5b",
            "epochs": 10,
            "training_steps": info["steps"],
            "training_units": info["sampling_units"],
            "data_draws": info["data_draws"],
            "trainable_params": info["trainable_params"],
            "checkpoint_sha256": manifest["checkpoint_sha256"],
        }, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


def devb_metadata():
    """Read only E21 split metadata and label-free manifest columns."""
    e21 = pd.read_csv(E21_CSV)
    if "split" not in e21 or "name" not in e21:
        raise RuntimeError("Unexpected E21 list schema")
    items = e21[e21.split.eq("DEV-B")].copy()
    if len(items) != 234 or items.name.nunique() != 234:
        raise RuntimeError(f"Expected 234 E21 DEV-B series, got {len(items)}")
    # Explicitly select label-free columns only; never materialize event_count.
    manifest = pd.read_csv(DEV_B_METADATA_CSV, usecols=["id", "T", "train_end"])
    manifest["name"] = manifest.id.astype(str).str.removeprefix("TSBADU::")
    items = items.merge(manifest[["name", "T", "train_end"]], on="name", validate="one_to_one")
    if items[["T", "train_end"]].isna().any().any():
        raise RuntimeError("Missing label-free DEV-B length/prefix metadata")
    items["T"] = items["T"].astype(int)
    items["train_end"] = items["train_end"].astype(int)
    items["crop"] = items["crop"].astype(bool)
    return items


def read_series_values_only(name, crop):
    """Open Data column only; intentionally never select/read the Label column."""
    import glob
    f = glob.glob(str(lab.DATA / (name + ".csv")))[0]
    x = pd.read_csv(f, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
    if crop:
        x = x[:40000]
    return x


def prepare_devb():
    verify_dev_a_screen()
    frozen = RESULTS / "devb_frozen_model.json"
    if not frozen.exists():
        raise RuntimeError("Freeze the full-DEV-A M5b checkpoint before DEV-B scoring")
    items = devb_metadata()
    if os.environ.get("S4LAB_WEIGHTS") != ENCODER_WEIGHTS_SENTINEL:
        raise RuntimeError("S4LAB_WEIGHTS must fail closed on any cache miss")
    split_dir = STORE / "DEV-B"
    split_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, row in enumerate(items.itertuples(index=False), 1):
        x = read_series_values_only(row.name, row.crop)
        if len(x) != (min(int(row.T), 40000) if row.crop else int(row.T)):
            raise RuntimeError(f"{row.name}: raw-value length disagrees with label-free metadata")
        z = lab.own(x)
        images, starts = lab.render(z, W=W, S=STRIDE, px=240)
        key = lab._sha(images)[:24] + "_12"
        token_cache = lab.CACHE / f"tok_{key}.npz"
        if not token_cache.exists():
            raise RuntimeError(f"DEV-B layer-12 token cache miss; encoding forbidden: {row.name}")
        token = lab.tokens(images, layers=(12,), tag="S5_P2_DEV_B_CACHE_ONLY")[12]
        if token.shape != (len(starts), 225, 896):
            raise RuntimeError(f"{row.name}: invalid cached tokens {token.shape}")
        mean = np.asarray(token, dtype=np.float32).reshape(-1, 15, 15, 896).mean(axis=1).astype(np.float16)
        # lab.tokens is cache-only by the explicit cache-file check above.
        np.save(split_dir / f"{row.name}.mean.npy", mean, allow_pickle=False)
        grid_path = GRID_DIR / f"{row.name}.npz"
        if not grid_path.exists():
            raise RuntimeError(f"Missing cached E21-A1 grid {grid_path}")
        grids = np.load(grid_path)
        expert_columns, grid_max_by_arm = [], []
        for arm in EXPERT_ARMS:
            maximum = np.asarray(grids[arm], dtype=np.float32).reshape(len(starts), 15, 15).max(axis=1)
            grid_max_by_arm.append(maximum)
            expert_columns.append(rank_logits_per_column(maximum))
        np.save(split_dir / f"{row.name}.experts.npy",
                np.stack(expert_columns, axis=-1).astype(np.float16), allow_pickle=False)
        np.save(split_dir / f"{row.name}.context.npy",
                grid_context_stats(grid_max_by_arm), allow_pickle=False)
        np.save(split_dir / f"{row.name}.starts.npy", starts.astype(np.int32), allow_pickle=False)
        rows.append({
            "series": row.name,
            "group": row.group,
            "stratum": row.stratum,
            "crop": bool(row.crop),
            "T": len(x),
            "train_end": min(int(row.train_end), len(x)),
            "n_windows": len(starts),
            "token_cache_sha256": hashlib.sha256(np.ascontiguousarray(token).view(np.uint8)).hexdigest(),
        })
        if i % 25 == 0 or i == len(items):
            print(f"prepared label-free DEV-B features {i}/{len(items)}", flush=True)
    # Fill P1-compatible eight novelty features from the four arms' y-mean/y-max
    # only after obtaining grids. These are the registered M4/M3 gate features.
    for row in rows:
        grid = np.load(GRID_DIR / f"{row['series']}.npz")
        features = []
        for arm in ARMS:
            g = np.asarray(grid[arm], dtype=np.float32).reshape(row["n_windows"], 15, 15)
            features.extend((g.mean(axis=1), g.max(axis=1)))
        from scipy.stats import rankdata
        ranked = []
        for value in features:
            flat = value.reshape(-1)
            if flat.size <= 1:
                ranked.append(np.zeros_like(value, dtype=np.float16))
            else:
                rank = rankdata(flat, method="average")
                ranked.append(((rank - 1.0) / (flat.size - 1.0)).reshape(value.shape).astype(np.float16))
        np.save(split_dir / f"{row['series']}.novelty.npy",
                np.stack(ranked, axis=-1), allow_pickle=False)
    pd.DataFrame(rows).to_csv(split_dir / "sequence_index.csv", index=False)
    write_json(CHECKS / "devb_label_free_prepare.json", {
        "status": "PASS",
        "n_series": len(rows),
        "n_groups": int(items.group.nunique()),
        "strata": items.stratum.value_counts().to_dict(),
        "label_columns_selected": [],
        "manifest_columns_selected": ["id", "T", "train_end"],
        "raw_series_column_selected": "Data",
        "new_encode_forwards": 0,
        "model_frozen": True,
    })


def load_frozen_devb_model():
    verify_dev_a_screen()
    manifest_path = RESULTS / "devb_frozen_model.json"
    manifest = json.loads(manifest_path.read_text())
    code_sha = sha256_file(Path(__file__))
    ckpt_path = Path(manifest["checkpoint"])
    if code_sha != manifest["scoring_code_sha256"]:
        raise RuntimeError("Scoring code differs from the pre-DEV-B frozen code")
    if sha256_file(ckpt_path) != manifest["checkpoint_sha256"]:
        raise RuntimeError("Frozen DEV-B checkpoint hash changed")
    model = EGRModel("M5b")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model, manifest


def score_devb():
    verify_dev_a_screen()
    prep = CHECKS / "devb_label_free_prepare.json"
    if not prep.exists() or json.loads(prep.read_text()).get("status") != "PASS":
        raise RuntimeError("DEV-B label-free feature preparation has not passed")
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("DEV-B scoring requires the queued CUDA slot")
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model, frozen = load_frozen_devb_model()
    model = model.to("cuda").eval()
    items = devb_metadata()
    store = ArrayStore()
    score_dir = POINTS / "DEV-B_M5b"
    score_dir.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(STORE / "DEV-B" / "sequence_index.csv").set_index("series")
    out = []
    for row in items.itertuples(index=False):
        name = row.name
        mean = np.load(STORE / "DEV-B" / f"{name}.mean.npy", mmap_mode="r")
        novelty = np.load(STORE / "DEV-B" / f"{name}.novelty.npy", mmap_mode="r")
        experts = np.load(STORE / "DEV-B" / f"{name}.experts.npy", mmap_mode="r")
        stats = np.load(STORE / "DEV-B" / f"{name}.context.npy")
        # Refresh sequence hidden context from label-free token features only.
        context = refresh_context_means(model, [name], store, "cuda", split="DEV-B")
        columns = []
        with torch.no_grad():
            for start in range(0, len(mean), 128):
                stop = min(len(mean), start + 128)
                xb = torch.from_numpy(np.asarray(mean[start:stop], dtype=np.float32)).cuda()
                nb = torch.from_numpy(np.asarray(novelty[start:stop], dtype=np.float32)).cuda()
                eb = torch.from_numpy(np.asarray(experts[start:stop], dtype=np.float32)).cuda()
                sb = torch.from_numpy(np.repeat(stats[None, :], stop-start, axis=0)).cuda()
                hb = torch.from_numpy(np.repeat(context[name][None, :], stop-start, axis=0)).cuda()
                logits = model(xb, nb, eb, sb, hb)
                columns.append(torch.sigmoid(logits).float().cpu().numpy())
        col = np.concatenate(columns, axis=0)
        starts = np.load(STORE / "DEV-B" / f"{name}.starts.npy")
        # Sequence point length is in the index created before scoring.
        T = int(index.loc[name, "T"])
        score = np.zeros(T, dtype=np.float64)
        count = np.zeros(T, dtype=np.float64)
        for st, p in zip(starts, col):
            score[int(st):int(st)+W] += np.repeat(p.astype(np.float64), COL_POINTS)
            count[int(st):int(st)+W] += 1
        if np.any(count == 0) or not np.isfinite(score).all():
            raise RuntimeError(f"{name}: invalid DEV-B stitched scores")
        score /= count
        path = score_dir / f"{name}.npy"
        np.save(path, score.astype(np.float32), allow_pickle=False)
        out.append({
            "series": name,
            "group": row.group,
            "stratum": row.stratum,
            "T": T,
            "score_sha256": sha256_file(path),
        })
    score_manifest = {
        "status": "DEV_B_SCORES_FROZEN_BEFORE_LABEL_EVALUATION",
        "n_series": len(out),
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "scoring_code_sha256": frozen["scoring_code_sha256"],
        "scores": out,
        "label_columns_selected": [],
        "new_encode_forwards": 0,
    }
    write_json(RESULTS / "devb_frozen_scores.json", score_manifest)
    torch.cuda.synchronize()
    score_seconds = time.perf_counter() - t0
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({
            "agent": "S5_P2",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "purpose": "devb_score_frozen_M5b",
            "n_forward": 0,
            "gpu_seconds": round(score_seconds, 3),
            "device": "cuda",
            "code_sha256": frozen["scoring_code_sha256"][:16],
            "inputs_sha256": frozen["checkpoint_sha256"][:16],
            "status": "ok",
            "n_series": len(out),
            "checkpoint_sha256": frozen["checkpoint_sha256"],
        }, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in score_manifest.items() if k != "scores"}, indent=2), flush=True)


def devb_bootstrap(df, proto_groups):
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for name, data in (("ALL", df), ("EXCLUDE_PROTO4", df[~df.group.isin(proto_groups)])):
        for metric in ("VUS_PR", "AUC_PR"):
            a = data[data.method == "M5b"].groupby("group", sort=True)[metric].mean()
            b = data[data.method == "PCW_x30"].groupby("group", sort=True)[metric].mean()
            joint = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
            diff = (joint.a - joint.b).to_numpy(dtype=np.float64)
            ix = rng.integers(0, len(diff), size=(10000, len(diff)))
            boot = diff[ix].mean(axis=1)
            out.append({
                "subset": name,
                "metric": metric,
                "groups": len(diff),
                "difference": float(diff.mean()),
                "ci_low_2_5": float(np.percentile(boot, 2.5)),
                "ci_high_97_5": float(np.percentile(boot, 97.5)),
                "bootstrap_replicates": 10000,
                "bootstrap_seed": BOOT_SEED,
            })
    result = pd.DataFrame(out)
    result.to_csv(RESULTS / "S5_P2_DEV_B_GROUP_BOOTSTRAP.csv", index=False)
    return result


def evaluate_devb():
    verify_dev_a_screen()
    frozen_model = json.loads((RESULTS / "devb_frozen_model.json").read_text())
    if sha256_file(Path(__file__)) != frozen_model["scoring_code_sha256"]:
        raise RuntimeError("Scoring code changed after DEV-B model freeze")
    frozen = RESULTS / "devb_frozen_scores.json"
    if not frozen.exists() or json.loads(frozen.read_text()).get("status") != "DEV_B_SCORES_FROZEN_BEFORE_LABEL_EVALUATION":
        raise RuntimeError("Freeze all DEV-B scores before opening labels")
    manifest = json.loads(frozen.read_text())
    for row in manifest["scores"]:
        path = POINTS / "DEV-B_M5b" / f"{row['series']}.npy"
        if sha256_file(path) != row["score_sha256"]:
            raise RuntimeError("A frozen DEV-B score changed")
    items = devb_metadata()
    tasks, source, labels = [], {}, {}
    for row in items.itertuples(index=False):
        # The first and only DEV-B Label-column access is after model+score hashes
        # have been frozen and verified above.
        glob_path = list(lab.DATA.glob(f"{row.name}.csv"))
        if len(glob_path) != 1:
            raise RuntimeError(f"Ambiguous DEV-B source path for {row.name}")
        label = pd.read_csv(glob_path[0], usecols=["Label"])["Label"].to_numpy(dtype=np.int8)
        if row.crop:
            label = label[:40000]
        expected_length = min(int(row.T), 40000) if row.crop else int(row.T)
        if len(label) != expected_length:
            raise RuntimeError(f"{row.name}: label length differs from label-free metadata")
        labels[row.name] = label
        pred = np.load(POINTS / "DEV-B_M5b" / f"{row.name}.npy").astype(np.float64)
        if pred.shape != label.shape:
            raise RuntimeError(f"{row.name}: frozen score/label shape mismatch")
        source[(row.name, "M5b")] = pred
        tasks.append((row.name, "M5b", pred, label))
        grid = np.load(GRID_DIR / f"{row.name}.npz")
        starts = np.load(STORE / "DEV-B" / f"{row.name}.starts.npy")
        for arm in ARMS:
            baseline = lab.readout(grid[arm], starts, len(label), W)
            source[(row.name, arm)] = baseline
            tasks.append((row.name, arm, baseline, label))
    from multiprocessing import get_context
    with get_context("spawn").Pool(processes=3) as pool:
        metrics = pool.map(eval_worker, tasks, chunksize=1)
    metric_map = {(n, m): (v, a) for n, m, v, a in metrics}
    index = pd.read_csv(STORE / "DEV-B" / "sequence_index.csv").set_index("series")
    out = []
    for row in items.itertuples(index=False):
        for method in ("M5b", *ARMS):
            score = source[(row.name, method)]
            label = labels[row.name]
            threshold, far, recall = operation_point(
                score, label, int(index.loc[row.name, "train_end"])
            )
            vus, auc = metric_map[(row.name, method)]
            out.append({
                "series": row.name,
                "group": row.group,
                "stratum": row.stratum,
                "method": method,
                "VUS_PR": vus,
                "AUC_PR": auc,
                "point_FAR": far,
                "event_recall": recall,
                "normal_prefix_q99_5": threshold,
            })
    df = pd.DataFrame(out)
    df.to_csv(RESULTS / "S5_P2_DEV_B_PER_SERIES.csv", index=False)
    # Use the exact Stage-4 E21 sensitivity set (same constant in
    # stage4/agents/S4_MAIN/e21_analyze.py), not the broader PROTO-12 cohort.
    proto_groups = {
        "G6d6389bc3b33",
        "G79bab158ebeb",
        "G7f61bb3c10e6",
        "Gc47be4b1840e",
    }
    if not proto_groups.issubset(set(items.group.astype(str))):
        raise RuntimeError("The preregistered four PROTO groups are not all present in DEV-B")
    boot = devb_bootstrap(df, proto_groups)
    strata = {}
    for st in ("UCR", "MULTI", "NONUCR"):
        d = df[df.stratum.eq(st)]
        a = d[d.method == "M5b"].groupby("group").VUS_PR.mean()
        b = d[d.method == "PCW_x30"].groupby("group").VUS_PR.mean()
        strata[st] = float((a - b).dropna().mean())
    primary = boot[(boot.subset == "ALL") & (boot.metric == "VUS_PR")].iloc[0]
    pass_devb = float(primary.ci_low_2_5) > 0 and all(v >= -0.05 for v in strata.values())
    write_json(RESULTS / "devb_decision.json", {
        "status": "DEV_B_DEVELOPMENT_EVIDENCE" if pass_devb else "DEV_B_SCREEN_FAILED",
        "primary": "M5b-PCW_x30",
        "VUS_PR_difference": float(primary.difference),
        "VUS_PR_95pct_CI": [float(primary.ci_low_2_5), float(primary.ci_high_97_5)],
        "stratum_point_differences": strata,
        "exclude_PROTO4_groups": sorted(proto_groups),
        "exposure_note": "DEV-B is exposed development validation, not confirmation.",
        "label_evaluation_started_after_frozen_model_and_scores": True,
    })
    print(json.dumps(json.loads((RESULTS / "devb_decision.json").read_text()), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=(
            "checks", "prepare", "smoke", "train", "evaluate",
            "train_devb", "prepare_devb", "score_devb", "evaluate_devb",
        ),
    )
    parser.add_argument("--fold", type=int)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    items = items_and_folds()
    if args.mode == "checks":
        run_unit_checks(items)
    elif args.mode == "prepare":
        prepare_dev_a(items)
    elif args.mode == "smoke":
        run_smoke(items)
    elif args.mode == "train":
        if args.fold not in (1, 2, 3, 4, 5) or args.model is None:
            parser.error("train requires --fold 1..5 and --model M5/M5b/M6")
        train_one(items, args.fold, args.model)
    elif args.mode == "evaluate":
        evaluate_dev_a(items)
    elif args.mode == "train_devb":
        train_devb(items)
    elif args.mode == "prepare_devb":
        prepare_devb()
    elif args.mode == "score_devb":
        score_devb()
    elif args.mode == "evaluate_devb":
        evaluate_devb()


if __name__ == "__main__":
    main()
