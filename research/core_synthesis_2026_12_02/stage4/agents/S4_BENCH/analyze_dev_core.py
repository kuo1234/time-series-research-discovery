#!/usr/bin/env python3
"""Official, label-authorized DEV-core metrics and source-group bootstrap.

Only IDs enumerated in the completed dev_core manifest are opened. Official
VUS-PR/AUC-PR and the normal-prefix operating point are delegated to the
Stage 4 ``s4_metrics.evaluate_one`` implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

for _thread_var in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
if (HERE / "s4_metrics.py").is_file():
    sys.path.insert(0, str(HERE))
else:
    sys.path.insert(0, str(HERE.parents[1] / "harness"))
import s4_metrics  # noqa: E402


METHOD_KEYS = {
    "FIXED_LMP": ("vit", "score_FIXED"),
    "FIXED_PONLY": ("vit", "score_FIXED_PONLY"),
    "RAW_k3": ("vit", "score_AP_k3_ovl_PONLY"),
    "RAW_x30": ("vit", "score_AP_x30_ovl_PONLY"),
    "PCW_k3": ("vit", "score_AP_k3_ovl_PCW_PONLY"),
    "PCW_x30": ("vit", "score_AP_x30_ovl_PCW_PONLY"),
    "MatrixProfile": ("baseline", "score_MatrixProfile"),
    "Sub_PCA": ("baseline", "score_Sub_PCA"),
    "discord_multiscale": ("baseline", "score_discord_multiscale"),
    "NUM_knn1_m4": ("baseline", "score_NUM_knn1_m4"),
}
METHOD_ORDER = list(METHOD_KEYS)
BASELINE_METHODS = [
    "MatrixProfile", "Sub_PCA", "discord_multiscale", "NUM_knn1_m4",
]
METRIC_COLUMNS = {
    "VUS-PR": ("VUS-PR", "whole_series"),
    "AUC-PR": ("AUC-PR", "whole_series"),
    "event_recall": ("op_event_recall_tol8", "test_operating_point"),
    "point_FAR": ("op_point_far", "test_operating_point"),
    "false_episodes": ("op_false_episodes", "test_operating_point"),
    "false_episodes_per_1000": (
        "op_false_episodes_per_1000", "test_operating_point",
    ),
    "threshold_train_q995": ("op_tau_train995", "test_operating_point"),
}
BOOTSTRAP_METRICS = [
    "VUS-PR", "AUC-PR", "event_recall", "point_FAR", "false_episodes",
    "false_episodes_per_1000",
]
CONTRASTS = [
    ("RAW_k3 − FIXED_PONLY", "RAW_k3", "FIXED_PONLY"),
    ("PCW_k3 − RAW_k3", "PCW_k3", "RAW_k3"),
    ("PCW_x30 − RAW_k3", "PCW_x30", "RAW_k3"),
    ("PCW_x30 − RAW_x30", "PCW_x30", "RAW_x30"),
]
SEED_DEFAULT = 20261208
BOOTSTRAP_DEFAULT = 10_000
EXPECTED_DATASETS = {"UCR-Archive-2021": 250, "TSB-AD-U": 350}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_dataset(value: str) -> str:
    value = str(value)
    return {
        "UCR2021": "UCR-Archive-2021",
        "UCR-Archive-2021": "UCR-Archive-2021",
        "TSBADU": "TSB-AD-U",
        "TSB-AD-U": "TSB-AD-U",
    }.get(value, value)


def manifest_key(dataset: str, series_id: str) -> tuple[str, str]:
    name = Path(str(series_id)).name
    for suffix in (".csv", ".txt"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return normalize_dataset(dataset), name


def read_indexed_manifest(path: Path, dataset_col: str, id_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["_join_dataset"] = frame[dataset_col].map(normalize_dataset)
    frame["_join_series"] = frame[id_col].map(
        lambda value: manifest_key("", value)[1],
    )
    if frame.duplicated(["_join_dataset", "_join_series"]).any():
        raise ValueError(f"duplicate series key in {path}")
    return frame.set_index(["_join_dataset", "_join_series"], drop=False)


class UnionFind:
    def __init__(self, values):
        self.parent = {str(value): str(value) for value in values}

    def find(self, value: str) -> str:
        value = str(value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            nxt = self.parent[value]
            self.parent[value] = root
            value = nxt
        return root

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            low, high = sorted((a, b))
            self.parent[high] = low


def build_scope(
    run_path: Path,
    dev_manifest_path: Path,
    split_path: Path,
    groups_path: Path,
) -> tuple[dict, pd.DataFrame, list[tuple[str, str]]]:
    run = json.loads(run_path.read_text())
    if (
        run.get("schema") != "stage4-dev-core-manifest-v1"
        or run.get("status") != "complete"
        or run.get("scope") != "all"
        or run.get("logical_series_count") != 600
        or run.get("unique_scored_series_count") != 531
        or run.get("raw_sha_alias_count") != 69
    ):
        raise ValueError("input is not the completed 531+69 dev_core manifest")

    entries = run["series"]
    ids = [str(item["id"]) for item in entries]
    if len(ids) != 600 or len(set(ids)) != 600:
        raise ValueError("dev_core manifest does not enumerate 600 distinct IDs")
    ids_by_status = {
        status: {str(row["id"]) for row in entries if row["status"] == status}
        for status in ("ok", "aliased")
    }
    if len(ids_by_status["ok"]) != 531 or len(ids_by_status["aliased"]) != 69:
        raise ValueError("unexpected unique/alias status counts")

    dev = pd.read_csv(dev_manifest_path)
    dev = dev[dev["id"].astype(str).isin(ids)].copy()
    if len(dev) != 600 or dev["id"].astype(str).nunique() != 600:
        raise ValueError("DEV label manifest does not cover exactly the 600 IDs")
    if dict(dev["dataset"].value_counts()) != EXPECTED_DATASETS:
        raise ValueError("DEV subset is not exactly UCR-250 + Eva-350")
    if not dev.loc[dev["dataset"] == "TSB-AD-U", "eva_member"].astype(bool).all():
        raise ValueError("a selected TSB-AD-U ID is not an official Eva member")

    dev_by_id = dev.set_index("id", drop=False)
    split_frame = read_indexed_manifest(split_path, "dataset", "series_id")
    groups_frame = read_indexed_manifest(groups_path, "dataset", "series_id")

    rows = []
    for sid in ids:
        source = dev_by_id.loc[sid]
        prefix, series_id = sid.split("::", 1)
        dataset = normalize_dataset(source["dataset"])
        if normalize_dataset(prefix) != dataset:
            raise ValueError(f"dataset prefix mismatch for {sid}")
        key = manifest_key(dataset, series_id)
        if key not in split_frame.index or key not in groups_frame.index:
            raise ValueError(f"{sid} is absent from DEV split/source-group manifests")
        split_row = split_frame.loc[key]
        group_row = groups_frame.loc[key]
        if isinstance(split_row, pd.DataFrame) or isinstance(group_row, pd.DataFrame):
            raise ValueError(f"non-unique group/split mapping for {sid}")
        if str(split_row["group_id"]) != str(group_row["group_id"]):
            raise ValueError(f"group_id mismatch across manifests for {sid}")
        rows.append({
            "id": sid,
            "dataset": dataset,
            "family": str(source["family"]),
            "T": int(source["T"]),
            "train_end": int(source["train_end"]),
            "event_count": int(source["event_count"]),
            "eva_member": bool(source["eva_member"]),
            "raw_sha256": str(source["sha256"]),
            "z_sha256": str(source["z_sha256"]),
            "split": str(split_row["split"]),
            "group_id": str(split_row["group_id"]),
            "group_family": str(split_row["group_family"]),
        })
    frame = pd.DataFrame(rows)
    if not set(frame["split"]).issubset({"DEV-A", "DEV-B"}):
        raise ValueError("DEV split contains a non-development assignment")

    by_id = frame.set_index("id")
    uf = UnionFind(frame["group_id"].unique())
    alias_pairs = []
    alias_source_by_id = {}
    for item in entries:
        if item["status"] != "aliased":
            continue
        alias_id = str(item["id"])
        source_id = str(item.get("source_id") or "")
        if source_id not in by_id.index or source_id not in ids_by_status["ok"]:
            raise ValueError(f"alias source is outside the 600-ID DEV scope: {alias_id}")
        alias_row, source_row = by_id.loc[alias_id], by_id.loc[source_id]
        if alias_row["split"] != source_row["split"]:
            raise ValueError(f"raw-SHA alias crosses DEV split: {alias_id}")
        if alias_row["raw_sha256"] != source_row["raw_sha256"]:
            raise ValueError(f"raw-SHA alias hash differs from source: {alias_id}")
        uf.union(alias_row["group_id"], source_row["group_id"])
        alias_pairs.append((alias_id, source_id))
        alias_source_by_id[alias_id] = source_id
    frame["stat_group_id"] = frame["group_id"].map(uf.find)
    frame["is_raw_sha_alias"] = frame["id"].isin(alias_source_by_id)
    frame["alias_source_id"] = frame["id"].map(alias_source_by_id).fillna("")
    if frame.groupby("stat_group_id")["split"].nunique().max() != 1:
        raise ValueError("a merged source group crosses DEV-A/DEV-B")

    def stratum(row) -> str:
        if row.dataset == "UCR-Archive-2021":
            return "UCR Archive"
        if row.dataset != "TSB-AD-U" or not row.eva_member:
            raise ValueError(f"out-of-scope DEV cohort row: {row.id}")
        if row.family.upper() == "UCR":
            return "TSB Eva UCR-linked"
        if row.event_count > 1:
            return "multi-event"
        return "non-UCR other"

    frame["stratum"] = [stratum(row) for row in frame.itertuples(index=False)]
    expected_strata = {
        "UCR Archive", "TSB Eva UCR-linked", "multi-event", "non-UCR other",
    }
    if set(frame["stratum"]) != expected_strata:
        raise ValueError(f"unexpected DEV stratum set: {set(frame['stratum'])}")
    if len(alias_pairs) != 69:
        raise ValueError(f"expected 69 raw-SHA alias pairs, found {len(alias_pairs)}")
    return run, frame, alias_pairs


def evaluate_one_task(task: dict) -> dict:
    sid = task["id"]
    record = s4_metrics.load_record(Path(task["data_dir"]), sid)
    if "label" not in record or "x" not in record:
        raise ValueError(f"{sid}: DEV data record lacks x/label")
    label = np.asarray(record["label"], dtype=np.uint8).reshape(-1)
    raw_x = np.asarray(record["x"], dtype=np.float64).reshape(-1)
    if len(label) != task["T"] or len(raw_x) != task["T"]:
        raise ValueError(f"{sid}: DEV label/value lengths differ from manifest")
    if len(s4_metrics.events_from_label(label)) != task["event_count"]:
        raise ValueError(f"{sid}: label event count differs from DEV manifest")

    vit, vit_meta = s4_metrics.load_scores(Path(task["vit_dir"]), sid, "")
    baseline, baseline_meta = s4_metrics.load_scores(
        Path(task["baseline_dir"]), sid, "baselines",
    )
    if (
        vit_meta.get("id") != sid
        or vit_meta.get("raw_sha256") != task["raw_sha256"]
        or vit_meta.get("z_sha256") != task["z_sha256"]
        or vit_meta.get("arm_profile") not in {"dev_core", "all_plus_rarity"}
    ):
        raise ValueError(f"{sid}: visual score provenance mismatch")
    if (
        baseline_meta.get("id") != sid
        or baseline_meta.get("raw_sha256") != task["raw_sha256"]
    ):
        raise ValueError(f"{sid}: CPU baseline provenance mismatch")
    if any(
        meta.get(key) is True
        for meta in (vit_meta, baseline_meta)
        for key in ("labels_read", "sealed_paths_read", "metrics_computed")
    ):
        raise ValueError(f"{sid}: score provenance unexpectedly includes metrics/labels")

    scores = {}
    for method, (source, key) in METHOD_KEYS.items():
        archive = vit if source == "vit" else baseline
        if key not in archive:
            raise ValueError(f"{sid}: missing required score {key}")
        score = np.asarray(archive[key], dtype=np.float64).reshape(-1)
        if len(score) != len(label) or not np.isfinite(score).all():
            raise ValueError(f"{sid}: invalid values in {key}")
        scores[method] = score
    eval_row = SimpleNamespace(
        id=sid, dataset=task["dataset"], family=task["family"],
        train_end=task["train_end"],
    )
    rows = s4_metrics.evaluate_one(eval_row, label, raw_x, scores)
    return {"id": sid, "rows": rows}


def metric_lookup(rows: list[dict]) -> dict[tuple[str, str, str], float]:
    output = {}
    for row in rows:
        metric, scope = str(row["metric"]), str(row["scope"])
        try:
            value = float(row["value"])
        except (TypeError, ValueError):
            value = float("nan")
        output[(str(row["method"]), metric, scope)] = value
    return output


def metric_record(row: pd.Series, lookup: dict) -> dict:
    result = row.to_dict()
    for output_name, (metric, scope) in METRIC_COLUMNS.items():
        result[output_name] = lookup.get((str(row["method"]), metric, scope), np.nan)
    result["test_points"] = max(0, int(row["T"]) - int(row["train_end"]))
    result["train_windows_240_60"] = max(
        0, (int(row["train_end"]) - s4_metrics.W) // s4_metrics.STEP + 1,
    )
    return result


def population_specs(frame: pd.DataFrame) -> list[tuple[str, str, pd.Series, bool]]:
    specs = [("ALL_DEV", "全部 DEV", pd.Series(True, index=frame.index), False)]
    specs.append((
        "EVA_350", "TSB-AD 官方 Eva 350",
        (frame["dataset"] == "TSB-AD-U") & frame["eva_member"], True,
    ))
    for split in ("DEV-A", "DEV-B"):
        for stratum in (
            "UCR Archive", "TSB Eva UCR-linked", "multi-event", "non-UCR other",
        ):
            specs.append((
                f"{split}|{stratum}", f"{split} / {stratum}",
                (frame["split"] == split) & (frame["stratum"] == stratum), False,
            ))
    return specs


def make_bootstrap_indices(
    cache: dict, group_ids: tuple[str, ...], n_boot: int, rng: np.random.Generator,
) -> np.ndarray:
    if group_ids not in cache:
        cache[group_ids] = rng.integers(
            0, len(group_ids), size=(n_boot, len(group_ids)), dtype=np.int32,
        )
    return cache[group_ids]


def summarize_bootstrap(
    frame: pd.DataFrame,
    n_boot: int,
    seed: int,
    best_baseline: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    output = []
    for population, label, mask, series_weighted in population_specs(frame):
        part = frame.loc[mask].copy()
        draw_cache = {}
        estimand = (
            "series_macro_cluster_bootstrap"
            if series_weighted else "source_group_macro_bootstrap"
        )
        groups = sorted(part["stat_group_id"].unique())

        def append_result(
            statistic_type: str,
            metric: str,
            method_a: str,
            method_b: str,
            group_ids: tuple[str, ...],
            sums_a: np.ndarray,
            sums_b: np.ndarray | None,
            counts: np.ndarray,
            series_count: int,
            group_diffs: np.ndarray | None = None,
        ) -> None:
            if not group_ids:
                estimate_a = estimate_b = estimate_diff = lo = hi = np.nan
                positive = negative = ties = 0
                n_groups = 0
            elif series_weighted:
                denom = float(counts.sum())
                estimate_a = float(sums_a.sum() / denom) if denom else np.nan
                if sums_b is None:
                    estimate_b = np.nan
                    estimate_diff = estimate_a
                    values = sums_a / counts
                    boot_values = values[
                        make_bootstrap_indices(draw_cache, group_ids, n_boot, rng)
                    ]
                    boot_counts = counts[
                        make_bootstrap_indices(draw_cache, group_ids, n_boot, rng)
                    ]
                    bs = (boot_values * boot_counts).sum(axis=1) / boot_counts.sum(axis=1)
                    positive = negative = ties = 0
                else:
                    estimate_b = float(sums_b.sum() / denom)
                    estimate_diff = float((sums_a - sums_b).sum() / denom)
                    diffs = (sums_a - sums_b) / counts
                    indices = make_bootstrap_indices(
                        draw_cache, group_ids, n_boot, rng,
                    )
                    boot_diffs = diffs[indices]
                    boot_counts = counts[indices]
                    bs = (boot_diffs * boot_counts).sum(axis=1) / boot_counts.sum(axis=1)
                    positive = int(np.sum(diffs > 0))
                    negative = int(np.sum(diffs < 0))
                    ties = int(np.sum(diffs == 0))
                n_groups = len(group_ids)
            else:
                group_a = sums_a / counts
                estimate_a = float(group_a.mean())
                if sums_b is None:
                    estimate_b = np.nan
                    estimate_diff = estimate_a
                    indices = make_bootstrap_indices(
                        draw_cache, group_ids, n_boot, rng,
                    )
                    bs = group_a[indices].mean(axis=1)
                    positive = negative = ties = 0
                else:
                    group_b = sums_b / counts
                    estimate_b = float(group_b.mean())
                    estimate_diff = float((group_a - group_b).mean())
                    indices = make_bootstrap_indices(
                        draw_cache, group_ids, n_boot, rng,
                    )
                    bs = (group_a - group_b)[indices].mean(axis=1)
                    positive = int(np.sum(group_diffs > 0))
                    negative = int(np.sum(group_diffs < 0))
                    ties = int(np.sum(group_diffs == 0))
                n_groups = len(group_ids)
            if n_groups:
                lo, hi = (float(value) for value in np.quantile(bs, [0.025, 0.975]))
            output.append({
                "population": population,
                "population_label": label,
                "estimand": estimand,
                "statistic_type": statistic_type,
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "strongest_nonvisual_baseline": best_baseline,
                "n_series": int(series_count),
                "n_groups": int(n_groups),
                "estimate_a": estimate_a,
                "estimate_b": estimate_b,
                "estimate_diff_a_minus_b": estimate_diff,
                "ci95_low": lo,
                "ci95_high": hi,
                "bootstrap_replicates": n_boot,
                "seed": seed,
                "groups_a_minus_b_positive": positive,
                "groups_a_minus_b_negative": negative,
                "groups_a_minus_b_tie": ties,
            })

        for metric in BOOTSTRAP_METRICS:
            # One-arm group means.
            for method in METHOD_ORDER:
                valid = part[
                    np.isfinite(pd.to_numeric(part[metric], errors="coerce"))
                    & part["method"].eq(method)
                ]
                grouped = valid.groupby("stat_group_id")[metric].agg(["sum", "count"])
                grouped = grouped.loc[grouped["count"] > 0].sort_index()
                group_ids = tuple(grouped.index.astype(str))
                append_result(
                    "arm_mean", metric, method, "",
                    group_ids,
                    grouped["sum"].to_numpy(float),
                    None,
                    grouped["count"].to_numpy(float),
                    len(valid),
                )

            comparisons = list(CONTRASTS) + [(
                f"PCW_x30 − strongest baseline ({best_baseline})",
                "PCW_x30", best_baseline,
            )]
            for contrast_label, method_a, method_b in comparisons:
                wide = part.pivot_table(
                    index=["id", "stat_group_id"], columns="method",
                    values=metric, aggfunc="mean",
                )
                if method_a not in wide or method_b not in wide:
                    paired = pd.DataFrame(columns=[method_a, method_b])
                else:
                    paired = wide[[method_a, method_b]].dropna()
                if paired.empty:
                    grouped = pd.DataFrame(columns=["sum_a", "sum_b", "count"])
                else:
                    grouped = paired.assign(
                        diff=paired[method_a] - paired[method_b],
                    ).groupby(level="stat_group_id").agg(
                        sum_a=(method_a, "sum"),
                        sum_b=(method_b, "sum"),
                        count=(method_a, "count"),
                        sum_diff=("diff", "sum"),
                    )
                    grouped = grouped.sort_index()
                group_ids = tuple(grouped.index.astype(str))
                if group_ids:
                    sums_a = grouped["sum_a"].to_numpy(float)
                    sums_b = grouped["sum_b"].to_numpy(float)
                    counts = grouped["count"].to_numpy(float)
                    group_diffs = grouped["sum_diff"].to_numpy(float) / counts
                else:
                    sums_a = sums_b = counts = np.asarray([], dtype=float)
                    group_diffs = np.asarray([], dtype=float)
                append_result(
                    f"paired_difference:{contrast_label}", metric,
                    method_a, method_b, group_ids, sums_a, sums_b, counts,
                    len(paired), group_diffs,
                )
    return pd.DataFrame(output)


def select_strongest_baseline(frame: pd.DataFrame) -> tuple[str, dict[str, float]]:
    values = {}
    all_rows = frame
    for method in BASELINE_METHODS:
        rows = all_rows[
            all_rows["method"].eq(method)
            & np.isfinite(pd.to_numeric(all_rows["VUS-PR"], errors="coerce"))
        ]
        means = rows.groupby("stat_group_id")["VUS-PR"].mean()
        values[method] = float(means.mean()) if len(means) else float("nan")
    best = max(
        BASELINE_METHODS,
        key=lambda method: (
            values[method] if np.isfinite(values[method]) else -np.inf,
            method,
        ),
    )
    if not np.isfinite(values[best]):
        raise ValueError("all non-visual baselines have undefined DEV VUS-PR")
    return best, values


def fmt(value, digits: int = 4) -> str:
    if value is None or not np.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def bootstrap_row(
    boot: pd.DataFrame, population: str, metric: str, method: str,
) -> pd.Series | None:
    selected = boot[
        boot["population"].eq(population)
        & boot["metric"].eq(metric)
        & boot["statistic_type"].eq("arm_mean")
        & boot["method_a"].eq(method)
    ]
    return None if selected.empty else selected.iloc[0]


def contrast_row(
    boot: pd.DataFrame, population: str, metric: str, method_a: str, method_b: str,
) -> pd.Series | None:
    selected = boot[
        boot["population"].eq(population)
        & boot["metric"].eq(metric)
        & boot["statistic_type"].str.startswith("paired_difference:")
        & boot["method_a"].eq(method_a)
        & boot["method_b"].eq(method_b)
    ]
    return None if selected.empty else selected.iloc[0]


def make_report(
    path: Path,
    run: dict,
    frame: pd.DataFrame,
    metrics: pd.DataFrame,
    boot: pd.DataFrame,
    best_baseline: str,
    baseline_means: dict[str, float],
    n_boot: int,
    seed: int,
    workers: int,
    input_hashes: dict[str, str],
) -> None:
    generated = datetime.now(timezone.utc).isoformat()
    lines = [
        "# Stage 4 DEV 官方對照表（dev_core）",
        "",
        f"- 產生時間：`{generated}`",
        "- 範圍：僅 completed `dev_core` manifest 列出的 600 個 DEV logical IDs：UCR Archive 250 + TSB-AD-U 官方 Eva 350。",
        "- DEV-A、DEV-B 均為已曝光開發資料；本分析明確讀取這 600 個 DEV label records。",
        "- 輸入 allowlist 只從 `dev_core_manifest.json` 取得；未讀 INCART、MCM、Stage 1 CONFIRM 或任何 sealed 路徑。",
        f"- 指標 worker：{workers} 個 CPU processes（外層以 `nice` 執行）；bootstrap：source-group paired bootstrap，{n_boot:,} 次，seed=`{seed}`。",
        "- 官方主指標：TSB-AD `get_metrics` 預設 `version=opt, thre=250` 的 whole-series VUS-PR；sliding window 使用原始 x 的 `find_length_rank(rank=1)`。另列同一官方呼叫的 whole-series AUC-PR。",
        "- 3 條 UCR 序列的 anomaly 起訖相同、實際 DEV label 全零；TSB-AD v1.5 `RangeAUC_volume_opt` 會因沒有 anomaly interval 而 `IndexError`。依官方套件同一 `basic_metricor.metric_PR` 保留 AUC-PR；VUS-PR 明確標為 `undefined_no_positive_events`（NA），不把 library crash 當成分數。",
        "- 操作點：每序列只用 `train_end` 前正常訓練前綴分數的 99.5th percentile 作門檻；在後綴 test 區計算事件召回（±8 點容差）、point FAR、false episode 數及每千點率。episode 以 ≤8 點間隔合併。",
        "- `FIXED_LMP` 是 FIXED 的 LMP readout；`FIXED_PONLY` 是 FIXED 的 P-only readout。raw/PCW 四臂只有 P-only 分數，因此第一項配對對比是 `RAW_k3 − FIXED_PONLY`（readout 相同）。",
        f"- 最強非視覺基線以全 DEV source-group macro VUS-PR 選定：**{best_baseline}**；各候選均值：" +
        ", ".join(f"`{name}`={fmt(value)}" for name, value in baseline_means.items()) + "。此選擇與比較均為描述性，不作獨立確認或多重比較推論。",
        f"- raw-SHA aliases：bootstrap 以 `groups_v1.csv` / `dev_split_v1.csv` 的 `group_id` 為來源組；69 個 alias/source 配對合併到 {frame.loc[frame['is_raw_sha_alias'], 'stat_group_id'].nunique()} 個來源組，確保同組抽樣。官方 Eva-350 文獻對照表仍保留原始 350 條系列，不刪除 69 個官方成員；其 paired CI 以 source groups 為 cluster。",
        "- `TSB Eva UCR-linked` 分層定義為 TSB-AD-U 官方 Eva 中 `family=UCR`（70 條，其中 69 條 raw-SHA aliases）；`multi-event` 為其餘 Eva 序列中 `event_count>1`；`non-UCR other` 為其餘 Eva 序列。四類與 UCR Archive 互斥。",
        "- DEV 分層的估計量為每來源組等權的 group macro；Eva-350 對文獻的點估計為 350-series arithmetic mean，CI 以來源組 cluster resampling 保留群內成員數。所有 paired CI 都在成對有效來源組上計算。",
        "- 95% CI 為 bootstrap percentile interval；`positive/negative/tie` 只計來源組內配對差方向，不是 p 值；沒有顯著性或因果宣稱。",
        "- 每序列 CSV 保留每個 logical ID 的分數列，因此同一 alias group 可有多個官方資料集列；推論時按來源組合併/抽樣。",
        "",
        "## Cohort 盤點",
        "",
        "| Split | 分層 | 序列數 | 合併後來源組數 |",
        "|---|---|---:|---:|",
    ]
    for split in ("DEV-A", "DEV-B"):
        for stratum in (
            "UCR Archive", "TSB Eva UCR-linked", "multi-event", "non-UCR other",
        ):
            part = frame[(frame["split"] == split) & (frame["stratum"] == stratum)]
            lines.append(
                f"| {split} | {stratum} | {len(part)} | {part['stat_group_id'].nunique()} |"
            )
    lines += [
        f"| ALL DEV | 全部 | {len(frame)} | {frame['stat_group_id'].nunique()} |",
        f"| TSB-AD Eva | 官方 350 | {int(frame['eva_member'].sum())} | "
        f"{frame.loc[frame['eva_member'], 'stat_group_id'].nunique()} |",
        "",
        "## TSB-AD 官方 Eva 350 整體（系列等權，whole-series）",
        "",
        "| 方法 | VUS-PR | AUC-PR | VUS/AUC 有效數 | 事件召回 | point FAR | false episodes/test | false episodes/1k test points |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    eva = metrics[(metrics["dataset"] == "TSB-AD-U") & metrics["eva_member"]]
    for method in METHOD_ORDER:
        part = eva[eva["method"] == method]
        vals = [part[column].mean() for column in (
            "VUS-PR", "AUC-PR", "event_recall", "point_FAR",
            "false_episodes", "false_episodes_per_1000",
        )]
        valid_counts = (
            int(part["VUS-PR"].notna().sum()),
            int(part["AUC-PR"].notna().sum()),
        )
        lines.append(
            "| " + method + " | " + fmt(vals[0]) + " | " + fmt(vals[1]) +
            f" | {valid_counts[0]}/{valid_counts[1]} | " +
            " | ".join(fmt(x) for x in vals[2:]) + " |"
        )
    lines += [
        "",
        "## 全 DEV source-group macro",
        "",
        "| 方法 | VUS-PR（95% 組級 CI） | AUC-PR（95% 組級 CI） | 事件召回 | point FAR | false episodes/test | false episodes/1k |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHOD_ORDER:
        vus = bootstrap_row(boot, "ALL_DEV", "VUS-PR", method)
        auc = bootstrap_row(boot, "ALL_DEV", "AUC-PR", method)
        other = [
            bootstrap_row(boot, "ALL_DEV", metric, method)
            for metric in (
                "event_recall", "point_FAR", "false_episodes",
                "false_episodes_per_1000",
            )
        ]
        ci = lambda row: (
            "NA" if row is None else
            f"{fmt(row['estimate_a'])} [{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}]"
        )
        lines.append(
            f"| {method} | {ci(vus)} | {ci(auc)} | "
            + " | ".join(ci(row) for row in other) + " |"
        )
    lines += [
        "",
        "## 主比較：VUS-PR paired source-group bootstrap",
        "",
        "下表報告每來源組等權的平均配對差及 95% CI；正值表示方法 A 較高。DEV-A/DEV-B × 四分層的 8 列均保留，另列 ALL DEV。",
        "",
        "| Population | 方法 A − 方法 B | 有效組數 | 平均差 | 95% CI |",
        "|---|---|---:|---:|---:|",
    ]
    primary_comparisons = list(CONTRASTS) + [(
        f"PCW_x30 − strongest baseline ({best_baseline})", "PCW_x30", best_baseline,
    )]
    for population, label, _, _ in population_specs(frame):
        if population == "EVA_350":
            continue
        for contrast_label, method_a, method_b in primary_comparisons:
            row = contrast_row(boot, population, "VUS-PR", method_a, method_b)
            if row is None:
                lines.append(f"| {label} | {contrast_label} | 0 | NA | NA |")
            else:
                lines.append(
                    f"| {label} | {contrast_label} | {int(row['n_groups'])} | "
                    f"{fmt(row['estimate_diff_a_minus_b'])} | "
                    f"[{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}] |"
                )
    lines += [
        "",
        "## 來源組 macro VUS-PR 分層明細",
        "",
        "| Split / 分層 | N series / groups | " + " | ".join(METHOD_ORDER) + " |",
        "|---|---:|" + "---:|" * len(METHOD_ORDER),
    ]
    for population, label, _, _ in population_specs(frame):
        if population in {"EVA_350"}:
            continue
        part = frame if population == "ALL_DEV" else None
        if population == "ALL_DEV":
            n_series = len(frame)
            n_groups = frame["stat_group_id"].nunique()
        else:
            split, stratum = population.split("|", 1)
            part = frame[(frame["split"] == split) & (frame["stratum"] == stratum)]
            n_series, n_groups = len(part), part["stat_group_id"].nunique()
        cells = [f"{n_series} / {n_groups}"]
        for method in METHOD_ORDER:
            row = bootstrap_row(boot, population, "VUS-PR", method)
            cells.append(fmt(row["estimate_a"]) if row is not None else "NA")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 指標定義與重現資訊",
        "",
        f"- 官方 metric 實作：`harness/s4_metrics.py::evaluate_one` → `TSB_AD.evaluation.metrics.get_metrics`；VUS-PR/AUC-PR 使用 `whole_series` scope。`agents/S4_MAIN/analyze_bench.py` 只彙總既有 `bench_v1` 長表且未涵蓋 dev_core 600-ID allowlist、Eva aliases 與本次交叉分層，因此本次以 `agents/S4_BENCH/analyze_dev_core.py` 作為等價計算/彙總器，直接重用官方 harness evaluator。",
        "- 每序列 false episode 原始數由同一 `evaluate_one` episode merge / ±8 event-overlap 邏輯直接記錄；另列 `/1000 test points` rate。",
        f"- workers=`{workers}`（上限 3），bootstrap replicates=`{n_boot}`，seed=`{seed}`；輸出 per-series rows=`{len(metrics)}`。",
        "- 資料使用範圍只有 DEV split labels 與 dev_core 分數；未載入或遍歷其他 benchmark / sealed 資料。",
        "",
        "輸入 SHA-256：",
        "",
    ]
    for name, digest in input_hashes.items():
        lines.append(f"- `{name}`: `{digest}`")
    lines += [
        "",
        f"dev_core manifest SHA-256：`{sha256(Path(run['_manifest_path']))}`。",
        "",
        "輸出：`S4_BENCH_DEV_per_series_metrics.csv`、`S4_BENCH_DEV_group_bootstrap.csv`。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--groups-manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--vit-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True,
                        help="campaign/baselines directory containing <id-hash>.npz")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 3:
        parser.error("--workers must be between 1 and 3")
    if args.bootstrap != BOOTSTRAP_DEFAULT:
        parser.error(f"this preregistered report requires --bootstrap {BOOTSTRAP_DEFAULT}")

    paths = {
        "run_manifest": args.run_manifest,
        "dev_manifest": args.dev_manifest,
        "split_manifest": args.split_manifest,
        "groups_manifest": args.groups_manifest,
        "data_dir": args.data_dir,
        "vit_dir": args.vit_dir,
        "baseline_dir": args.baseline_dir,
        "out_dir": args.out_dir,
    }
    for name, path in list(paths.items()):
        if name == "out_dir":
            continue
        paths[name] = path.expanduser().resolve(strict=True)
        if "sealed" in paths[name].parts:
            parser.error(f"refusing sealed path: {paths[name]}")
    out_dir = args.out_dir.expanduser().resolve()
    if "sealed" in out_dir.parts:
        parser.error(f"refusing sealed output path: {out_dir}")
    allowed_existing = {".work"}
    if out_dir.exists() and any(
        child.name not in allowed_existing for child in out_dir.iterdir()
    ):
        parser.error(f"refusing to overwrite output directory with existing deliverables: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    run, metadata, alias_pairs = build_scope(
        paths["run_manifest"], paths["dev_manifest"],
        paths["split_manifest"], paths["groups_manifest"],
    )
    run["_manifest_path"] = str(paths["run_manifest"])
    manifest_entries = {str(item["id"]): item for item in run["series"]}
    baseline_entries = {str(item["id"]): item for item in run["cpu_baselines"]}
    input_hashes = {
        name: sha256(path)
        for name, path in (
            ("dev_core_manifest.json", paths["run_manifest"]),
            ("dev_series_v1.csv", paths["dev_manifest"]),
            ("dev_split_v1.csv", paths["split_manifest"]),
            ("groups_v1.csv", paths["groups_manifest"]),
            ("s4_metrics.py", Path(s4_metrics.__file__).resolve()),
            ("analyze_dev_core.py", Path(__file__).resolve()),
        )
    }
    cache_root = out_dir / ".work"
    cache_root.mkdir(exist_ok=True)
    tasks = []
    for row in metadata.itertuples(index=False):
        if row.id not in baseline_entries or row.id not in manifest_entries:
            raise ValueError(f"{row.id}: missing score provenance entry")
        task_signature = {
            "id": row.id,
            "manifest_inputs": input_hashes,
            "gpu_artifact_sha256": manifest_entries[row.id]["output_sha256"],
            "cpu_artifact_sha256": baseline_entries[row.id]["output_sha256"],
        }
        cache_key = hashlib.sha256(
            json.dumps(task_signature, sort_keys=True).encode()
        ).hexdigest()
        tasks.append({
            "id": row.id, "dataset": row.dataset, "family": row.family,
            "T": row.T, "train_end": row.train_end,
            "event_count": row.event_count, "raw_sha256": row.raw_sha256,
            "z_sha256": row.z_sha256,
            "cache_key": cache_key,
            "data_dir": str(paths["data_dir"]),
            "vit_dir": str(paths["vit_dir"]),
            "baseline_dir": str(paths["baseline_dir"]),
        })

    evaluated_rows = []
    errors = []
    futures_to_tasks = {}
    cache_hits = 0
    print(
        f"scope_preflight=passed logical_ids={len(tasks)} aliases={len(alias_pairs)} "
        f"workers={args.workers} only_dev=True sealed_paths_read=False",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task in tasks:
            cache_path = cache_root / f"{task['cache_key']}.json"
            if cache_path.is_file():
                cached = json.loads(cache_path.read_text())
                if (
                    cached.get("cache_key") != task["cache_key"]
                    or cached.get("id") != task["id"]
                    or not isinstance(cached.get("rows"), list)
                ):
                    raise ValueError(f"invalid metric checkpoint: {cache_path}")
                evaluated_rows.extend(cached["rows"])
                cache_hits += 1
            else:
                futures_to_tasks[pool.submit(evaluate_one_task, task)] = task
        for done, future in enumerate(as_completed(futures_to_tasks), start=1):
            task = futures_to_tasks[future]
            sid = task["id"]
            result = future.result()
            metric_rows = result["rows"]
            errors.extend({
                "id": sid,
                "method": row["method"],
                "error": str(row["value"]),
            } for row in metric_rows if row["metric"] == "official_error")
            evaluated_rows.extend(metric_rows)
            cache_path = cache_root / f"{task['cache_key']}.json"
            temp_path = cache_path.with_suffix(f".json.tmp.{os.getpid()}")
            temp_path.write_text(json.dumps({
                "cache_key": task["cache_key"],
                "id": sid,
                "rows": metric_rows,
            }, allow_nan=True))
            temp_path.replace(cache_path)
            if done % 10 == 0 or done == len(futures_to_tasks):
                print(f"evaluated={done}/{len(tasks)} id={sid}", flush=True)
    print(f"metric_checkpoint_hits={cache_hits}/{len(tasks)}", flush=True)
    if len({row["id"] for row in evaluated_rows}) != 600:
        raise ValueError("official metric run did not evaluate all 600 requested IDs")
    if errors:
        print(f"official_metric_errors={json.dumps(errors, sort_keys=True)}", flush=True)
        raise RuntimeError(
            f"official TSB-AD metric failed for {len(errors)} ID-method pairs"
        )

    per_series_rows = []
    metric_rows_by_id = {}
    for row in evaluated_rows:
        metric_rows_by_id.setdefault(row["id"], []).append(row)
    for metadata_row in metadata.itertuples(index=False):
        base = metadata_row._asdict()
        for method in METHOD_ORDER:
            lookup = metric_lookup(metric_rows_by_id[metadata_row.id])
            record = {
                **base,
                "method": method,
                "VUS-PR_status": (
                    "undefined_no_positive_events"
                    if int(metadata_row.event_count) == 0 else "defined"
                ),
            }
            for output_name, (metric, scope) in METRIC_COLUMNS.items():
                record[output_name] = lookup.get((method, metric, scope), np.nan)
            record["test_points"] = max(
                0, int(metadata_row.T) - int(metadata_row.train_end),
            )
            record["train_windows_240_60"] = max(
                0,
                (int(metadata_row.train_end) - s4_metrics.W) // s4_metrics.STEP + 1,
            )
            per_series_rows.append(record)
    metrics = pd.DataFrame(per_series_rows)
    if len(metrics) != 6000:
        raise AssertionError(f"expected 6000 ID × method rows, got {len(metrics)}")
    best_baseline, baseline_means = select_strongest_baseline(metrics)
    boot = summarize_bootstrap(
        metrics, args.bootstrap, args.seed, best_baseline,
    )
    per_series_path = out_dir / "S4_BENCH_DEV_per_series_metrics.csv"
    bootstrap_path = out_dir / "S4_BENCH_DEV_group_bootstrap.csv"
    table_path = out_dir / "S4_BENCH_DEV_TABLE.md"
    for path in (per_series_path, bootstrap_path, table_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    metrics.to_csv(per_series_path, index=False, na_rep="")
    boot.to_csv(bootstrap_path, index=False, na_rep="")

    make_report(
        table_path, run, metadata, metrics, boot, best_baseline,
        baseline_means, args.bootstrap, args.seed, args.workers, input_hashes,
    )
    evaluation = {
        "schema": "stage4-dev-core-official-metrics-v1",
        "status": "complete",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "logical_series_count": 600,
        "metric_series_rows": len(metrics),
        "methods": METHOD_ORDER,
        "metrics": list(METRIC_COLUMNS),
        "official_metric_function": (
            "TSB_AD.evaluation.metrics.get_metrics via s4_metrics.evaluate_one"
        ),
        "official_vus_pr": {
            "scope": "whole_series",
            "version": "opt",
            "threshold_grid": 250,
            "sliding_window": "find_length_rank(raw_x, rank=1)",
        },
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_seed": args.seed,
        "workers": args.workers,
        "strongest_nonvisual_baseline": best_baseline,
        "baseline_group_macro_vuspr": baseline_means,
        "official_metric_error_ids": errors,
        "alias_pair_count": len(alias_pairs),
        "labels_read": True,
        "label_scope": "600 IDs in completed dev_core manifest only; DEV-A and DEV-B",
        "sealed_paths_read": False,
        "incart_mcm_stage1_confirm_read": False,
        "metrics_computed": True,
        "input_sha256": input_hashes,
        "output_sha256": {
            path.name: sha256(path)
            for path in (per_series_path, bootstrap_path, table_path)
        },
        "package_versions": s4_metrics.package_versions(),
    }
    (out_dir / "evaluation_run.json").write_text(
        json.dumps(evaluation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "complete",
        "ids": 600,
        "per_series_method_rows": len(metrics),
        "group_bootstrap_rows": len(boot),
        "strongest_nonvisual_baseline": best_baseline,
        "official_metric_error_ids": errors,
        "labels_read": True,
        "sealed_paths_read": False,
        "workers": args.workers,
        "seed": args.seed,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
