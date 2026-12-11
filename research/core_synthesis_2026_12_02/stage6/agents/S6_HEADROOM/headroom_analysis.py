#!/usr/bin/env python3
"""Group-bootstrap analysis and report for PREREG_HEADROOM v1."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE6 = HERE.parents[1]
RESEARCH = STAGE6.parent
GEO_DIR = STAGE6 / "agents/S6_GEO"
W0_DIR = STAGE6 / "agents/S6_W0"
for path in (GEO_DIR, W0_DIR, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import geo_eval
import geo_run
from headroom_core import points_near_events
from s6_analysis import fixed_candidate_budget

SEED = 202712111101
N_BOOT = 10_000
STRATA = ("ALL", "UCR", "MULTI", "NONUCR")
THREE = ("UCR", "MULTI", "NONUCR")
ARMS = ("H0", "H-R", "H-Q", "H-RQ")
SHAM_ARMS = ("H-R-sham", "H-Q-sham")
STATS = ("x30", "k3")
HEADROOMS = {
    "headroom_R": ("vus_H-R_x30", "vus_H0_x30"),
    "headroom_Q": ("vus_H-Q_x30", "vus_H0_x30"),
    "headroom_RQ": ("vus_H-RQ_x30", "vus_H0_x30"),
}
METRICS = {
    "VUS-PR": "VUS-PR",
    "AP": "AUC-PR",
    "recall1pct": "event_recall",
    "coverage_long": "coverage_long",
}


def bootstrap_ci(values: np.ndarray, seed: int = SEED, n_boot: int = N_BOOT) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("bootstrap requires a nonempty finite vector")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def group_means(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    complete = frame.dropna(subset=columns)
    if complete.empty:
        return pd.DataFrame(columns=columns)
    return complete.groupby("group_id", sort=True)[columns].mean()


def contrast(frame: pd.DataFrame, plus: str, minus: str, stratum: str) -> dict:
    subset = frame if stratum == "ALL" else frame[frame["stratum"] == stratum]
    groups = group_means(subset, [plus, minus])
    if groups.empty:
        return {
            "stratum": stratum,
            "groups": 0,
            "series_used": 0,
            "level_plus": None,
            "level_minus": None,
            "difference": None,
            "ci_low": None,
            "ci_high": None,
        }
    delta = (groups[plus] - groups[minus]).to_numpy(dtype=np.float64)
    low, high = bootstrap_ci(delta)
    return {
        "stratum": stratum,
        "groups": int(len(groups)),
        "series_used": int(subset.dropna(subset=[plus, minus]).shape[0]),
        "level_plus": float(groups[plus].mean()),
        "level_minus": float(groups[minus].mean()),
        "difference": float(delta.mean()),
        "ci_low": low,
        "ci_high": high,
    }


def one_sample_contrast(frame: pd.DataFrame, value: str, stratum: str) -> dict:
    subset = frame if stratum == "ALL" else frame[frame["stratum"] == stratum]
    groups = group_means(subset, [value])
    if groups.empty:
        return {"stratum": stratum, "groups": 0, "series_used": 0, "difference": None, "ci_low": None, "ci_high": None}
    delta = groups[value].to_numpy(dtype=np.float64)
    low, high = bootstrap_ci(delta)
    return {
        "stratum": stratum,
        "groups": int(len(groups)),
        "series_used": int(subset[value].notna().sum()),
        "difference": float(delta.mean()),
        "ci_low": low,
        "ci_high": high,
    }


def level(frame: pd.DataFrame, value: str, stratum: str) -> dict:
    subset = frame if stratum == "ALL" else frame[frame["stratum"] == stratum]
    groups = group_means(subset, [value])
    return {
        "groups": int(len(groups)),
        "series_used": int(subset[value].notna().sum()),
        "mean": float(groups[value].mean()) if len(groups) else None,
    }


def build_frame(out_dir: Path, pool: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in pool.itertuples(index=False):
        record_path = out_dir / "metrics" / f"{row.series}.json"
        if not record_path.is_file():
            raise FileNotFoundError(f"missing evaluation record: {record_path}")
        record = json.loads(record_path.read_text())
        out = {
            "series": str(row.series),
            "group_id": str(row.group_id),
            "stratum": str(row.stratum),
            "n_events": int(record["n_events"]),
            "event_lengths": [int(x) for x in record["event_lengths"]],
            "median_event_length": float(np.median(record["event_lengths"])),
            "T": int(record["T"]),
            "eval_seconds": float(record.get("eval_seconds", float("nan"))),
        }
        for key, values in record["metrics"].items():
            stat = key.rsplit("_", 1)[1]
            arm = key[: -(len(stat) + 1)]
            out[f"vus_{arm}_{stat}"] = values.get("VUS-PR", np.nan)
            out[f"ap_{arm}_{stat}"] = values.get("AUC-PR", np.nan)
            out[f"rec_{arm}_{stat}"] = values.get("event_recall", np.nan)
            out[f"covlong_{arm}_{stat}"] = values.get("coverage_long", np.nan)
            out[f"covall_{arm}_{stat}"] = values.get("coverage_all", np.nan)
        rows.append(out)
    frame = pd.DataFrame(rows)

    # Sequence-level bins are used for VUS/AP strata.  A sequence with multiple
    # events is assigned by its median duration; event-level recall is also
    # reported separately below by pooled-event tercile.
    count_bin = np.select(
        [frame["n_events"] == 1, frame["n_events"].between(2, 5), frame["n_events"] > 5],
        ["1", "2-5", ">5"],
        default="invalid",
    )
    frame["event_count_bin"] = count_bin
    event_lengths = np.asarray(
        [length for lengths in frame["event_lengths"] for length in lengths],
        dtype=np.float64,
    )
    if not len(event_lengths):
        raise RuntimeError("the P5 pool unexpectedly contains no labeled events")
    q1, q2 = np.quantile(event_lengths, [1 / 3, 2 / 3])
    frame["event_length_bin"] = np.where(
        frame["median_event_length"] <= q1,
        "short",
        np.where(frame["median_event_length"] <= q2, "middle", "long"),
    )
    frame.attrs["event_length_tercile_cutpoints"] = [float(q1), float(q2)]

    for stat in STATS:
        for arm in ARMS:
            frame[f"vus_{arm}_{stat}"] = pd.to_numeric(frame[f"vus_{arm}_{stat}"], errors="coerce")
    frame["headroom_R_x30"] = frame["vus_H-R_x30"] - frame["vus_H0_x30"]
    frame["headroom_Q_x30"] = frame["vus_H-Q_x30"] - frame["vus_H0_x30"]
    frame["headroom_RQ_x30"] = frame["vus_H-RQ_x30"] - frame["vus_H0_x30"]
    frame["interaction_x30"] = (
        frame["vus_H-RQ_x30"] - frame["vus_H-R_x30"] - frame["vus_H-Q_x30"] + frame["vus_H0_x30"]
    )
    return frame


def compare_full_h0_parity(out_dir: Path, baseline_dir: Path, pool: pd.DataFrame) -> dict:
    rows = []
    for row in pool.itertuples(index=False):
        name = str(row.series)
        h_metric = json.loads((out_dir / "metrics" / f"{name}.json").read_text())
        g_metric_path = baseline_dir / "metrics" / f"{name}.json"
        h_score_path = out_dir / "scores" / f"{name}.npz"
        g_score_path = baseline_dir / "scores" / f"{name}.npz"
        if not g_metric_path.is_file() or not g_score_path.is_file() or not h_score_path.is_file():
            raise FileNotFoundError(f"{name}: missing GEO G0 parity input")
        g_metric = json.loads(g_metric_path.read_text())
        h_vus = float(h_metric["metrics"]["H0_x30"]["VUS-PR"])
        g_vus = float(g_metric["metrics"]["G0_x30"]["VUS-PR"])
        with np.load(h_score_path, allow_pickle=False) as h, np.load(g_score_path, allow_pickle=False) as g:
            point_eq = {
                stat: bool(np.array_equal(h[f"H0_{stat}"], g[f"G0_{stat}"]))
                for stat in STATS
            }
        rows.append(
            {
                "series": name,
                "H0_x30_VUS_PR": h_vus,
                "G0_x30_VUS_PR": g_vus,
                "vus_exact_equal": h_vus == g_vus,
                "point_scores_equal": point_eq,
            }
        )
    failures = [row for row in rows if not row["vus_exact_equal"]]
    return {
        "status": "PASS" if not failures else "FAIL",
        "n_series": len(rows),
        "n_vus_exact_equal": len(rows) - len(failures),
        "n_x30_point_scores_exact_equal": sum(row["point_scores_equal"]["x30"] for row in rows),
        "n_k3_point_scores_exact_equal": sum(row["point_scores_equal"]["k3"] for row in rows),
        "failures": failures,
    }


def analyze_vus(frame: pd.DataFrame) -> dict:
    contrasts = {}
    for name, (plus, minus) in HEADROOMS.items():
        contrasts[name] = {stratum: contrast(frame, plus, minus, stratum) for stratum in STRATA}
    contrasts["interaction"] = {
        stratum: one_sample_contrast(frame, "interaction_x30", stratum) for stratum in STRATA
    }

    case_strata = {}
    for axis, categories in (
        ("event_count_bin", ("1", "2-5", ">5")),
        ("event_length_bin", ("short", "middle", "long")),
    ):
        case_strata[axis] = {}
        for category in categories:
            subset = frame[frame[axis] == category]
            case_strata[axis][category] = {
                name: (
                    one_sample_contrast(subset, "interaction_x30", "ALL")
                    if name == "interaction"
                    else contrast(subset, plus, minus, "ALL")
                )
                for name, (plus, minus) in {
                    **HEADROOMS,
                    "interaction": ("interaction_x30", "interaction_x30"),
                }.items()
            }
    return {"contrasts": contrasts, "case_strata": case_strata}


def analyze_levels_and_secondary(frame: pd.DataFrame) -> dict:
    levels = {}
    secondary = {}
    for stat in STATS:
        for arm in ARMS:
            for metric, prefix in (
                ("VUS-PR", "vus"),
                ("AP", "ap"),
                ("recall1pct", "rec"),
                ("coverage_long", "covlong"),
            ):
                col = f"{prefix}_{arm}_{stat}"
                levels[f"{metric}|{arm}|{stat}"] = {
                    s: level(frame, col, s) for s in STRATA
                }
                if arm == "H0":
                    continue
                contrast_key = f"{metric}|{arm}-H0|{stat}"
                secondary[contrast_key] = {
                    s: contrast(frame, col, f"{prefix}_H0_{stat}", s) for s in STRATA
                }
    return {"levels": levels, "secondary_contrasts": secondary}


def analyze_shams(frame: pd.DataFrame) -> dict:
    """Group-equal descriptive paired VUS-PR contrasts for the two shams."""
    output = {}
    for stat in STATS:
        for intervention, sham in (("H-R", "H-R-sham"), ("H-Q", "H-Q-sham")):
            output[f"{intervention}_minus_{sham}_{stat}"] = {
                stratum: contrast(
                    frame,
                    f"vus_{intervention}_{stat}",
                    f"vus_{sham}_{stat}",
                    stratum,
                )
                for stratum in STRATA
            }
    return output


def event_recall_by_length_tercile(
    out_dir: Path, pool: pd.DataFrame, cutpoints: tuple[float, float]
) -> dict:
    q1, q2 = cutpoints
    rows = []
    geo_root = Path(os.environ.get("GEO_ROOT", Path.home() / "geo_pilot/core2612"))
    for item in pool.itertuples(index=False):
        name = str(item.series)
        label = np.asarray(np.load(geo_root / f"S5_P4/store/labels/{name}.npy"), dtype=bool)
        if bool(item.crop):
            label = label[:40_000]
        events = geo_eval.events_of(label)
        if not events:
            continue
        tiers = []
        for start, end in events:
            duration = end - start
            tier = "short" if duration <= q1 else ("middle" if duration <= q2 else "long")
            tiers.append((start, end, tier))
        with np.load(out_dir / "scores" / f"{name}.npz", allow_pickle=False) as scores:
            for stat in STATS:
                for arm in ARMS:
                    vector = np.asarray(scores[f"{arm}_{stat}"], dtype=np.float64)
                    budget = int(math.ceil(0.01 * len(vector)))
                    selected = np.zeros(len(vector), dtype=bool)
                    selected[np.argsort(-vector, kind="stable")[:budget]] = True
                    for tier in ("short", "middle", "long"):
                        events_in_tier = [(a, b) for a, b, e in tiers if e == tier]
                        if events_in_tier:
                            recall = float(np.mean([selected[a:b].any() for a, b in events_in_tier]))
                            rows.append(
                                {
                                    "group_id": str(item.group_id),
                                    "series": name,
                                    "tier": tier,
                                    "arm": arm,
                                    "stat": stat,
                                    "event_recall": recall,
                                    "n_events": len(events_in_tier),
                                }
                            )
    data = pd.DataFrame(rows)
    result = {}
    if data.empty:
        return result
    for stat in STATS:
        result[stat] = {}
        for arm in ARMS:
            result[stat][arm] = {}
            for tier in ("short", "middle", "long"):
                subset = data[(data.stat == stat) & (data.arm == arm) & (data.tier == tier)]
                per_group = subset.groupby("group_id", sort=True).event_recall.mean()
                result[stat][arm][tier] = {
                    "groups": int(len(per_group)),
                    "series": int(subset.series.nunique()),
                    "events": int(subset.n_events.sum()),
                    "event_recall_group_equal": float(per_group.mean()) if len(per_group) else None,
                }
    return result


def _sum_reference_support(items: list[dict]) -> dict:
    keys = (
        "original_legal",
        "removed",
        "remaining",
        "x30_aggregation_count",
    )
    result = {f"{key}_sum": int(sum(int(row[key]) for row in items)) for key in keys}
    result["query_windows"] = int(len(items))
    result["fallback_query_windows"] = int(
        sum(bool(row["fallback_to_h0"]) for row in items)
    )
    for key in keys:
        result[f"{key}_mean_per_query"] = (
            result[f"{key}_sum"] / len(items) if items else None
        )
    return result


def _summarize_support_rows(rows: list[dict]) -> dict:
    if not rows:
        return {"series": 0, "groups": 0}
    result = {
        "series": int(len(rows)),
        "groups": int(len({str(row["group_id"]) for row in rows})),
        "events": int(sum(int(row["n_events"]) for row in rows)),
        "normal_points": int(sum(int(row["normal_points"]) for row in rows)),
        "query_windows": int(sum(int(row["query_windows"]) for row in rows)),
    }
    arm_keys = sorted({key for row in rows for key in row["arms"]})
    result["arms"] = {}
    for arm in arm_keys:
        arm_rows = [row["arms"][arm] for row in rows if arm in row["arms"]]
        columns = sorted(
            {
                key
                for row in arm_rows
                for key, value in row.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and "fraction" not in key
                and "_mean_per_query" not in key
                and key != "seed"
            }
        )
        arm_summary = {
            key: int(sum(int(row.get(key, 0)) for row in arm_rows))
            for key in columns
        }
        arm_summary["series"] = int(len(arm_rows))
        if arm_summary.get("query_windows"):
            for key in (
                "original_legal",
                "removed",
                "remaining",
                "x30_aggregation_count",
            ):
                sum_key = f"{key}_sum"
                if sum_key in arm_summary:
                    arm_summary[f"{key}_mean_per_query"] = (
                        arm_summary[sum_key] / arm_summary["query_windows"]
                    )
        if "not_applicable_query_windows" in arm_summary:
            arm_summary["applicable_query_windows"] = (
                arm_summary.get("query_windows", 0)
                - arm_summary["not_applicable_query_windows"]
            )
        if "fallback_query_windows" in arm_summary and arm_summary.get("query_windows"):
            arm_summary["fallback_query_fraction"] = (
                arm_summary["fallback_query_windows"] / arm_summary["query_windows"]
            )
        if "removed_sum" in arm_summary and arm_summary.get("original_legal_sum"):
            arm_summary["removed_fraction"] = (
                arm_summary["removed_sum"] / arm_summary["original_legal_sum"]
            )
        if "normal_points_rewritten" in arm_summary and arm_summary.get("normal_points"):
            arm_summary["normal_points_rewritten_fraction"] = (
                arm_summary["normal_points_rewritten"] / arm_summary["normal_points"]
            )
        if "normal_points_without_eligible_view" in arm_summary and arm_summary.get("normal_points"):
            arm_summary["normal_points_without_eligible_view_fraction"] = (
                arm_summary["normal_points_without_eligible_view"]
                / arm_summary["normal_points"]
            )
        if "near_event_240_normal_points_rewritten" in arm_summary and arm_summary.get("near_event_240_normal_points"):
            arm_summary["near_event_240_rewritten_fraction"] = (
                arm_summary["near_event_240_normal_points_rewritten"]
                / arm_summary["near_event_240_normal_points"]
            )
        if "near_event_240_normal_points_without_eligible_view" in arm_summary and arm_summary.get("near_event_240_normal_points"):
            arm_summary["near_event_240_without_clean_view_fraction"] = (
                arm_summary["near_event_240_normal_points_without_eligible_view"]
                / arm_summary["near_event_240_normal_points"]
            )
        result["arms"][arm] = arm_summary
    return result


def support_receipts(out_dir: Path, pool: pd.DataFrame) -> dict:
    """Per-series, stratum, and group support counts for every scored arm."""
    rows = []
    for item in pool.itertuples(index=False):
        path = out_dir / "scores" / f"{item.series}.npz"
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
        support = {
            "series": str(item.series),
            "group_id": str(item.group_id),
            "stratum": str(item.stratum),
            "n_events": int(metadata["support_by_arm"]["H0"]["events"]),
            "normal_points": int(metadata["support_by_arm"]["H0"]["normal_points"]),
            "query_windows": int(metadata["n_windows"]),
            "arms": {},
        }
        support["arms"]["H0"] = {
            "query_windows": int(metadata["n_windows"]),
            "events": support["n_events"],
            "normal_points": support["normal_points"],
        }
        hr_refs = metadata["query_reference_support"]
        hr = _sum_reference_support(hr_refs)
        hr.update(
            {
                "removed_fraction": (
                    hr["removed_sum"] / hr["original_legal_sum"]
                    if hr["original_legal_sum"]
                    else None
                ),
                "affected_events": int(metadata["support_by_arm"]["H-R"]["affected_events"]),
                "affected_normal_points": int(
                    metadata["support_by_arm"]["H-R"]["affected_normal_points"]
                ),
            }
        )
        support["arms"]["H-R"] = hr
        hrq_reference_support = dict(hr)
        support["arms"]["H-RQ_references"] = hrq_reference_support
        hr_sham_receipt = metadata["H-R-sham"]
        hr_sham = _sum_reference_support(hr_sham_receipt["query_reference_support"])
        hr_sham["not_applicable_query_windows"] = int(
            hr_sham_receipt["not_applicable_query_windows"]
        )
        hr_sham["removed_fraction"] = (
            hr_sham["removed_sum"] / hr_sham["original_legal_sum"]
            if hr_sham["original_legal_sum"]
            else None
        )
        support["arms"]["H-R-sham"] = hr_sham
        for stat in STATS:
            for arm in ("H-Q", "H-RQ"):
                receipt = metadata["q_receipts"][stat][arm]
                support["arms"].setdefault(f"{arm}_{stat}", {}).update(
                    {
                        key: int(value)
                        for key, value in receipt.items()
                        if isinstance(value, (int, np.integer))
                    }
                )
                support["arms"][f"{arm}_{stat}"]["normal_points_rewritten_fraction"] = float(
                    receipt["normal_points_rewritten_fraction"]
                )
                support["arms"][f"{arm}_{stat}"][
                    "normal_points_without_eligible_view_fraction"
                ] = float(receipt["normal_points_without_eligible_view_fraction"])
                support["arms"][f"{arm}_{stat}"][
                    "near_event_240_normal_points_rewritten_fraction"
                ] = (
                    receipt["near_event_240_normal_points_rewritten"]
                    / receipt["near_event_240_normal_points"]
                    if receipt["near_event_240_normal_points"]
                    else None
                )
                support["arms"][f"{arm}_{stat}"][
                    "near_event_240_normal_points_without_eligible_view_fraction"
                ] = (
                    receipt["near_event_240_normal_points_without_eligible_view"]
                    / receipt["near_event_240_normal_points"]
                    if receipt["near_event_240_normal_points"]
                    else None
                )
            receipt = metadata["q_receipts"][stat]["H-Q-sham"]
            support["arms"].setdefault(f"H-Q-sham_{stat}", {}).update(
                {
                    key: int(value)
                    for key, value in receipt.items()
                    if isinstance(value, (int, np.integer))
                }
            )
        rows.append(support)

    by_stratum = {}
    for stratum in STRATA:
        selected = rows if stratum == "ALL" else [row for row in rows if row["stratum"] == stratum]
        by_stratum[stratum] = _summarize_support_rows(selected)
    by_group = {}
    for group_id in sorted({row["group_id"] for row in rows}):
        selected = [row for row in rows if row["group_id"] == group_id]
        by_group[group_id] = {
            "strata": sorted({row["stratum"] for row in selected}),
            **_summarize_support_rows(selected),
        }
    return {
        "sham": {
            "root_seed": 20261211,
            "series_seed": "first 32 bits of SHA-256(series id)",
            "effective_seed": "SeedSequence([root_seed, series_seed]); reused for H-Q-sham per x30/k3 series",
        },
        "definition": {
            "H-R_affected": "an event/normal point is affected when covered by any query view with at least one reference removed",
            "event_240_range": "normal points within 240 samples before/after any labeled event",
            "H-R_remaining": "locally legal references remaining after the anomaly-overlap mask, before any <3-reference fallback; fallback status is reported separately",
            "H-R_x30_aggregation_count": "number of lowest-distance references actually averaged; H-R fallback reports the H0 aggregation count",
        },
        "by_stratum": by_stratum,
        "by_group": by_group,
        "per_series": rows,
    }


def _point_budget_threshold(scores: np.ndarray, fraction: float = 0.01) -> float:
    values = np.asarray(scores, dtype=np.float64)
    budget = max(1, int(math.ceil(fraction * len(values))))
    order = np.argsort(-values, kind="stable")
    return float(values[order[budget - 1]])


def _candidate_event_details(
    scores: np.ndarray, labels: np.ndarray, events: list[tuple[int, int]]
) -> tuple[dict, list[dict]]:
    """Use the frozen W2-Q fixed_candidate_budget selector; add event diagnostics."""
    selected = fixed_candidate_budget(
        scores,
        labels,
        window=240,
        stride=60,
        fractions=(1,),
        primary_fraction=1.0,
        nms_distance=120,
    )
    if selected["status"] != "OK":
        raise RuntimeError("event bridge encountered a sequence with no labeled events")
    candidate = selected["fractions"]["1%"]
    starts = [int(start) for start in candidate["selected_starts"]]
    budget = int(candidate["budget"])
    details = []
    for event_index, (begin, end) in enumerate(events, 1):
        hit_candidates = [
            (rank, start)
            for rank, start in enumerate(starts, 1)
            if start < end and start + 240 > begin
        ]
        covered = np.zeros(end - begin, dtype=bool)
        candidate_point_intersections = 0
        for _rank, start in hit_candidates:
            left = max(begin, start)
            right = min(end, start + 240)
            covered[left - begin : right - begin] = True
            candidate_point_intersections += right - left
        details.append(
            {
                "event_index": event_index,
                "hit": bool(hit_candidates),
                "first_hit_rank": hit_candidates[0][0] if hit_candidates else None,
                "first_hit_candidate_start": hit_candidates[0][1] if hit_candidates else None,
                "overlapping_selected_candidates": int(len(hit_candidates)),
                "point_coverage": (
                    float(covered.mean()) if end > begin else None
                ),
                "covered_event_points": int(covered.sum()),
                "duplicate_candidate_points_in_event": int(
                    candidate_point_intersections - int(covered.sum())
                ),
            }
        )
    unique_points = int(candidate["unique_point_coverage"])
    duplicate_budget_points = max(0, len(starts) * 240 - unique_points)
    return (
        {
            "candidate_budget": budget,
            "selected_candidates": int(len(starts)),
            "budget_unfilled_after_nms": int(max(0, budget - len(starts))),
            "unique_point_coverage": unique_points,
            "candidate_point_budget": int(len(starts) * 240),
            "duplicate_candidate_points": duplicate_budget_points,
            "selected_starts": starts,
        },
        details,
    )


def _group_equal_count_and_rate(
    selected_rows: list[dict], population_rows: list[dict]
) -> dict:
    population_by_group: dict[str, set[tuple[str, int]]] = {}
    selected_by_group_series: dict[str, dict[tuple[str, int], int]] = {}
    for row in population_rows:
        key = (str(row["series"]), int(row["event_index"]))
        population_by_group.setdefault(str(row["group_id"]), set()).add(key)
    for row in selected_rows:
        group = str(row["group_id"])
        key = (str(row["series"]), int(row["event_index"]))
        selected_by_group_series.setdefault(group, {}).setdefault(key, 0)
        selected_by_group_series[group][key] = 1

    group_counts = []
    group_rates = []
    for group, population in population_by_group.items():
        by_series_population: dict[str, int] = {}
        by_series_selected: dict[str, int] = {}
        for series, _event_index in population:
            by_series_population[series] = by_series_population.get(series, 0) + 1
        for series, _event_index in selected_by_group_series.get(group, {}):
            by_series_selected[series] = by_series_selected.get(series, 0) + 1
        series_counts = [
            float(by_series_selected.get(series, 0))
            for series in sorted(by_series_population)
        ]
        group_counts.append(float(np.mean(series_counts)) if series_counts else 0.0)
        series_rates = [
            by_series_selected.get(series, 0) / event_count
            for series, event_count in by_series_population.items()
            if event_count
        ]
        group_rates.append(float(np.mean(series_rates)) if series_rates else float("nan"))
    finite_rates = [value for value in group_rates if np.isfinite(value)]
    return {
        "n_groups": int(len(population_by_group)),
        "raw_selected_events": int(len(selected_rows)),
        "group_equal_events_per_series": (
            float(np.mean(group_counts)) if group_counts else None
        ),
        "group_equal_rate": (
            float(np.mean(finite_rates)) if finite_rates else None
        ),
    }


def _event_population_summary(
    event_rows: list[dict], selected_mask, population_mask
) -> dict:
    selected_rows = [row for row in event_rows if selected_mask(row)]
    population_rows = [row for row in event_rows if population_mask(row)]
    return {
        **_group_equal_count_and_rate(selected_rows, population_rows),
        "population_events": int(len(population_rows)),
        "raw_population_events": int(len(population_rows)),
    }


def _records_with_nulls(frame: pd.DataFrame) -> list[dict]:
    """Keep N/A numeric event fields JSON-compliant after pandas materializes them."""
    records = frame.to_dict(orient="records")
    for row in records:
        for key, value in row.items():
            if not isinstance(value, (float, np.floating)):
                continue
            if not np.isfinite(value):
                row[key] = None
            elif key.endswith(("_first_hit_rank", "_first_hit_candidate_start")):
                if not float(value).is_integer():
                    raise ValueError(f"{key} must be an integer or N/A")
                row[key] = int(value)
    return records


def event_level_bridge(
    out_dir: Path, pool: pd.DataFrame, event_length_cutpoints: tuple[float, float]
) -> dict:
    """Paired event/rank bridge using the frozen W2-Q 1%+NMS selector."""
    q1, q2 = event_length_cutpoints
    series_event_rows: list[dict] = []
    series_candidate_rows: list[dict] = []
    false_positive_rows: list[dict] = []
    strata_metadata: list[dict] = []
    for item in pool.itertuples(index=False):
        name = str(item.series)
        labels = np.asarray(
            np.load(
                Path(os.environ.get("GEO_ROOT", Path.home() / "geo_pilot/core2612"))
                / f"S5_P4/store/labels/{name}.npy"
            ),
            dtype=bool,
        )
        if bool(item.crop):
            labels = labels[:40_000]
        events = geo_eval.events_of(labels)
        if not events:
            continue
        score_path = out_dir / "scores" / f"{name}.npz"
        with np.load(score_path, allow_pickle=False) as saved:
            scores = {
                f"{arm}_{stat}": np.asarray(saved[f"{arm}_{stat}"], dtype=np.float64)
                for stat in STATS
                for arm in ARMS
            }
            metadata = json.loads(str(saved["metadata_json"].item()))
            starts = np.asarray(saved["starts"], dtype=np.int64)
        if any(vector.shape != labels.shape for vector in scores.values()):
            raise RuntimeError(f"{name}: event bridge score/label shape mismatch")
        event_count_bin = (
            "1" if len(events) == 1 else ("2-5" if len(events) <= 5 else ">5")
        )
        per_event_hr_refs = []
        for begin, end in events:
            view_mask = (starts < end) & (starts + 240 > begin)
            support_rows = metadata["query_reference_support"]
            remaining = [
                int(support_rows[index]["remaining"])
                for index in np.flatnonzero(view_mask)
            ]
            per_event_hr_refs.append(float(np.mean(remaining)) if remaining else 0.0)
        for index, (begin, end) in enumerate(events):
            length = int(end - begin)
            length_bin = "short" if length <= q1 else ("middle" if length <= q2 else "long")
            strata_metadata.append(
                {
                    "series": name,
                    "group_id": str(item.group_id),
                    "event_index": index + 1,
                    "length": length,
                    "hr_remaining_references": per_event_hr_refs[index],
                    "event_count_bin": event_count_bin,
                    "event_length_tercile": length_bin,
                }
            )
        hr_values = np.asarray(per_event_hr_refs, dtype=np.float64)

        for stat in STATS:
            per_arm: dict[str, list[dict]] = {}
            thresholds = {}
            for arm in ARMS:
                vector = scores[f"{arm}_{stat}"]
                candidate_summary, event_details = _candidate_event_details(
                    vector, labels, events
                )
                per_arm[arm] = event_details
                series_candidate_rows.append(
                    {
                        "series": name,
                        "group_id": str(item.group_id),
                        "stratum": str(item.stratum),
                        "stat": stat,
                        "arm": arm,
                        **candidate_summary,
                    }
                )
                thresholds[arm] = _point_budget_threshold(vector)
            h0_threshold = thresholds["H0"]
            near_event = points_near_events(labels, radius=240)
            h0_normal = ~labels
            false_positive_mask = h0_normal & (scores[f"H0_{stat}"] >= h0_threshold)
            close_fp = int(np.count_nonzero(false_positive_mask & near_event))
            far_fp = int(np.count_nonzero(false_positive_mask & ~near_event))
            false_positive_rows.append(
                {
                    "series": name,
                    "group_id": str(item.group_id),
                    "stratum": str(item.stratum),
                    "stat": stat,
                    "point_1pct_threshold": h0_threshold,
                    "false_positive_normal_points": int(false_positive_mask.sum()),
                    "within_240_points": close_fp,
                    "outside_240_points": far_fp,
                }
            )
            for index, (begin, end) in enumerate(events):
                row = {
                    "series": name,
                    "group_id": str(item.group_id),
                    "stratum": str(item.stratum),
                    "stat": stat,
                    "event_index": index + 1,
                    "start": int(begin),
                    "end": int(end),
                    "length": int(end - begin),
                    "event_count_bin": event_count_bin,
                    "event_length_tercile": (
                        "short"
                        if (end - begin) <= q1
                        else ("middle" if (end - begin) <= q2 else "long")
                    ),
                    "hr_remaining_references_mean": hr_values[index],
                }
                for arm in ARMS:
                    for key, value in per_arm[arm][index].items():
                        if key != "event_index":
                            row[f"{arm}_{key}"] = value
                row["h0_missed"] = not bool(per_arm["H0"][index]["hit"])
                if row["h0_missed"]:
                    if per_arm["H-R"][index]["hit"]:
                        row["h0_miss_error_family"] = "R_can_rescue"
                    elif per_arm["H-Q"][index]["hit"]:
                        row["h0_miss_error_family"] = "Q_can_rescue"
                    elif per_arm["H-RQ"][index]["hit"]:
                        row["h0_miss_error_family"] = "only_RQ_can_rescue"
                    elif np.any(scores[f"H0_{stat}"][begin:end] >= h0_threshold):
                        row["h0_miss_error_family"] = "budget_or_NMS_failure"
                    else:
                        row["h0_miss_error_family"] = "no_local_separable_signal"
                else:
                    row["h0_miss_error_family"] = None
                series_event_rows.append(row)

    event_frame = pd.DataFrame(series_event_rows)
    candidate_frame = pd.DataFrame(series_candidate_rows)
    fp_frame = pd.DataFrame(false_positive_rows)
    if event_frame.empty:
        raise RuntimeError("event bridge produced no labeled events")

    remaining_values = np.asarray(
        [row["hr_remaining_references"] for row in strata_metadata], dtype=np.float64
    )
    ref_q1, ref_q2 = (
        np.quantile(remaining_values, [1 / 3, 2 / 3]).tolist()
        if len(remaining_values)
        else (0.0, 0.0)
    )
    ref_bins = []
    for row in strata_metadata:
        value = row["hr_remaining_references"]
        ref_bins.append(
            "low"
            if value <= ref_q1
            else ("middle" if value <= ref_q2 else "high")
        )
    strata_lookup = {
        (row["series"], row["event_index"]): tier
        for row, tier in zip(strata_metadata, ref_bins)
    }
    event_frame["hr_remaining_reference_tercile"] = [
        strata_lookup[(row.series, int(row.event_index))]
        for row in event_frame.itertuples(index=False)
    ]

    result = {
        "candidate_definition": {
            "implementation": "stage6/agents/S6_W0/s6_analysis.py::fixed_candidate_budget (also used by S6_W2Q)",
            "window": 240,
            "stride": 60,
            "nms_start_distance": 120,
            "budget": "ceil(1% of candidate windows), greedily selected in frozen score order with stable start ties",
            "first_hit_rank": "1-based order among selected candidates after NMS",
            "point_threshold": "minimum point score among the stable top ceil(1% of sequence points)",
            "duplicate_candidate_points": "sum of selected window lengths minus unique time points covered; event-level value is clipped to the event interval",
        },
        "event_length_tercile_cutpoints": [float(q1), float(q2)],
        "hr_remaining_reference_tercile_cutpoints": [float(ref_q1), float(ref_q2)],
        "events": _records_with_nulls(event_frame),
        "candidate_receipts": candidate_frame.to_dict(orient="records"),
        "h0_false_positives": {},
        "by_stat": {},
        "stratified_error_families": {},
    }
    for stat in STATS:
        subset = event_frame[event_frame["stat"] == stat].to_dict(orient="records")
        h0_misses = [row for row in subset if row["h0_missed"]]
        arm_summary = {}
        for arm in ARMS:
            hits = [bool(row[f"{arm}_hit"]) for row in subset]
            point_coverages = [float(row[f"{arm}_point_coverage"]) for row in subset]
            group_rows = {}
            group_coverage_rows = {}
            for row, hit in zip(subset, hits):
                group_rows.setdefault(row["group_id"], {}).setdefault(
                    row["series"], []
                ).append(float(hit))
                group_coverage_rows.setdefault(row["group_id"], {}).setdefault(
                    row["series"], []
                ).append(float(row[f"{arm}_point_coverage"]))
            by_group_hit = [
                float(
                    np.mean(
                        [
                            np.mean(series_values)
                            for series_values in by_series.values()
                        ]
                    )
                )
                for by_series in group_rows.values()
            ]
            by_group_coverage = [
                float(
                    np.mean(
                        [
                            np.mean(series_values)
                            for series_values in by_series.values()
                        ]
                    )
                )
                for by_series in group_coverage_rows.values()
            ]
            arm_summary[arm] = {
                "events": len(subset),
                "groups": int(event_frame[event_frame["stat"] == stat]["group_id"].nunique()),
                "raw_event_hit_rate": float(np.mean(hits)),
                "group_equal_event_hit_rate": (
                    float(np.mean(by_group_hit)) if by_group_hit else None
                ),
                "mean_event_point_coverage": float(np.mean(point_coverages)),
                "group_equal_mean_event_point_coverage": (
                    float(np.mean(by_group_coverage))
                    if by_group_coverage
                    else None
                ),
                **{
                    key: _event_population_summary(
                        subset,
                        lambda row, a=arm, k=key: (
                            (not row["h0_missed"])
                            and (not bool(row[f"{a}_hit"]))
                        )
                        if k == "new_misses"
                        else (
                            row["h0_missed"] and bool(row[f"{a}_hit"])
                        ),
                        lambda row, k=key: (
                            not row["h0_missed"] if k == "new_misses" else row["h0_missed"]
                        ),
                    )
                    for key in ("rescued", "new_misses")
                    if arm != "H0"
                },
            }
        family_names = (
            "R_can_rescue",
            "Q_can_rescue",
            "only_RQ_can_rescue",
            "budget_or_NMS_failure",
            "no_local_separable_signal",
        )
        family_summary = {}
        for family in family_names:
            family_summary[family] = _event_population_summary(
                h0_misses,
                lambda row, f=family: row["h0_miss_error_family"] == f,
                lambda _row: True,
            )
        result["h0_false_positives"][stat] = {
            "series": fp_frame[fp_frame["stat"] == stat].to_dict(orient="records"),
            "within_240_points": int(
                fp_frame.loc[fp_frame.stat == stat, "within_240_points"].sum()
            ),
            "outside_240_points": int(
                fp_frame.loc[fp_frame.stat == stat, "outside_240_points"].sum()
            ),
            "total_normal_points_at_or_above_threshold": int(
                fp_frame.loc[
                    fp_frame.stat == stat, "false_positive_normal_points"
                ].sum()
            ),
        }
        total_fp = result["h0_false_positives"][stat][
            "total_normal_points_at_or_above_threshold"
        ]
        result["h0_false_positives"][stat]["within_240_fraction"] = (
            result["h0_false_positives"][stat]["within_240_points"] / total_fp
            if total_fp
            else None
        )
        result["h0_false_positives"][stat]["outside_240_fraction"] = (
            result["h0_false_positives"][stat]["outside_240_points"] / total_fp
            if total_fp
            else None
        )
        result["by_stat"][stat] = {
            "events": len(subset),
            "groups": int(event_frame[event_frame.stat == stat].group_id.nunique()),
            "arms": arm_summary,
            "h0_miss_error_families": family_summary,
        }
        result["stratified_error_families"][stat] = {}
        for axis in (
            "event_count_bin",
            "event_length_tercile",
            "hr_remaining_reference_tercile",
        ):
            result["stratified_error_families"][stat][axis] = {}
            for category in sorted(event_frame[axis].dropna().unique()):
                stratum_events = [
                    row
                    for row in h0_misses
                    if row[axis] == category
                ]
                result["stratified_error_families"][stat][axis][str(category)] = {
                    family: _event_population_summary(
                        stratum_events,
                        lambda row, f=family: row["h0_miss_error_family"] == f,
                        lambda _row: True,
                    )
                    for family in family_names
                }
    return result


def interpretation(value: float, ci_high: float | None = None) -> str:
    if value < 0.02:
        if ci_high is not None and ci_high >= 0.02:
            return (
                "< .02：點估計小，但 95% CI 上界 ≥ .02，依 A1 判為「證據不足」；"
                "不能據此說機制不重要。"
            )
        if value < 0:
            return (
                "< .02：點估計小且為負，表示這項指定操作移除了有用資訊；"
                "不表示可修補性為零。"
            )
        return (
            "< .02：在本管線與本有效集合上，這項指定操作的平均增量小。"
            "若回退比例高或某個來源族明顯受益，仍只能說「證據不足」，不能說機制不重要。"
        )
    if value < 0.05:
        return (
            ".02–.05：有潛在的改善空間；是否值得投入，取決於 CI、適用支援、sham "
            "與自然錯誤組成；不代表已有可部署的增量。"
        )
    return (
        "≥ .05：這項特權操作的平均增量較大；不能直接推論先前修正未轉成自然效用"
        "是修正方式本身造成，標籤選擇、支援差異、指標非線性與分布不匹配都是替代解釋。"
    )


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _run_receipt(directory: Path) -> dict:
    records = read_jsonl(directory / "run_log.jsonl")
    done = [row for row in records if row.get("status") == "DONE"]
    receipt = {
        "records": len(records),
        "done_records": len(done),
        "started_utc": done[0].get("utc") if done else None,
        "finished_utc": done[-1].get("utc") if done else None,
        "encode_gpu_seconds_sum": float(sum(row.get("encode_gpu_s", 0.0) for row in done)),
        "grid_gpu_seconds_sum": float(sum(row.get("grid_gpu_s", 0.0) for row in done)),
        "grid_wall_seconds_sum": float(sum(row.get("grid_s", 0.0) for row in done)),
        "readout_seconds_sum": float(sum(row.get("readout_s", 0.0) for row in done)),
        "gpu_peak_alloc_gib": float(max((row.get("gpu_peak_alloc_gib", 0.0) for row in done), default=0.0)),
        "rss_peak_gib": float(max((row.get("rss_peak_gib", 0.0) for row in done), default=0.0)),
    }
    stdout = directory / "run_stdout.log"
    if stdout.is_file():
        lines = stdout.read_text(errors="replace").splitlines()
        for line in reversed(lines):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "summary" in value:
                receipt["summary"] = value["summary"]
                break
    return receipt


def _evaluation_receipt(out_dir: Path) -> dict:
    stdout = out_dir / "eval_stdout.log"
    receipt = {"wall_seconds": None, "summary": None}
    if not stdout.is_file():
        return receipt
    for line in reversed(stdout.read_text(errors="replace").splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "summary" in value:
            receipt["summary"] = value["summary"]
            receipt["wall_seconds"] = value["summary"].get("wall_s")
            break
    return receipt


def execution_receipt(out_dir: Path) -> dict:
    run = _run_receipt(out_dir)
    parity_dir = Path(
        os.environ.get("HEADROOM_H0_PARITY", Path.home() / "geo_pilot/headroom_h0parity")
    )
    h0_parity = _run_receipt(parity_dir)
    run["h0_parity_pass"] = h0_parity
    run["evaluation"] = _evaluation_receipt(out_dir)
    run["total_encode_gpu_seconds_including_h0_parity"] = (
        run["encode_gpu_seconds_sum"] + h0_parity["encode_gpu_seconds_sum"]
    )
    run["total_grid_gpu_seconds_including_h0_parity"] = (
        run["grid_gpu_seconds_sum"] + h0_parity["grid_gpu_seconds_sum"]
    )
    return run


def _fmt(value, digits=4):
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{value:+.{digits}f}"


def _fmt_percent(value) -> str:
    if value is None or not np.isfinite(float(value)):
        return "—"
    return f"{100 * float(value):.2f}%"


def markdown_report_a1(
    result: dict,
    frame: pd.DataFrame,
    run: dict,
    parity: dict,
    preflight: dict,
    info_state: str,
) -> str:
    lines = [
        "# S6_HEADROOM_REPORT：標籤知情的可修補性診斷",
        "",
        "**狀態：A1 全量計分與分析完成。** 這是使用標籤的描述性診斷，不是部署方法或因果分解；A1 前已產生的輸出及資訊狀態如下，細節見 `INFO_STATE_LEDGER.md`。",
        "",
        "## 摘要",
        "",
        f"- 資料：{result['n_series']} 條／{result['n_groups']} 組；H0 x30 組等權 VUS-PR = **{_fmt(result['levels']['VUS-PR|H0|x30']['ALL']['mean'])}**。",
        f"- H0/GEO G0 全量逐序列 VUS-PR 精確相同：**{parity['n_vus_exact_equal']}/{parity['n_series']}**；x30 點分數逐點相同：{parity['n_x30_point_scores_exact_equal']}/{parity['n_series']}。",
        f"- H0/GEO G0 preflight：**{preflight.get('status', 'UNKNOWN')}**（{preflight.get('sequences_checked', 0)} 條）。合成回歸測試：{result.get('unit_test_receipt', 'receipt missing')}。",
        "- 三個分級只依全體 x30 VUS-PR 點估計套用 .02／.05 界線；不作因果歸因或部署推論。",
        "",
        "## A1 前資訊狀態與既有輸出",
        "",
        info_state.strip(),
        "",
        "## 方法",
        "",
        "- 零樣本、不訓練；P5 511 條／381 組；H0 為 PCW_x30 / `lab.readout` / 官方 `evaluate_one`。",
        "- H-R 移除 H0 局部合法參考中與標註異常重疊的參考；少於 3 個剩餘參考時回退 H0。這同時改變參考數、參考分布與正常支援，既有 PCW 幾何不變，異常仍可能影響位置均值與 covariance。",
        "- H-Q 只以完全不含異常點的覆蓋視窗拼接正常點；無 clean view 時維持 H0，異常點維持 H0。此操作不保證消除 halo，也不保證逐點降低分數。",
        "- H-RQ 先套用 H-R，再用 H-R 視窗讀出拼接；正常點無 clean view 和異常點均維持 H-R。重疊合成 fixture 已逐點驗證。",
        "- H-R-sham 對非異常重疊參考隨機移除相同數量；H-Q-sham 在 H-Q 改寫點隨機移除相同數量的覆蓋視窗且至少保留一個。root seed=20261211；H-R-sham 不適用 query 另行計數。",
        "- 四個主臂的事件橋接呼叫 W2-Q 共用 `fixed_candidate_budget`：240 點視窗、60 stride、120 點 NMS、1% 候選預算；未另寫候選/NMS selector。",
        "",
        "## x30 VUS-PR 指定操作差值",
        "",
        "| 對比 | 分層 | 組數 | 操作臂 | H0 | 差 | 組級 bootstrap 95% CI |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "headroom_R": ("H-R", "H-R − H0"),
        "headroom_Q": ("H-Q", "H-Q − H0"),
        "headroom_RQ": ("H-RQ", "H-RQ − H0"),
    }
    for name, (arm, label) in labels.items():
        for stratum in STRATA:
            row = result["vus"]["contrasts"][name][stratum]
            lines.append(
                f"| {label} | {stratum} | {row['groups']} | {_fmt(row['level_plus'])} | "
                f"{_fmt(row['level_minus'])} | {_fmt(row['difference'])} | "
                f"[{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}] |"
            )
    for stratum in STRATA:
        row = result["vus"]["contrasts"]["interaction"][stratum]
        lines.append(
            f"| 交互作用 | {stratum} | {row['groups']} | — | — | "
            f"{_fmt(row['difference'])} | [{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}] |"
        )
    lines += [
        "",
        "### §4 全體點估計分級與解讀",
        "",
        "| 指定操作 | 點估計 | 依 A1 的解讀 |",
        "|---|---:|---|",
    ]
    for name in ("headroom_R", "headroom_Q", "headroom_RQ"):
        row = result["vus"]["contrasts"][name]["ALL"]
        lines.append(
            f"| {name} | {_fmt(row['difference'])} | "
            f"{interpretation(row['difference'], row['ci_high'])} |"
        )

    lines += [
        "",
        "## 次要指標與分層",
        "",
        "完整 x30/k3 × ALL/UCR/MULTI/NONUCR 各臂水準與組級差值在 JSON；`coverage_long` 是 GEO 相容的長事件點覆蓋，不是下方 NMS 事件召回。",
        "",
        "| 指標 | 讀出 | 分層 | H0 | H-R | H-Q | H-RQ |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for metric in ("VUS-PR", "AP", "recall1pct", "coverage_long"):
        for stat in STATS:
            for stratum in STRATA:
                vals = [
                    result["secondary"]["levels"][f"{metric}|{arm}|{stat}"][stratum]["mean"]
                    for arm in ARMS
                ]
                lines.append(
                    f"| {metric} | {stat} | {stratum} | "
                    + " | ".join(_fmt(value) for value in vals)
                    + " |"
                )
    lines += [
        "",
        "| VUS-PR 分層軸 | 類別 | 組數 | H-R−H0 | H-Q−H0 | H-RQ−H0 | 交互作用 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for axis, categories in result["vus"]["case_strata"].items():
        for category, contrasts in categories.items():
            values = [
                contrasts[name]["difference"]
                for name in ("headroom_R", "headroom_Q", "headroom_RQ", "interaction")
            ]
            groups = max(contrasts[name]["groups"] for name in contrasts)
            lines.append(
                f"| {axis} | {category} | {groups} | "
                + " | ".join(_fmt(value) for value in values)
                + " |"
            )
    lines += [
        "",
        f"事件長度三分位切點：q1={result['event_length_tercile_cutpoints'][0]:.1f}、"
        f"q2={result['event_length_tercile_cutpoints'][1]:.1f} 點。",
        "",
        "## Sham 對比（描述性）",
        "",
        "| 差值 | 分層 | 組數 | 差 | 組級 bootstrap 95% CI |",
        "|---|---|---:|---:|---:|",
    ]
    for contrast_name, rows in result["sham_contrasts"].items():
        for stratum in STRATA:
            row = rows[stratum]
            lines.append(
                f"| {contrast_name} | {stratum} | {row['groups']} | "
                f"{_fmt(row['difference'])} | [{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}] |"
            )

    support = result["support"]
    lines += [
        "",
        "## 支援量：全體與各層",
        "",
        "每組每臂的 n 與計數完整列於 JSON `support.by_group` 及 `S6_HEADROOM_A1_SUPPORT_BY_GROUP.csv`。",
        "",
        "| 分層 | 臂 | 組 n | 序列 n | Query / 指定分母 | 摘要支援量 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for stratum in STRATA:
        summary = support["by_stratum"][stratum]
        arms_support = summary.get("arms", {})
        for arm, key in (
            ("H0", "H0"),
            ("H-R", "H-R"),
            ("H-RQ reference base", "H-RQ_references"),
            ("H-R-sham", "H-R-sham"),
            ("H-Q x30", "H-Q_x30"),
            ("H-RQ x30", "H-RQ_x30"),
            ("H-Q-sham x30", "H-Q-sham_x30"),
        ):
            item = arms_support.get(key, {})
            if arm in ("H-R", "H-RQ reference base"):
                denominator = item.get("query_windows", 0)
                detail = (
                    f"原合法參考={item.get('original_legal_sum', 0)} "
                    f"(均/query {item.get('original_legal_mean_per_query', 0):.2f})；移除="
                    f"{item.get('removed_sum', 0)} "
                    f"(均/query {item.get('removed_mean_per_query', 0):.2f})；剩餘="
                    f"{item.get('remaining_sum', 0)} "
                    f"(均/query {item.get('remaining_mean_per_query', 0):.2f})；"
                    f"x30 聚合數={item.get('x30_aggregation_count_sum', 0)} "
                    f"(均/query {item.get('x30_aggregation_count_mean_per_query', 0):.2f})；"
                    f"回退={item.get('fallback_query_windows', 0)} "
                    f"({_fmt_percent(item.get('fallback_query_fraction'))})；受影響事件/正常點="
                    f"{item.get('affected_events', 0)}/{item.get('affected_normal_points', 0)}"
                )
            elif arm == "H-R-sham":
                denominator = item.get("query_windows", 0)
                detail = (
                    f"N/A={item.get('not_applicable_query_windows', 0)}；"
                    f"可用={item.get('applicable_query_windows', 0)}；"
                    f"回退={item.get('fallback_query_windows', 0)} "
                    f"({_fmt_percent(item.get('fallback_query_fraction'))})"
                )
            elif arm in ("H-Q x30", "H-RQ x30"):
                denominator = item.get("normal_points", 0)
                detail = (
                    f"改寫={item.get('normal_points_rewritten', 0)} "
                    f"({_fmt_percent(item.get('normal_points_rewritten_fraction'))})；"
                    f"無 clean view={item.get('normal_points_without_eligible_view', 0)} "
                    f"({_fmt_percent(item.get('normal_points_without_eligible_view_fraction'))})；"
                    f"事件±240 改寫="
                    f"{item.get('near_event_240_normal_points_rewritten', 0)}/"
                    f"{item.get('near_event_240_normal_points', 0)} "
                    f"({_fmt_percent(item.get('near_event_240_rewritten_fraction'))})；"
                    f"無 clean="
                    f"{item.get('near_event_240_normal_points_without_eligible_view', 0)} "
                    f"({_fmt_percent(item.get('near_event_240_without_clean_view_fraction'))})"
                )
            elif arm == "H-Q-sham x30":
                denominator = item.get("normal_points_sampled_by_sham", 0)
                detail = f"sham 改寫={item.get('normal_points_sham_changed', 0)}"
            else:
                denominator = item.get("query_windows", 0)
                detail = f"事件={item.get('events', 0)}；正常點={item.get('normal_points', 0)}"
            lines.append(
                f"| {stratum} | {arm} | {summary.get('groups', 0)} | "
                f"{summary.get('series', 0)} | {denominator} | {detail} |"
            )

    bridge = result["event_bridge"]
    lines += [
        "",
        "## 事件級橋接：固定 1% 候選預算與 NMS",
        "",
        "首個命中 rank 是 NMS 後選中候選的序位；事件內 coverage 是所選候選覆蓋點的聯集比例。重複候選消耗量以候選交集長度總和減去聯集點數計。逐事件 rank、命中/漏失、coverage、重複候選與錯誤族均列於 `S6_HEADROOM_A1_EVENTS.csv`。",
        "組等權摘要先算序列內事件率／事件數，再在組內平均，最後組等權；逐事件明細保留原始 n。",
        "",
        "| 讀出 | 臂 | 組等權命中率 | 救回：組等權事件數／比率 | 新漏失：組等權事件數／比率 |",
        "|---|---|---:|---:|---:|",
    ]
    for stat in STATS:
        for arm in ARMS:
            row = bridge["by_stat"][stat]["arms"][arm]
            rescued, missed = row.get("rescued", {}), row.get("new_misses", {})
            lines.append(
                f"| {stat} | {arm} | {_fmt(row['group_equal_event_hit_rate'])} | "
                f"{_fmt(rescued.get('group_equal_events_per_series'))} / "
                f"{_fmt(rescued.get('group_equal_rate'))} | "
                f"{_fmt(missed.get('group_equal_events_per_series'))} / "
                f"{_fmt(missed.get('group_equal_rate'))} |"
            )
    lines += [
        "",
        "### H0 漏失的五個互斥錯誤族",
        "",
        "| 讀出 | 錯誤族 | 事件數 | 組等權事件數／族內比率 |",
        "|---|---|---:|---:|",
    ]
    for stat in STATS:
        for family, row in bridge["by_stat"][stat]["h0_miss_error_families"].items():
            lines.append(
                f"| {stat} | {family} | {row['raw_selected_events']} | "
                f"{_fmt(row['group_equal_events_per_series'])} / "
                f"{_fmt(row['group_equal_rate'])} |"
            )
    lines += [
        "",
        "### H0 偽陽性正常點：事件 ±240 點內外",
        "",
        "| 讀出 | 正常點 FP | 事件 ±240 內 n (%) | 事件 ±240 外 n (%) |",
        "|---|---:|---:|---:|",
    ]
    for stat in STATS:
        row = bridge["h0_false_positives"][stat]
        lines.append(
            f"| {stat} | {row['total_normal_points_at_or_above_threshold']} | "
            f"{row['within_240_points']} ({_fmt_percent(row['within_240_fraction'])}) | "
            f"{row['outside_240_points']} ({_fmt_percent(row['outside_240_fraction'])}) |"
        )
    lines += [
        "",
        "### H0 漏失錯誤族分層",
        "",
        "按序列事件數（1、2–5、>5）、全池事件長度三分位，以及事件所重疊 query 視窗在參考遮罩後、回退前的 H-R 平均剩餘參考數三分位分層；逐格事件 n 與組等權族內比率如下。",
        "",
        "| 讀出 | 軸 | 類別 | 錯誤族 | 事件 n | 組等權比例 |",
        "|---|---|---|---|---:|---:|",
    ]
    for stat in STATS:
        for axis, categories in bridge["stratified_error_families"][stat].items():
            for category, families in categories.items():
                for family, row in families.items():
                    lines.append(
                        f"| {stat} | {axis} | {category} | {family} | "
                        f"{row['raw_selected_events']} | {_fmt(row['group_equal_rate'])} |"
                    )

    lines += [
        "",
        "## GEO 絕對差值",
        "",
        f"- GEO x30 VUS-PR G1−G0：**{_fmt(result['geo_absolute_difference'])}**。僅並列絕對差值，不計與 H-R 的比例；不並列 W2-Q。",
        "",
        "## 執行紀錄與限制",
        "",
        f"- A1 全量重算 {run['done_records']} 條；執行時間 {run.get('started_utc')} 至 {run.get('finished_utc')}；裝置 {run.get('summary', {}).get('device_name', 'N/A')} / torch {run.get('summary', {}).get('torch', 'N/A')}。",
        f"- 前置 H0 parity pass {run['h0_parity_pass']['done_records']} 條；牆鐘 {run['h0_parity_pass'].get('summary', {}).get('wall_s', 'N/A')} 秒。",
        f"- A1 encode/grid GPU 秒數 {run['encode_gpu_seconds_sum']:.1f}/{run['grid_gpu_seconds_sum']:.1f}；含 parity pass 共 {run['total_encode_gpu_seconds_including_h0_parity']:.1f}/{run['total_grid_gpu_seconds_including_h0_parity']:.1f}；峰值 GPU/RSS {run['gpu_peak_alloc_gib']:.2f}/{run['rss_peak_gib']:.2f} GiB。",
        "- 組級 bootstrap：序列先在組內平均，組等權；10,000 次、seed=202712111101、percentile 95% CI；未作多重比較校正。",
        "- H-R/Q/RQ 皆是標籤知情的特權操作；差值不等同機制因果分解或可部署改善。",
        "- 未 commit／push。",
        "",
        "完整結果：`S6_HEADROOM_REPORT.json`；逐序列、逐組支援量、逐事件橋接：`results/H_headroom_per_series.csv`、`results/S6_HEADROOM_A1_SUPPORT_BY_GROUP.csv`、`results/S6_HEADROOM_A1_EVENTS.csv`。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("HEADROOM_OUT", Path.home() / "geo_pilot/headroom_a1_full")))
    parser.add_argument("--baseline", type=Path, default=Path(os.environ.get("GEO_OUT", Path.home() / "geo_pilot/out_full")))
    parser.add_argument("--preflight", type=Path, default=Path(os.environ.get("HEADROOM_PREFLIGHT", Path.home() / "geo_pilot/headroom_smoke/headroom_preflight.json")))
    parser.add_argument("--test-log", type=Path, default=Path(os.environ.get("HEADROOM_TEST_LOG", Path.home() / "geo_pilot/headroom_smoke/unit_tests.log")))
    parser.add_argument("--info-state", type=Path, default=HERE / "INFO_STATE_LEDGER.md")
    args = parser.parse_args()

    pool = geo_run.load_pool()
    if (len(pool), pool.group_id.nunique()) != geo_run.POOL_EXPECTED:
        raise RuntimeError("P5 pool must remain 511 series / 381 groups")
    if not args.preflight.is_file():
        raise FileNotFoundError(f"required A1 smoke parity receipt missing: {args.preflight}")
    preflight = json.loads(args.preflight.read_text())
    if preflight.get("status") != "PASS":
        raise RuntimeError("A1 smoke H0/G0 parity failed; stopping before statistical analysis")
    tests = args.test_log.read_text(errors="replace") if args.test_log.is_file() else ""
    if "11 passed" not in tests.lower():
        raise RuntimeError(f"synthetic unit-test receipt missing or invalid: {args.test_log}")
    if not args.info_state.is_file():
        raise FileNotFoundError(f"information-state ledger missing: {args.info_state}")
    info_state = args.info_state.read_text(errors="replace")

    parity = compare_full_h0_parity(args.out, args.baseline, pool)
    (args.out / "S6_HEADROOM_A1_PARITY.json").write_text(
        json.dumps(parity, indent=2, sort_keys=True) + "\n"
    )
    if parity["status"] != "PASS":
        raise RuntimeError(
            f"H0/G0 per-series VUS-PR mismatch: {len(parity['failures'])}; "
            "stop before headroom analysis"
        )
    if (
        parity["n_x30_point_scores_exact_equal"] != len(pool)
        or parity["n_k3_point_scores_exact_equal"] != len(pool)
    ):
        raise RuntimeError("full H0/G0 x30 or k3 point-score parity failed")

    frame = build_frame(args.out, pool)
    if len(frame) != 511 or frame.group_id.nunique() != 381:
        raise RuntimeError("analysis frame does not match the frozen P5 pool")
    if frame[[f"vus_{arm}_x30" for arm in (*ARMS, *SHAM_ARMS)]].isna().any().any():
        raise RuntimeError("undefined x30 VUS-PR found; stop and inspect scoring/evaluation")

    vus = analyze_vus(frame)
    secondary = analyze_levels_and_secondary(frame)
    sham_contrasts = analyze_shams(frame)
    cutpoints = tuple(frame.attrs["event_length_tercile_cutpoints"])
    recall_by_length = event_recall_by_length_tercile(args.out, pool, cutpoints)
    support = support_receipts(args.out, pool)
    event_bridge = event_level_bridge(args.out, pool, cutpoints)
    run = execution_receipt(args.out)

    geo_absolute_difference = -0.046068135586678896
    result = {
        "preregistration": "stage6/PREREG_HEADROOM.md v1 + HEADROOM-A1",
        "n_series": int(len(frame)),
        "n_groups": int(frame.group_id.nunique()),
        "strata_series": {s: int((frame.stratum == s).sum()) for s in THREE},
        "strata_groups": {
            s: int(frame.loc[frame.stratum == s, "group_id"].nunique()) for s in THREE
        },
        "bootstrap": {
            "unit": "group",
            "n_resamples": N_BOOT,
            "seed": SEED,
            "ci": "percentile 95%",
            "grouping": "series mean within group, then equal-weight groups",
            "multiplicity_adjustment": "none",
        },
        "h0_geo_g0_parity": parity,
        "h0_g0_preflight": preflight,
        "unit_test_receipt": tests.strip().splitlines()[-1] if tests.strip() else None,
        "event_length_tercile_cutpoints": list(cutpoints),
        "levels": secondary["levels"],
        "vus": vus,
        "secondary": secondary,
        "sham_contrasts": sham_contrasts,
        "event_recall_by_length_tercile": recall_by_length,
        "support": support,
        "event_bridge": event_bridge,
        "geo_absolute_difference": geo_absolute_difference,
        "execution": run,
        "interpretation_bands": {
            "below_0.02": "small mean increment for the specified operation on this pipeline/effective set; high CI, fallback, or source heterogeneity means insufficient evidence",
            "0.02_to_below_0.05": "potential repair space; weigh CI, applicable support, shams, and natural error composition",
            "at_least_0.05": "large mean increment for a privileged operation; does not identify why prior methods failed to transfer",
        },
        "limitations": [
            "Label-informed interventions are diagnostic only and not deployable.",
            "H-R changes reference count/distribution and normal support; fixed PCW geometry still allows anomaly influence.",
            "H-Q only measures clean-view stitching and does not guarantee halo removal or pointwise score reduction.",
            "No causal decomposition, deployment claim, or multiplicity adjustment.",
        ],
    }

    results_dir = args.out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(results_dir / "H_headroom_per_series.csv", index=False)
    event_bridge["events"] and pd.DataFrame(event_bridge["events"]).to_csv(
        results_dir / "S6_HEADROOM_A1_EVENTS.csv", index=False
    )
    pd.DataFrame(event_bridge["candidate_receipts"]).to_csv(
        results_dir / "S6_HEADROOM_A1_CANDIDATE_RECEIPTS.csv", index=False
    )
    pd.DataFrame(support["per_series"]).to_csv(
        results_dir / "S6_HEADROOM_A1_SUPPORT_BY_SERIES.csv", index=False
    )
    group_rows = []
    for group_id, item in support["by_group"].items():
        flat = {
            "group_id": group_id,
            "strata": ",".join(item["strata"]),
            **{key: value for key, value in item.items() if key != "arms" and key != "strata"},
        }
        for arm, values in item.get("arms", {}).items():
            for key, value in values.items():
                flat[f"{arm}.{key}"] = value
        group_rows.append(flat)
    pd.DataFrame(group_rows).to_csv(
        results_dir / "S6_HEADROOM_A1_SUPPORT_BY_GROUP.csv", index=False
    )
    (args.out / "INFO_STATE_LEDGER.md").write_text(info_state)
    (args.out / "S6_HEADROOM_REPORT.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    (args.out / "S6_HEADROOM_REPORT.md").write_text(
        markdown_report_a1(result, frame, run, parity, preflight, info_state)
    )
    hr = vus["contrasts"]["headroom_R"]["ALL"]["difference"]
    hq = vus["contrasts"]["headroom_Q"]["ALL"]["difference"]
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "n_series": result["n_series"],
                "n_groups": result["n_groups"],
                "repairability_R": hr,
                "repairability_Q": hq,
                "repairability_RQ": vus["contrasts"]["headroom_RQ"]["ALL"]["difference"],
                "interaction": vus["contrasts"]["interaction"]["ALL"]["difference"],
                "report": str(args.out / "S6_HEADROOM_REPORT.md"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
