#!/usr/bin/env python3
"""Remote, zero-encode Part B for the frozen S2B follow-up2 preregistration."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
OUT = HOME / "core2612" / "S2_S2B_routing"
I96 = HOME / "i96_r1"
STAGE_A = I96 / "stageA"
STAGE_A_CODE = I96 / "code"
P2X_CODE = I96 / "code_v5" / "vendor_i94"
P2X_SHA256 = "f647c77e775793c16fc346993c48f739162219f87c02e343224b6351daaa9f9a"
sys.path[:0] = [
    str(P2X_CODE), str(STAGE_A_CODE),
    str(STAGE_A_CODE / "vendor_i94"),
]

import i94_fixture as fx  # noqa: E402
import i94_eval as ev  # noqa: E402
import p2x_numeric as pn  # noqa: E402

T = 1440
WIN = 240
STEP = 60
STARTS = np.arange(0, T - WIN + 1, STEP)
DET_FAR = 0.001
EVAL_FAR = 0.01
BOOT_N = 10_000
BOOT_SEED = 202612021003
FAR_BINS = ((9, 16), (17, 32), (33, 60), (61, 120), (121, 239), (240, T))
STRONG = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")
SCORE_ARMS = ("BASE_LMP", "TILE_P", "JOINT_P", "ZFUSE")
CANDIDATES = (
    "STITCHED_PRESERVE_DET_TRIM_NUM",
    "SCALE_SAFE_ONLY",
    "SCALE_SAFE_PRESERVE_DET_TRIM_NUM",
)
METHODS = SCORE_ARMS + ("NUM_knn1_m4", "ZFUSE_NUM") + CANDIDATES
CORE_WEAK = ("SPIKE4_a0.4", "SHIFT32_a0.4")
CORE_STRONG = ("SPIKE4_a5", "SHIFT128_a3")
RAW_REFERENCE = HOME / "core2612" / "S2_S2C_forkenc" / "verified_raw_inputs.csv"
PREREG = OUT / "PREREG_REPLICATION24.md"
PREREG_SHA = "aa22d3ae4a1e3333562ee7444b1dfe242af66a72dd845ce0ea654f9f37176eec"


def sha_file(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            dig.update(block)
    return dig.hexdigest()


def sha_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def raw_sha(x: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(x, dtype="<f8").view(np.uint8)
    ).hexdigest()


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = float(np.median(x))
    scale = float(1.4826 * np.median(np.abs(x - med)))
    if scale <= 1e-12:
        scale = float(np.std(x) + 1e-12)
    return (x - med) / scale


def scale_stats(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    med = float(np.median(x))
    scale = float(1.4826 * np.median(np.abs(x - med)))
    if scale <= 1e-12:
        scale = float(np.std(x) + 1e-12)
    return med, scale


def threshold_from(series: list[np.ndarray], far: float) -> float:
    return float(ev.calibrate_threshold(series, far)["tau"])


def strict_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if not idx.size:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return [
        (int(part[0]), int(part[-1]) + 1)
        for part in np.split(idx, cuts) if part.size
    ]


def expand_points(mask: np.ndarray, margin: int) -> np.ndarray:
    delta = np.zeros(T + 1, dtype=np.int32)
    for idx in np.flatnonzero(mask):
        delta[max(0, int(idx) - margin)] += 1
        delta[min(T, int(idx) + margin + 1)] -= 1
    return np.cumsum(delta[:-1]) > 0


def context_reachable(mask: np.ndarray) -> np.ndarray:
    reachable = np.zeros(T, dtype=bool)
    if not mask.any():
        return reachable
    for start in STARTS:
        start = int(start)
        if mask[start:start + WIN].any():
            reachable[start:start + WIN] = True
    return reachable


def det_trim_mask(lmp: np.ndarray, num: np.ndarray, gate: dict):
    lmp_runs = strict_runs(lmp > gate["lmp_hi"])
    num_high = num > gate["num_hi"]
    mask = np.zeros(T, dtype=bool)
    supported = 0
    unsupported = 0
    for a, b in lmp_runs:
        hits = np.flatnonzero(num_high[a:b]) + a
        if not hits.size:
            unsupported += 1
            continue
        supported += 1
        mask[int(hits[0]):int(hits[-1]) + 1] = True
    return mask, {
        "lmp_gate_runs": len(lmp_runs),
        "num_high_runs": len(strict_runs(num_high)),
        "supported_runs": supported,
        "unsupported_runs": unsupported,
        "gate_triggered": bool((lmp > gate["lmp_hi"]).any()),
    }


def make_scores(case: dict, gate: dict):
    lmp = case["BASE_LMP"]
    num = case["NUM_knn1_m4"]
    mask, details = det_trim_mask(lmp, num, gate)
    expanded = expand_points(mask, 16)
    reachable = context_reachable(expanded)
    safe = ~(mask | reachable)
    med, scale = scale_stats(lmp[safe]) if safe.sum() >= 240 else scale_stats(lmp)
    lmp_z = robust_z(lmp)
    num_z = robust_z(num)
    zfuse_num = 0.5 * (lmp_z + num_z)
    safe_score = 0.5 * ((lmp - med) / scale + num_z)
    preserve_score = zfuse_num.copy()
    safe_preserve_score = safe_score.copy()
    if mask.any():
        preserve_score[mask] = np.maximum(preserve_score[mask], lmp_z[mask])
        safe_preserve_score[mask] = np.maximum(
            safe_preserve_score[mask], lmp_z[mask]
        )
    scores = {
        "BASE_LMP": lmp,
        "TILE_P": case["TILE_P"],
        "JOINT_P": case["JOINT_P"],
        "ZFUSE": 0.5 * (robust_z(lmp) + robust_z(case["TILE_P"])),
        "NUM_knn1_m4": num,
        "ZFUSE_NUM": zfuse_num,
        "STITCHED_PRESERVE_DET_TRIM_NUM": preserve_score,
        "SCALE_SAFE_ONLY": safe_score,
        "SCALE_SAFE_PRESERVE_DET_TRIM_NUM": safe_preserve_score,
    }
    for method, score in scores.items():
        assert score.shape == (T,) and np.isfinite(score).all(), method
    return scores, {
        **details,
        "mask_points": int(mask.sum()),
        "safe_scale_points": int(safe.sum()),
        "safe_scale_fallback": bool(safe.sum() < 240),
        "safe_lmp_median": med,
        "safe_lmp_scaled_mad": scale,
    }


def span(labels: dict, cls: str):
    rows = [
        (int(e["start"]), int(e["end"]))
        for e in labels.get("events", []) if e["cls"] == cls
    ]
    return rows[0] if rows else None


def event_zone(span_: tuple[int, int], pad: int) -> np.ndarray:
    a, b = span_
    mask = np.zeros(T, dtype=bool)
    mask[max(0, a - pad):min(T, b + pad)] = True
    return mask


def metric_values(scores: np.ndarray, labels: dict, tau: float) -> dict:
    scores = np.asarray(scores, dtype=float)
    out = {}
    weak = span(labels, "weak")
    strong = span(labels, "strong")
    tolerance = np.zeros(T, dtype=bool)
    for event in labels.get("events", []):
        tolerance[
            max(0, int(event["start"]) - 8):
            min(T, int(event["end"]) + 8)
        ] = True
    alarm = scores > tau
    episodes = ev.alarm_episodes(alarm, merge_gap=8)
    false_episodes = [ab for ab in episodes if not tolerance[ab[0]:ab[1]].any()]
    out["fa_ep_per_1k_1pct"] = float(1000 * len(false_episodes) / T)
    out["far_point_1pct"] = (
        float(alarm[~tolerance].mean()) if (~tolerance).any() else float("nan")
    )
    halo = np.zeros(T, dtype=bool)
    for event in labels.get("events", []):
        halo[max(0, int(event["start"]) - 240):
             min(T, int(event["end"]) + 240)] = True
    out["far_point_halo_1pct"] = (
        float(alarm[~halo].mean()) if (~halo).any() else float("nan")
    )
    if weak:
        wa, wb = weak
        out["weak_local_ap"] = float(ev._local_ap(scores, labels, "weak", 16, 240))
        out["weak_recall_1pct"] = float(
            scores[max(0, wa - 8):min(T, wb + 8)].max() > tau
        )
        peak = float(scores[max(0, wa - 8):min(T, wb + 8)].max())
        ring = np.zeros(T, dtype=bool)
        ring[max(0, wa - 64):max(0, wa - 16)] = True
        ring[min(T, wb + 16):min(T, wb + 64)] = True
        out["weak_local_contrast_iqr"] = float(
            (peak - np.median(scores[ring])) / 1.0
        )
        out["weak_coverage_1pct"] = float((scores[wa:wb] > tau).mean())
    if strong:
        sa, sb = strong
        out["strong_local_ap"] = float(
            ev._local_ap(scores, labels, "strong", 16, 240)
        )
        out["strong_recall_1pct"] = float(
            scores[max(0, sa - 8):min(T, sb + 8)].max() > tau
        )
        out["strong_coverage_1pct"] = float((scores[sa:sb] > tau).mean())
        strong_type = str(labels.get("strong_type", ""))
        if "SHIFT128_a3" in strong_type or sb - sa == 128:
            center = (sa + sb) // 2
            inner = scores[max(sa, center - 32):min(sb, center + 32)]
            out["shift128_inner64_coverage_1pct"] = float(
                (inner > tau).mean()
            )
        out["event_outside_far_1pct"] = out["far_point_1pct"]
        ticks = np.arange(T)
        distance = np.maximum(
            np.maximum(sa - ticks, ticks - (sb - 1)), 0
        )
        excluded_weak = np.zeros(T, dtype=bool)
        if weak:
            wa, wb = weak
            excluded_weak[max(0, wa - 8):min(T, wb + 8)] = True
        for low, high in FAR_BINS:
            band = (distance >= low) & (distance <= high) & ~excluded_weak
            if band.any():
                out[f"event_outside_far_1pct:FAR_{low}_{high}"] = float(
                    alarm[band].mean()
                )
        if weak:
            wa, wb = weak
            y = np.zeros(T, dtype=int)
            y[sa:sb] = 1
            y[wa:wb] = 1
            out["vus_pr"] = float(ev.vus_pr(y, scores, window=16))
            out["joint_recall_1pct"] = float(
                scores[max(0, wa - 8):min(T, wb + 8)].max() > tau
                and scores[max(0, sa - 8):min(T, sb + 8)].max() > tau
            )
    return out


def condition_group(cond: str) -> tuple[str, str]:
    if cond in ("N0", "N1", "BEN_LVL", "BEN_AMP"):
        return cond, ""
    parts = cond.split("|")
    if parts[0] in ("W", "S", "WS"):
        return parts[0], parts[-1] if parts[0] in ("S", "WS") else ""
    raise ValueError(f"unrecognized Stage A condition {cond}")


def condition_types(cond: str) -> tuple[str, ...]:
    parts = cond.split("|")
    types = []
    if parts[0] in ("W", "WS") and len(parts) >= 2:
        if parts[1] == "BUMP16_a0.5":
            types.append("ADDED_WEAK_BUMP16")
        elif parts[1] == "VAR64_a0.06":
            types.append("ADDED_WEAK_VAR64")
    strong_spec = (
        parts[1] if parts[0] == "S" else
        parts[2] if parts[0] == "WS" and len(parts) >= 4 else None
    )
    if strong_spec == "BUMP64_a3":
        types.append("ADDED_STRONG_BUMP64_A3")
    return tuple(types)


def is_core_condition(cond: str) -> bool:
    if cond in ("N0", "N1", "BEN_LVL", "BEN_AMP"):
        return True
    parts = cond.split("|")
    if parts[0] == "W":
        return parts[1] in CORE_WEAK
    if parts[0] == "S":
        return parts[1] in CORE_STRONG
    if parts[0] == "WS":
        return parts[1] in CORE_WEAK and parts[2] in CORE_STRONG
    return False


def is_replication_base(base: str) -> bool:
    return base.rsplit("_", 1)[1] not in ("202612010001", "202612010002")


def is_reference_base(base: str) -> bool:
    return not is_replication_base(base)


def load_all_inputs():
    if np.__version__ != "1.26.4":
        raise RuntimeError(f"NumPy 1.26.4 required, got {np.__version__}")
    if sha_file(P2X_CODE / "p2x_numeric.py") != P2X_SHA256:
        raise RuntimeError("NUM scorer source differs from the v2-pinned p2x_numeric.py")
    assert sha_file(PREREG) == PREREG_SHA, "remote preregistration hash mismatch"
    sidecar = PREREG.with_name("PREREG_REPLICATION24.sha256")
    assert sidecar.exists() and sidecar.read_text().split()[0] == PREREG_SHA
    summary_path = STAGE_A / "run_summary.json"
    run_summary = json.loads(summary_path.read_text())
    # Verify every Stage A source file named by the archived score manifest.
    source_paths = [
        STAGE_A_CODE / "stageA_run.py",
        STAGE_A_CODE / "i96_core.py",
        *sorted((STAGE_A_CODE / "vendor_i94").glob("*.py")),
    ]
    source_actual = {p.name: sha_file(p) for p in source_paths}
    source_expected = run_summary["code_sha256"]
    source_mismatches = {
        k: {"expected": source_expected.get(k), "actual": v}
        for k, v in source_actual.items() if source_expected.get(k) != v
    }
    if source_mismatches or set(source_expected) != set(source_actual):
        raise RuntimeError(f"Stage A source code hash mismatch: {source_mismatches}")
    if sha_file(Path(fx.__file__)) != source_expected["i94_fixture.py"]:
        raise RuntimeError("loaded fixture module differs from Stage A fixture source")
    if sha_file(Path(ev.__file__)) != source_expected["i94_eval.py"]:
        raise RuntimeError("loaded evaluator differs from Stage A evaluator source")
    assert len(run_summary["bases"]) == 30
    bases = fx.bases("DEV", n_per_gen=10)
    assert len(bases) == 30
    assert {b.name for b in bases} == set(run_summary["bases"])
    # No CONFIRM constructor/token/API is used anywhere in this program.

    verified_raw = {}
    if RAW_REFERENCE.exists():
        with RAW_REFERENCE.open() as f:
            for row in csv.DictReader(f):
                verified_raw[row["key"]] = row["raw_sha256"]

    data = {}
    metadata_hashes = {}
    archive_hashes = {}
    raw_rows = []
    num_rows = []
    num_cache = {}
    labels_match = True
    metadata_raw_hash_keys = set()
    for base_obj in bases:
        base = base_obj.name
        archive_path = STAGE_A / "scores" / f"{base}.npz"
        metadata_path = STAGE_A / "meta" / f"{base}.json"
        expected_archive = run_summary["bases"][base]["sha256"]
        actual_archive = sha_file(archive_path)
        if actual_archive != expected_archive:
            raise RuntimeError(f"Stage A archive hash mismatch for {base}")
        archive_hashes[base] = actual_archive
        metadata_hashes[base] = sha_file(metadata_path)
        meta = json.loads(metadata_path.read_text())
        expected_cases = fx.conditions(
            base_obj, fx.WEAK_CORE, STRONG, fx.POS_CORE
        )
        assert len(meta) == len(expected_cases) == 53, (base, len(meta))
        with np.load(archive_path, allow_pickle=False) as archive:
            expected_keys = {
                f"{arm}|{cond}" for cond in expected_cases for arm in SCORE_ARMS
            }
            missing = sorted(expected_keys - set(archive.files))
            if missing:
                raise RuntimeError(f"missing Stage A arms for {base}: {missing[:5]}")
            for cond, generated in expected_cases.items():
                row_meta = meta[cond]
                labels_match &= row_meta["labels"] == generated["labels"]
                for key in row_meta.get("meta", {}):
                    if "raw" in key.lower() and "hash" in key.lower():
                        metadata_raw_hash_keys.add(key)
                raw = np.asarray(generated["x"], dtype=np.float64)
                rhash = raw_sha(raw)
                key = f"{base}|{cond}"
                expected_raw = verified_raw.get(key)
                raw_rows.append({
                    "base": base, "cond": cond, "raw_sha256": rhash,
                    "reference_raw_sha256": expected_raw or "",
                    "reference_available": expected_raw is not None,
                    "reference_match": (
                        rhash == expected_raw if expected_raw is not None else None
                    ),
                })
                num = np.asarray(
                    pn.knn_profile(pn.prep(raw), 4, 1), dtype=np.float64
                )
                assert num.shape == (T,) and np.isfinite(num).all()
                nkey = f"NUM_knn1_m4|{base}|{cond}"
                num_cache[nkey] = num
                num_rows.append({
                    "base": base, "cond": cond,
                    "num_sha256": sha_array(num),
                })
                case = {
                    "raw": raw, "NUM_knn1_m4": num,
                    "labels": row_meta["labels"],
                    "meta": row_meta.get("meta", {}),
                }
                for arm in SCORE_ARMS:
                    vec = np.asarray(archive[f"{arm}|{cond}"], dtype=np.float64)
                    assert vec.shape == (T,) and np.isfinite(vec).all()
                    case[arm] = vec
                data[(base, cond)] = case
                num_cache[f"RAW|{base}|{cond}"] = raw
    if not labels_match:
        raise RuntimeError("regenerated DEV labels differ from Stage A metadata")
    ref_rows = [r for r in raw_rows if r["reference_available"]]
    if len(ref_rows) != len(verified_raw):
        raise RuntimeError("not all available raw-hash references were joined")
    if any(not r["reference_match"] for r in ref_rows):
        raise RuntimeError("NumPy 1.26.4 raw parity failed on reference DEV cases")
    return (
        bases, data, run_summary, archive_hashes, metadata_hashes,
        raw_rows, num_rows, num_cache, labels_match, metadata_raw_hash_keys,
    )


def fold_gates(base_set: list[str], data: dict) -> dict[str, dict]:
    gates = {}
    for held in base_set:
        calibration = [
            data[(base, cond)]
            for base in base_set if base != held
            for cond in ("N0", "N1")
        ]
        lmp_hi = threshold_from(
            [case["BASE_LMP"] for case in calibration], DET_FAR
        )
        num_hi = threshold_from(
            [case["NUM_knn1_m4"] for case in calibration], DET_FAR
        )
        tile_hi = threshold_from(
            [case["TILE_P"] for case in calibration], DET_FAR
        )
        tile_low = float(np.quantile(
            np.concatenate([case["TILE_P"] for case in calibration]), 0.975
        ))
        num_low = float(np.quantile(
            np.concatenate([case["NUM_knn1_m4"] for case in calibration]), 0.975
        ))
        raw_diffs = [
            np.abs(np.diff(case["raw"], prepend=case["raw"][0]))
            for case in calibration
        ]
        cp_hi = threshold_from(raw_diffs, DET_FAR)
        gates[held] = {
            "lmp_hi": lmp_hi, "tile_hi": tile_hi, "num_hi": num_hi,
            "cp_hi": cp_hi, "tile_low": tile_low, "num_low": num_low,
            "n_calibration_bases": len(base_set) - 1,
            "n_calibration_normal_series": 2 * (len(base_set) - 1),
        }
    return gates


def evaluate_split(name: str, base_set: list[str], data: dict):
    metric_rows = []
    threshold_rows = []
    gate_rows = []
    score_hash_rows = []
    mask_rows = []
    gates = fold_gates(base_set, data)
    for held in base_set:
        gate = gates[held]
        fold_scores = {}
        fold_diags = {}
        for base in base_set:
            for cond in sorted(c for (b, c) in data if b == base):
                case = data[(base, cond)]
                scores, diag = make_scores(case, gate)
                fold_scores[(base, cond)] = scores
                fold_diags[(base, cond)] = diag
        taus = {}
        for method in METHODS:
            normals = [
                fold_scores[(base, cond)][method]
                for base in base_set if base != held
                for cond in ("N0", "N1")
            ]
            taus[method] = threshold_from(normals, EVAL_FAR)
            threshold_rows.append({
                "dataset": name, "held_base": held, "method": method,
                "tau_1pct": taus[method],
                "n_calibration_bases": len(base_set) - 1,
                "n_normal_series": 2 * (len(base_set) - 1),
                **gate,
            })
        for cond in sorted(c for (b, c) in data if b == held):
            case = data[(held, cond)]
            group, position = condition_group(cond)
            core = is_core_condition(cond)
            types = condition_types(cond)
            diag = fold_diags[(held, cond)]
            mask_rows.append({
                "dataset": name, "base": held, "cond": cond,
                "group": group, "position": position, "core144_type": core,
                "added_types": ";".join(types),
                **diag,
            })
            for method in METHODS:
                score = fold_scores[(held, cond)][method]
                values = metric_values(score, case["labels"], taus[method])
                score_hash_rows.append({
                    "dataset": name, "held_base": held, "base": held,
                    "cond": cond, "method": method,
                    "score_sha256": sha_array(score),
                })
                for metric, value in values.items():
                    if not np.isfinite(value):
                        continue
                    metric_rows.append({
                        "dataset": name, "base": held, "held_base": held,
                        "cond": cond, "group": group, "position": position,
                        "core144_type": core,
                        "added_types": ";".join(types),
                        "method": method, "metric": metric,
                        "value": float(value), "tau": float(taus[method]),
                    })
    return (
        pd.DataFrame(metric_rows), pd.DataFrame(threshold_rows),
        pd.DataFrame(gate_rows), pd.DataFrame(score_hash_rows),
        pd.DataFrame(mask_rows),
    )


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    ids = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    draws = x[ids].mean(axis=1)
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def summary_groups(df: pd.DataFrame):
    core = df[df["core144_type"]]
    yield "CORE_ALL", core
    for group in ("N0", "N1", "BEN_LVL", "BEN_AMP", "W", "S", "WS"):
        sub = core[core.group == group]
        if not sub.empty:
            yield group, sub
    for group in ("S", "WS"):
        sub = core[core.group == group]
        for pos in ("SAME", "NEAR", "FAR"):
            part = sub[sub.position == pos]
            if not part.empty:
                yield f"{group}|{pos}", part
    for added in (
        "ADDED_WEAK_BUMP16", "ADDED_WEAK_VAR64",
        "ADDED_STRONG_BUMP64_A3",
    ):
        for group in ("W", "S", "WS"):
            part = df[
                (df.group == group)
                & df.added_types.fillna("").str.split(";").apply(
                    lambda xs: added in xs
                )
            ]
            if not part.empty:
                yield f"{added}|{group}", part


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, sub in summary_groups(metrics):
        for (method, metric), ms in sub.groupby(["method", "metric"], sort=True):
            per_base = ms.groupby("base", sort=True).value.mean()
            lo, hi = bootstrap_ci(per_base.to_numpy())
            rows.append({
                "dataset": str(ms.dataset.iloc[0]),
                "group": group, "method": method, "metric": metric,
                "mean": float(per_base.mean()), "ci95_lo": lo, "ci95_hi": hi,
                "n_base": len(per_base), "n_condition": len(ms),
            })
    return pd.DataFrame(rows)


def paired_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    controls = ("BASE_LMP", "ZFUSE", "ZFUSE_NUM", "TILE_P",
                "NUM_knn1_m4", "JOINT_P")
    for group, sub in summary_groups(metrics):
        for method in CANDIDATES:
            for control in controls:
                for metric in sorted(sub.metric.unique()):
                    m = sub[(sub.method == method) & (sub.metric == metric)]
                    c = sub[(sub.method == control) & (sub.metric == metric)]
                    if m.empty or c.empty:
                        continue
                    mp = m.groupby("base", sort=True).value.mean()
                    cp = c.groupby("base", sort=True).value.mean()
                    pair = pd.concat(
                        [mp.rename("m"), cp.rename("c")], axis=1
                    ).dropna()
                    if len(pair) < 2:
                        continue
                    delta = (pair.m - pair.c).to_numpy(dtype=float)
                    lo, hi = bootstrap_ci(delta)
                    rows.append({
                        "dataset": str(sub.dataset.iloc[0]),
                        "group": group, "method": method, "control": control,
                        "metric": metric, "mean_diff": float(delta.mean()),
                        "ci95_lo": lo, "ci95_hi": hi,
                        "n_pos": int((delta > 0).sum()),
                        "n_neg": int((delta < 0).sum()), "n_base": len(delta),
                    })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sha_file(PREREG) != PREREG_SHA:
        raise RuntimeError("Replication24 preregistration digest changed")
    (
        bases, data, stage_summary, archive_hashes, metadata_hashes,
        raw_rows, num_rows, num_cache, labels_match, metadata_raw_keys,
    ) = load_all_inputs()
    rep_bases = sorted(b.name for b in bases if is_replication_base(b.name))
    ref_bases = sorted(b.name for b in bases if is_reference_base(b.name))
    assert len(rep_bases) == 24 and len(ref_bases) == 6
    assert len(data) == 30 * 53

    # Candidate method and score generation operate only on stitched arrays.
    rep_metrics, rep_thresholds, _, rep_hashes, rep_masks = evaluate_split(
        "REPLICATION24", rep_bases, data
    )
    ref_metrics, ref_thresholds, _, ref_hashes, ref_masks = evaluate_split(
        "EXPOSED6_REFERENCE", ref_bases, data
    )
    summaries = pd.concat([
        summarize(rep_metrics), summarize(ref_metrics)
    ], ignore_index=True)
    deltas = pd.concat([
        paired_deltas(rep_metrics), paired_deltas(ref_metrics)
    ], ignore_index=True)
    metrics = pd.concat([rep_metrics, ref_metrics], ignore_index=True)
    thresholds = pd.concat([rep_thresholds, ref_thresholds], ignore_index=True)
    score_hashes = pd.concat([rep_hashes, ref_hashes], ignore_index=True)
    mask_diagnostics = pd.concat([rep_masks, ref_masks], ignore_index=True)

    pd.DataFrame(raw_rows).to_csv(OUT / "raw_hashes.csv", index=False)
    pd.DataFrame(num_rows).to_csv(OUT / "num_hashes.csv", index=False)
    metrics.to_csv(OUT / "condition_metrics.csv", index=False)
    summaries.to_csv(OUT / "metric_summary.csv", index=False)
    deltas.to_csv(OUT / "paired_deltas.csv", index=False)
    thresholds.to_csv(OUT / "thresholds.csv", index=False)
    score_hashes.to_csv(OUT / "score_hashes.csv", index=False)
    mask_diagnostics.to_csv(OUT / "mask_diagnostics.csv", index=False)

    cache_path = OUT / "raw_num_cache.npz"
    np.savez_compressed(cache_path, **num_cache)
    source_files = [
        STAGE_A / "run_summary.json",
        STAGE_A_CODE / "stageA_run.py",
        STAGE_A_CODE / "i96_core.py",
        STAGE_A_CODE / "vendor_i94" / "i94_fixture.py",
        STAGE_A_CODE / "vendor_i94" / "i94_eval.py",
        P2X_CODE / "p2x_numeric.py",
        Path(__file__),
        PREREG,
        PREREG.with_name("PREREG_REPLICATION24.sha256"),
    ]
    available_reference_rows = [
        r for r in raw_rows if r["reference_available"]
    ]
    manifest = {
        "analysis": "S2B follow-up 2, Part B, stitched-only, zero-encode",
        "prereg_sha256": sha_file(PREREG),
        "part_a_manifest_sha256": (
            "09e97aedc41e81274c7e2e59677920cbaf580c3add04fe2290a9a0ce4f9c7555"
        ),
        "n_stageA_bases": len(bases), "conditions_per_base": 53,
        "n_replication_bases": len(rep_bases),
        "replication_bases": rep_bases,
        "n_exposed_reference_bases": len(ref_bases),
        "exposed_reference_bases": ref_bases,
        "condition_rows": len(data),
        "candidate_methods": list(CANDIDATES),
        "control_methods": [
            "BASE_LMP", "ZFUSE", "ZFUSE_NUM", "TILE_P",
            "NUM_knn1_m4", "JOINT_P",
        ],
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "python": platform.python_version(),
        "bootstrap_draws": BOOT_N, "bootstrap_seed": BOOT_SEED,
        "outer_fold_protocol": (
            "For each held base, calibrate DET_TRIM gates on other bases' "
            "N0/N1 only; freeze the same gate across calibration normals and "
            "all held conditions; calibrate method-specific 1% tau only from "
            "the other bases' N0/N1 candidate outputs."
        ),
        "gate_far": DET_FAR, "evaluation_far": EVAL_FAR,
        "no_encode": True, "no_vit_forward": True, "no_training": True,
        "confirm_accessed": False,
        "stageA_run_summary_sha256": sha_file(STAGE_A / "run_summary.json"),
        "stageA_score_archive_hashes_match_run_summary": True,
        "stageA_source_hashes_match_run_summary": True,
        "generated_labels_match_stageA_meta": labels_match,
        "raw_reference_rows": len(available_reference_rows),
        "raw_reference_matches": sum(
            bool(r["reference_match"]) for r in available_reference_rows
        ),
        "raw_reference_description": (
            "Independent exact hashes exist for 144 conditions on the six "
            "previously exposed bases. Stage A meta/run_summary contain no raw "
            "hash field for the 24 replication bases; their raw hashes are "
            "recorded from the registered NumPy 1.26.4 DEV fixture generator."
        ),
        "stageA_meta_raw_hash_fields_found": sorted(metadata_raw_keys),
        "stageA_run_summary_base_entries": {
            b: stage_summary["bases"][b] for b in sorted(stage_summary["bases"])
        },
        "stageA_score_archive_hashes": archive_hashes,
        "stageA_metadata_hashes": metadata_hashes,
        "source_hashes": {
            str(p.relative_to(HOME)): sha_file(p) for p in source_files
        },
        "raw_num_cache_sha256": sha_file(cache_path),
        "raw_num_cache_bytes": cache_path.stat().st_size,
        "row_counts": {
            "condition_metrics": len(metrics),
            "metric_summary": len(summaries),
            "paired_deltas": len(deltas),
            "thresholds": len(thresholds),
            "score_hashes": len(score_hashes),
            "raw_hashes": len(raw_rows),
            "num_hashes": len(num_rows),
        },
        "output_hashes": {},
    }
    output_names = [
        "raw_hashes.csv", "num_hashes.csv", "condition_metrics.csv",
        "metric_summary.csv", "paired_deltas.csv", "thresholds.csv",
        "score_hashes.csv", "mask_diagnostics.csv", "raw_num_cache.npz",
    ]
    manifest["output_hashes"] = {
        name: sha_file(OUT / name) for name in output_names
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "replication_bases": len(rep_bases),
        "exposed_reference_bases": len(ref_bases),
        "conditions_per_base": 53,
        "raw_hash_reference_matches": manifest["raw_reference_matches"],
        "raw_hash_reference_rows": manifest["raw_reference_rows"],
        "n_metrics": len(metrics), "manifest": str(OUT / "manifest.json"),
        "output_sha256": sha_file(OUT / "manifest.json"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
