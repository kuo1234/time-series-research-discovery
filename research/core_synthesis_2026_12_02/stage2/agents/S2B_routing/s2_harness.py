#!/usr/bin/env python3
"""Unified label-free routing/evaluation harness for the six exposed DEV bases.

No encoder is imported or called. Candidate inputs deliberately omit condition
identity/type, labels, and c-tilde availability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[5]
STAGE2_AGENT = Path(__file__).resolve().parent
H3 = ROOT / "research/core_synthesis_2026_12_02/agents/H3_headroom"
I102 = Path("/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01")
I96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27"
sys.path.insert(0, str(H3))
import analyze_headroom as h  # noqa: E402
import analyze_local_boundary as local  # noqa: E402

T = h.T
BASES = list(h.BASES)
STARTS = np.asarray(h.STARTS)
WIN = h.WIN
BOOT_SEED = h.BOOT_SEED
BOOT_N = h.BOOT
EVAL_FAR = 0.01
DET_FAR = 0.001
METHOD_FAMILIES = {
    "GATE_DET_TRIM": ("GATE_DET_TRIM_TILE", "GATE_DET_TRIM_NUM"),
    "DECAY_DET_TRIM": ("DECAY_DET_TRIM_TILE", "DECAY_DET_TRIM_NUM"),
    "VIEW_EXCLUDE_DET_TRIM": (
        "VIEW_EXCLUDE_DET_TRIM_TILE", "VIEW_EXCLUDE_DET_TRIM_NUM"
    ),
    "GATE_CP_SEGMENT": ("GATE_CP_SEGMENT_TILE", "GATE_CP_SEGMENT_NUM"),
    "GATE_HYSTERESIS": ("GATE_HYSTERESIS_TILE", "GATE_HYSTERESIS_NUM"),
}
POSTHOC_FAMILIES = {
    "VIEW_EXCLUDE_RAW0_DET_TRIM": (
        "VIEW_EXCLUDE_RAW0_DET_TRIM_TILE", "VIEW_EXCLUDE_RAW0_DET_TRIM_NUM"
    ),
    "GATE_CP_SEGMENT_PM32": (
        "GATE_CP_SEGMENT_PM32_TILE", "GATE_CP_SEGMENT_PM32_NUM"
    ),
    "VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32": (
        "VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_TILE",
        "VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_NUM",
    ),
}
CANDIDATE_FAMILIES = METHOD_FAMILIES | POSTHOC_FAMILIES
BASE_METHODS = (
    "BASE_LMP", "BASE_P", "TILE_P", "JOINT_P", "NUM_knn1_m4",
    "ZFUSE", "ZFUSE_NUM",
)
ORACLE_METHODS = (
    "ORACLE_CT_OLDCONTRACT", "ORACLE_CT_OLDCONTRACT_NUM",
    "ORACLE_GOLD",
)
ALL_METHODS = BASE_METHODS + tuple(
    m for family in CANDIDATE_FAMILIES.values() for m in family
) + ORACLE_METHODS
METRIC_KEYS = (
    "weak_local_ap", "weak_recall_1pct", "weak_coverage_1pct",
    "strong_local_ap", "strong_recall_1pct", "strong_coverage_1pct",
    "shift128_inner64_coverage_1pct", "far_point_1pct",
    "fa_ep_per_1k_1pct", "joint_recall_1pct", "vus_pr",
)
MASK_FAMILIES = ("DET_TRIM", "CP_SEGMENT", "HYSTERESIS")
MASK_DIAGNOSTIC_FAMILIES = MASK_FAMILIES + ("CP_SEGMENT_PM32",)
GROUP_ORDER = ("N0", "N1", "BEN_LVL", "BEN_AMP", "W", "S", "WS")
SHAM_SEED = 202612031203


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def group_for(cond: str) -> str:
    if cond.startswith(("S|", "WS|")):
        return cond.split("|", 1)[0]
    if cond.startswith("W|"):
        return "W"
    if cond.startswith("BEN_"):
        return cond
    return cond


def position_for(cond: str) -> str:
    if cond.startswith(("S|", "WS|")):
        return cond.rsplit("|", 1)[-1]
    return ""


def zfuse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (h.robust_z(a) + h.robust_z(b))


def runs(points: np.ndarray) -> list[tuple[int, int]]:
    return local.strict_runs(np.asarray(points, dtype=bool))


def event_zone(strong_span: tuple[int, int], pad: int) -> np.ndarray:
    return h.event_zone(strong_span, pad)


def context_reachable(mask: np.ndarray) -> np.ndarray:
    """Points sharing at least one global 240-point view with the mask."""
    reachable = np.zeros(T, dtype=bool)
    if not mask.any():
        return reachable
    for start in STARTS:
        end = int(start) + WIN
        if mask[int(start):end].any():
            reachable[int(start):end] = True
    return reachable


def views_for_mask(mask: np.ndarray, footprint: int = 16) -> list[int]:
    expanded = local.expand_points(np.asarray(mask, dtype=bool), footprint)
    return [
        i for i, start in enumerate(STARTS)
        if expanded[int(start):int(start) + WIN].any()
    ]


def trimmed_mask(
    lmp: np.ndarray, local_score: np.ndarray, thresholds: dict
) -> tuple[np.ndarray, dict]:
    lmp_high = lmp > thresholds["lmp_hi"]
    local_high = local_score > thresholds["local_hi"]
    lmp_runs = runs(lmp_high)
    mask, supported, unsupported = local.trim_lmp_runs(lmp_runs, local_high, 0)
    return mask, {
        "lmp_gate_runs": len(lmp_runs),
        "local_high_runs": len(runs(local_high)),
        "supported_runs": supported,
        "unsupported_runs": unsupported,
        "gate_triggered": bool(lmp_high.any()),
    }


def make_mask(
    family: str,
    x: dict,
    local_name: str,
) -> tuple[np.ndarray, dict]:
    """Mask rule using only score/raw input and normal-only held-base cutoffs."""
    lmp = x["lmp"]
    local_score = x[local_name]
    thresholds = x["thresholds"]
    local_hi = thresholds[f"{local_name}_hi"]
    local_low = thresholds[f"{local_name}_low"]
    lmp_high = lmp > thresholds["lmp_hi"]
    lmp_runs = runs(lmp_high)
    mask = np.zeros(T, dtype=bool)
    if family == "DET_TRIM":
        mask, details = trimmed_mask(
            lmp, local_score, thresholds | {"local_hi": local_hi}
        )
        return mask, details

    if family in ("CP_SEGMENT", "CP_SEGMENT_PM32"):
        cp = np.abs(np.diff(x["raw"], prepend=x["raw"][0])) > thresholds["cp_hi"]
        for a, b in lmp_runs:
            if family == "CP_SEGMENT":
                # Preregistered search is confined to the LMP gate run [a, b).
                pts = np.flatnonzero(cp[a:b]) + a
            else:
                # Historical ±32 search retained as a post-hoc DEV control.
                search_start = max(0, a - 32)
                pts = np.flatnonzero(
                    cp[search_start:min(T, b + 32)]
                ) + search_start
            if not pts.size:
                continue
            lo, hi = int(pts[0]), int(pts[-1])
            if lo == hi:
                mask[max(0, lo - 32):min(T, hi + 33)] = True
            else:
                mask[max(0, lo - 8):min(T, hi + 9)] = True
        return mask, {
            "lmp_gate_runs": len(lmp_runs),
            "cp_hits": int(cp.sum()),
            "cp_search": family,
            "supported_runs": sum(
                bool(mask[a:b].any()) for a, b in lmp_runs
            ),
            "unsupported_runs": sum(
                not bool(mask[a:b].any()) for a, b in lmp_runs
            ),
            "gate_triggered": bool(lmp_high.any()),
        }

    if family == "HYSTERESIS":
        high = local_score > local_hi
        low = local_score > local_low
        seed_count = 0
        supported = 0
        for a, b in lmp_runs:
            seeds = np.flatnonzero(high[a:b]) + a
            if not seeds.size:
                continue
            seed_count += int(seeds.size)
            supported += 1
            low_hits = np.flatnonzero(low[a:b]) + a
            if low_hits.size:
                mask[int(low_hits[0]):int(low_hits[-1]) + 1] = True
        return mask, {
            "lmp_gate_runs": len(lmp_runs),
            "high_seed_points": seed_count,
            "supported_runs": supported,
            "unsupported_runs": len(lmp_runs) - supported,
            "gate_triggered": bool(lmp_high.any()),
        }
    raise ValueError(family)


def view_excluded_lmp(
    x: dict,
    mask: np.ndarray,
    fallback: np.ndarray,
    footprint: int = 16,
) -> np.ndarray:
    """Re-stitch accessible points using views disjoint from mask ± footprint."""
    result = x["lmp"].copy()
    if not mask.any():
        return result
    exclusion = local.expand_points(np.asarray(mask, dtype=bool), footprint)
    blocked = set(views_for_mask(mask, footprint=footprint))
    sums = np.zeros(T, dtype=float)
    counts = np.zeros(T, dtype=np.int32)
    for i, start_ in enumerate(STARTS):
        if i in blocked:
            continue
        start = int(start_)
        sums[start:start + WIN] += x["lmp_views"][i]
        counts[start:start + WIN] += 1
    available = counts > 0
    stitched = np.zeros(T, dtype=float)
    stitched[available] = sums[available] / counts[available]
    outside = ~mask
    reachable = context_reachable(exclusion)
    use = outside & reachable & available
    result[use] = stitched[use]
    result[outside & reachable & ~available] = fallback[
        outside & reachable & ~available
    ]
    return result


def _route_candidate(
    cond_inputs: dict,
    family: str,
    local_branch: str,
    scoring: str = "GATE",
) -> tuple[np.ndarray, dict]:
    """Run one frozen method. No labels, condition name/type, or c-tilde input."""
    local_name = "tile" if local_branch == "TILE" else "num"
    local_score = cond_inputs[local_name]
    rule = family
    mask, details = make_mask(rule, cond_inputs, local_name)
    reach_mask = (
        local.expand_points(mask, 16) if scoring == "VIEW" else mask
    )
    reachable = context_reachable(reach_mask)
    adjusted = cond_inputs["lmp"].copy()
    outside = ~mask
    eligible = outside & reachable
    if scoring == "GATE":
        adjusted[eligible] = local_score[eligible]
    elif scoring == "DECAY":
        zlmp, zlocal = h.robust_z(adjusted), h.robust_z(local_score)
        adjusted[eligible] = np.minimum(zlmp[eligible], zlocal[eligible])
    elif scoring == "VIEW":
        adjusted = view_excluded_lmp(
            cond_inputs, mask, local_score, footprint=16
        )
    elif scoring == "VIEW_RAW0":
        adjusted = view_excluded_lmp(
            cond_inputs, mask, local_score, footprint=0
        )
    else:
        raise ValueError(scoring)
    score = zfuse(adjusted, local_score)
    diagnostics = {
        "mask": mask.copy(),
        "triggered": bool(mask.any()),
        "gate_triggered": bool(details.get("gate_triggered", False)),
        "need_forward_views": views_for_mask(mask, footprint=16),
        "context_points": int(reachable.sum()),
        "routed_points": int(eligible.sum()),
        "local_branch": local_branch,
        "mask_family": family,
        "view_exclusion_footprint": (
            0 if scoring == "VIEW_RAW0" else 16 if scoring == "VIEW" else None
        ),
        **details,
    }
    return score, diagnostics


def make_candidate(
    family: str, local_branch: str, scoring: str = "GATE"
) -> Callable[[dict], tuple[np.ndarray, dict]]:
    """Bind a frozen routing rule to the required candidate(cond_inputs) API."""
    def run(cond_inputs: dict) -> tuple[np.ndarray, dict]:
        return _route_candidate(cond_inputs, family, local_branch, scoring)
    run.__name__ = f"{family}_{scoring}_{local_branch}".lower()
    return run


def candidate_specs() -> dict[str, tuple[str, str, str]]:
    """Map output name to (mask rule, local branch, score transform)."""
    specs = {}
    for method in METHOD_FAMILIES["GATE_DET_TRIM"]:
        specs[method] = ("DET_TRIM", "TILE" if method.endswith("_TILE") else "NUM", "GATE")
    for method in METHOD_FAMILIES["DECAY_DET_TRIM"]:
        specs[method] = ("DET_TRIM", "TILE" if method.endswith("_TILE") else "NUM", "DECAY")
    for method in METHOD_FAMILIES["VIEW_EXCLUDE_DET_TRIM"]:
        specs[method] = ("DET_TRIM", "TILE" if method.endswith("_TILE") else "NUM", "VIEW")
    for method in METHOD_FAMILIES["GATE_CP_SEGMENT"]:
        specs[method] = ("CP_SEGMENT", "TILE" if method.endswith("_TILE") else "NUM", "GATE")
    for method in METHOD_FAMILIES["GATE_HYSTERESIS"]:
        specs[method] = ("HYSTERESIS", "TILE" if method.endswith("_TILE") else "NUM", "GATE")
    for method in POSTHOC_FAMILIES["VIEW_EXCLUDE_RAW0_DET_TRIM"]:
        specs[method] = ("DET_TRIM", "TILE" if method.endswith("_TILE") else "NUM", "VIEW_RAW0")
    for method in POSTHOC_FAMILIES["GATE_CP_SEGMENT_PM32"]:
        specs[method] = ("CP_SEGMENT_PM32", "TILE" if method.endswith("_TILE") else "NUM", "GATE")
    for method in POSTHOC_FAMILIES["VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32"]:
        specs[method] = ("CP_SEGMENT_PM32", "TILE" if method.endswith("_TILE") else "NUM", "VIEW_RAW0")
    return specs


def build_data() -> tuple[dict, dict, dict, dict]:
    """Load only named DEV score archives / H3 metadata and reconstruct NUM."""
    meta = {
        p.stem: json.loads(p.read_text())
        for p in sorted((H3 / "input_meta").glob("*.json"))
    }
    assert sorted(meta) == sorted(BASES)
    phase_dir = I102 / "results/factorial"
    i1_dir = I102 / "results/i1/factorial"
    phase = {b: np.load(phase_dir / f"{b}.npz", allow_pickle=False) for b in BASES}
    i1 = {b: np.load(i1_dir / f"{b}.npz", allow_pickle=False) for b in BASES}
    items: dict[tuple[str, str], dict] = {}
    labels: dict[tuple[str, str], dict] = {}
    cond_meta: dict[tuple[str, str], dict] = {}
    for base in BASES:
        conditions = sorted(
            c for c in meta[base]
            if c in ("N0", "N1", "BEN_LVL", "BEN_AMP")
            or c.startswith(("W|", "S|", "WS|"))
        )
        assert len(conditions) == 24, (base, len(conditions))
        assert all(meta[base][c]["meta"]["split"] == "DEV" for c in conditions)
        for cond in conditions:
            archive = phase[base]
            lmp_views = archive[f"self|OEWK|LMP_OEWK|{cond}"].astype(float)
            tile_views = archive[f"self|OEWK|TILE_P|{cond}"].astype(float)
            basep_views = archive[f"self|OEWK|BASE_P|{cond}"].astype(float)
            joint_views = archive[f"self|OEWK|JOINT_P|{cond}"].astype(float)
            lmp = h.stitch(lmp_views)
            tile = h.stitch(tile_views)
            basep = h.stitch(basep_views)
            joint = h.stitch(joint_views)
            num = local.numeric_knn_score(base, cond, meta)
            raw = local.raw_series(base, cond, meta)
            assert all(a.shape == (21, 240) for a in (lmp_views, tile_views, basep_views))
            labels[(base, cond)] = meta[base][cond]["labels"]
            cond_meta[(base, cond)] = meta[base][cond]["meta"]
            items[(base, cond)] = {
                "lmp_views": lmp_views,
                "lmp": lmp,
                "tile": tile,
                "num": num,
                "basep": basep,
                "joint": joint,
                "raw": np.asarray(raw, dtype=float),
                "ctilde_lmp": (
                    h.stitch(i1[base][f"i1xr|LMP_OEWK|{cond}"])
                    if cond.startswith(("S|", "WS|")) else None
                ),
            }
    return items, labels, cond_meta, meta


def normal_calibrations(items: dict) -> dict:
    """Held-base thresholds all derive from the other five bases' N0/N1 only."""
    thresholds = {}
    for held in BASES:
        cal = [
            items[(b, cond)]
            for b in BASES if b != held
            for cond in ("N0", "N1")
        ]
        def tau_for(key: str, far: float = DET_FAR) -> float:
            return h.threshold_from([x[key] for x in cal], far)
        raw_diffs = [np.abs(np.diff(x["raw"], prepend=x["raw"][0])) for x in cal]
        thresholds[held] = {
            "lmp_hi": tau_for("lmp"),
            "tile_hi": tau_for("tile"),
            "num_hi": tau_for("num"),
            "cp_hi": h.threshold_from(raw_diffs, DET_FAR),
            "tile_low": float(np.quantile(np.concatenate([x["tile"] for x in cal]), .975)),
            "num_low": float(np.quantile(np.concatenate([x["num"] for x in cal]), .975)),
        }
    return thresholds


def make_cond_inputs(item: dict, tau: dict) -> dict:
    # Deliberate whitelist: no condition key/type, labels, or ctilde key.
    return {
        "lmp_views": item["lmp_views"],
        "lmp": item["lmp"],
        "tile": item["tile"],
        "num": item["num"],
        "raw": item["raw"],
        "thresholds": tau,
    }


def test_candidate_invariance(item: dict, thresholds: dict) -> dict:
    """Metamorphic test: injected type/label fields cannot affect any candidate."""
    x = make_cond_inputs(item, thresholds)
    x_with_noise = dict(x)
    x_with_noise.update(
        condition_type="S|WS|BEN|N0|N1|W",
        cond_type="WS",
        labels={"events": [{"cls": "strong", "start": 0, "end": T}]},
        ctilde_available=True,
    )
    x_with_noise["condition_type"] = "N0"
    checks = 0
    for method, (rule, branch, mode) in candidate_specs().items():
        fn = make_candidate(rule, branch, mode)
        a, da = fn(x)
        b, db = fn(x_with_noise)
        assert np.array_equal(a, b) and np.array_equal(da["mask"], db["mask"])
        checks += 1
    # Removing any candidate-irrelevant type-like field is also invariant.
    x_removed = {k: v for k, v in x_with_noise.items()
                 if k not in ("condition_type", "cond_type")}
    fn = make_candidate("DET_TRIM", "TILE", "GATE")
    a, _ = fn(x)
    b, _ = fn(x_removed)
    assert np.array_equal(a, b)
    return {
        "candidate_method_checks": checks + 1,
        "condition_type_scramble_invariant": True,
        "condition_type_removed_invariant": True,
        "labels_and_ctilde_ignored": True,
    }


def run_all_candidates(items: dict, thresholds: dict) -> tuple[dict, dict]:
    scores = {}
    diagnostics = {}
    bound_candidates = {}
    for method, (rule, branch, mode) in candidate_specs().items():
        bound_candidates[method] = make_candidate(rule, branch, mode)
    for key, item in items.items():
        base, _cond = key
        inp = make_cond_inputs(item, thresholds[base])
        tau = thresholds[base]
        for method in BASE_METHODS:
            if method == "BASE_LMP":
                y = item["lmp"]
            elif method == "BASE_P":
                y = item["basep"]
            elif method == "TILE_P":
                y = item["tile"]
            elif method == "JOINT_P":
                y = item["joint"]
            elif method == "NUM_knn1_m4":
                y = item["num"]
            elif method == "ZFUSE":
                y = zfuse(item["lmp"], item["tile"])
            elif method == "ZFUSE_NUM":
                y = zfuse(item["lmp"], item["num"])
            scores[(base, _cond, method)] = y
        for method, fn in bound_candidates.items():
            y, diag = fn(inp)
            scores[(base, _cond, method)] = y
            diagnostics[(base, _cond, method)] = diag

        # Oracle references are computed outside candidate input/routing.
        old_lmp = item["lmp"].copy()
        gold_lmp = item["lmp"].copy()
        ctilde = item["ctilde_lmp"]
        # This label-aware branch is a reference only, never a candidate.
        labels_placeholder = None
        del labels_placeholder
        # Caller installs true-span oracle scores once labels are available.
        scores[(base, _cond, "ORACLE_CT_OLDCONTRACT_PENDING")] = old_lmp
        scores[(base, _cond, "ORACLE_GOLD_PENDING")] = gold_lmp
    return scores, diagnostics


def install_oracles(scores: dict, diagnostics: dict, items: dict, labels: dict, thresholds: dict) -> None:
    for (base, cond), item in items.items():
        if not cond.startswith(("S|", "WS|")):
            scores[(base, cond, "ORACLE_CT_OLDCONTRACT")] = scores[
                (base, cond, "ZFUSE")
            ].copy()
            scores[(base, cond, "ORACLE_CT_OLDCONTRACT_NUM")] = scores[
                (base, cond, "ZFUSE_NUM")
            ].copy()
            scores[(base, cond, "ORACLE_GOLD")] = scores[
                (base, cond, "ZFUSE")
            ].copy()
            continue
        lb = labels[(base, cond)]
        strong = h.span(lb, "strong")
        assert strong is not None and item["ctilde_lmp"] is not None
        inp = make_cond_inputs(item, thresholds[base])
        mask, det = make_mask("DET_TRIM", inp, "num")
        trim = item["lmp"].copy()
        if det["gate_triggered"]:
            trim[~mask] = item["ctilde_lmp"][~mask]
        scores[(base, cond, "ORACLE_CT_OLDCONTRACT")] = zfuse(trim, item["tile"])
        scores[(base, cond, "ORACLE_CT_OLDCONTRACT_NUM")] = zfuse(
            trim, item["num"]
        )
        gold_mask = event_zone(strong, 8)
        gold = item["lmp"].copy()
        gold[~gold_mask] = item["ctilde_lmp"][~gold_mask]
        scores[(base, cond, "ORACLE_GOLD")] = zfuse(gold, item["tile"])


def calibrate_final(
    scores: dict, held_base: str, methods: tuple[str, ...] = ALL_METHODS
) -> dict:
    """Calibrate final taus from outer-fold scores routed by held_base's gate."""
    taus = {}
    if held_base not in BASES:
        raise ValueError(f"unknown held base {held_base!r}")
    for method in methods:
        normal = [
            scores[(base, cond, method)]
            for base in BASES if base != held_base
            for cond in ("N0", "N1")
        ]
        taus[(held_base, method)] = h.threshold_from(normal, EVAL_FAR)
    return taus


def run_outer_fold(
    items: dict, labels: dict, held: str, gate: dict | None = None
) -> tuple[dict, dict, dict, dict]:
    """Run a leakage-safe outer fold with one frozen gate for all six bases.

    The gate is calibrated only from the five non-held bases' N0/N1. That
    exact gate is applied to both those calibration normals and every held
    condition. The final arm thresholds use only the five calibration bases.
    """
    if gate is None:
        gate = normal_calibrations(items)[held]
    shared_gates = {base: gate for base in BASES}
    scores, diagnostics = run_all_candidates(items, shared_gates)
    install_oracles(scores, diagnostics, items, labels, shared_gates)
    for key in list(scores):
        if key[-1].endswith("_PENDING"):
            del scores[key]
    methods = tuple(sorted({key[2] for key in scores}))
    taus = calibrate_final(scores, held, methods)
    return scores, diagnostics, taus, gate


def run_outer_lobo(
    items: dict, labels: dict
) -> tuple[dict, dict, dict, dict]:
    """Return held-base scores/diagnostics evaluated with fold-consistent gates."""
    gate_calibrations = normal_calibrations(items)
    eval_scores, eval_diagnostics, final_taus = {}, {}, {}
    for held in BASES:
        fold_scores, fold_diagnostics, fold_taus, _gate = run_outer_fold(
            items, labels, held, gate_calibrations[held]
        )
        final_taus.update(fold_taus)
        for (base, cond, method), score in fold_scores.items():
            if base == held:
                eval_scores[(base, cond, method)] = score
        for (base, cond, method), diag in fold_diagnostics.items():
            if base == held:
                eval_diagnostics[(base, cond, method)] = diag
    return eval_scores, eval_diagnostics, final_taus, gate_calibrations


def metric_table(scores: dict, labels: dict, taus: dict) -> pd.DataFrame:
    rows = []
    for (base, cond, method), y in scores.items():
        if method.endswith("_PENDING"):
            continue
        group = group_for(cond)
        lb = labels[(base, cond)]
        vals = h.metric_values(y, lb, taus[(base, method)], norm_iqr=1.0)
        for metric, value in vals.items():
            if np.isfinite(value):
                rows.append({
                    "base": base, "cond": cond, "group": group,
                    "position": position_for(cond), "method": method,
                    "metric": metric, "value": float(value),
                    "tau": float(taus[(base, method)]),
                })
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    draws = x[idx].mean(axis=1)
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def group_masks(df: pd.DataFrame):
    yield "ALL", df
    for group in GROUP_ORDER:
        sub = df[df.group == group]
        if not sub.empty:
            yield group, sub
    for group in ("S", "WS"):
        sub = df[(df.group == group) & df.position.isin(("SAME", "NEAR", "FAR"))]
        for pos in ("SAME", "NEAR", "FAR"):
            part = sub[sub.position == pos]
            if not part.empty:
                yield f"{group}|{pos}", part


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_name, sub in group_masks(df):
        for (method, metric), ms in sub.groupby(["method", "metric"], sort=True):
            per_base = ms.groupby("base", sort=True).value.mean()
            vals = per_base.to_numpy(float)
            lo, hi = bootstrap_ci(vals)
            rows.append({
                "group": group_name, "method": method, "metric": metric,
                "mean": float(vals.mean()), "ci95_lo": lo, "ci95_hi": hi,
                "n_base": len(vals), "n_condition": len(ms),
            })
    return pd.DataFrame(rows)


def paired_deltas(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    method_controls = ["ZFUSE", "ZFUSE_NUM"]
    for group_name, sub in group_masks(df):
        for method in sorted(set(sub.method) - set(BASE_METHODS) | set(ORACLE_METHODS)):
            # All deployable candidates / oracle references vs both matched fusions.
            if method not in ORACLE_METHODS and not method.startswith(
                ("GATE_", "DECAY_", "VIEW_EXCLUDE_")
            ):
                continue
            for control in method_controls:
                for metric in sorted(sub.metric.unique()):
                    m = sub[(sub.method == method) & (sub.metric == metric)]
                    c = sub[(sub.method == control) & (sub.metric == metric)]
                    if m.empty or c.empty:
                        continue
                    mp = m.groupby("base").value.mean()
                    cp = c.groupby("base").value.mean()
                    pair = pd.concat([mp.rename("m"), cp.rename("c")], axis=1).dropna()
                    if len(pair) < 2:
                        continue
                    delta = (pair.m - pair.c).to_numpy()
                    lo, hi = bootstrap_ci(delta)
                    rows.append({
                        "group": group_name, "method": method, "control": control,
                        "metric": metric, "mean_diff": float(delta.mean()),
                        "ci95_lo": lo, "ci95_hi": hi,
                        "n_pos": int((delta > 0).sum()),
                        "n_neg": int((delta < 0).sum()), "n_base": len(delta),
                    })
    return pd.DataFrame(rows)


def mask_diagnostics(
    diagnostics: dict, labels: dict, items: dict
) -> pd.DataFrame:
    rows = []
    for (base, cond, method), diag in diagnostics.items():
        mask = diag["mask"]
        lb = labels[(base, cond)]
        strong = h.span(lb, "strong")
        if strong:
            target = event_zone(strong, 8)
            tp = int((mask & target).sum())
            rows.append({
                "base": base, "cond": cond, "group": group_for(cond),
                "position": position_for(cond), "method": method,
                "triggered": diag["triggered"],
                "gate_triggered": diag["gate_triggered"],
                "mask_points": int(mask.sum()),
                "mask_precision": tp / max(int(mask.sum()), 1),
                "strong_pm8_target_zone_in_mask_fraction": (
                    tp / max(int(target.sum()), 1)
                ),
                "strong_pm8_target_zone_outside_mask_fraction": (
                    1.0 - tp / max(int(target.sum()), 1)
                ),
                "strong_event_body_in_mask_fraction": float(
                    mask[strong[0]:strong[1]].mean()
                ),
                "strong_event_body_outside_mask_fraction": float(
                    1.0 - mask[strong[0]:strong[1]].mean()
                ),
                "mask_hit": bool(mask[strong[0]:strong[1]].any()),
                "routed_points": diag["routed_points"],
                "need_forward_views": len(diag["need_forward_views"]),
                "forward_view_ids": ";".join(map(str, diag["need_forward_views"])),
            })
        else:
            rows.append({
                "base": base, "cond": cond, "group": group_for(cond),
                "position": "", "method": method,
                "triggered": diag["triggered"],
                "gate_triggered": diag["gate_triggered"],
                "mask_points": int(mask.sum()),
                "mask_precision": np.nan,
                "strong_pm8_target_zone_in_mask_fraction": np.nan,
                "strong_pm8_target_zone_outside_mask_fraction": np.nan,
                "strong_event_body_in_mask_fraction": np.nan,
                "strong_event_body_outside_mask_fraction": np.nan,
                "mask_hit": np.nan,
                "routed_points": diag["routed_points"],
                "need_forward_views": len(diag["need_forward_views"]),
                "forward_view_ids": ";".join(map(str, diag["need_forward_views"])),
            })
    return pd.DataFrame(rows)


def mask_budget(
    diagnostics: dict, items: dict, labels: dict, thresholds: dict
) -> pd.DataFrame:
    """Count views touched by masks with an additional +/-16-point footprint."""
    rows = []
    rng = np.random.default_rng(SHAM_SEED)
    for (base, cond), item in items.items():
        inp = make_cond_inputs(item, thresholds[base])
        lmp_gate = item["lmp"] > thresholds[base]["lmp_hi"]
        group = group_for(cond)
        for family in MASK_DIAGNOSTIC_FAMILIES:
            for branch in ("TILE", "NUM"):
                mask, _ = make_mask(family, inp, branch.lower())
                count = len(views_for_mask(mask, 16))
                sham = np.zeros(T, dtype=bool)
                if mask.any():
                    length = int(mask.sum())
                    starts = np.arange(0, T - length + 1)
                    eligible = [
                        int(s) for s in starts
                        if not lmp_gate[int(s):int(s) + length].any()
                    ]
                    if eligible:
                        start = int(rng.choice(eligible))
                        sham[start:start + length] = True
                lb = labels[(base, cond)]
                strong = h.span(lb, "strong")
                gold = event_zone(strong, 8) if strong else np.zeros(T, dtype=bool)
                rows.append({
                    "base": base, "cond": cond, "group": group,
                    "mask_rule": family, "mask_branch": branch,
                    "candidate_mask_points": int(mask.sum()),
                    "candidate_condition_views": count,
                    "sham_mask_points": int(sham.sum()),
                    "sham_condition_views": len(views_for_mask(sham, 16)),
                    "sham_placement_found": bool(sham.any()),
                    "gold_mask_points": int(gold.sum()),
                    "gold_condition_views": len(views_for_mask(gold, 16)),
                })
    df = pd.DataFrame(rows)
    out = []
    for (rule, branch, group), sub in df.groupby(
        ["mask_rule", "mask_branch", "group"], sort=True
    ):
        out.append({
            "mask_rule": rule, "mask_branch": branch,
            "group": group, "n_condition": len(sub),
            "candidate_condition_view_pairs": int(sub.candidate_condition_views.sum()),
            "candidate_mean_views_per_condition": float(sub.candidate_condition_views.mean()),
            "sham_condition_view_pairs": int(sub.sham_condition_views.sum()),
            "gold_condition_view_pairs": int(sub.gold_condition_views.sum()),
            "gold_mean_views_per_condition": float(sub.gold_condition_views.mean()),
            "sham_placements_found": int(sub.sham_placement_found.sum()),
        })
    return pd.DataFrame(out)


def parity_table(
    summary: pd.DataFrame, cond_metrics: pd.DataFrame | None = None
) -> pd.DataFrame:
    legacy = pd.read_csv(H3 / "fusion_metric_summary.csv")
    map_method = {
        "FZ_TRIM_TILE": "ORACLE_CT_OLDCONTRACT",
        "FZ_TRIM_NUM": "ORACLE_CT_OLDCONTRACT_NUM",
        "FZ_OR_TILE": "ORACLE_GOLD",
    }
    rows = []
    for _, r in legacy.iterrows():
        method = map_method.get(r.method, r.method)
        if r.group == "BEN" and cond_metrics is not None:
            ben = cond_metrics[
                cond_metrics.group.isin(("BEN_LVL", "BEN_AMP"))
                & (cond_metrics.method == method)
                & (cond_metrics.metric == r.metric)
            ]
            per_base = ben.groupby("base", sort=True).value.mean()
            if per_base.empty:
                continue
            ours = float(per_base.mean())
        else:
            match = summary[
                (summary.group == r.group)
                & (summary.method == method)
                & (summary.metric == r.metric)
            ]
            if match.empty:
                continue
            ours = float(match.iloc[0]["mean"])
        rows.append({
            "group": r.group, "legacy_method": r.method,
            "harness_method": method, "metric": r.metric,
            "legacy_mean": float(r["mean"]), "harness_mean": ours,
            "abs_diff": abs(ours - float(r["mean"])),
            "comparison_type": "shared evaluator aggregate-mean reproduction",
            "reason": "same cache, outer-LOBO N0/N1, metric and base aggregation"
            if abs(ours - float(r["mean"])) < 1e-10 else
            "outer-fold gate differs from historical fold pipeline; inspect",
        })
    frame = pd.DataFrame(rows)
    expected_keys = set(zip(legacy.group, legacy.method, legacy.metric))
    actual_keys = set(zip(frame.group, frame.legacy_method, frame.metric))
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise AssertionError(
            f"H3 aggregate parity key mismatch: missing={missing}, extra={extra}"
        )
    return frame


def contract_audit(thresholds: dict, diagnostics: dict, items: dict) -> tuple[pd.DataFrame, dict]:
    rows = []
    no_ct = []
    for (base, cond), item in items.items():
        if cond.startswith(("S|", "WS|")):
            continue
        inp = make_cond_inputs(item, thresholds[base])
        mask, det = make_mask("DET_TRIM", inp, "num")
        row = {
            "base": base, "cond": cond, "kind": group_for(cond),
            "lmp_gate_runs": det["lmp_gate_runs"],
            "supported_runs": det["supported_runs"],
            "triggered": bool(det["gate_triggered"] and det["supported_runs"] > 0),
            "mask_points": int(mask.sum()),
        }
        rows.append(row)
        if row["triggered"]:
            no_ct.append(f"{base}|{cond}")
    frame = pd.DataFrame(rows)
    summary = {
        "no_ctilde_conditions": len(frame),
        "det_trim_num_trigger_conditions_unified": int(frame.triggered.sum()),
        "det_trim_num_trigger_condition_names_unified": no_ct,
        "h3_old_contract_trigger_count_36": int(pd.read_csv(
            H3 / "local_boundary_no_ctilde_triggers.csv"
        ).query("detector == 'DET_TRIM' and x_arm == 'NUM_knn1_m4'")
        .trigger_segments.gt(0).sum()),
    }
    return frame, summary


def ctilde_mask_recall(
    diagnostics: dict, items: dict, labels: dict, thresholds: dict
) -> pd.DataFrame:
    """Report strong±8 target-zone and event-body portions outside each mask."""
    rows = []
    for (base, cond), item in items.items():
        if not cond.startswith(("S|", "WS|")):
            continue
        strong = h.span(labels[(base, cond)], "strong")
        assert strong
        target = event_zone(strong, 8)
        for family in MASK_DIAGNOSTIC_FAMILIES:
            for branch in ("TILE", "NUM"):
                mask, mask_diag = make_mask(
                    family, make_cond_inputs(item, thresholds[base]),
                    branch.lower()
                )
                body = np.zeros(T, dtype=bool)
                body[strong[0]:strong[1]] = True
                target_outside = float(
                    (target & ~mask).sum() / max(int(target.sum()), 1)
                )
                body_outside = float(
                    (body & ~mask).sum() / max(int(body.sum()), 1)
                )
                active_replaced = (
                    body_outside if mask_diag.get("gate_triggered", False) else 0.0
                )
                rows.append({
                    "base": base, "cond": cond, "group": group_for(cond),
                    "position": position_for(cond), "mask_rule": family,
                    "mask_branch": branch,
                    "target_points": int(target.sum()),
                    "strong_pm8_target_zone_outside_mask_fraction": target_outside,
                    "strong_event_body_outside_mask_fraction": body_outside,
                    "active_old_contract_event_body_replaced_fraction": active_replaced,
                    "strong_pm8_target_zone_outside_points": int((target & ~mask).sum()),
                    "strong_event_body_outside_points": int((body & ~mask).sum()),
                    "gate_triggered": bool(mask_diag.get("gate_triggered", False)),
                })
    return pd.DataFrame(rows)


def mask_coverage_relation(
    condition_metrics: pd.DataFrame, mask_recall: pd.DataFrame
) -> pd.DataFrame:
    """Condition-level descriptive link between mask recall and c-tilde loss."""
    rows = []
    for group in ("S", "WS"):
        for family in MASK_DIAGNOSTIC_FAMILIES:
            for branch in ("TILE", "NUM"):
                mr = mask_recall[
                    (mask_recall.group == group)
                    & (mask_recall.mask_rule == family)
                    & (mask_recall.mask_branch == branch)
                ][["base", "cond", "strong_pm8_target_zone_outside_mask_fraction",
                   "strong_event_body_outside_mask_fraction"]]
                for metric in (
                    "strong_coverage_1pct",
                    "shift128_inner64_coverage_1pct",
                ):
                    subset = condition_metrics[
                        (condition_metrics.group == group)
                        & (condition_metrics.method.isin(
                            ("ORACLE_CT_OLDCONTRACT", "ZFUSE")
                        ))
                        & (condition_metrics.metric == metric)
                    ]
                    if subset.empty:
                        continue
                    pv = subset.pivot(
                        index=["base", "cond"], columns="method", values="value"
                    ).dropna()
                    pv["oracle_minus_zfuse"] = (
                        pv["ORACLE_CT_OLDCONTRACT"] - pv["ZFUSE"]
                    )
                    q = pv.reset_index().merge(mr, on=["base", "cond"])
                    if len(q) < 3:
                        continue
                    r_p = float(pearsonr(
                        1.0 - q.strong_pm8_target_zone_outside_mask_fraction,
                        q.oracle_minus_zfuse
                    ).statistic)
                    r_s = float(spearmanr(
                        1.0 - q.strong_pm8_target_zone_outside_mask_fraction,
                        q.oracle_minus_zfuse
                    ).statistic)
                    per_base = q.groupby("base", sort=True).agg(
                        recall=("strong_pm8_target_zone_outside_mask_fraction",
                                lambda x: float((1.0 - x).mean())),
                        delta=("oracle_minus_zfuse", "mean"),
                    )
                    base_r_s = (
                        float(spearmanr(per_base.recall, per_base.delta).statistic)
                        if len(per_base) >= 3 else np.nan
                    )
                    rows.append({
                        "group": group, "mask_rule": family,
                        "mask_branch": branch, "metric": metric,
                        "n_condition": len(q),
                        "mean_strong_pm8_target_zone_outside_mask_fraction": float(
                            q.strong_pm8_target_zone_outside_mask_fraction.mean()
                        ),
                        "mean_strong_event_body_outside_mask_fraction": float(
                            q.strong_event_body_outside_mask_fraction.mean()
                        ),
                        "mean_oracle_ct_minus_zfuse": float(
                            q.oracle_minus_zfuse.mean()
                        ),
                        "condition_pearson_recall_vs_delta": r_p,
                        "condition_spearman_recall_vs_delta": r_s,
                        "base_mean_spearman_recall_vs_delta": base_r_s,
                        "interpretation": (
                            "descriptive association; repeated DEV conditions, "
                            "not causal or independent-sample inference"
                        ),
                    })
    return pd.DataFrame(rows)


def write_run(items: dict, labels: dict, meta: dict, outdir: Path) -> dict:
    scores, diagnostics, final_taus, thresholds = run_outer_lobo(items, labels)
    cond_metrics = metric_table(scores, labels, final_taus)
    summary = summarize(cond_metrics)
    paired = paired_deltas(cond_metrics)
    masks = mask_diagnostics(diagnostics, labels, items)
    budgets = mask_budget(diagnostics, items, labels, thresholds)
    budget_rows = []
    # Include condition-level detail separately from grouped totals.
    pd.DataFrame([
        {"base": b, "cond": c, "method": m,
         "need_forward_views": len(d["need_forward_views"]),
         "forward_view_ids": ";".join(map(str, d["need_forward_views"]))}
        for (b, c, m), d in diagnostics.items()
    ]).to_csv(outdir / "forward_view_requests.csv", index=False)
    thresholds_rows = []
    for base in BASES:
        for k, val in thresholds[base].items():
            thresholds_rows.append({"held_base": base, "threshold": k, "value": val,
                                    "calibration": "other five DEV bases N0/N1"})
    for (base, method), tau in final_taus.items():
        thresholds_rows.append({"held_base": base, "threshold": f"eval_{method}",
                                "value": tau,
                                "calibration": (
                                    "outer-fold: one frozen other-five gate applied "
                                    "to calibration normals and held-base conditions; "
                                    "tau from calibration-side full-arm outputs"
                                )})
    parity = parity_table(summary, cond_metrics)
    audit_rows, audit_summary = contract_audit(thresholds, diagnostics, items)
    recall = ctilde_mask_recall(diagnostics, items, labels, thresholds)
    recall_relation = mask_coverage_relation(cond_metrics, recall)
    numeric_parity = pd.read_csv(H3 / "numeric_score_parity.csv")
    numeric_hash_ref = pd.read_csv(H3 / "local_boundary_numeric_score_hashes.csv")
    numeric_hash_rows = []
    # Keep this score parity separate from H3's metric parity: no raw-score
    # cache was exported; H3 re-generated numeric scores with the same scorer.
    for (base, cond), item in items.items():
        numeric_hash_rows.append({
            "base": base, "cond": cond, "score_sha256": sha_array(item["num"]),
        })
    numhash = pd.DataFrame(numeric_hash_rows)
    hash_compare = numhash.merge(
        numeric_hash_ref, on=["base", "cond"], suffixes=("_harness", "_h3")
    )
    hash_compare["exact_score_hash_match"] = (
        hash_compare.score_sha256_harness == hash_compare.score_sha256_h3
    )
    score_hash_rows = [
        {
            "base": base, "cond": cond, "method": method,
            "score_sha256": sha_array(score),
        }
        for (base, cond, method), score in sorted(scores.items())
    ]

    # Candidate and oracle headroom: fraction of oracle-vs-fusion difference.
    headroom_rows = []
    candidate_methods = sorted(
        method for family in CANDIDATE_FAMILIES.values() for method in family
    )
    metric_direction = {
        "weak_local_ap": 1, "weak_recall_1pct": 1,
        "strong_coverage_1pct": 1, "shift128_inner64_coverage_1pct": 1,
        "vus_pr": 1, "far_point_1pct": -1, "fa_ep_per_1k_1pct": -1,
    }
    for group in ("WS", "S", "WS|SAME", "WS|NEAR", "WS|FAR"):
        for metric in (
            "weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
            "shift128_inner64_coverage_1pct", "far_point_1pct",
            "fa_ep_per_1k_1pct", "vus_pr",
        ):
            base_row = summary[
                (summary.group == group) & (summary.method == "ZFUSE")
                & (summary.metric == metric)
            ]
            if base_row.empty:
                continue
            bval = float(base_row.iloc[0]["mean"])
            for oracle in ORACLE_METHODS:
                orow = summary[
                    (summary.group == group) & (summary.method == oracle)
                    & (summary.metric == metric)
                ]
                if orow.empty:
                    continue
                oval = float(orow.iloc[0]["mean"])
                for name in candidate_methods:
                    mrow = summary[
                        (summary.group == group) & (summary.method == name)
                        & (summary.metric == metric)
                    ]
                    if mrow.empty:
                        continue
                    mval = float(mrow.iloc[0]["mean"])
                    direction = metric_direction[metric]
                    oracle_delta = direction * (oval - bval)
                    candidate_delta = direction * (mval - bval)
                    has_headroom = oracle_delta > 1e-12
                    headroom_rows.append({
                        "group": group, "metric": metric, "method": name,
                        "oracle": oracle, "baseline": "ZFUSE",
                        "candidate_mean": mval, "baseline_mean": bval,
                        "oracle_mean": oval,
                        "metric_direction": (
                            "higher_is_better" if direction == 1
                            else "lower_is_better"
                        ),
                        "oracle_improves_vs_baseline": has_headroom,
                        "fraction_oracle_headroom_recovered": (
                            candidate_delta / oracle_delta
                            if has_headroom else np.nan
                        ),
                    })
    # Actual method names once each, not each condition-key tuple.
    hr = pd.DataFrame(headroom_rows).drop_duplicates(
        ["group", "metric", "method", "oracle"]
    )

    # Trigger rate and mask quality summarized by condition type and rule.
    trigger_rows = []
    for (method, group), sub in masks.groupby(["method", "group"], sort=True):
        trigger_rows.append({
            "method": method, "group": group, "n_condition": len(sub),
            "triggered_conditions": int(sub.triggered.sum()),
            "trigger_rate": float(sub.triggered.mean()),
            "mean_mask_points": float(sub.mask_points.mean()),
            "mean_mask_precision": float(sub.mask_precision.mean()),
            "mean_strong_pm8_target_zone_outside_mask_fraction": float(
                sub.strong_pm8_target_zone_outside_mask_fraction.mean()
            ) if "strong_pm8_target_zone_outside_mask_fraction" in sub else np.nan,
            "mean_need_forward_views": float(sub.need_forward_views.mean()),
        })

    files = {
        "condition_metrics.csv": cond_metrics,
        "metric_summary.csv": summary,
        "paired_deltas.csv": paired,
        "mask_diagnostics.csv": masks,
        "trigger_summary.csv": pd.DataFrame(trigger_rows),
        "forward_view_budget.csv": budgets,
        "forward_view_budget_conditions.csv": pd.DataFrame([
            {
                "base": b, "cond": c, "group": group_for(c),
                "mask_rule": rule, "mask_branch": branch, **r
            }
            for (b, c), item in items.items()
            for rule in MASK_DIAGNOSTIC_FAMILIES
            for branch in ("TILE", "NUM")
            for r in [{
                "candidate_condition_views": len(views_for_mask(
                    make_mask(
                        rule, make_cond_inputs(item, thresholds[b]), branch.lower()
                    )[0], 16
                )),
                "gold_condition_views": len(views_for_mask(
                    event_zone(h.span(labels[(b, c)], "strong"), 8), 16
                )) if h.span(labels[(b, c)], "strong") else 0,
            }]
        ]),
        "thresholds.csv": pd.DataFrame(thresholds_rows),
        "h3_parity.csv": parity,
        "contract_audit_no_ctilde.csv": audit_rows,
        "strong_pm8_mask_diagnostics.csv": recall,
        "mask_recall_coverage_relation.csv": recall_relation,
        "strong_pm8_mask_summary.csv": recall.groupby(
            ["group", "mask_rule", "mask_branch"], sort=True
        ).agg(
            mean_strong_pm8_target_zone_outside_mask_fraction=(
                "strong_pm8_target_zone_outside_mask_fraction", "mean"
            ),
            mean_strong_event_body_outside_mask_fraction=(
                "strong_event_body_outside_mask_fraction", "mean"
            ),
            mean_active_old_contract_event_body_replaced_fraction=(
                "active_old_contract_event_body_replaced_fraction", "mean"
            ),
            n_condition=("cond", "count"),
        ).reset_index(),
        "oracle_headroom.csv": hr,
        "numeric_score_hashes.csv": hash_compare,
        "score_hashes.csv": pd.DataFrame(score_hash_rows),
        "numeric_score_metric_parity_reference.csv": numeric_parity,
        "raw_input_parity_reference.csv": pd.read_csv(H3 / "raw_input_parity.csv"),
    }
    for fname, frame in files.items():
        frame.to_csv(outdir / fname, index=False)

    # Mask-budget detail includes sham and gold counts by condition type.
    budget_detail = []
    rng = np.random.default_rng(SHAM_SEED)
    for (base, cond), item in items.items():
        gate = item["lmp"] > thresholds[base]["lmp_hi"]
        lb = labels[(base, cond)]
        strong = h.span(lb, "strong")
        for rule in MASK_DIAGNOSTIC_FAMILIES:
            for branch in ("TILE", "NUM"):
                mask, _ = make_mask(
                    rule, make_cond_inputs(item, thresholds[base]), branch.lower()
                )
                sham = np.zeros(T, dtype=bool)
                if mask.any():
                    length = int(mask.sum())
                    legal = np.array([
                        s for s in range(T - length + 1)
                        if not gate[s:s + length].any()
                    ], dtype=int)
                    if len(legal):
                        start = int(rng.choice(legal))
                        sham[start:start + length] = True
                gold = event_zone(strong, 8) if strong else np.zeros(T, dtype=bool)
                budget_detail.append({
                    "base": base, "cond": cond, "group": group_for(cond),
                    "mask_rule": rule, "mask_branch": branch,
                    "candidate_mask_points": int(mask.sum()),
                    "candidate_condition_view_pairs": len(views_for_mask(mask, 16)),
                    "sham_mask_points": int(sham.sum()),
                    "sham_condition_view_pairs": len(views_for_mask(sham, 16)),
                    "sham_placement_found": bool(sham.any()),
                    "gold_mask_points": int(gold.sum()),
                    "gold_condition_view_pairs": len(views_for_mask(gold, 16)),
                })
    bd = pd.DataFrame(budget_detail)
    grouped = bd.groupby(["mask_rule", "mask_branch", "group"], sort=True).agg(
        n_condition=("cond", "count"),
        candidate_condition_view_pairs=("candidate_condition_view_pairs", "sum"),
        candidate_mean_views_per_condition=("candidate_condition_view_pairs", "mean"),
        sham_condition_view_pairs=("sham_condition_view_pairs", "sum"),
        gold_condition_view_pairs=("gold_condition_view_pairs", "sum"),
        gold_mean_views_per_condition=("gold_condition_view_pairs", "mean"),
        sham_placements_found=("sham_placement_found", "sum"),
    ).reset_index()
    bd.to_csv(outdir / "forward_view_budget_condition_detail.csv", index=False)
    grouped.to_csv(outdir / "forward_view_budget.csv", index=False)
    pd.DataFrame(audit_summary.items(), columns=["audit", "value"]).to_csv(
        outdir / "contract_audit_summary.csv", index=False
    )

    return {
        "n_bases": len(BASES), "n_conditions": len(items),
        "outer_fold_protocol": (
            "For each held H, calibrate all normal-data gates on other five; "
            "freeze that gate across five calibration bases and H; calibrate "
            "each final arm tau only from the five bases' N0/N1 outputs."
        ),
        "n_preregistered_candidate_methods": sum(map(len, METHOD_FAMILIES.values())),
        "n_posthoc_control_methods": sum(map(len, POSTHOC_FAMILIES.values())),
        "metric_rows": len(cond_metrics), "max_h3_parity_abs_diff": (
            float(parity.abs_diff.max()) if not parity.empty else None
        ),
        "numeric_score_hash_exact": (
            int(hash_compare.exact_score_hash_match.sum())
            if "exact_score_hash_match" in hash_compare else None
        ),
        "numeric_score_hash_n": len(hash_compare),
        "numeric_metric_parity_max_abs": float(numeric_parity.abs_diff.max()),
        "audit": audit_summary,
        "invariance_test": test_candidate_invariance(
            items[(BASES[0], "S|SPIKE4_a5|SAME")],
            {
                **thresholds[BASES[0]],
                "lmp_hi": thresholds[BASES[0]]["lmp_hi"],
                "local_hi": thresholds[BASES[0]]["tile_hi"],
                "local_low": thresholds[BASES[0]]["tile_low"],
                "cp_hi": thresholds[BASES[0]]["cp_hi"],
            }
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STAGE2_AGENT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    items, labels, cond_meta, _meta = build_data()
    result = write_run(items, labels, cond_meta, args.out)
    prereg = STAGE2_AGENT / "PREREG_0ENCODE.md"
    result["preregistration_sha256"] = sha_file(prereg)
    result["input_hashes"] = {
        "preregistration": result["preregistration_sha256"],
        "s2_harness.py": sha_file(Path(__file__)),
        "H3_analyze_fusion.py": sha_file(H3 / "analyze_fusion.py"),
        "H3_analyze_local_boundary.py": sha_file(H3 / "analyze_local_boundary.py"),
        "H3_analyze_headroom.py": sha_file(H3 / "analyze_headroom.py"),
        "H3_input_meta": {
            p.name: sha_file(p) for p in sorted((H3 / "input_meta").glob("*.json"))
        },
        "i96_eval_all.csv.gz": sha_file(I96 / "results/dev/eval_all.csv.gz"),
        "i94_eval.py": sha_file(I96 / "code/vendor_i94/i94_eval.py"),
        "i94_p2x_numeric.py": sha_file(I96 / "code/vendor_i94/p2x_numeric.py"),
        "six_phase_archives": {
            b: sha_file(I102 / f"results/factorial/{b}.npz") for b in BASES
        },
        "six_i1_archives": {
            b: sha_file(I102 / f"results/i1/factorial/{b}.npz") for b in BASES
        },
    }
    result["environment"] = {
        "numpy": np.__version__, "pandas": pd.__version__,
        "no_encode": True, "no_training": True, "confirm_accessed": False,
        "bootstrap_draws": BOOT_N, "bootstrap_seed": BOOT_SEED,
        "numeric_parity_csv_max_abs": float(
            pd.read_csv(H3 / "numeric_score_parity.csv").abs_diff.max()
        ),
        "raw_parity_exact_matches": int(
            pd.read_csv(H3 / "raw_input_parity.csv").exact_match.sum()
        ),
    }
    result["output_hashes"] = {
        p.name: sha_file(p)
        for p in sorted(args.out.glob("*.csv"))
    }
    (args.out / "s2_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
