#!/usr/bin/env python3
"""R11-5A: legacy x30 capacity/denominator mismatch diagnostic (descriptive only).

S4_BENCH divides by ``ceil(float32(n_valid) * float32(.3))`` but its top-k capacity is
``min(n_cols, ceil(.3 * n_cols))`` in Python floats.  When the former exceeds the
latter the prefix index is clamped while the larger divisor is kept (a down-scaled
score).  For every arm this module reports the fraction of query views in which the
x30 reduction that actually produced the score is affected.  It needs only series
length and reference counts: no token, score, label or metric; repaired-x30 is
**not** computed.

All 225 patches of one query view share the same reference counts, so the per-view
fraction equals the per-patch fraction.

R2 depends on which windows its raw-x30 cleaning removed (token-dependent), so for
R2 the exact legal count is only known to lie in an interval; the report then gives
``lower`` (mismatch under every possibility) and ``upper`` (under some).  All other
arms are exact (lower == upper).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import s7_a4_eval as ev  # noqa: E402
from s7_a4_eval import s7, stream  # noqa: E402

FRACTION = 0.30


def legacy_k(n_valid: int) -> int:
    """S4's float32 per-query count."""
    return max(1, int(np.ceil(np.float32(n_valid) * np.float32(FRACTION))))


def mismatch(n_valid: int, n_cols: int) -> bool:
    """True when the divisor exceeds the Python top-k capacity (n_valid > 0)."""
    if n_valid < 1 or n_cols < 1:
        return False
    return legacy_k(n_valid) > s7.x30_topk_capacity(n_cols, FRACTION)


def _b0_mismatch(n_valid_b0: int, n_refs: int) -> bool:
    return mismatch(n_valid_b0, n_refs)


def view_structure(series_length: int) -> tuple[np.ndarray, np.ndarray]:
    n_views = (int(series_length) - s7.W) // s7.STEP + 1
    if n_views < 1:
        raise ValueError("series shorter than one 240-point view")
    starts = np.arange(n_views, dtype=np.int64) * s7.STEP
    return starts, s7.reference_ids(n_views)


def variant_flags(
    series_length: int, spec: Mapping[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Per query view: (lower, upper) booleans that the arm's x30 score is affected."""
    starts, refs = view_structure(series_length)
    n_refs = len(refs)
    scheme = str(spec["scheme"])
    n_views = len(starts)
    lower = np.zeros(n_views, dtype=bool)
    upper = np.zeros(n_views, dtype=bool)
    r2_cols = n_refs
    n_removed = 0
    if scheme == "R2":
        n_removed = min(
            int(math.ceil(float(spec.get("r2_exclusion_fraction", 0.10)) * n_refs)),
            max(0, n_refs - 3),
        )
        r2_cols = n_refs - n_removed
        if r2_cols < 1:
            r2_cols, n_removed = n_refs, 0
    for q in range(n_views):
        legal_b0 = s7.legal_reference_mask(starts, q, refs, s7.W)
        n_b0 = int(legal_b0.sum())
        b0_bad = _b0_mismatch(n_b0, n_refs)
        if scheme == "B0":
            lower[q] = upper[q] = b0_bad
        elif scheme == "R1a":
            n_valid = int(s7.legal_reference_mask(
                starts, q, refs, int(spec.get("r1a_gap", s7.R1A_GAP))).sum())
            bad = mismatch(n_valid, n_refs) if n_valid >= 3 else b0_bad
            lower[q] = upper[q] = bad
        elif scheme in {"R1b-x30", "R1b-k3"}:
            width = int(spec.get("r1b_block_width", s7.R1B_BLOCK_WIDTH))
            blocks = np.unique(starts[refs][legal_b0] // width)
            n_blocks = len(blocks)
            if n_blocks < 3:
                bad = b0_bad
            elif scheme == "R1b-x30":
                bad = mismatch(n_blocks, n_blocks)
            else:
                bad = False  # kth-smallest reduction has no x30 denominator
            lower[q] = upper[q] = bad
        elif scheme == "R2":
            n_illegal = n_refs - n_b0
            # kept illegal windows: the removed ones are an unknown subset of the pool
            removed_illegal_lo = max(0, n_removed - n_b0)
            removed_illegal_hi = min(n_removed, n_illegal)
            outcomes = set()
            for removed_illegal in range(removed_illegal_lo, removed_illegal_hi + 1):
                kept_illegal = n_illegal - removed_illegal
                n_valid = r2_cols - kept_illegal
                outcomes.add(
                    mismatch(n_valid, r2_cols) if n_valid >= 3 else b0_bad
                )
            lower[q] = all(outcomes)
            upper[q] = any(outcomes)
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
    return lower, upper


def series_diagnostic(series_length: int) -> dict[str, dict]:
    """Per reference variant: exact/bounded mismatch counts for one series."""
    out = {}
    for name, spec in stream.preregistered_reference_variants().items():
        lower, upper = variant_flags(series_length, spec)
        out[name] = {
            "n_queries": int(len(lower)),
            "n_mismatch_lower": int(lower.sum()),
            "n_mismatch_upper": int(upper.sum()),
            "fraction_lower": float(lower.mean()),
            "fraction_upper": float(upper.mean()),
        }
    return out


def arm_for_variant(variant: str) -> list[str]:
    """Visual arms that share a variant's reference structure (T7 scales use the same refs)."""
    return [variant, *(f"{variant}__T7_k{k}" for k in stream.T7_POOL_SENSITIVITY)]


def x30_capacity_diagnostic(
    records: Sequence[Mapping], series_length_by_id: Mapping[str, int],
) -> dict:
    """Aggregate over the retained cohort (series-level mean and source-group macro)."""
    per_series: dict[str, dict] = {
        str(r["id"]): series_diagnostic(int(series_length_by_id[str(r["id"])]))
        for r in records
    }
    groups = {str(r["id"]): str(r["group_id"]) for r in records}
    variants = list(stream.preregistered_reference_variants())
    summary = {}
    for variant in variants:
        row: dict[str, object] = {"arms": arm_for_variant(variant)}
        for bound in ("lower", "upper"):
            fractions = {
                sid: d[variant][f"fraction_{bound}"] for sid, d in per_series.items()
            }
            row[f"series_mean_fraction_{bound}"] = float(np.mean(list(fractions.values())))
            row[f"group_macro_fraction_{bound}"] = s7.group_macro_mean(fractions, groups)
            row[f"pooled_fraction_{bound}"] = float(
                sum(d[variant][f"n_mismatch_{bound}"] for d in per_series.values())
                / sum(d[variant]["n_queries"] for d in per_series.values())
            )
            row[f"n_series_with_any_mismatch_{bound}"] = int(
                sum(d[variant][f"n_mismatch_{bound}"] > 0 for d in per_series.values())
            )
        row["exact"] = row["pooled_fraction_lower"] == row["pooled_fraction_upper"]
        summary[variant] = row
    return {
        "descriptive_only": True,
        "repaired_x30_computed": False,
        "definition": (
            "fraction of query views whose producing x30 reduction has "
            "ceil(float32(n_valid)*float32(.3)) > min(n_cols, ceil(.3*n_cols)); "
            "uses reference counts only (no scores, labels or metrics)"
        ),
        "n_series": len(per_series),
        "per_variant": summary,
        "per_series": per_series,
    }
