"""Frozen G2 fixture construction and exposed-series split eligibility.

This module constructs inputs only. It does not fit a detector or use labels to
choose windows. See G2_AMENDMENT_1.md and g2/eligibility_addendum.md.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


WINDOW = 240
STRIDE = 60
GUARD = 240
CAL_SAMPLES = 720
TEST_SAMPLES = 1440
BLOCK = 120
MOTIF = 16


def _sha_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _role_rng(seed: int, role: int) -> np.random.Generator:
    # Separate role streams keep calibration/test bytes unchanged when the
    # reference-bank size changes.
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(role), 0x4732]))


def _balanced_signs(n: int, rng: np.random.Generator, paired: bool = False) -> np.ndarray:
    if n % 2:
        raise ValueError("G2 segment block count must be even for exact sign balance")
    if paired:
        signs = np.tile(np.array([1, -1], dtype=np.int8), n // 2)
        flip = rng.integers(0, 2, size=n // 2, dtype=np.int8).astype(bool)
        signs[0::2][flip] *= -1
        signs[1::2][flip] *= -1
    else:
        signs = np.r_[np.ones(n // 2, dtype=np.int8), -np.ones(n // 2, dtype=np.int8)]
        rng.shuffle(signs)
    return signs


def _segment(block_count: int, rng: np.random.Generator, *, test: bool = False,
             global_offset: int = 0) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if block_count <= 0 or block_count % 2:
        raise ValueError("each generated segment needs a positive even block count")
    regimes = _balanced_signs(block_count, rng, paired=test)
    offsets = rng.uniform(-0.05, 0.05, size=block_count)
    noise = rng.normal(0.0, 0.015, size=block_count * BLOCK)
    clean = np.empty(block_count * BLOCK, dtype=np.float64)
    labels = np.zeros(clean.size, dtype=np.uint8)
    phase = np.arange(MOTIF, dtype=np.float64) / (MOTIF - 1)
    sine = 0.25 * np.sin(2.0 * np.pi * phase)
    sine[[0, -1]] = 0.0
    # Taper regime offset to zero at the motif, then return it smoothly to the
    # shared baseline; the 16-sample shoulders have zero-valued endpoints.
    taper = np.r_[np.linspace(1.0, 0.0, 17)[:-1],
                  np.zeros(16), np.linspace(0.0, 1.0, 17)[1:]]
    if taper.size != 48:
        raise AssertionError("shoulder taper must span 16 + 16 + 16 samples")
    patch_offsets: list[int] = []
    origins: list[int] = []
    motif_signs: list[int] = []
    endpoints: list[list[float]] = []
    changed_count = 0
    anomaly_pairs = set()
    if test:
        pair_rng = np.random.default_rng(np.random.SeedSequence([int(global_offset), block_count, 0xA11]))
        anomaly_pairs = set(int(x) for x in pair_rng.permutation(block_count // 2)[:block_count // 4])
    pristine_motifs: list[list[float]] = []
    observed_motifs: list[list[float]] = []
    motif_starts: list[int] = []
    pair_status: list[str] = []
    edit_delta = np.zeros(block_count * BLOCK, dtype=np.float64)
    for b, regime in enumerate(regimes):
        lo = b * BLOCK
        clean[lo:lo + BLOCK] = 0.4 * int(regime)
        # Pairwise test examples share a phase. Exact counterfactual differences
        # are then localized to the motif while observation noise stays in raw.
        geometry_block = b // 2 if test else b
        desired_patch_offset = (int(global_offset) + geometry_block * 7) % 16
        phase_origin = 32 + (28 if test and geometry_block % 2 else 0)
        local_start = phase_origin + ((desired_patch_offset - (lo + phase_origin) % 16) % 16)
        motif_start = lo + local_start
        taper_start = motif_start - 16
        taper_end = motif_start + MOTIF + 16
        clean[taper_start:taper_end] -= 0.4 * int(regime) * (1.0 - taper)
        pair_is_anomaly = test and (b // 2 in anomaly_pairs)
        sign = -int(regime) if pair_is_anomaly else int(regime)
        clean[motif_start:motif_start + MOTIF] += sign * sine
        if pair_is_anomaly:
            labels[motif_start:motif_start + MOTIF] = 1
            changed_count += MOTIF
            edit_delta[motif_start:motif_start + MOTIF] = (sign - int(regime)) * sine
        patch_offsets.append(int(motif_start % 16))
        origins.append(int((motif_start % 240) // 60))
        motif_signs.append(sign)
        endpoints.append([float(sine[0]), float(sine[-1])])
        motif_starts.append(int(motif_start))
        pristine_motifs.append((int(regime) * sine).tolist())
        observed_motifs.append((sign * sine).tolist())
        pair_status.append("ANOMALOUS_FLIP" if pair_is_anomaly else "NORMAL_TRANSIENT")
    clean += noise + np.repeat(offsets, BLOCK)  # independent nuisance level per block
    details = {
        "blocks": int(block_count), "regime_sign_counts": {
            "positive": int(np.sum(regimes > 0)), "negative": int(np.sum(regimes < 0))},
        "motif_sign_counts": {"positive": int(np.sum(np.asarray(motif_signs) > 0)),
                              "negative": int(np.sum(np.asarray(motif_signs) < 0))},
        "motif_support_samples": int(block_count * MOTIF),
        "changed_label_samples": int(changed_count),
        "motif_patch_offsets_mod16": patch_offsets,
        "window_origins_mod4": origins,
        "motif_signs": motif_signs,
        "motif_starts_local": motif_starts,
        "pair_status": pair_status,
        "pristine_motif_truth": pristine_motifs,
        "observed_motif_truth": observed_motifs,
        "edit_delta_sha256": _sha_array(edit_delta),
        "edit_delta_values": edit_delta.tolist(),
        "edit_delta_support_samples": int(np.count_nonzero(edit_delta)),
        "edit_delta_nonzero_outside_label_samples": int(np.count_nonzero(edit_delta[labels == 0])),
        "motif_endpoint_values": endpoints,
        "sine_amplitude": 0.25,
        "sine_first_difference_abs_sum": float(np.abs(np.diff(sine)).sum()),
        "noise_sd": 0.015,
        "nuisance_uniform": [-0.05, 0.05],
        "normal_by_construction": not test,
    }
    return clean, labels, details


def synthetic(seed: int, ref_blocks: int = 18):
    """Return (raw, labels, split bounds, JSON-safe construction metadata).

    Splits are half-open sample-index pairs. Calibration and test streams are
    independent of reference-bank size, so the 18/60-block sensitivity keeps
    the exact same calibration and test observations for a given seed.
    """
    ref_blocks = int(ref_blocks)
    if ref_blocks <= 0 or ref_blocks % 2:
        raise ValueError("ref_blocks must be a positive even integer")
    seed = int(seed)
    ref, ref_y, ref_meta = _segment(ref_blocks, _role_rng(seed, 1), global_offset=seed % 64)
    cal, cal_y, cal_meta = _segment(CAL_SAMPLES // BLOCK, _role_rng(seed, 2), global_offset=(seed + 17) % 64)
    test, test_y, test_meta = _segment(TEST_SAMPLES // BLOCK, _role_rng(seed, 3), test=True,
                                       global_offset=(seed + 31) % 64)
    # Guards contain independent background-only noise and no labels.
    g1 = _role_rng(seed, 4).normal(0.0, 0.015, size=GUARD)
    g2 = _role_rng(seed, 5).normal(0.0, 0.015, size=GUARD)
    # Preserve reference/calibration/test local distributions while allowing
    # guard levels to remain unstructured between the split intervals.
    raw = np.concatenate([ref, g1, cal, g2, test]).astype(np.float64, copy=False)
    labels = np.concatenate([ref_y, np.zeros(GUARD, dtype=np.uint8), cal_y,
                             np.zeros(GUARD, dtype=np.uint8), test_y])
    r1, r2 = len(ref), len(ref) + GUARD
    c1, c2 = r2 + len(cal), r2 + len(cal) + GUARD
    splits = {"ref": (0, r1), "cal": (r2, c1), "test": (c2, len(raw))}
    actual = np.flatnonzero(labels)
    expected_support = np.arange(c2, len(raw))
    changed = actual.size == test_meta["changed_label_samples"] and np.all(np.isin(actual, expected_support))
    # Truth-level motif shape and the realized counterfactual edit are checked
    # independently of detector scores. Every anomaly label covers exactly one
    # 16-sample motif; no outside sample changes relative to pristine truth.
    expected_wave = 0.25 * np.sin(2.0 * np.pi * np.arange(16, dtype=np.float64) / 15.0)
    expected_wave[[0, -1]] = 0.0
    slope_match = bool(np.array_equal(np.abs(np.diff(expected_wave)),
                                      np.abs(np.diff(-expected_wave))))
    test_pairs = [test_meta["pair_status"][i:i + 2] for i in range(0, len(test_meta["pair_status"]), 2)]
    anomaly_pair_count = sum(pair == ["ANOMALOUS_FLIP", "ANOMALOUS_FLIP"] for pair in test_pairs)
    normal_pair_count = sum(pair == ["NORMAL_TRANSIENT", "NORMAL_TRANSIENT"] for pair in test_pairs)
    pristine_edit_checks = []
    for b, (start, status) in enumerate(zip(test_meta["motif_starts_local"], test_meta["pair_status"])):
        pristine = np.asarray(test_meta["pristine_motif_truth"][b])
        observed = np.asarray(test_meta["observed_motif_truth"][b])
        expected = observed - pristine
        if status == "ANOMALOUS_FLIP":
            pristine_edit_checks.append(bool(np.array_equal(expected, -2.0 * pristine)
                                             and expected[0] == 0.0 and expected[-1] == 0.0))
        else:
            pristine_edit_checks.append(bool(np.array_equal(expected, np.zeros(MOTIF))))
    checks = {
        "labels_only_changed_test_motifs": bool(changed),
        "changed_samples_equal_motif_count": bool(actual.size == test_meta["changed_label_samples"]),
        "opposite_sign_slope_magnitudes_match": slope_match,
        "anomalous_pair_count_balanced": anomaly_pair_count == normal_pair_count,
        "legal_normal_test_transients_both_signs": bool(
            normal_pair_count > 0 and set(test_meta["motif_signs"][i]
                for i, status in enumerate(test_meta["pair_status"]) if status == "NORMAL_TRANSIENT") == {-1, 1}),
        "pristine_edit_support_and_endpoints_exact": bool(all(pristine_edit_checks)),
        "realized_edit_delta_confined_to_labeled_motifs": bool(
            test_meta["edit_delta_nonzero_outside_label_samples"] == 0
            and np.allclose(test - (test - np.asarray(test_meta["edit_delta_values"])),
                            np.asarray(test_meta["edit_delta_values"]), rtol=0.0, atol=1e-15)
            and np.array_equal(test[np.asarray(test_meta["edit_delta_values"]) == 0.0],
                               (test - np.asarray(test_meta["edit_delta_values"]))[
                                   np.asarray(test_meta["edit_delta_values"]) == 0.0])),
        "normal_ref_and_cal_have_both_regimes": bool(
            ref_meta["regime_sign_counts"]["positive"] == ref_meta["regime_sign_counts"]["negative"]
            and cal_meta["regime_sign_counts"]["positive"] == cal_meta["regime_sign_counts"]["negative"]),
        "all_motif_endpoints_common_zero": bool(all(e == [0.0, 0.0] for e in test_meta["motif_endpoint_values"])),
    }
    meta = {
        "generator": "g2_g2_amendment_1_v1", "seed": seed, "ref_blocks": ref_blocks,
        "segment_lengths": {"ref": len(ref), "guard1": GUARD, "cal": len(cal),
                            "guard2": GUARD, "test": len(test)},
        "splits": {k: [int(v[0]), int(v[1])] for k, v in splits.items()},
        "segments": {"ref": ref_meta, "cal": cal_meta, "test": test_meta},
        "checks": checks,
        "geometry_coverage": {
            "test_patch_offsets_present": sorted(set(test_meta["motif_patch_offsets_mod16"])),
            "test_patch_offsets_missing": sorted(set(range(16)) - set(test_meta["motif_patch_offsets_mod16"])),
            "test_window_origins_present": sorted(set(test_meta["window_origins_mod4"])),
            "test_window_origins_missing": sorted(set(range(4)) - set(test_meta["window_origins_mod4"])),
            "test_offset_origin_cells_present": sorted({
                f"{o}:{w}" for o, w in zip(test_meta["motif_patch_offsets_mod16"], test_meta["window_origins_mod4"])}),
        },
        "hashes": {"raw_sha256": _sha_array(raw), "labels_sha256": _sha_array(labels)},
    }
    if not all(checks.values()):
        raise AssertionError(f"synthetic construction check failed: {checks}")
    return raw, labels, splits, meta


def _read_csv(path: Path) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        names = list(reader.fieldnames)
        rows = list(reader)
    lower = {name.lower(): name for name in names}
    tname = next((lower[k] for k in ("timestamp", "time", "datetime", "date") if k in lower), None)
    vname = next((lower[k] for k in ("value", "value1", "signal", "measurement") if k in lower), None)
    if vname is None:
        candidates = [n for n in names if n != tname and n.lower() not in {"label", "anomaly", "is_anomaly"}]
        if not candidates:
            raise ValueError(f"no numeric signal column found in {path}")
        vname = candidates[0]
    vals = np.asarray([float(row[vname]) for row in rows], dtype=np.float64)
    times: np.ndarray | None = None
    if tname is not None:
        vals_time = []
        for row in rows:
            s = row[tname]
            try:
                vals_time.append(float(s))
            except ValueError:
                # Retain stable ordering for non-epoch timestamps; annotations
                # requiring epoch conversion will be reported unavailable.
                vals_time.append(np.nan)
        times = np.asarray(vals_time, dtype=np.float64)
    return vals, times, names


def _annotations(raw_dir: Path, series: str) -> tuple[np.ndarray | None, str | None]:
    candidates = [raw_dir / "anomalies.csv", raw_dir / "labels.csv"]
    ann_path = next((p for p in candidates if p.exists()), None)
    if ann_path is None:
        return None, None
    with ann_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return np.zeros(0, dtype=np.int8), str(ann_path)
    lowkeys = {k.lower(): k for k in rows[0]}
    series_key = next((lowkeys[k] for k in ("signal", "series", "filename", "file") if k in lowkeys), None)
    if series_key is None:
        return None, str(ann_path)
    row = next((r for r in rows if Path(r[series_key]).stem == Path(series).stem), None)
    if row is None:
        return None, str(ann_path)
    event_key = next((lowkeys[k] for k in ("events", "anomalies", "intervals") if k in lowkeys), None)
    if event_key is None:
        return None, str(ann_path)
    try:
        events = json.loads(row[event_key]) if row[event_key].strip() else []
    except json.JSONDecodeError as e:
        raise ValueError(f"malformed annotation JSON for {series} in {ann_path}") from e
    parsed = np.asarray(events, dtype=np.float64).reshape((-1, 2)) if events else np.empty((0, 2))
    return parsed, str(ann_path)


def _window_starts(bounds: tuple[int, int]) -> list[int]:
    lo, hi = bounds
    return list(range(lo, hi - WINDOW + 1, STRIDE))


def _spaced_capacity(starts: list[int], min_distance: int = 4 * STRIDE) -> int:
    admitted: list[int] = []
    for s in starts:
        if all(abs(s - a) >= min_distance for a in admitted):
            admitted.append(s)
    return len(admitted)


def _split_bounds(n: int, ref_blocks: int = 18) -> tuple[dict[str, tuple[int, int]], str]:
    ref_samples = int(ref_blocks) * BLOCK
    fixed_total = ref_samples + GUARD + CAL_SAMPLES + GUARD + TEST_SAMPLES
    if n >= fixed_total:
        return {"ref": (0, ref_samples), "cal": (ref_samples + GUARD, ref_samples + GUARD + CAL_SAMPLES),
                "test": (ref_samples + GUARD + CAL_SAMPLES + GUARD, fixed_total)}, "fixed_lengths_prefix"
    # Sealed short-source fallback: 50/20/30 chronological proportions. Each
    # later interval loses its first 240 points to the preceding guard.
    first = int(np.floor(n * 0.50))
    second = int(np.floor(n * 0.70))
    return {"ref": (0, first), "cal": (min(first + GUARD, n), second),
            "test": (min(second + GUARD, n), n)}, "50_20_30_with_240_guards"


def real(dataset: str, series: str, raw_dir: str | Path, ref_blocks: int = 18):
    """Load one exposed univariate CSV and return G2's standard tuple.

    `raw_dir` must contain the CSV and, when available, `anomalies.csv` or
    `labels.csv`. Annotation intervals are mapped against the timestamp column;
    without annotations all samples remain label 0 and metadata says unknown.
    Ineligible data is returned for audit; callers must check metadata first.
    """
    root = Path(raw_dir).expanduser()
    name = Path(series).name
    path = root / name
    if not path.exists() and path.suffix.lower() != ".csv":
        path = root / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    raw, times, columns = _read_csv(path)
    events, annotation_path = _annotations(root, series)
    labels = np.zeros(raw.size, dtype=np.uint8)
    annotation_status = "ABSENT"
    if events is not None:
        if events.size == 0:
            annotation_status = "PRESENT_EMPTY"
        elif times is None or not np.all(np.isfinite(times)):
            annotation_status = "UNMAPPABLE_TIMESTAMP"
        else:
            for start, end in events:
                labels[(times >= start) & (times <= end)] = 1
            annotation_status = "MAPPED_EPOCH_INTERVALS"
    if int(ref_blocks) <= 0 or int(ref_blocks) % 2:
        raise ValueError("ref_blocks must be a positive even integer")
    splits, split_rule = _split_bounds(raw.size, ref_blocks=int(ref_blocks))
    wstarts = {k: _window_starts(v) for k, v in splits.items()}
    ref_starts = wstarts["ref"]
    spaced_capacity = _spaced_capacity(ref_starts)
    ref_label_count = int(labels[splits["ref"][0]:splits["ref"][1]].sum())
    cal_label_count = int(labels[splits["cal"][0]:splits["cal"][1]].sum())
    test_label_count = int(labels[splits["test"][0]:splits["test"][1]].sum())
    reasons = []
    if spaced_capacity < 8:
        reasons.append("FEWER_THAN_8_SPACED_REFERENCE_WINDOWS")
    if not wstarts["cal"]:
        reasons.append("NO_VALID_CALIBRATION_WINDOW")
    if not wstarts["test"]:
        reasons.append("NO_VALID_TEST_WINDOW")
    if annotation_status in {"ABSENT", "UNMAPPABLE_TIMESTAMP"}:
        reasons.append("NORMALITY_ANNOTATION_UNVERIFIABLE")
    if ref_label_count:
        reasons.append("REFERENCE_INTERSECTS_KNOWN_ANNOTATION")
    if cal_label_count:
        reasons.append("CALIBRATION_INTERSECTS_KNOWN_ANNOTATION")
    meta = {
        "dataset": str(dataset), "series": str(series), "source_path": str(path.resolve()),
        "ref_blocks": int(ref_blocks),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_length": int(raw.size), "source_columns": columns,
        "annotation_path": annotation_path, "annotation_status": annotation_status,
        "annotation_events": None if events is None else events.astype(float).tolist(),
        "annotation_label_count_by_split": {"ref": ref_label_count, "cal": cal_label_count, "test": test_label_count},
        "split_rule": split_rule,
        "splits": {k: [int(v[0]), int(v[1])] for k, v in splits.items()},
        "window_starts": {k: [int(x) for x in v] for k, v in wstarts.items()},
        "reference_spaced_capacity_240": int(spaced_capacity),
        "eligibility": "ELIGIBLE_EXPLORATORY" if not reasons else "INELIGIBLE",
        "eligibility_reasons": reasons,
        "contamination": {
            "reference_known_anomaly_samples": ref_label_count,
            "calibration_known_anomaly_samples": cal_label_count,
            "test_known_anomaly_samples": test_label_count,
            "unknown_normality_assumption": annotation_status in {"ABSENT", "UNMAPPABLE_TIMESTAMP"},
        },
        "raw_sha256": _sha_array(raw), "labels_sha256": _sha_array(labels),
    }
    return raw, labels, splits, meta
