"""Frozen pool, group-equal sampling, and W1 intervention data helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

WINDOW = 240
STRIDE = 60
REFERENCE_LIMIT = 400
PREF_LENGTH = 1740
DONOR_BEGIN = 80
DONOR_END = 160
CROSSFADE = 4


@dataclass(frozen=True, order=True)
class SampleRef:
    kind: str
    sequence: str
    index: int


@dataclass(frozen=True)
class TrainingSample:
    ref: SampleRef
    group: str
    token_path: Path
    labels_path: Path
    label_offset: int


def starts_of(length: int, window: int = WINDOW, stride: int = STRIDE) -> np.ndarray:
    if length < window or window < 1 or stride < 1:
        raise ValueError("sequence/window/stride geometry is invalid")
    starts = list(range(0, max(length - window, 0) + 1, stride))
    if starts[-1] + window < length:
        starts.append(length - window)
    return np.asarray(starts, dtype=np.int64)


def unique_material_pool_row(pool, *, group: str, series: str):
    """Resolve a W1 material by its frozen group+series identity."""
    matches = pool.loc[
        pool.group.astype(str).eq(str(group))
        & pool.series.astype(str).eq(str(series))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{group}/{series}: W1 material does not map to exactly one frozen P5 row"
        )
    return matches.iloc[0]


def p5_reference_valid_mask(starts: Sequence[int], *, limit: int = REFERENCE_LIMIT) -> np.ndarray:
    """Exact P5 c=0 mask: a query needs at least one sampled non-overlap reference."""
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        start_array.ndim != 1
        or not len(start_array)
        or np.any(np.diff(start_array) < 0)
        or limit < 1
    ):
        raise ValueError("invalid starts or reference limit")
    if len(start_array) <= limit:
        refs = np.arange(len(start_array), dtype=np.int64)
    else:
        refs = np.unique(np.linspace(0, len(start_array) - 1, limit).round().astype(np.int64))
    return np.any(
        np.abs(start_array[:, None] - start_array[refs][None, :]) >= WINDOW,
        axis=1,
    )


def point_to_column_targets(point_labels: Sequence[int]) -> np.ndarray:
    values = np.asarray(point_labels)
    if values.shape != (WINDOW,) or not np.isin(values, (0, 1)).all():
        raise ValueError("a W2-Q view must have exactly 240 binary point labels")
    return values.astype(np.float32).reshape(15, 16).mean(axis=1)


def point_window_labels(labels: Sequence[int], start: int) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or not np.isin(values, (0, 1)).all():
        raise ValueError("sequence labels must be a binary vector")
    begin = int(start)
    if begin < 0 or begin + WINDOW > len(values):
        raise ValueError("point-label window falls outside its sequence")
    return values[begin : begin + WINDOW].astype(np.uint8, copy=True)


def sample_group_epoch(
    refs_by_group: Mapping[str, Sequence[SampleRef]],
    rng: np.random.Generator,
    *,
    draws_per_group: int = 256,
) -> tuple[list[SampleRef], np.ndarray, int]:
    """P5 sampler: 256 draws/group, equal group mass, replacement if needed."""
    if draws_per_group != 256:
        raise ValueError("W2-Q fixes P5's 256 draws per group and epoch")
    group_lookup = {str(group): list(pool) for group, pool in refs_by_group.items()}
    groups = sorted(group_lookup)
    if not groups or any(not group_lookup[group] for group in groups):
        raise ValueError("every training group must have at least one AD sample")
    samples: list[SampleRef] = []
    weights: list[float] = []
    per_draw_weight = 1.0 / (len(groups) * draws_per_group)
    for group in groups:
        pool = group_lookup[group]
        picks = rng.choice(len(pool), size=draws_per_group, replace=len(pool) < draws_per_group)
        samples.extend(pool[int(index)] for index in picks)
        weights.extend([per_draw_weight] * draws_per_group)
    order = rng.permutation(len(samples))
    return (
        [samples[int(index)] for index in order],
        np.asarray(weights, dtype=np.float32)[order],
        len(groups),
    )


def sample_group_pairs(
    refs_by_group: Mapping[str, Sequence[str]],
    rng: np.random.Generator,
    *,
    count: int = 64,
) -> list[tuple[str, str]]:
    """Draw equal-weight group pairs, with replacement across eligible groups."""
    groups = sorted(str(group) for group in refs_by_group if refs_by_group[group])
    if not groups or count != 64:
        raise ValueError("paired losses require eligible groups and exactly 64 draws")
    chosen_groups = rng.choice(groups, size=count, replace=True)
    result = []
    for group in chosen_groups:
        options = refs_by_group[str(group)]
        result.append((str(group), str(options[int(rng.integers(len(options)))])))
    return result


def group_equal_positive_weight(
    labels_by_sequence: Mapping[str, Sequence[int]],
    group_by_sequence: Mapping[str, str],
    *,
    cap: float = 50.0,
) -> float:
    """P5 A1-2 positive weight: sequence prevalence, equal-weighted by group."""
    if (
        not labels_by_sequence
        or set(labels_by_sequence) != set(group_by_sequence)
        or cap <= 0
    ):
        raise ValueError("positive-weight labels and group map must match and be nonempty")
    prevalence_by_group: dict[str, list[float]] = {}
    for sequence in sorted(labels_by_sequence):
        labels = np.asarray(labels_by_sequence[sequence])
        if labels.ndim != 1 or not len(labels) or not np.isin(labels, (0, 1)).all():
            raise ValueError(f"{sequence}: positive-weight labels must be a nonempty binary vector")
        prevalence_by_group.setdefault(
            str(group_by_sequence[sequence]), []
        ).append(float(labels.mean(dtype=np.float64)))
    prevalence = float(
        np.mean(
            [
                np.mean(sequence_prevalences)
                for sequence_prevalences in prevalence_by_group.values()
            ]
        )
    )
    if not np.isfinite(prevalence) or prevalence >= 1.0:
        raise ValueError("training-label prevalence must be finite and below one")
    return float(min(cap, (1.0 - prevalence) / prevalence) if prevalence else cap)


def crossfade_context(context: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """S6-A9 W1b' splice: donor [80,160), 4-point crossfades."""
    base = np.asarray(context, dtype=np.float64)
    source = np.asarray(donor, dtype=np.float64)
    if base.shape != (WINDOW,) or source.shape != (DONOR_END - DONOR_BEGIN,):
        raise ValueError("benign context splice requires [240] context and [80] donor")
    output = base.copy()
    for index in range(CROSSFADE):
        alpha = (index + 1) / (CROSSFADE + 1)
        output[DONOR_BEGIN + index] = (
            (1.0 - alpha) * base[DONOR_BEGIN + index] + alpha * source[index]
        )
        output[DONOR_END - CROSSFADE + index] = (
            (1.0 - alpha) * source[-CROSSFADE + index]
            + alpha * base[DONOR_END - CROSSFADE + index]
        )
    output[DONOR_BEGIN + CROSSFADE : DONOR_END - CROSSFADE] = source[
        CROSSFADE:-CROSSFADE
    ]
    return output


def inject_w1a_point(
    clean_window: np.ndarray,
    *,
    sigma: float,
    position: int = 60,
) -> np.ndarray:
    """Apply the registered W1a single-point +6σ nuisance intervention."""
    values = np.asarray(clean_window, dtype=np.float64)
    if values.shape != (WINDOW,) or not np.isfinite(values).all():
        raise ValueError("W1a intervention requires one finite 240-point window")
    if not np.isfinite(sigma) or sigma <= 0 or not 0 < position < WINDOW - 1:
        raise ValueError("W1a sigma and intervention position are invalid")
    output = values.copy()
    output[position] += 6.0 * float(sigma)
    return output


def label_change_mask(clean_labels: Sequence[int], changed_labels: Sequence[int]) -> np.ndarray:
    """Return the point-level labels preserved by an intervention pair."""
    clean = np.asarray(clean_labels)
    changed = np.asarray(changed_labels)
    if clean.ndim < 1 or clean.shape != changed.shape:
        raise ValueError("paired point-label arrays must have matching shapes")
    if not np.isin(clean, (0, 1)).all() or not np.isin(changed, (0, 1)).all():
        raise ValueError("paired labels must be binary")
    return clean == changed


def benign_point_replacement(
    clean_window: np.ndarray,
    clean_segment: np.ndarray,
    *,
    position: int = 60,
    jump_limit: float,
    forbidden_donor_indices: Iterable[int] = (),
) -> tuple[np.ndarray, int, float, bool]:
    """Replace a W1a point from the same sequence, reporting seam-QC fallback."""
    base = np.asarray(clean_window, dtype=np.float64)
    clean = np.asarray(clean_segment, dtype=np.float64)
    if base.shape != (WINDOW,) or clean.shape != (PREF_LENGTH,):
        raise ValueError("benign point replacement geometry mismatch")
    if not np.isfinite(base).all() or not np.isfinite(clean).all() or jump_limit < 0:
        raise ValueError("benign point replacement inputs must be finite")
    forbidden = {int(value) for value in forbidden_donor_indices}
    best: tuple[float, int, float] | None = None
    for donor_index, donor_value in enumerate(clean):
        if donor_index in forbidden or donor_value == base[position]:
            continue
        candidate = base.copy()
        candidate[position] = donor_value
        jump = max(
            abs(float(candidate[position] - candidate[position - 1])),
            abs(float(candidate[position + 1] - candidate[position])),
        )
        if jump <= jump_limit:
            return candidate, donor_index, jump, True
        if best is None or jump < best[0]:
            best = (jump, donor_index, float(donor_value))
    if best is None:
        raise ValueError("no distinct same-sequence normal point is available as donor")
    # Some naturally occurring normal query edges make the strict seam limit
    # infeasible for every one-point replacement. Preserve the material with
    # the deterministic least-seam donor, and let the caller record the QC
    # exception rather than silently relaxing the threshold.
    jump, donor_index, donor_value = best
    candidate = base.copy()
    candidate[position] = donor_value
    return candidate, donor_index, jump, False


def benign_context_replacement(
    clean_window: np.ndarray,
    clean_segment: np.ndarray,
    *,
    jump_limit: float,
    forbidden_donor_starts: Iterable[int] = (),
    window_start: int | None = None,
    labels: Sequence[int] | None = None,
) -> tuple[np.ndarray, int, tuple[float, float]]:
    """Use the first distinct same-sequence normal 80-point donor passing W1b' seam QC."""
    base = np.asarray(clean_window, dtype=np.float64)
    clean = np.asarray(clean_segment, dtype=np.float64)
    forbidden = {int(value) for value in forbidden_donor_starts}
    if base.shape != (WINDOW,) or clean.shape != (PREF_LENGTH,):
        raise ValueError("benign context replacement geometry mismatch")
    if not np.isfinite(base).all() or not np.isfinite(clean).all() or jump_limit < 0:
        raise ValueError("benign context replacement inputs must be finite")
    label_values = None
    if labels is not None:
        label_values = np.asarray(labels)
        if (
            label_values.ndim != 1
            or not np.isin(label_values, (0, 1)).all()
            or len(label_values) < PREF_LENGTH
        ):
            raise ValueError("context replacement labels must cover the clean segment")
    original_context = (
        None
        if window_start is None
        else (int(window_start) + DONOR_BEGIN, int(window_start) + DONOR_END)
    )
    for donor_start in range(0, len(clean) - (DONOR_END - DONOR_BEGIN) + 1):
        if donor_start in forbidden:
            continue
        donor_end = donor_start + (DONOR_END - DONOR_BEGIN)
        if original_context is not None and (
            donor_start < original_context[1] and donor_end > original_context[0]
        ):
            continue
        if label_values is not None:
            if label_values[donor_start:donor_end].any():
                continue
            if original_context is not None and label_values[slice(*original_context)].any():
                continue
        donor = clean[donor_start : donor_start + (DONOR_END - DONOR_BEGIN)]
        candidate = crossfade_context(base, donor)
        left_jump = float(abs(candidate[DONOR_BEGIN] - candidate[DONOR_BEGIN - 1]))
        right_jump = float(abs(candidate[DONOR_END] - candidate[DONOR_END - 1]))
        if left_jump <= jump_limit and right_jump <= jump_limit:
            return candidate, donor_start, (left_jump, right_jump)
    raise ValueError("no same-sequence benign 80-point donor passes seam quality")


def fit_renderer(clean_segment: np.ndarray) -> tuple[float, float, float, float]:
    x = np.asarray(clean_segment, dtype=np.float64)
    if x.shape != (PREF_LENGTH,) or not np.isfinite(x).all():
        raise ValueError("renderer fit needs one finite 1740-point clean segment")
    time_axis = np.arange(len(x), dtype=np.float64)
    centered_time = time_axis - time_axis.mean()
    slope = float(np.dot(centered_time, x - x.mean()) / np.dot(centered_time, centered_time))
    intercept = float(x.mean() - slope * time_axis.mean())
    residual = x - (slope * time_axis + intercept)
    lo, hi = float(residual.min()), float(residual.max())
    if not hi > lo:
        raise ValueError("renderer fit has zero residual range")
    return slope, intercept, lo, hi - lo


def apply_renderer_fit(
    window: np.ndarray,
    *,
    absolute_start: int,
    fit: tuple[float, float, float, float],
) -> np.ndarray:
    values = np.asarray(window, dtype=np.float64)
    slope, intercept, lo, scale = fit
    if values.shape != (WINDOW,) or scale <= 0 or not np.isfinite(values).all():
        raise ValueError("fixed renderer expects a finite 240-point window")
    time_axis = np.arange(absolute_start, absolute_start + WINDOW, dtype=np.float64)
    return ((values - (slope * time_axis + intercept) - lo) / scale).astype(np.float32)


def sha256_array(values: np.ndarray, dtype: str) -> str:
    import hashlib

    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


__all__ = [
    "CROSSFADE",
    "DONOR_BEGIN",
    "DONOR_END",
    "PREF_LENGTH",
    "REFERENCE_LIMIT",
    "STRIDE",
    "WINDOW",
    "SampleRef",
    "TrainingSample",
    "apply_renderer_fit",
    "benign_context_replacement",
    "benign_point_replacement",
    "crossfade_context",
    "fit_renderer",
    "group_equal_positive_weight",
    "inject_w1a_point",
    "label_change_mask",
    "point_to_column_targets",
    "point_window_labels",
    "p5_reference_valid_mask",
    "sample_group_epoch",
    "sample_group_pairs",
    "sha256_array",
    "starts_of",
]
