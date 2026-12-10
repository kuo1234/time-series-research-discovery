"""Stage 6 W1a/W1b/W1c intervention builders.

These helpers construct interventions only.  They do not encode a model,
compute anomaly scores, or calculate any W1 effect contrast.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

WINDOW = 240
STRIDE = 60
PREF_LENGTH = 1740
QUERY_START = 1500
REFERENCE_STARTS = np.arange(0, 22 * STRIDE, STRIDE, dtype=np.int64)
COPY_SEED_BASE = 20261212
SIMILAR_SLOTS = tuple(range(8, 13))


@dataclass(frozen=True)
class W1aArm:
    name: str
    query: np.ndarray
    references: np.ndarray
    reference_starts: np.ndarray
    q_level: int
    r_level: str
    deleted_slots: tuple[int, ...] = ()


@dataclass(frozen=True)
class W1bMaterial:
    period: int
    acf_at_period: float
    applicable: bool
    context_starts: tuple[int, int]
    donor_starts: tuple[int, int]
    windows: Mapping[str, np.ndarray]
    masked_windows: Mapping[str, np.ndarray]


def _finite_1d(values: np.ndarray, name: str = "series") -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return result


def acf_period(
    clean_segment: np.ndarray,
    *,
    min_lag: int = 30,
    max_lag: int = 240,
    threshold: float = 0.5,
) -> dict:
    """Return the largest ACF lag in the fixed inclusive [30,240] range.

    The biased ACF is computed by FFT after centring and z-standardizing the
    supplied clean segment.  ``np.argmax`` selects the smallest lag on ties.
    """
    x = _finite_1d(clean_segment, "clean_segment")
    if min_lag < 1 or max_lag < min_lag or len(x) <= max_lag:
        raise ValueError("ACF lag range must fit inside the clean segment")
    sd = float(x.std(ddof=0))
    if not sd > 0:
        return {
            "period": None,
            "acf_at_period": None,
            "applicable": False,
            "reason": "zero_variance",
        }
    z = (x - x.mean()) / sd
    n = len(z)
    fft = np.fft.rfft(z, n=2 * n)
    acf = np.fft.irfft(fft * np.conjugate(fft), n=2 * n)[: max_lag + 1]
    acf = acf / acf[0]
    lags = np.arange(min_lag, max_lag + 1)
    period = int(lags[int(np.argmax(acf[min_lag : max_lag + 1]))])
    value = float(acf[period])
    return {
        "period": period,
        "acf_at_period": value,
        "applicable": bool(value >= threshold),
        "reason": "acf_threshold" if value < threshold else "applicable",
    }


def _copy_parameters(group_index: int, slot: int) -> tuple[float, int, int]:
    seed = COPY_SEED_BASE + 100 * int(group_index) + int(slot)
    rng = np.random.default_rng(seed)
    return float(rng.uniform(0.8, 1.2)), int(rng.integers(-10, 11)), seed


def _make_target(
    clean_window: np.ndarray, target: str, sigma: float
) -> np.ndarray:
    query = np.asarray(clean_window, dtype=np.float64).copy()
    if target == "normal":
        return query
    if target != "weak":
        raise ValueError("target must be 'normal' or 'weak'")
    query[105:135] += float(sigma)
    return query


def _similar_reference(
    reference: np.ndarray,
    target_clean_patch: np.ndarray,
    *,
    target: str,
    sigma: float,
    amplitude: float,
    shift: int,
) -> np.ndarray:
    result = np.asarray(reference, dtype=np.float64).copy()
    start = 105 + int(shift)
    destination = result[start : start + 30]
    centered_pattern = target_clean_patch - target_clean_patch.mean()
    if target == "normal":
        # The normal-repeat control remains a replacement, as frozen in S6-A2.
        result[start : start + 30] = (
            destination.mean() + amplitude * centered_pattern
        )
    elif target == "weak":
        # For T-weak, R1 is additive so its nuisance injection has the same
        # location/amplitude perturbation contract as DF; only its shape differs.
        result[start : start + 30] += amplitude * (
            centered_pattern + float(sigma)
        )
    else:
        raise ValueError("target must be 'normal' or 'weak'")
    return result


def _df_reference(
    reference: np.ndarray,
    *,
    sigma: float,
    amplitude: float,
    shift: int,
) -> np.ndarray:
    result = np.asarray(reference, dtype=np.float64).copy()
    # Frequency-shaped weak-event control. It uses exactly R1's slot-specific
    # amplitude and location perturbations and is added to the clean slot.
    positions = np.arange(30, dtype=np.float64)
    start = 105 + int(shift)
    result[start : start + 30] += (
        float(amplitude)
        * 2.0
        * float(sigma)
        * np.sin(2.0 * np.pi * positions / 10.0)
    )
    return result


def build_w1a(
    clean_segment: np.ndarray,
    *,
    group_index: int,
    target: str,
) -> dict[str, W1aArm]:
    """Build the fixed-query 2x2 W1a matrix plus DF and equal-deletion controls."""
    clean = _finite_1d(clean_segment, "clean_segment")
    if len(clean) != PREF_LENGTH:
        raise ValueError(f"W1a requires exactly {PREF_LENGTH} clean points")
    sigma = float(clean.std(ddof=0))
    if not sigma > 0:
        raise ValueError("W1a requires positive clean-segment variance")

    query_clean = clean[QUERY_START : QUERY_START + WINDOW].copy()
    query_target = _make_target(query_clean, target, sigma)
    q0 = query_target.copy()
    q1 = query_target.copy()
    q1[60] += 6.0 * sigma

    base_refs = np.stack(
        [clean[int(start) : int(start) + WINDOW] for start in REFERENCE_STARTS]
    )
    similar_refs = base_refs.copy()
    df_refs = None
    clean_patch = query_clean[105:135]
    for slot in SIMILAR_SLOTS:
        amp, shift, _seed = _copy_parameters(group_index, slot)
        similar_refs[slot] = _similar_reference(
            base_refs[slot],
            clean_patch,
            target=target,
            sigma=sigma,
            amplitude=amp,
            shift=shift,
        )
        if target == "weak":
            if df_refs is None:
                df_refs = base_refs.copy()
            df_refs[slot] = _df_reference(
                base_refs[slot], sigma=sigma, amplitude=amp, shift=shift
            )

    starts = REFERENCE_STARTS.copy()
    arms = {
        "A": W1aArm("A", q0, base_refs.copy(), starts, 0, "R0"),
        "B": W1aArm("B", q0, similar_refs.copy(), starts, 0, "R1"),
        "C": W1aArm("C", q1, base_refs.copy(), starts, 1, "R0"),
        "D": W1aArm("D", q1, similar_refs.copy(), starts, 1, "R1"),
    }
    if df_refs is not None:
        arms["DF_Q0"] = W1aArm("DF_Q0", q0, df_refs.copy(), starts, 0, "DF")
        arms["DF_Q1"] = W1aArm("DF_Q1", q1, df_refs.copy(), starts, 1, "DF")
    keep = np.asarray([i for i in range(len(starts)) if i not in SIMILAR_SLOTS])
    deleted_starts = starts[keep]
    arms["DELETE"] = W1aArm(
        "DELETE",
        q0,
        base_refs[keep].copy(),
        deleted_starts.copy(),
        0,
        "R0_EQUAL_DELETE",
        deleted_slots=SIMILAR_SLOTS,
    )

    # Invariants are part of construction, not measured model results.
    if not np.array_equal(arms["A"].query, arms["B"].query):
        raise AssertionError("R changed the W1a query at Q0")
    if not np.array_equal(arms["C"].query, arms["D"].query):
        raise AssertionError("R changed the W1a query at Q1")
    if not np.array_equal(arms["A"].references, arms["C"].references):
        raise AssertionError("Q changed the W1a R0 reference bank")
    if not np.array_equal(arms["B"].references, arms["D"].references):
        raise AssertionError("Q changed the W1a R1 reference bank")
    if len(arms["DELETE"].references) != 17:
        raise AssertionError("Equal-deletion control must retain 17 reference windows")
    if int(np.ceil(0.30 * len(arms["A"].references))) != 7:
        raise AssertionError("22-reference x30 contract must select 7")
    if int(np.ceil(0.30 * len(arms["DELETE"].references))) != 6:
        raise AssertionError("17-reference x30 contract must select 6")
    return arms


def _crossfade_context(
    context: np.ndarray, donor: np.ndarray, *, crossfade: int = 4
) -> np.ndarray:
    if context.shape != (WINDOW,) or donor.shape != (48,):
        raise ValueError("W1b contexts/donors must have shapes 240 and 48")
    if crossfade != 4:
        raise ValueError("W1b fixes the crossfade width at four points")
    out = np.asarray(context, dtype=np.float64).copy()
    # The four transition samples on each side use linear blending.  The
    # central [112,128) span remains a literal copy of the same donor samples.
    for i in range(crossfade):
        alpha = (i + 1) / (crossfade + 1)
        out[96 + i] = (1.0 - alpha) * context[96 + i] + alpha * donor[i]
        alpha_out = (i + 1) / (crossfade + 1)
        donor_index = 48 - crossfade + i
        out[140 + i] = (
            (1.0 - alpha_out) * donor[donor_index]
            + alpha_out * context[140 + i]
        )
    out[100:140] = donor[4:44]
    return out


def context_mask(window: np.ndarray) -> np.ndarray:
    """Keep [60,180), replace the context outside it by this view's mean."""
    values = np.asarray(window, dtype=np.float64)
    if values.shape != (WINDOW,):
        raise ValueError("context-mask input must contain 240 points")
    masked = values.copy()
    mean_level = float(values.mean())
    masked[:60] = mean_level
    masked[180:] = mean_level
    return masked


def build_w1b(
    clean_segment: np.ndarray,
    *,
    period: int,
    acf_at_period: float,
) -> W1bMaterial:
    """Build balanced u0/u1 x c0/c1 real-splice W1b conditions.

    The same 48 donor points occupy the interior of the splice for a fixed u
    under both contexts, leaving pixels 112:128 (column 7) byte-identical.
    """
    clean = _finite_1d(clean_segment, "clean_segment")
    if len(clean) != PREF_LENGTH:
        raise ValueError(f"W1b requires exactly {PREF_LENGTH} clean points")
    if not 30 <= int(period) <= 240:
        raise ValueError("W1b period must be in [30,240]")
    half = (int(period) + 1) // 2  # preregistered nearest integer, ties upward
    context_starts = (630, 630 + half)
    donor_starts = (726 + int(period), 726 + half + int(period))
    contexts = []
    donors = []
    for context_start, donor_start in zip(context_starts, donor_starts):
        context = clean[context_start : context_start + WINDOW].copy()
        donor = clean[donor_start : donor_start + 48].copy()
        if context.shape != (WINDOW,) or donor.shape != (48,):
            raise ValueError("W1b donor/context falls outside clean material")
        contexts.append(context)
        donors.append(donor)

    context_names = ("c0", "c1")
    donor_names = ("u0", "u1")
    windows: dict[str, np.ndarray] = {}
    for ui, donor_name in enumerate(donor_names):
        for ci, context_name in enumerate(context_names):
            key = f"{donor_name}_{context_name}"
            windows[key] = _crossfade_context(contexts[ci], donors[ui])
    masked = {name: context_mask(values) for name, values in windows.items()}

    for donor_name in donor_names:
        left = windows[f"{donor_name}_c0"][112:128]
        right = windows[f"{donor_name}_c1"][112:128]
        if not np.array_equal(left, right):
            raise AssertionError(f"{donor_name}: balanced W1b local region changed")
    return W1bMaterial(
        period=int(period),
        acf_at_period=float(acf_at_period),
        applicable=bool(acf_at_period >= 0.5),
        context_starts=context_starts,
        donor_starts=donor_starts,
        windows=windows,
        masked_windows=masked,
    )


def fit_fixed_renderer(clean_segment: np.ndarray) -> tuple[float, float, float, float]:
    """Return (slope, intercept, residual_min, residual_range)."""
    x = _finite_1d(clean_segment, "clean_segment")
    t = np.arange(len(x), dtype=np.float64)
    tc = t - t.mean()
    slope = float(np.dot(tc, x - x.mean()) / np.dot(tc, tc))
    intercept = float(x.mean() - slope * t.mean())
    residual = x - (slope * t + intercept)
    lo, hi = float(residual.min()), float(residual.max())
    if not hi > lo:
        raise ValueError("renderer fit has zero range")
    return slope, intercept, lo, hi - lo


def apply_fixed_renderer_fit(
    window: np.ndarray,
    *,
    absolute_start: int,
    fit: tuple[float, float, float, float],
) -> np.ndarray:
    values = np.asarray(window, dtype=np.float64)
    slope, intercept, lo, scale = fit
    if values.shape != (WINDOW,) or scale <= 0:
        raise ValueError("fixed renderer expects a 240-point window and positive scale")
    t = np.arange(absolute_start, absolute_start + WINDOW, dtype=np.float64)
    return ((values - (slope * t + intercept) - lo) / scale).astype(np.float32)


def render_w1b_images(
    material: W1bMaterial,
    clean_segment: np.ndarray,
    draw: Callable[[np.ndarray], np.ndarray],
    *,
    masked: bool = False,
) -> dict[str, np.ndarray]:
    """Render W1b cells with one clean-fitted vertical scale and no refit.

    ``masked=True`` renders the preregistered context-mask cells while retaining
    the exact same clean-fitted y transform as the unmasked 2x2.
    """
    fit = fit_fixed_renderer(clean_segment)
    source = material.masked_windows if masked else material.windows
    output = {}
    for name, values in source.items():
        scaled = apply_fixed_renderer_fit(
            values, absolute_start=QUERY_START, fit=fit
        )
        output[name] = np.asarray(draw(scaled))
    return output


def w1b_renderer_clip_fractions(
    material: W1bMaterial, clean_segment: np.ndarray
) -> dict[str, dict[str, float]]:
    """Measure fixed-ylim clipping for each balanced W1b cell.

    The primary contract is evaluated on the four unmasked cells. Masked-cell
    clipping is retained as a diagnostic and does not change eligibility.
    """
    fit = fit_fixed_renderer(clean_segment)
    result: dict[str, dict[str, float]] = {}
    for label, windows in (
        ("unmasked", material.windows),
        ("masked", material.masked_windows),
    ):
        fractions = {}
        for name, values in windows.items():
            scaled = apply_fixed_renderer_fit(
                values, absolute_start=QUERY_START, fit=fit
            )
            if scaled.shape != (WINDOW,) or not np.isfinite(scaled).all():
                raise ValueError(f"W1b {label}/{name} renderer values are invalid")
            fractions[name] = float(
                np.mean((scaled < 0.0) | (scaled > 1.0))
            )
        result[label] = fractions
    return result


def seam_quality(
    material: W1bMaterial, clean_segment: np.ndarray, *, multiplier: float = 2.0
) -> dict:
    clean = _finite_1d(clean_segment, "clean_segment")
    threshold = float(multiplier * np.quantile(np.abs(np.diff(clean)), 0.95))
    seams = {}
    for name, window in material.windows.items():
        seams[name] = {
            "left_jump": float(abs(window[96] - window[95])),
            "right_jump": float(abs(window[144] - window[143])),
        }
    passed = all(
        jump <= threshold
        for pair in seams.values()
        for jump in pair.values()
    )
    return {
        "pass": bool(passed),
        "threshold": threshold,
        "clean_abs_diff_q95": threshold / multiplier,
        "multiplier": float(multiplier),
        "seams": seams,
    }


def local_detector_features(
    material: W1bMaterial, clean_segment: np.ndarray, *, support: int = 8
) -> dict[str, dict[str, float]]:
    """Return four short-support detector features per W1b cell (no contrast)."""
    clean = _finite_1d(clean_segment, "clean_segment")
    if support != 8:
        raise ValueError("W1b fixes local support at +/-8 points")
    mean = float(clean.mean())
    sd = float(clean.std(ddof=0))
    if not sd > 0:
        raise ValueError("raw-patch probe needs nonzero clean variance")
    zclean = (clean - mean) / sd
    bank = np.lib.stride_tricks.sliding_window_view(zclean, 64)
    features: dict[str, dict[str, float]] = {}
    for name, window in material.windows.items():
        local = np.asarray(window[88:152], dtype=np.float64)
        zlocal = (local - mean) / sd
        spectrum = np.abs(np.fft.rfft(zlocal - zlocal.mean(), n=64))[1:4]
        distances = np.linalg.norm(bank - zlocal[None, :], axis=1)
        features[name] = {
            "amplitude": float(local.max() - local.min()),
            "curvature": float(np.abs(np.diff(local, n=2)).mean()),
            "spectrum_1": float(spectrum[0]),
            "spectrum_2": float(spectrum[1]),
            "spectrum_3": float(spectrum[2]),
            "raw_patch_knn": float(distances.min()),
        }
    return features


def outside_window_sham(
    series: np.ndarray,
    *,
    query_start: int = QUERY_START,
    window: int = WINDOW,
    sham_start: int = 900,
    sham_value: float = 0.0,
) -> np.ndarray:
    """Change only a region outside the query window, returning a copy."""
    values = _finite_1d(series, "series").copy()
    if sham_start < 0 or sham_start + 16 > len(values):
        raise ValueError("sham interval falls outside the series")
    if not (sham_start + 16 <= query_start or sham_start >= query_start + window):
        raise ValueError("sham interval overlaps the query view")
    values[sham_start : sham_start + 16] = float(sham_value)
    return values


def left_reference_indices(
    query_start: int,
    reference_starts: np.ndarray,
    *,
    window: int = WINDOW,
    min_gap: int = WINDOW,
) -> np.ndarray:
    """LEFT-k3: keep only earlier-starting, non-overlapping reference windows."""
    starts = np.asarray(reference_starts, dtype=np.int64)
    if (
        starts.ndim != 1
        or np.any(starts < 0)
        or int(window) < 1
        or int(min_gap) < 0
    ):
        raise ValueError("reference_starts must be a nonnegative vector")
    return np.flatnonzero(
        (starts < int(query_start))
        & (np.abs(starts - int(query_start)) >= int(min_gap))
        & (starts + int(window) <= int(query_start))
    )


def denoise_reference_patch_mask(
    reference_tokens: np.ndarray,
    *,
    drop_fraction: float = 0.10,
    knn_k: int = 3,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """DENOISE-k3 patch kNN mask, excluding same-window patches and top 10%.

    Returns a Boolean keep-mask with the original ``[references, patches]``
    shape and flat patch outlier scores.  Exact score ties are broken by the
    stable flattened patch index, so the retained count is deterministic. The
    kNN population excludes every patch from the query patch's own reference
    window, preventing within-window texture from making the outlier score
    artificially small.
    """
    refs = np.asarray(reference_tokens, dtype=np.float32)
    if refs.ndim != 3 or not np.isfinite(refs).all():
        raise ValueError("reference_tokens must be finite [M,P,D]")
    if not 0.0 < drop_fraction < 1.0 or knn_k < 1:
        raise ValueError("invalid DENOISE fraction or k")
    n_ref, n_patch, dim = refs.shape
    flat = refs.reshape(-1, dim)
    if n_ref < 2:
        raise ValueError("DENOISE requires at least two reference windows")
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    normalized = flat / np.maximum(norm, np.float32(1e-12))
    # Chunk query patches to bound memory for the real 22x225x896 bank.
    kth = np.empty(len(flat), dtype=np.float32)
    k = min(int(knn_k), (n_ref - 1) * n_patch)
    if device == "cpu":
        for begin in range(0, len(flat), 128):
            end = min(len(flat), begin + 128)
            distances = 1.0 - normalized[begin:end] @ normalized.T
            query_windows = np.arange(begin, end) // n_patch
            reference_windows = np.arange(len(flat)) // n_patch
            same_window = query_windows[:, None] == reference_windows[None, :]
            distances[same_window] = np.inf
            kth[begin:end] = np.partition(distances, kth=k - 1, axis=1)[:, k - 1]
    else:
        try:
            import torch
            import torch.nn.functional as F
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required for accelerated DENOISE scoring"
            ) from exc
        target = torch.device(device)
        normalized_tensor = F.normalize(
            torch.from_numpy(np.ascontiguousarray(flat)).to(target), dim=-1
        )
        reference_windows = (
            torch.arange(len(flat), device=target) // n_patch
        )
        for begin in range(0, len(flat), 128):
            end = min(len(flat), begin + 128)
            query_windows = torch.arange(begin, end, device=target) // n_patch
            distances = 1.0 - (
                normalized_tensor[begin:end] @ normalized_tensor.T
            )
            distances.masked_fill_(
                query_windows[:, None] == reference_windows[None, :],
                float("inf"),
            )
            kth[begin:end] = (
                torch.kthvalue(distances, k, dim=1)
                .values.detach()
                .cpu()
                .numpy()
            )
    drop_count = int(np.ceil(drop_fraction * len(flat)))
    # Descending score then original position gives deterministic tie handling.
    order = np.lexsort((np.arange(len(flat)), -kth))
    keep_flat = np.ones(len(flat), dtype=bool)
    keep_flat[order[:drop_count]] = False
    keep = keep_flat.reshape(n_ref, n_patch)
    return keep, kth.reshape(n_ref, n_patch)


def filter_empty_denoise_references(
    reference_tokens: np.ndarray,
    keep_mask: np.ndarray,
    reference_starts: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """Remove reference windows whose DENOISE mask retains no patches."""
    references = np.asarray(reference_tokens)
    keep = np.asarray(keep_mask, dtype=bool)
    if references.ndim != 3 or keep.shape != references.shape[:2]:
        raise ValueError("DENOISE references and keep mask must have matching [R,P]")
    starts = (
        None
        if reference_starts is None
        else np.asarray(reference_starts, dtype=np.int64)
    )
    if starts is not None and starts.shape != (len(references),):
        raise ValueError("DENOISE reference starts must match the reference bank")
    retained = keep.any(axis=1)
    removed_indices = np.flatnonzero(~retained)
    diagnostics = {
        "input_reference_count": int(len(references)),
        "fully_removed_reference_count": int(len(removed_indices)),
        "retained_reference_count": int(retained.sum()),
        "fully_removed_reference_indices": removed_indices.astype(int).tolist(),
        "fully_removed_reference_starts": (
            starts[~retained].astype(int).tolist() if starts is not None else None
        ),
    }
    if not len(removed_indices):
        return references, keep, starts, diagnostics
    return (
        references[retained],
        keep[retained],
        starts[retained] if starts is not None else None,
        diagnostics,
    )


def denoise_k3_grid(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    keep_mask: np.ndarray,
    *,
    allowed_references: np.ndarray | None = None,
    k: int = 3,
    query_batch: int = 2,
) -> np.ndarray:
    """Compute a DENOISE-k3 patch-distance grid from caller-supplied tokens.

    This is an arm implementation only.  The W0 runner and synthetic tests do
    not evaluate or compare its output on real materials.
    """
    q = np.asarray(query_tokens, dtype=np.float32)
    r = np.asarray(reference_tokens, dtype=np.float32)
    keep = np.asarray(keep_mask, dtype=bool)
    if q.ndim != 3 or r.ndim != 3 or q.shape[1:] != r.shape[1:]:
        raise ValueError("query/reference tokens must be [N,P,D] with matching P,D")
    if keep.shape != r.shape[:2] or not np.isfinite(q).all() or not np.isfinite(r).all():
        raise ValueError("invalid DENOISE keep mask or nonfinite token")
    if query_batch < 1:
        raise ValueError("query_batch must be positive")
    retained = keep.any(axis=1)
    r = r[retained]
    keep = keep[retained]
    if allowed_references is not None:
        allowed_references = np.asarray(allowed_references, dtype=bool)
        if allowed_references.shape != (len(q), len(retained)):
            raise ValueError("allowed_references must have shape [N_query,N_ref]")
        allowed_references = allowed_references[:, retained]
    m = len(r)
    if m == 0:
        raise ValueError("DENOISE removed every reference window")
    if allowed_references is None:
        allowed = np.ones((len(q), m), dtype=bool)
    else:
        allowed = np.asarray(allowed_references, dtype=bool)
        if allowed.shape != (len(q), m):
            raise ValueError("allowed_references must have shape [N_query,N_ref]")
    out = np.empty((len(q), q.shape[1]), dtype=np.float32)
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    rn = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12)
    k_eff_global = min(int(k), m)
    if k_eff_global < 1:
        raise ValueError("DENOISE-k3 needs at least one reference window")
    for begin in range(0, len(q), query_batch):
        end = min(len(q), begin + query_batch)
        for qi in range(begin, end):
            per_ref = np.full((m, q.shape[1]), np.inf, dtype=np.float32)
            for ri in np.flatnonzero(allowed[qi]):
                sim = qn[qi] @ rn[ri].T
                per_ref[ri] = 0.5 * (1.0 - sim[:, keep[ri]].max(axis=1))
            n_allowed = int(allowed[qi].sum())
            if n_allowed == 0:
                raise ValueError("query has no allowed DENOISE references")
            kth = min(int(k), n_allowed)
            out[qi] = np.partition(per_ref, kth - 1, axis=0)[kth - 1]
    return np.clip(out, 0.0, 1.0)


__all__ = [
    "COPY_SEED_BASE",
    "PREF_LENGTH",
    "QUERY_START",
    "REFERENCE_STARTS",
    "SIMILAR_SLOTS",
    "W1aArm",
    "W1bMaterial",
    "acf_period",
    "apply_fixed_renderer_fit",
    "build_w1a",
    "build_w1b",
    "context_mask",
    "fit_fixed_renderer",
    "local_detector_features",
    "left_reference_indices",
    "denoise_k3_grid",
    "denoise_reference_patch_mask",
    "filter_empty_denoise_references",
    "outside_window_sham",
    "render_w1b_images",
    "w1b_renderer_clip_fractions",
    "seam_quality",
]
