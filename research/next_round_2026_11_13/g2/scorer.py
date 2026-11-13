"""Label-free G2 scoring and numeric controls.

The caller supplies already extracted features for fixed w240/s60 windows.  The
feature arrays are expected to follow the contracts in G2_AMENDMENT_1.md:
``b3``, ``b0`` and ``final`` are one morphology vector per patch column, while
``ctx``, ``linear_ctx`` and ``unmasked_ctx`` are the corresponding two-sided
context descriptors.  Window samples are expected to have had the reference-
only detrend/scale transform applied by the caller.

No labels or calibration scores are consumed here.  In particular, the simple
B3/final combination is an uncalibrated diagnostic approximation, not OEWK.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

WINDOW = 240
STRIDE = 60
N_COLUMNS = 15
PATCH = 16
N_NEIGHBORS = 8
MIN_REFERENCE_SEPARATION = 4
RANDOM_BANK_SEED = 7126

ARM_LABELS = {
    "candidate_b3_context": "B3 morphology predicted from masked contextual neighbors",
    "b3_unconditional": "B3 morphology distance to unconditional reference mean",
    "b3_random_context": "B3 morphology predicted from a fixed random spaced bank",
    "candidate_b0_context": "B0 pre-attention morphology predicted from masked contextual neighbors",
    "candidate_final_context": "final-layer morphology predicted from masked contextual neighbors",
    "candidate_b3_unmasked_context": "B3 morphology predicted from unmasked-context neighbors",
    "candidate_b3_permuted_context": "B3 morphology with cyclically permuted reference association",
    "candidate_b3_linear_fill": "B3 morphology predicted from linear-interpolation-fill context",
    "numeric_contextual": "two-sided numeric context predicts 16-sample center",
    "numeric_joint_knn": "joint numeric context-and-center distance to eighth neighbor",
    "numeric_concordance": "reference-frozen flank/motif sign concordance",
    "absolute_first_difference": "absolute first difference",
    "approx_b3_final_fusion_not_oewk": "uncalibrated arithmetic mean of B3 and final cosine distances; not OEWK",
}


class IneligibleReferenceBank(ValueError):
    """Raised when eight greedily spaced reference windows cannot be admitted."""


def _as_windows(value: object, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != WINDOW:
        raise ValueError(f"{name} must have shape (n, {WINDOW}); got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one window")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_features(value: object, name: str, n: int, width: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    expected = (n, N_COLUMNS, width)
    if arr.shape != expected:
        raise ValueError(f"feature {name!r} must have shape {expected}; got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"feature {name!r} contains non-finite values")
    return arr


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine distance with a defined zero-vector result of 1."""
    an = _unit_rows(a)
    bn = _unit_rows(b)
    both_nonzero = (np.linalg.norm(a, axis=-1) > 0) & (np.linalg.norm(b, axis=-1) > 0)
    similarity = np.sum(an * bn, axis=-1)
    return np.where(both_nonzero, np.clip(1.0 - similarity, 0.0, 2.0), 1.0)


def _admit_greedy(indices: np.ndarray, distances: np.ndarray, *, count: int,
                  min_separation: int, context: str) -> np.ndarray:
    # lexsort's last key is primary: distance, then chronological reference index.
    order = np.lexsort((indices, distances))
    admitted: list[int] = []
    for pos in order:
        candidate = int(indices[pos])
        if all(abs(candidate - previous) >= min_separation for previous in admitted):
            admitted.append(candidate)
            if len(admitted) == count:
                return np.asarray(admitted, dtype=np.int64)
    raise IneligibleReferenceBank(
        f"ineligible reference bank for {context}: admitted {len(admitted)} of {count} "
        f"windows with minimum separation {min_separation}"
    )


def _neighbors(query: np.ndarray, bank: np.ndarray, column: int, *, context: str) -> np.ndarray:
    distances = np.linalg.norm(bank[:, column, :] - query[column], axis=1)
    return _admit_greedy(np.arange(len(bank)), distances, count=N_NEIGHBORS,
                         min_separation=MIN_REFERENCE_SEPARATION, context=context)


def _random_bank(n_reference: int) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_BANK_SEED)
    order = rng.permutation(n_reference)
    admitted: list[int] = []
    for candidate in order:
        candidate = int(candidate)
        if all(abs(candidate - previous) >= MIN_REFERENCE_SEPARATION for previous in admitted):
            admitted.append(candidate)
            if len(admitted) == N_NEIGHBORS:
                return np.asarray(sorted(admitted), dtype=np.int64)
    raise IneligibleReferenceBank(
        f"ineligible random reference bank: admitted {len(admitted)} of {N_NEIGHBORS} "
        f"windows from {n_reference} references with minimum separation "
        f"{MIN_REFERENCE_SEPARATION}"
    )


def _interpolate_flank(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(PATCH, dtype=np.float64)
    if values.size == 1:
        return np.repeat(values[0], PATCH)
    return np.interp(np.linspace(0.0, values.size - 1, PATCH),
                     np.arange(values.size, dtype=np.float64), values)


def _numeric_parts(windows: np.ndarray, column: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start = PATCH * column
    end = start + PATCH
    # Remove center plus a PATCH-wide guard on either side before retaining flanks.
    left = windows[:, :max(0, start - PATCH)]
    right = windows[:, min(WINDOW, end + PATCH):]
    left_rs = np.stack([_interpolate_flank(row) for row in left])
    right_rs = np.stack([_interpolate_flank(row) for row in right])
    centers = windows[:, start:end]
    return left_rs, right_rs, centers


def _numeric_contextual(ref_windows: np.ndarray, windows: np.ndarray) -> np.ndarray:
    scores = np.empty((len(windows), N_COLUMNS), dtype=np.float64)
    ref_parts = [_numeric_parts(ref_windows, col) for col in range(N_COLUMNS)]
    query_parts = [_numeric_parts(windows, col) for col in range(N_COLUMNS)]
    for col, ((rl, rr, rc), (ql, qr, qc)) in enumerate(zip(ref_parts, query_parts)):
        ref_ctx = np.concatenate((rl, rr), axis=1)
        query_ctx = np.concatenate((ql, qr), axis=1)
        for i, ctx in enumerate(query_ctx):
            ids = _neighbors_for_numeric(ctx, ref_ctx, context=f"numeric contextual query {i}, column {col}")
            prediction = np.mean(rc[ids], axis=0)
            scores[i, col] = np.mean(np.square(qc[i] - prediction))
    return scores


def _neighbors_for_numeric(query: np.ndarray, bank: np.ndarray, *, context: str) -> np.ndarray:
    distances = np.linalg.norm(bank - query[None, :], axis=1)
    return _admit_greedy(np.arange(len(bank)), distances, count=N_NEIGHBORS,
                         min_separation=MIN_REFERENCE_SEPARATION, context=context)


def _numeric_joint(ref_windows: np.ndarray, windows: np.ndarray) -> np.ndarray:
    scores = np.empty((len(windows), N_COLUMNS), dtype=np.float64)
    ref_parts = [_numeric_parts(ref_windows, col) for col in range(N_COLUMNS)]
    query_parts = [_numeric_parts(windows, col) for col in range(N_COLUMNS)]
    for col, ((rl, rr, rc), (ql, qr, qc)) in enumerate(zip(ref_parts, query_parts)):
        ref_joint = np.concatenate((rl, rr, rc), axis=1)
        query_joint = np.concatenate((ql, qr, qc), axis=1)
        for i, query in enumerate(query_joint):
            distances = np.linalg.norm(ref_joint - query[None, :], axis=1)
            ids = _admit_greedy(np.arange(len(ref_joint)), distances, count=N_NEIGHBORS,
                                min_separation=MIN_REFERENCE_SEPARATION,
                                context=f"numeric joint query {i}, column {col}")
            # Distances are Euclidean in concatenated (flanks, center) sample space.
            scores[i, col] = np.linalg.norm(ref_joint[ids[-1]] - query)
    return scores


def _numeric_concordance(ref_windows: np.ndarray, windows: np.ndarray) -> np.ndarray:
    scores = np.empty((len(windows), N_COLUMNS), dtype=np.float64)
    for col in range(N_COLUMNS):
        rl, rr, rc = _numeric_parts(ref_windows, col)
        ql, qr, qc = _numeric_parts(windows, col)
        ref_available = np.stack((rl.mean(axis=1), rr.mean(axis=1)), axis=1)
        ref_nonempty = np.stack((
            np.full(len(ref_windows), max(0, PATCH * col - PATCH) > 0),
            np.full(len(ref_windows), min(WINDOW, PATCH * col + 2 * PATCH) < WINDOW),
        ), axis=1)
        ref_count = ref_nonempty.sum(axis=1)
        ref_level = np.divide((ref_available * ref_nonempty).sum(axis=1), ref_count,
                              out=np.zeros(len(ref_windows)), where=ref_count > 0)
        ref_contrast = rc[:, :8].mean(axis=1) - rc[:, 8:].mean(axis=1)
        level_cut = float(np.median(ref_level))
        contrast_cut = float(np.median(ref_contrast))
        products = np.sign(ref_level - level_cut) * np.sign(ref_contrast - contrast_cut)
        products[products == 0] = 1.0  # zero belongs to the positive side
        expected = 1.0 if np.sum(products) >= 0 else -1.0

        q_available = np.stack((ql.mean(axis=1), qr.mean(axis=1)), axis=1)
        q_nonempty = ref_nonempty[:1].repeat(len(windows), axis=0)
        q_count = q_nonempty.sum(axis=1)
        q_level = np.divide((q_available * q_nonempty).sum(axis=1), q_count,
                            out=np.zeros(len(windows)), where=q_count > 0)
        q_contrast = qc[:, :8].mean(axis=1) - qc[:, 8:].mean(axis=1)
        scores[:, col] = -expected * (q_level - level_cut) * (q_contrast - contrast_cut)
    return scores


def _stitch(column_scores: np.ndarray, n_windows: int) -> np.ndarray:
    if column_scores.shape != (n_windows, N_COLUMNS):
        raise ValueError(f"column score matrix must have shape {(n_windows, N_COLUMNS)}")
    centers = np.arange(N_COLUMNS, dtype=np.float64) * PATCH + (PATCH - 1) / 2.0
    sample_scores = np.stack([
        np.interp(np.arange(WINDOW, dtype=np.float64), centers, row)
        for row in column_scores
    ])
    total = (n_windows - 1) * STRIDE + WINDOW
    out = np.zeros(total, dtype=np.float64)
    counts = np.zeros(total, dtype=np.int64)
    for i, row in enumerate(sample_scores):
        start = i * STRIDE
        out[start:start + WINDOW] += row
        counts[start:start + WINDOW] += 1
    covered = counts > 0
    return out[covered] / counts[covered]


def _stitch_point(point_scores: np.ndarray) -> np.ndarray:
    """Stitch already pointwise scores from windows on the fixed w240/s60 grid."""
    if point_scores.ndim != 2 or point_scores.shape[1] != WINDOW:
        raise ValueError(f"point score matrix must have shape (n, {WINDOW})")
    total = (len(point_scores) - 1) * STRIDE + WINDOW
    out = np.zeros(total, dtype=np.float64)
    counts = np.zeros(total, dtype=np.int64)
    for i, row in enumerate(point_scores):
        start = i * STRIDE
        out[start:start + WINDOW] += row
        counts[start:start + WINDOW] += 1
    return out[counts > 0] / counts[counts > 0]


def _morphology_scores(ref_morph: np.ndarray, query_morph: np.ndarray,
                       descriptors: np.ndarray, ref_descriptors: np.ndarray,
                       *, label: str) -> np.ndarray:
    result = np.empty((len(query_morph), N_COLUMNS), dtype=np.float64)
    for i, query in enumerate(descriptors):
        for col in range(N_COLUMNS):
            ids = _neighbors(query, ref_descriptors, col,
                             context=f"{label} query {i}, column {col}")
            expected = np.mean(ref_morph[ids, col], axis=0)
            result[i, col] = _cosine_distance(query_morph[i, col], expected)
    return result


def score(ref_windows: object, windows: object,
          ref_features: Mapping[str, object], features: Mapping[str, object]) -> dict[str, np.ndarray]:
    """Return stitched point-score arrays for G2 and its prespecified controls.

    Windows are consecutive chronological w240/s60 windows. ``ref_windows`` and
    ``windows`` must already be transformed with the reference-only linear trend
    and min/range scaling. Features contain the exact arrays listed in the module
    docstring. The function never accepts or accesses labels.
    """
    ref_x = _as_windows(ref_windows, "ref_windows")
    x = _as_windows(windows, "windows")
    if not isinstance(ref_features, Mapping) or not isinstance(features, Mapping):
        raise TypeError("ref_features and features must be mappings of named arrays")
    required = {"b3": 896, "b0": 896, "final": 896,
                "ctx": 1792, "linear_ctx": 1792, "unmasked_ctx": 1792}
    rf = {key: _as_features(ref_features[key], key, len(ref_x), width)
          for key, width in required.items() if key in ref_features}
    qf = {key: _as_features(features[key], key, len(x), width)
          for key, width in required.items() if key in features}
    missing_ref = sorted(set(required) - set(rf))
    missing_query = sorted(set(required) - set(qf))
    if missing_ref or missing_query:
        raise ValueError(f"missing required feature arrays; reference={missing_ref}, query={missing_query}")

    # Confirm the bank can support the exclusion rule before any arm is scored.
    _random_bank(len(ref_x))

    column_arms: dict[str, np.ndarray] = {}
    column_arms["candidate_b3_context"] = _morphology_scores(
        rf["b3"], qf["b3"], qf["ctx"], rf["ctx"], label="masked context")
    column_arms["candidate_b0_context"] = _morphology_scores(
        rf["b0"], qf["b0"], qf["ctx"], rf["ctx"], label="B0 masked context")
    column_arms["candidate_final_context"] = _morphology_scores(
        rf["final"], qf["final"], qf["ctx"], rf["ctx"], label="final morphology")
    column_arms["candidate_b3_unmasked_context"] = _morphology_scores(
        rf["b3"], qf["b3"], qf["unmasked_ctx"], rf["unmasked_ctx"], label="unmasked context")
    column_arms["candidate_b3_linear_fill"] = _morphology_scores(
        rf["b3"], qf["b3"], qf["linear_ctx"], rf["linear_ctx"], label="linear-fill context")

    # Permute reference morphology against the original descriptors by a fixed
    # half-bank cyclic shift. For very small banks (<8) eligibility already fails.
    shift = max(1, len(ref_x) // 2)
    permuted = np.roll(np.arange(len(ref_x)), shift)
    column_arms["candidate_b3_permuted_context"] = _morphology_scores(
        rf["b3"][permuted], qf["b3"], qf["ctx"], rf["ctx"], label="permuted context")

    unconditional = np.mean(rf["b3"], axis=0)
    column_arms["b3_unconditional"] = _cosine_distance(qf["b3"], unconditional[None, :, :])

    random_ids = _random_bank(len(ref_x))
    random_mean = np.mean(rf["b3"][random_ids], axis=0)
    column_arms["b3_random_context"] = _cosine_distance(qf["b3"], random_mean[None, :, :])

    # This is deliberately an uncalibrated per-column average; OEWK's original
    # row reductions, scale maps and calibration-ECDF fusion are unavailable here.
    column_arms["approx_b3_final_fusion_not_oewk"] = 0.5 * (
        column_arms["candidate_b3_context"] + column_arms["candidate_final_context"])

    column_arms["numeric_contextual"] = _numeric_contextual(ref_x, x)
    column_arms["numeric_joint_knn"] = _numeric_joint(ref_x, x)
    column_arms["numeric_concordance"] = _numeric_concordance(ref_x, x)

    # Absolute first-difference control, pointwise and then overlap-averaged.
    diff = np.abs(np.diff(x, axis=1, prepend=x[:, :1]))
    result = {arm: _stitch(values, len(x)) for arm, values in column_arms.items()}
    result["absolute_first_difference"] = _stitch_point(diff)
    return result

