"""Token-space scoring primitives for the fixed Stage 6 W1 contract.

No data or labels are loaded here.  The runner supplies rendered images,
encoder callbacks, and the frozen Stage 6 P-only readout.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Mapping

import numpy as np

from s6_analysis import W1_COMMON_ANCHOR_SLOTS, W1A_TARGET_ZONE, W1B_TARGET_ZONE
from w0_checks import pcw_fixed_state_check
from w1_probes import filter_empty_denoise_references

PCW_STATE_ATOL = 1e-6


def state_sha256(state: tuple[np.ndarray, np.ndarray, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for array in state:
        values = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.view(np.uint8))
    return digest.hexdigest()


def compare_pcw_states(
    expected: tuple[np.ndarray, np.ndarray, np.ndarray],
    actual: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    tolerance: float = PCW_STATE_ATOL,
) -> dict:
    """Compare independently fitted PCW states with a measured max-abs delta."""
    if tolerance < 0 or len(expected) != len(actual):
        raise ValueError("invalid PCW state comparison")
    differences = []
    for expected_array, actual_array in zip(expected, actual):
        left = np.asarray(expected_array, dtype=np.float64)
        right = np.asarray(actual_array, dtype=np.float64)
        if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("PCW states must be finite and have matching shapes")
        differences.append(float(np.max(np.abs(left - right))))
    maximum = max(differences, default=0.0)
    return {
        "pass": bool(maximum <= tolerance),
        "max_abs_difference": maximum,
        "tolerance": float(tolerance),
        "component_max_abs_differences": differences,
        "expected_state_sha256": state_sha256(expected),
        "actual_state_sha256": state_sha256(actual),
    }


def fit_pcw_state(
    clean_tokens: np.ndarray, *, shrinkage: float = 0.1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit position centring + shrinkage ZCA on clean reference tokens only."""
    values = np.asarray(clean_tokens, dtype=np.float32)
    if values.ndim != 3 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("PCW fit requires finite [clean windows,patches,features]")
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must be in [0,1]")
    position_mean = values.mean(axis=0, keepdims=True, dtype=np.float64)
    centered = (values.astype(np.float64) - position_mean).reshape(-1, values.shape[-1])
    mean = centered.mean(axis=0)
    centered -= mean
    covariance = centered.T @ centered / len(centered)
    covariance = (1.0 - shrinkage) * covariance + (
        shrinkage * np.trace(covariance) / values.shape[-1]
    ) * np.eye(values.shape[-1], dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise FloatingPointError("PCW covariance is not positive definite")
    whitening = (eigenvectors * (eigenvalues ** -0.5)) @ eigenvectors.T
    return position_mean, mean, whitening


def apply_pcw_state(
    tokens: np.ndarray, state: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    values = np.asarray(tokens, dtype=np.float32)
    position_mean, mean, whitening = state
    if values.ndim != 3 or values.shape[1:] != position_mean.shape[1:]:
        raise ValueError("tokens do not match the fitted PCW geometry")
    centered = (values.astype(np.float64) - position_mean).reshape(
        -1, values.shape[-1]
    )
    result = ((centered - mean) @ whitening).reshape(values.shape)
    if not np.isfinite(result).all():
        raise FloatingPointError("PCW output is nonfinite")
    return result.astype(np.float32)


def encode_unique_images(
    named_images: Mapping[str, np.ndarray],
    encode: Callable[[np.ndarray], np.ndarray],
) -> tuple[dict[str, np.ndarray], dict]:
    """Encode every distinct image once and share tokens across W1 arms."""
    keys = list(named_images)
    arrays = {key: np.asarray(named_images[key]) for key in keys}
    digests = {}
    digest_to_image = {}
    for key, image in arrays.items():
        if image.ndim != 2 or not np.issubdtype(image.dtype, np.integer):
            raise ValueError(f"{key}: expected a 2-D integer grayscale image")
        digest = hashlib.sha256(
            np.ascontiguousarray(image).view(np.uint8)
        ).hexdigest()
        digests[key] = digest
        digest_to_image.setdefault(digest, image)
    unique_digests = list(digest_to_image)
    unique_images = np.stack([digest_to_image[key] for key in unique_digests])
    unique_tokens = np.asarray(encode(unique_images), dtype=np.float32)
    if (
        unique_tokens.ndim != 4
        or len(unique_tokens) != len(unique_digests)
        or not np.isfinite(unique_tokens).all()
    ):
        raise ValueError("encoder must return finite [images,rows,cols,features]")
    lookup = dict(zip(unique_digests, unique_tokens))
    return (
        {key: lookup[digest] for key, digest in digests.items()},
        {
            "requested_image_count": len(arrays),
            "unique_image_count": len(unique_digests),
            "image_hashes": digests,
        },
    )


def k3_patch_grid(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    *,
    allowed_references: np.ndarray | None = None,
    keep_mask: np.ndarray | None = None,
    k: int = 3,
    device: str = "cpu",
) -> np.ndarray:
    """E21-style kth reference-window cosine distance per query patch."""
    query = np.asarray(query_tokens, dtype=np.float32)
    references = np.asarray(reference_tokens, dtype=np.float32)
    if query.ndim == 2:
        query = query[None, ...]
    if query.ndim != 3 or references.ndim != 3:
        raise ValueError("tokens must be [query,patch,feature] and [ref,patch,feature]")
    if query.shape[1:] != references.shape[1:] or not len(references):
        raise ValueError("query and reference token geometry must match and be nonempty")
    if not np.isfinite(query).all() or not np.isfinite(references).all():
        raise ValueError("token arrays must be finite")
    q_count, patch_count, _ = query.shape
    ref_count = len(references)
    allowed = (
        np.ones((q_count, ref_count), dtype=bool)
        if allowed_references is None
        else np.asarray(allowed_references, dtype=bool)
    )
    if allowed.shape != (q_count, ref_count):
        raise ValueError("allowed_references must have shape [queries,references]")
    keep = (
        np.ones((ref_count, patch_count), dtype=bool)
        if keep_mask is None
        else np.asarray(keep_mask, dtype=bool)
    )
    if keep.shape != (ref_count, patch_count):
        raise ValueError("DENOISE keep mask must match reference geometry")
    if keep_mask is not None:
        retained = keep.any(axis=1)
        references, keep, _, _ = filter_empty_denoise_references(
            references, keep
        )
        allowed = allowed[:, retained]
        ref_count = len(references)
        if ref_count == 0:
            raise ValueError("DENOISE removed every reference window")
    if device != "cpu":
        return _torch_patch_grid(
            query,
            references,
            allowed,
            keep,
            statistic="k3",
            k=k,
            device=device,
        )
    q_norm = query / np.maximum(
        np.linalg.norm(query, axis=-1, keepdims=True), np.float32(1e-12)
    )
    r_norm = references / np.maximum(
        np.linalg.norm(references, axis=-1, keepdims=True), np.float32(1e-12)
    )
    output = np.empty((q_count, patch_count), dtype=np.float32)
    for qi in range(q_count):
        per_reference = np.full((ref_count, patch_count), np.inf, dtype=np.float32)
        for ri in np.flatnonzero(allowed[qi]):
            similarities = q_norm[qi] @ r_norm[ri, keep[ri]].T
            per_reference[ri] = 0.5 * (1.0 - similarities.max(axis=1))
        n_allowed = int(allowed[qi].sum())
        if n_allowed == 0:
            raise ValueError("query has no legal reference windows")
        k_eff = min(int(k), n_allowed)
        if k_eff < 1:
            raise ValueError("k must be positive")
        output[qi] = np.partition(per_reference, k_eff - 1, axis=0)[
            k_eff - 1
        ]
    return output


def x30_patch_grid(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    *,
    allowed_references: np.ndarray | None = None,
    keep_mask: np.ndarray | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """Mean nearest 30% cross-window distance (22 refs→7; 17 refs→6)."""
    query = np.asarray(query_tokens, dtype=np.float32)
    references = np.asarray(reference_tokens, dtype=np.float32)
    if query.ndim == 2:
        query = query[None, ...]
    if query.ndim != 3 or references.ndim != 3 or query.shape[1:] != references.shape[1:]:
        raise ValueError("x30 token geometry must match")
    q_count, patch_count, _ = query.shape
    ref_count = len(references)
    allowed = (
        np.ones((q_count, ref_count), dtype=bool)
        if allowed_references is None
        else np.asarray(allowed_references, dtype=bool)
    )
    if allowed.shape != (q_count, ref_count):
        raise ValueError("allowed_references must have shape [queries,references]")
    keep = (
        np.ones((ref_count, patch_count), dtype=bool)
        if keep_mask is None
        else np.asarray(keep_mask, dtype=bool)
    )
    if keep.shape != (ref_count, patch_count):
        raise ValueError("DENOISE keep mask must match reference geometry")
    if keep_mask is not None:
        retained = keep.any(axis=1)
        references, keep, _, _ = filter_empty_denoise_references(
            references, keep
        )
        allowed = allowed[:, retained]
        ref_count = len(references)
        if ref_count == 0:
            raise ValueError("DENOISE removed every reference window")
    if device != "cpu":
        return _torch_patch_grid(
            query,
            references,
            allowed,
            keep,
            statistic="x30",
            k=3,
            device=device,
        )
    q_norm = query / np.maximum(
        np.linalg.norm(query, axis=-1, keepdims=True), np.float32(1e-12)
    )
    r_norm = references / np.maximum(
        np.linalg.norm(references, axis=-1, keepdims=True), np.float32(1e-12)
    )
    output = np.empty((q_count, patch_count), dtype=np.float32)
    for qi in range(q_count):
        per_reference = np.full((ref_count, patch_count), np.inf, dtype=np.float32)
        for ri in np.flatnonzero(allowed[qi]):
            similarities = q_norm[qi] @ r_norm[ri, keep[ri]].T
            per_reference[ri] = 0.5 * (1.0 - similarities.max(axis=1))
        count = int(allowed[qi].sum())
        if count == 0:
            raise ValueError("query has no legal x30 references")
        n_best = max(1, (3 * count + 9) // 10)
        selected = np.partition(per_reference, n_best - 1, axis=0)[:n_best]
        output[qi] = selected.mean(axis=0, dtype=np.float32)
    return output


def _torch_patch_grid(
    query: np.ndarray,
    references: np.ndarray,
    allowed: np.ndarray,
    keep: np.ndarray,
    *,
    statistic: str,
    k: int,
    device: str,
) -> np.ndarray:
    """Accelerated token-grid reduction; reference patches stay on device."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for accelerated patch scoring") from exc
    target = torch.device(device)
    q = F.normalize(
        torch.from_numpy(np.ascontiguousarray(query)).to(target), dim=-1
    )
    r = F.normalize(
        torch.from_numpy(np.ascontiguousarray(references)).to(target), dim=-1
    )
    q_count, patch_count, dim = q.shape
    ref_count = len(r)
    flat_refs = r.reshape(ref_count * patch_count, dim)
    keep_tensor = torch.as_tensor(keep, dtype=torch.bool, device=target)
    allowed_tensor = torch.as_tensor(allowed, dtype=torch.bool, device=target)
    output = np.empty((q_count, patch_count), dtype=np.float32)
    for query_index in range(q_count):
        if not bool(allowed_tensor[query_index].any()):
            raise ValueError("query has no legal reference windows")
        similarities = (q[query_index] @ flat_refs.T).reshape(
            patch_count, ref_count, patch_count
        )
        similarities.masked_fill_(~keep_tensor[None, :, :], float("-inf"))
        best = similarities.amax(dim=-1)
        distances = 0.5 * (1.0 - best)
        distances[:, ~allowed_tensor[query_index]] = float("inf")
        count = int(allowed_tensor[query_index].sum().item())
        if statistic == "k3":
            if k < 1:
                raise ValueError("k must be positive")
            rank = min(int(k), count)
            selected = torch.kthvalue(distances, rank, dim=-1).values
        elif statistic == "x30":
            rank = max(1, (3 * count + 9) // 10)
            selected = torch.sort(distances, dim=-1).values[:, :rank].mean(dim=-1)
        else:
            raise ValueError("unknown patch-grid statistic")
        output[query_index] = selected.detach().cpu().numpy()
    return output


def readout_point_scores(grid: np.ndarray, readout: Callable) -> np.ndarray:
    """Apply Stage 4 P-only readout to one 225-cell distance grid."""
    values = np.asarray(grid, dtype=np.float32)
    if values.shape != (225,) or not np.isfinite(values).all():
        raise ValueError("P-only readout requires a finite 225-patch grid")
    output = np.asarray(
        readout(values[None, :], np.asarray([0], dtype=np.int64), 240, 240),
        dtype=np.float64,
    )
    if output.shape != (240,) or not np.isfinite(output).all():
        raise ValueError("P-only readout must return 240 finite point scores")
    return output


def _zone_mean(point_scores: np.ndarray, zone: tuple[int, int]) -> float:
    begin, end = zone
    values = np.asarray(point_scores, dtype=np.float64)
    if values.shape != (240,) or not (0 <= begin < end <= len(values)):
        raise ValueError("score zone does not fit the 240-point query")
    return float(values[begin:end].mean())


def score_probe(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    readout: Callable,
    *,
    keep_mask: np.ndarray | None = None,
    allowed_references: np.ndarray | None = None,
    zone: tuple[int, int] = W1A_TARGET_ZONE,
    statistic: str = "k3",
    device: str = "cpu",
) -> dict:
    query = np.asarray(query_tokens, dtype=np.float32)
    references = np.asarray(reference_tokens, dtype=np.float32)
    allowed = (
        np.ones((1, len(references)), dtype=bool)
        if allowed_references is None
        else np.asarray(allowed_references, dtype=bool)
    )
    if allowed.shape == (len(references),):
        allowed = allowed[None, :]
    if allowed.shape != (1, len(references),):
        raise ValueError("allowed_references must match the reference bank")
    removed_reference_count = 0
    if keep_mask is not None:
        keep = np.asarray(keep_mask, dtype=bool)
        if keep.shape != references.shape[:2]:
            raise ValueError("DENOISE keep mask must match reference geometry")
        retained = keep.any(axis=1)
        removed_reference_count = int((~retained).sum())
        references = references[retained]
        keep_mask = keep[retained]
        allowed = allowed[:, retained]
    legal_reference_count = int(allowed.sum())
    if legal_reference_count == 0:
        return {
            "score": None,
            "point_scores": None,
            "patch_grid": None,
            "legal_reference_count": 0,
            "fully_removed_reference_count": removed_reference_count,
            "k_reduced": False,
            "status": "INVALID_QUERY_NO_LEGAL_REFERENCES",
        }
    if statistic == "k3":
        scorer = k3_patch_grid
    elif statistic == "x30":
        scorer = x30_patch_grid
    else:
        raise ValueError("statistic must be k3 or x30")
    grid = scorer(
        query,
        references,
        allowed_references=allowed,
        keep_mask=keep_mask,
        device=device,
    )[0]
    points = readout_point_scores(grid, readout)
    return {
        "score": _zone_mean(points, zone),
        "point_scores": points,
        "patch_grid": grid,
        "legal_reference_count": legal_reference_count,
        "fully_removed_reference_count": removed_reference_count,
        "k_reduced": bool(statistic == "k3" and legal_reference_count < 3),
        "status": "SCORED",
    }


def score_common_anchors(
    clean_reference_tokens: np.ndarray,
    reference_starts: np.ndarray,
    readout: Callable,
    *,
    zone: tuple[int, int] = W1A_TARGET_ZONE,
    keep_mask: np.ndarray | None = None,
    min_gap: int = 240,
    device: str = "cpu",
) -> dict:
    refs = np.asarray(clean_reference_tokens, dtype=np.float32)
    starts = np.asarray(reference_starts, dtype=np.int64)
    if refs.ndim != 3 or len(refs) != len(starts):
        raise ValueError("anchor references and starts must match")
    if keep_mask is None:
        retained = np.ones(len(refs), dtype=bool)
    else:
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if keep_mask.shape != refs.shape[:2]:
            raise ValueError("DENOISE keep mask must match reference geometry")
        retained = keep_mask.any(axis=1)
    if np.any(np.asarray(W1_COMMON_ANCHOR_SLOTS) >= len(refs)):
        raise ValueError("common-anchor slots exceed the clean reference bank")
    scores = []
    details = []
    for slot in W1_COMMON_ANCHOR_SLOTS:
        allowed = np.abs(starts - starts[slot]) >= int(min_gap)
        allowed[slot] = False
        if not allowed.any():
            raise ValueError(f"anchor slot {slot} has no non-overlapping references")
        grid = k3_patch_grid(
            refs[slot],
            refs,
            allowed_references=allowed[None, :],
            keep_mask=keep_mask,
            device=device,
        )[0]
        point = readout_point_scores(grid, readout)
        value = _zone_mean(point, zone)
        scores.append(value)
        details.append(
            {
                "slot": int(slot),
                "start": int(starts[slot]),
                "legal_reference_count": int((allowed & retained).sum()),
                "score": value,
            }
        )
    return {
        "scores": scores,
        "anchor_slots": list(W1_COMMON_ANCHOR_SLOTS),
        "details": details,
    }


def fixed_state_assertion(
    states_by_arm: Mapping[
        str, tuple[np.ndarray, np.ndarray, np.ndarray]
    ]
) -> dict:
    hashes = {
        str(name): state_sha256(state)
        for name, state in states_by_arm.items()
    }
    check = pcw_fixed_state_check(hashes)
    if not check["pass"]:
        raise AssertionError("PCW state changed across intervention arms")
    return check


def w1b_reference_offsets(
    context_starts: tuple[int, int], reference_starts: np.ndarray
) -> dict:
    starts = np.asarray(reference_starts, dtype=np.int64)
    result = {}
    for label, start in zip(("c0", "c1"), context_starts):
        nearest = int(np.argmin(np.abs(starts - int(start))))
        result[label] = {
            "context_start": int(start),
            "nearest_reference_slot": nearest,
            "nearest_reference_start": int(starts[nearest]),
            "offset_points": int(starts[nearest] - int(start)),
        }
    return result


__all__ = [
    "apply_pcw_state",
    "compare_pcw_states",
    "encode_unique_images",
    "fit_pcw_state",
    "fixed_state_assertion",
    "k3_patch_grid",
    "readout_point_scores",
    "score_common_anchors",
    "score_probe",
    "state_sha256",
    "w1b_reference_offsets",
    "x30_patch_grid",
    "W1B_TARGET_ZONE",
]
