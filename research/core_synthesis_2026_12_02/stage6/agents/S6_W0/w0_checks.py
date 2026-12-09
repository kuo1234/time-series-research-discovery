"""W0 technical-contract checks; no research outcome metrics."""
from __future__ import annotations

import hashlib

import numpy as np


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def token_independence_check(
    *,
    query_tokens_q0_r0: np.ndarray,
    query_tokens_q0_r1: np.ndarray,
    query_tokens_q1_r0: np.ndarray,
    query_tokens_q1_r1: np.ndarray,
    reference_tokens_q0_r0: np.ndarray,
    reference_tokens_q1_r0: np.ndarray,
    reference_tokens_q0_r1: np.ndarray,
    reference_tokens_q1_r1: np.ndarray,
) -> dict:
    """Check Q/R factor independence by exact token-array equality."""
    query_r0 = np.array_equal(query_tokens_q0_r0, query_tokens_q0_r1)
    query_r1 = np.array_equal(query_tokens_q1_r0, query_tokens_q1_r1)
    refs_q0_r0 = np.array_equal(reference_tokens_q0_r0, reference_tokens_q1_r0)
    refs_q0_r1 = np.array_equal(reference_tokens_q0_r1, reference_tokens_q1_r1)
    return {
        "pass": bool(query_r0 and query_r1 and refs_q0_r0 and refs_q0_r1),
        "query_same_across_r": {
            "q0": bool(query_r0),
            "q1": bool(query_r1),
        },
        "reference_bank_same_across_q": {
            "r0": bool(refs_q0_r0),
            "r1": bool(refs_q0_r1),
        },
        "sha256": {
            "query_q0_r0": _sha256_array(query_tokens_q0_r0),
            "query_q0_r1": _sha256_array(query_tokens_q0_r1),
            "query_q1_r0": _sha256_array(query_tokens_q1_r0),
            "query_q1_r1": _sha256_array(query_tokens_q1_r1),
            "reference_q0_r0": _sha256_array(reference_tokens_q0_r0),
            "reference_q1_r0": _sha256_array(reference_tokens_q1_r0),
            "reference_q0_r1": _sha256_array(reference_tokens_q0_r1),
            "reference_q1_r1": _sha256_array(reference_tokens_q1_r1),
        },
    }


def central_patch_pixel_check(images: dict[str, np.ndarray]) -> dict:
    """Verify central 7th patch-column pixels [112,128) for fixed local u."""
    checks = {}
    for donor in ("u0", "u1"):
        left = np.asarray(images[f"{donor}_c0"])
        right = np.asarray(images[f"{donor}_c1"])
        if left.shape != right.shape or left.ndim not in (2, 3):
            checks[donor] = {"pass": False, "reason": "shape_mismatch"}
            continue
        checks[donor] = {
            "pass": bool(np.array_equal(left[..., 112:128], right[..., 112:128])),
            "patch_column_zero_based": 7,
            "pixel_columns_half_open": [112, 128],
            "left_sha256": _sha256_array(left[..., 112:128]),
            "right_sha256": _sha256_array(right[..., 112:128]),
        }
    return {
        "pass": bool(all(item["pass"] for item in checks.values())),
        "donors": checks,
    }


def sham_input_check(
    original_input: np.ndarray, sham_input: np.ndarray
) -> dict:
    """Verify a view-external sham did not change the rendered query input."""
    original = np.asarray(original_input)
    sham = np.asarray(sham_input)
    same = original.shape == sham.shape and np.array_equal(original, sham)
    return {
        "pass": bool(same),
        "shape": list(original.shape),
        "original_sha256": _sha256_array(original),
        "sham_sha256": _sha256_array(sham),
    }


def w1a_target_pixel_check(
    q0_image: np.ndarray,
    q1_image: np.ndarray,
    *,
    columns: tuple[int, int] = (96, 144),
) -> dict:
    """Verify the intended W1a target region is pixel-identical across Q."""
    left = np.asarray(q0_image)
    right = np.asarray(q1_image)
    begin, end = columns
    shape_ok = (
        left.shape == right.shape
        and left.ndim == 2
        and left.shape[1] == 240
        and 0 <= begin < end <= left.shape[1]
    )
    if not shape_ok:
        return {"pass": False, "reason": "shape_mismatch"}
    left_region = left[:, begin:end]
    right_region = right[:, begin:end]
    return {
        "pass": bool(np.array_equal(left_region, right_region)),
        "pixel_columns_half_open": [int(begin), int(end)],
        "q0_sha256": _sha256_array(left_region),
        "q1_sha256": _sha256_array(right_region),
    }


def renderer_clip_check(values_by_arm: dict[str, np.ndarray]) -> dict:
    """Report, but never filter on, the fraction outside fixed renderer ylim."""
    result = {}
    for arm, values in values_by_arm.items():
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0 or not np.isfinite(array).all():
            result[str(arm)] = {
                "point_count": int(array.size),
                "clipped_point_count": None,
                "clipped_fraction": None,
                "pass": False,
                "reason": "empty_or_nonfinite",
            }
            continue
        clipped = (array < 0.0) | (array > 1.0)
        result[str(arm)] = {
            "point_count": int(array.size),
            "clipped_point_count": int(clipped.sum()),
            "clipped_fraction": float(clipped.mean()),
            "below_ylim_count": int((array < 0.0).sum()),
            "above_ylim_count": int((array > 1.0).sum()),
            "pass": True,
        }
    return result


def _native_view_reduce(grids: np.ndarray) -> np.ndarray:
    """Reference implementation of Stage 4 rows+columns interpolation/readout."""
    import torch
    import torch.nn.functional as F

    values = torch.as_tensor(np.asarray(grids, dtype=np.float64))
    if values.ndim != 3 or values.shape[1:] != (15, 15):
        raise ValueError("readout fixture grids must be [N,15,15]")
    rows = F.interpolate(
        values.unsqueeze(1), size=(240, 15), mode="bilinear", align_corners=False
    ).squeeze(1)
    centers = np.arange(15, dtype=np.float64) * 16 + 7.5
    dest = np.arange(240, dtype=np.float64)
    pos = np.clip(np.interp(dest, centers, np.arange(15)), 0, 14)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, 14)
    weight = torch.as_tensor(pos - lo, dtype=rows.dtype)
    expanded_weight = weight.reshape(1, 1, 240)
    full = rows[:, :, lo] * (1.0 - expanded_weight) + rows[:, :, hi] * expanded_weight
    top_k = int(np.ceil(240 * 0.25))
    return full.topk(top_k, dim=1).values.mean(dim=1).cpu().numpy()


def readout_parity_fixture(lab_module) -> dict:
    """Compare P-only and LMP fixtures against Stage 4 native readout paths."""
    rng = np.random.default_rng(20261216)
    p_grid = rng.normal(size=(4, 15, 15)).astype(np.float64)
    l_grid = rng.normal(size=(4, 15, 15)).astype(np.float64)
    m_grid = rng.normal(size=(4, 15, 15)).astype(np.float64)
    lmp_grid = (l_grid + m_grid + p_grid) / 3.0
    starts = np.asarray([0, 60, 120, 180], dtype=np.int64)
    cases = {
        "P-only": p_grid,
        "LMP": lmp_grid,
    }
    outputs = {}
    details = {}
    for name, grid in cases.items():
        reference = _native_view_reduce(grid)
        lab_views = np.stack(
            [
                np.asarray(lab_module.readout(g[None], np.asarray([0]), 240, 240))
                for g in grid
            ]
        )
        max_abs = float(np.max(np.abs(reference - lab_views)))
        outputs[name] = lab_views
        details[name] = {
            "max_abs_error": max_abs,
            "pass": bool(np.allclose(reference, lab_views, atol=1e-9, rtol=1e-9)),
        }
    # Also verify the point stitch contract on the same four-view fixture.
    stitch_details = {}
    for name, vectors in outputs.items():
        stitched = np.zeros(420, dtype=np.float64)
        count = np.zeros(420, dtype=np.float64)
        for vector, start in zip(vectors, starts):
            stitched[start : start + 240] += vector
            count[start : start + 240] += 1
        stitched /= np.maximum(count, 1)
        reference_vectors = _native_view_reduce(cases[name])
        reference_stitched = np.zeros(420, dtype=np.float64)
        reference_count = np.zeros(420, dtype=np.float64)
        for vector, start in zip(reference_vectors, starts):
            reference_stitched[start : start + 240] += vector
            reference_count[start : start + 240] += 1
        reference_stitched /= np.maximum(reference_count, 1)
        error = float(np.max(np.abs(stitched - reference_stitched)))
        stitch_details[name] = {
            "max_abs_error": error,
            "pass": bool(error <= 1e-9),
        }
    return {
        "pass": bool(
            all(item["pass"] for item in details.values())
            and all(item["pass"] for item in stitch_details.values())
        ),
        "per_view": details,
        "point_stitch": stitch_details,
        "fixture_only": True,
    }


def pcw_fixed_state_check(state_hashes_by_arm: dict[str, str]) -> dict:
    """Guard that all W1 arms consume one unchanged clean-fitted PCW state ID."""
    unique = sorted(set(str(value) for value in state_hashes_by_arm.values()))
    return {
        "pass": bool(len(state_hashes_by_arm) > 0 and len(unique) == 1),
        "arm_count": int(len(state_hashes_by_arm)),
        "unique_state_count": int(len(unique)),
        "state_sha256": unique[0] if len(unique) == 1 else None,
    }


__all__ = [
    "central_patch_pixel_check",
    "pcw_fixed_state_check",
    "readout_parity_fixture",
    "renderer_clip_check",
    "sham_input_check",
    "token_independence_check",
    "w1a_target_pixel_check",
]
