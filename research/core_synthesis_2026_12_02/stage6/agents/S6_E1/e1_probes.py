"""Stage 6 S6-A6 W1b' probe builder (new file; S6_W0 is imported, never edited).

Spec: stage6/STAGE6_PLAN_DRAFT.md, "修正案 S6-A6" item 2.

Differences from S6_W0/w1_probes.py (W1b):

=====================  ===========================  ===============================
item                   W1b (S6_W0)                  W1b' (this file)
=====================  ===========================  ===============================
donor span             48 pts, [96,144)             80 pts, [80,160)
crossfade              [96,100) and [140,144)       [80,84) and [156,160)  (cols 5, 9)
literal donor copy     [100,140)                    [84,156)  (covers cols 6-8 and
                                                    the line-render neighbours)
donor start (u_k)      ctx_start_k + 96 + P         ctx_start_k + 80 + P
scored zone            [108,132)                    [104,136)
W0 pixel check         col 7 only, rows all         cols 6-8 (pixels [96,144)), rows all
period contract        argmax ACF in [30,240],      + P interior (30<P<240), strict
                       ACF(P) >= .5                 local maximum, ACF(round(P/2)) <= 0
local detectors        64 pts [88,152)              support [96,144) (C_local == 0 by
                                                    construction) + seam supports
                                                    [76,92), [148,164)
seam-jump positions    |w[96]-w[95]|, |w[144]-w[143]|  |w[80]-w[79]|, |w[160]-w[159]|
=====================  ===========================  ===============================

S6-A8 item 1 (amendment after the pre-run count): the PRIMARY subset is "period contract
+ W0 pixel check + render condition" (13 of 40 groups); seam quality (jump <= 2 x q95) is
a covariate and its pass subset (7 groups) the pre-registered sensitivity analysis.

Unchanged: context starts (630, 630+round(P/2)), query window start 1500, mask
arm (keep [60,180), replace the rest by the view mean), seam-quality threshold
(2 x q95 |first difference| of the clean segment), render-clipping condition
(<= 50% of points outside the fixed ylim, on the four unmasked cells), z-scale.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

W0_DIR = Path(__file__).resolve().parents[1] / "S6_W0"
if str(W0_DIR) not in sys.path:
    sys.path.insert(0, str(W0_DIR))

from w1_probes import (  # noqa: E402  (S6_W0, read-only import)
    PREF_LENGTH,
    QUERY_START,
    WINDOW,
    REFERENCE_STARTS,
    acf_period,
    apply_fixed_renderer_fit,
    context_mask,
    fit_fixed_renderer,
    render_w1b_images,
    w1b_renderer_clip_fractions,
)

DONOR_BEGIN = 80
DONOR_LENGTH = 80
DONOR_END = DONOR_BEGIN + DONOR_LENGTH  # 160
CROSSFADE = 4
CONTEXT_START_C0 = 630
W1BP_ZONE = (104, 136)
PIXEL_COLUMNS = (96, 144)  # patch columns 6, 7, 8
LOCAL_SUPPORT = (96, 144)
SEAM_LEFT = (76, 92)
SEAM_RIGHT = (148, 164)
CELL_NAMES = ("u0_c0", "u0_c1", "u1_c0", "u1_c1")
PERIOD_MIN_LAG = 30
PERIOD_MAX_LAG = 240
ACF_THRESHOLD = 0.5
HALF_PERIOD_ACF_MAX = 0.0
SEAM_MULTIPLIER = 2.0
RENDER_CLIP_MAX = 0.50


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _finite_1d(values: np.ndarray, name: str = "series") -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return result


# --------------------------------------------------------------------------- period
def acf_curve(clean_segment: np.ndarray, *, max_lag: int = PERIOD_MAX_LAG) -> np.ndarray:
    """Biased FFT ACF, identical to ``w1_probes.acf_period`` (lags 0..max_lag)."""
    x = _finite_1d(clean_segment, "clean_segment")
    sd = float(x.std(ddof=0))
    if not sd > 0 or len(x) <= max_lag:
        raise ValueError("ACF needs a non-constant segment longer than max_lag")
    z = (x - x.mean()) / sd
    n = len(z)
    fft = np.fft.rfft(z, n=2 * n)
    acf = np.fft.irfft(fft * np.conjugate(fft), n=2 * n)[: max_lag + 1]
    return acf / acf[0]


def half_period(period: int) -> int:
    """Pre-registered nearest integer of P/2, ties upward (as in W1b)."""
    return (int(period) + 1) // 2


def period_contract(clean_segment: np.ndarray) -> dict:
    """S6-A6 item 2 period contract (label-free).

    P is the W1 period (argmax of the ACF over lags 30..240, ties -> smaller lag;
    obtained from ``acf_period`` so it is the same P as W1).  Applicable iff
    * 30 < P < 240 and ACF(P) > ACF(P-1), ACF(P) > ACF(P+1)  (interior strict local max);
    * ACF(P) >= .5;
    * ACF(round(P/2)) <= 0  (the half period is anti-phase).
    """
    base = acf_period(
        clean_segment,
        min_lag=PERIOD_MIN_LAG,
        max_lag=PERIOD_MAX_LAG,
        threshold=ACF_THRESHOLD,
    )
    if base["period"] is None:
        return {
            "period": None,
            "acf_at_period": None,
            "applicable": False,
            "reasons": ["zero_variance"],
        }
    acf = acf_curve(clean_segment)
    period = int(base["period"])
    value = float(acf[period])
    if abs(value - float(base["acf_at_period"])) > 1e-12:
        raise AssertionError("ACF curve disagrees with w1_probes.acf_period")
    interior = PERIOD_MIN_LAG < period < PERIOD_MAX_LAG
    local_max = bool(
        interior and acf[period] > acf[period - 1] and acf[period] > acf[period + 1]
    )
    half = half_period(period)
    acf_half = float(acf[half])
    ge_threshold = bool(value >= ACF_THRESHOLD)
    half_ok = bool(acf_half <= HALF_PERIOD_ACF_MAX)
    reasons = []
    if not interior:
        reasons.append("period_at_search_boundary")
    elif not local_max:
        reasons.append("not_strict_local_maximum")
    if not ge_threshold:
        reasons.append("acf_below_threshold")
    if not half_ok:
        reasons.append("half_period_acf_positive")
    return {
        "period": period,
        "acf_at_period": value,
        "interior": bool(interior),
        "strict_local_maximum": local_max,
        "acf_threshold_ok": ge_threshold,
        "half_period": int(half),
        "acf_at_half_period": acf_half,
        "half_period_ok": half_ok,
        "applicable": bool(interior and local_max and ge_threshold and half_ok),
        "reasons": reasons,
        "w1_applicable": bool(base["applicable"]),
    }


# --------------------------------------------------------------------------- construction
@dataclass(frozen=True)
class W1bPrimeMaterial:
    period: int
    acf_at_period: float
    half_period: int
    context_starts: tuple[int, int]
    donor_starts: tuple[int, int]
    windows: Mapping[str, np.ndarray]
    masked_windows: Mapping[str, np.ndarray]


def _crossfade_context_prime(
    context: np.ndarray, donor: np.ndarray, *, crossfade: int = CROSSFADE
) -> np.ndarray:
    """Splice an 80-point donor into [80,160) with 4-point linear crossfades.

    Same blend rule as W1b (alpha=(i+1)/5): out[80+i] blends context->donor and
    out[156+i] blends donor->context; out[84:156) is the literal donor copy.
    """
    if context.shape != (WINDOW,) or donor.shape != (DONOR_LENGTH,):
        raise ValueError("W1b' contexts/donors must have shapes 240 and 80")
    if crossfade != CROSSFADE:
        raise ValueError("W1b' fixes the crossfade width at four points")
    out = np.asarray(context, dtype=np.float64).copy()
    for i in range(crossfade):
        alpha = (i + 1) / (crossfade + 1)
        out[DONOR_BEGIN + i] = (1.0 - alpha) * context[DONOR_BEGIN + i] + alpha * donor[i]
        out[DONOR_END - crossfade + i] = (
            (1.0 - alpha) * donor[DONOR_LENGTH - crossfade + i]
            + alpha * context[DONOR_END - crossfade + i]
        )
    out[DONOR_BEGIN + crossfade : DONOR_END - crossfade] = donor[
        crossfade : DONOR_LENGTH - crossfade
    ]
    return out


def build_w1b_prime(
    clean_segment: np.ndarray, *, period: int, acf_at_period: float
) -> W1bPrimeMaterial:
    """Balanced u0/u1 x c0/c1 real-splice W1b' cells (plus context-mask cells)."""
    clean = _finite_1d(clean_segment, "clean_segment")
    if len(clean) != PREF_LENGTH:
        raise ValueError(f"W1b' requires exactly {PREF_LENGTH} clean points")
    if not PERIOD_MIN_LAG <= int(period) <= PERIOD_MAX_LAG:
        raise ValueError("W1b' period must be in [30,240]")
    half = half_period(period)
    context_starts = (CONTEXT_START_C0, CONTEXT_START_C0 + half)
    donor_starts = tuple(c + DONOR_BEGIN + int(period) for c in context_starts)
    contexts, donors = [], []
    for context_start, donor_start in zip(context_starts, donor_starts):
        if donor_start + DONOR_LENGTH > len(clean) or context_start + WINDOW > len(clean):
            raise ValueError("W1b' donor/context falls outside clean material")
        contexts.append(clean[context_start : context_start + WINDOW].copy())
        donors.append(clean[donor_start : donor_start + DONOR_LENGTH].copy())
    windows: dict[str, np.ndarray] = {}
    for ui in range(2):
        for ci in range(2):
            windows[f"u{ui}_c{ci}"] = _crossfade_context_prime(contexts[ci], donors[ui])
    masked = {name: context_mask(values) for name, values in windows.items()}
    for ui in range(2):
        left = windows[f"u{ui}_c0"][DONOR_BEGIN + CROSSFADE : DONOR_END - CROSSFADE]
        right = windows[f"u{ui}_c1"][DONOR_BEGIN + CROSSFADE : DONOR_END - CROSSFADE]
        if not np.array_equal(left, right):
            raise AssertionError(f"u{ui}: W1b' literal donor span changed with context")
    return W1bPrimeMaterial(
        period=int(period),
        acf_at_period=float(acf_at_period),
        half_period=int(half),
        context_starts=context_starts,
        donor_starts=donor_starts,
        windows=windows,
        masked_windows=masked,
    )


# --------------------------------------------------------------------------- checks
def identical_pixel_run(left: np.ndarray, right: np.ndarray, *, anchor: int = 120) -> list[int]:
    """Maximal run [lo,hi) of pixel columns (all rows equal) containing ``anchor``."""
    same = np.all(np.asarray(left) == np.asarray(right), axis=0)
    if not same[anchor]:
        return [anchor, anchor]
    lo = anchor
    while lo > 0 and same[lo - 1]:
        lo -= 1
    hi = anchor + 1
    while hi < len(same) and same[hi]:
        hi += 1
    return [int(lo), int(hi)]


def pixel_check(
    images: Mapping[str, np.ndarray],
    *,
    columns: tuple[int, int] = PIXEL_COLUMNS,
) -> dict:
    """W0 check for W1b': patch columns 6-8 (all rows) bitwise equal per donor.

    ``images`` maps ``u{0,1}_c{0,1}`` to 240x240 uint8 renderings.  Also reports
    (diagnostic, not part of the contract) the maximal pixel-identical column run
    around the centre -- it may stop a few pixels inside [84,156) because the
    renderer joins sample 83 (crossfaded, context dependent) to sample 84 -- and
    whether the seam columns [80,96)/[144,160) actually differ.
    """
    result = {}
    for donor in ("u0", "u1"):
        left = np.asarray(images[f"{donor}_c0"])
        right = np.asarray(images[f"{donor}_c1"])
        if left.shape != right.shape or left.ndim != 2:
            result[donor] = {"pass": False, "reason": "shape_mismatch"}
            continue
        begin, end = columns
        result[donor] = {
            "pass": bool(np.array_equal(left[:, begin:end], right[:, begin:end])),
            "pixel_columns_half_open": [int(begin), int(end)],
            "left_sha256": _sha(left[:, begin:end]),
            "right_sha256": _sha(right[:, begin:end]),
            "identical_pixel_run": identical_pixel_run(left, right),
            "seam_left_columns_differ": bool(
                not np.array_equal(left[:, DONOR_BEGIN:96], right[:, DONOR_BEGIN:96])
            ),
            "seam_right_columns_differ": bool(
                not np.array_equal(left[:, 144:DONOR_END], right[:, 144:DONOR_END])
            ),
        }
    return {
        "pass": bool(all(item["pass"] for item in result.values())),
        "donors": result,
    }


def seam_quality_prime(
    material: W1bPrimeMaterial,
    clean_segment: np.ndarray,
    *,
    multiplier: float = SEAM_MULTIPLIER,
) -> dict:
    """W1b quality contract at the new seam positions (jumps at 79->80, 159->160)."""
    clean = _finite_1d(clean_segment, "clean_segment")
    threshold = float(multiplier * np.quantile(np.abs(np.diff(clean)), 0.95))
    seams = {}
    for name, window in material.windows.items():
        seams[name] = {
            "left_jump": float(abs(window[DONOR_BEGIN] - window[DONOR_BEGIN - 1])),
            "right_jump": float(abs(window[DONOR_END] - window[DONOR_END - 1])),
        }
    passed = all(jump <= threshold for pair in seams.values() for jump in pair.values())
    return {
        "pass": bool(passed),
        "threshold": threshold,
        "clean_abs_diff_q95": threshold / multiplier,
        "multiplier": float(multiplier),
        "seams": seams,
    }


def seam_jump_amounts(material: W1bPrimeMaterial) -> dict[str, dict[str, float]]:
    """Per-cell seam jump amounts (reported for every cell; used as a covariate)."""
    out = {}
    for name, window in material.windows.items():
        steps_left = np.abs(np.diff(window[SEAM_LEFT[0] : SEAM_LEFT[1] + 1]))
        steps_right = np.abs(np.diff(window[SEAM_RIGHT[0] : SEAM_RIGHT[1] + 1]))
        left = float(abs(window[DONOR_BEGIN] - window[DONOR_BEGIN - 1]))
        right = float(abs(window[DONOR_END] - window[DONOR_END - 1]))
        out[name] = {
            "left_jump": left,
            "right_jump": right,
            "total_jump": left + right,
            "max_step_in_seam_regions": float(max(steps_left.max(), steps_right.max())),
        }
    return out


def balanced_contrast(values: Mapping[str, float]) -> float:
    """C = [v(u0,c1) - v(u0,c0) + v(u1,c0) - v(u1,c1)] / 2 (same sign as C_ctx)."""
    return float(
        (values["u0_c1"] - values["u0_c0"] + values["u1_c0"] - values["u1_c1"]) / 2.0
    )


# --------------------------------------------------------------------------- local / seam detectors
def _support_features(
    windows: Mapping[str, np.ndarray],
    clean: np.ndarray,
    begin: int,
    end: int,
) -> dict[str, dict[str, float]]:
    """Four short-support detector features per cell on window[begin:end].

    Same definitions as ``w1_probes.local_detector_features`` (amplitude,
    curvature, first three nonzero FFT magnitudes, z-standardized Euclidean nearest
    neighbour distance to every same-length clean-segment patch) with a
    configurable support length.
    """
    length = end - begin
    mean = float(clean.mean())
    sd = float(clean.std(ddof=0))
    if not sd > 0:
        raise ValueError("raw-patch probe needs nonzero clean variance")
    zclean = (clean - mean) / sd
    bank = np.lib.stride_tricks.sliding_window_view(zclean, length)
    features: dict[str, dict[str, float]] = {
        key: {}
        for key in (
            "amplitude",
            "curvature",
            "spectrum_1",
            "spectrum_2",
            "spectrum_3",
            "raw_patch_knn",
        )
    }
    for name, window in windows.items():
        local = np.asarray(window[begin:end], dtype=np.float64)
        zlocal = (local - mean) / sd
        spectrum = np.abs(np.fft.rfft(zlocal - zlocal.mean(), n=length))[1:4]
        distances = np.linalg.norm(bank - zlocal[None, :], axis=1)
        features["amplitude"][name] = float(local.max() - local.min())
        features["curvature"][name] = float(np.abs(np.diff(local, n=2)).mean())
        features["spectrum_1"][name] = float(spectrum[0])
        features["spectrum_2"][name] = float(spectrum[1])
        features["spectrum_3"][name] = float(spectrum[2])
        features["raw_patch_knn"][name] = float(distances.min())
    return features


def local_and_seam_detectors(
    material: W1bPrimeMaterial, clean_segment: np.ndarray
) -> dict[str, dict[str, float]]:
    """``feature -> cell -> value`` for the S6-A6 item-2 controls.

    * ``local48_*``: support [96,144).  This span is a literal donor copy under
      both contexts, so every balanced contrast is exactly 0 (sanity check).
    * ``seam_left_*`` / ``seam_right_*``: supports [76,92) and [148,164), the
      16-point regions straddling the two crossfades; these measure the seam signal.
    """
    clean = _finite_1d(clean_segment, "clean_segment")
    result: dict[str, dict[str, float]] = {}
    for prefix, (begin, end) in (
        ("local48", LOCAL_SUPPORT),
        ("seam_left", SEAM_LEFT),
        ("seam_right", SEAM_RIGHT),
    ):
        for feature, cells in _support_features(
            material.windows, clean, begin, end
        ).items():
            result[f"{prefix}_{feature}"] = cells
    return result


# --------------------------------------------------------------------------- group audit
def audit_group(
    clean_segment: np.ndarray, draw: Callable[[np.ndarray], np.ndarray]
) -> dict:
    """Label-free/geometry-only W1b' eligibility for one group (no model).

    ``draw`` is the Stage 4 renderer (``lab.draw``); it is used only for the W0
    pixel check and render-clipping fractions.
    """
    clean = _finite_1d(clean_segment, "clean_segment")
    contract = period_contract(clean)
    record = {
        "period_contract": contract,
        "period_applicable": bool(contract["applicable"]),
        "pixel_check_pass": None,
        "seam_quality_pass": None,
        "render_quality_pass": None,
        "primary": False,
        "seam_sensitivity": False,
        "material": None,
        "images": None,
    }
    if not contract["applicable"]:
        return record
    material = build_w1b_prime(
        clean, period=contract["period"], acf_at_period=contract["acf_at_period"]
    )
    images = render_w1b_images(material, clean, draw)
    masked_images = render_w1b_images(material, clean, draw, masked=True)
    pixels = pixel_check(images)
    quality = seam_quality_prime(material, clean)
    clipping = w1b_renderer_clip_fractions(material, clean)
    render_pass = all(v <= RENDER_CLIP_MAX for v in clipping["unmasked"].values())
    record.update(
        {
            "pixel_check": pixels,
            "pixel_check_pass": bool(pixels["pass"]),
            "seam_quality": quality,
            "seam_quality_pass": bool(quality["pass"]),
            "render_clipping_fractions": clipping,
            "render_quality_pass": bool(render_pass),
            # S6-A8 item 1: primary = period contract + pixel check + render condition;
            # seam quality is a covariate, its pass subset is the pre-registered sensitivity.
            "primary": bool(pixels["pass"] and render_pass),
            "seam_sensitivity": bool(pixels["pass"] and render_pass and quality["pass"]),
            "seam_jumps": seam_jump_amounts(material),
            "material": material,
            "images": images,
            "masked_images": masked_images,
        }
    )
    return record


__all__ = [
    "CELL_NAMES",
    "DONOR_BEGIN",
    "DONOR_END",
    "LOCAL_SUPPORT",
    "PIXEL_COLUMNS",
    "SEAM_LEFT",
    "SEAM_RIGHT",
    "W1BP_ZONE",
    "W1bPrimeMaterial",
    "acf_curve",
    "audit_group",
    "balanced_contrast",
    "build_w1b_prime",
    "half_period",
    "local_and_seam_detectors",
    "period_contract",
    "pixel_check",
    "seam_jump_amounts",
    "seam_quality_prime",
]
