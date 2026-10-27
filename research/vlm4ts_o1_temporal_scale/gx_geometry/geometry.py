"""Explicit pixel support and source-time projection for GX renderings.

Pixel coordinates are expressed as continuous distances from the left canvas
edge. Integer column ``j`` occupies ``[j, j+1)`` and has center ``j + 0.5``.
The 240-pixel canvas is not implicitly treated as 240 observations. Only pixel
centers declared valid by a :class:`WindowMapping` may contribute to a score.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


GX_FULL_240 = "GX-FULL-240"
GX_PAD_28 = "GX-PAD-28"
GX_PARTIAL_120 = "GX-PARTIAL-120-CENTER"
IMAGE_SIZE = 240
WINDOW_SIZE = 28
PLACEMENTS = ("LEFT", "CENTER", "RIGHT")
MODES = (GX_FULL_240, GX_PAD_28, GX_PARTIAL_120)


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.asarray(array).copy()
    result.setflags(write=False)
    return result


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


@dataclass(frozen=True, slots=True)
class WindowMapping:
    """Invertible mapping between one 28-point window and a 240px canvas.

    ``pixel_left``/``pixel_right`` are ROI *edges*, while data points map to
    pixel-center coordinates inside that ROI. The FULL renderer retains the
    pinned Matplotlib autoscale endpoints 0 and 240. PAD/PARTIAL centers begin
    half a pixel inside their ROI, so their boundary columns stay background.
    """

    mode: str
    placement: str
    window_start: int
    pixel_left: float
    pixel_right: float
    first_point_x: float
    x_pixels_per_sample: float
    canvas_width: int = IMAGE_SIZE

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unsupported GX mode: {self.mode}")
        if self.placement not in PLACEMENTS:
            raise ValueError(f"unsupported placement: {self.placement}")
        _integer(self.window_start, "window_start")
        if self.canvas_width != IMAGE_SIZE:
            raise ValueError("GX renderer uses a fixed 240-pixel canvas")
        if not (
            np.isfinite(self.pixel_left)
            and np.isfinite(self.pixel_right)
            and np.isfinite(self.first_point_x)
            and np.isfinite(self.x_pixels_per_sample)
        ):
            raise ValueError("pixel geometry must be finite")
        if not (0 <= self.pixel_left < self.pixel_right <= self.canvas_width):
            raise ValueError("ROI edges must lie inside the 240px canvas")
        if self.x_pixels_per_sample <= 0:
            raise ValueError("x scale must be positive")
        if self.mode == GX_FULL_240 and (
            self.pixel_left != 0.0
            or self.pixel_right != 240.0
            or self.first_point_x != 0.0
            or not np.isclose(self.x_pixels_per_sample, 240.0 / 27.0)
            or self.placement != "CENTER"
        ):
            raise ValueError("FULL-240 mapping differs from pinned source geometry")
        if self.mode == GX_PAD_28 and (
            self.pixel_right - self.pixel_left != 28.0
            or self.pixel_left not in (0.0, 106.0, 212.0)
            or not np.isclose(self.first_point_x, self.pixel_left + 0.5)
            or not np.isclose(self.x_pixels_per_sample, 1.0)
            or self.pixel_left != {"LEFT": 0.0, "CENTER": 106.0, "RIGHT": 212.0}[self.placement]
        ):
            raise ValueError("PAD-28 mapping must retain one source sample per pixel")
        if self.mode == GX_PARTIAL_120 and (
            self.placement != "CENTER"
            or self.pixel_left != 60.0
            or self.pixel_right != 180.0
            or not np.isclose(self.first_point_x, 60.5)
            or not np.isclose(self.x_pixels_per_sample, 119.0 / 27.0)
        ):
            raise ValueError("PARTIAL-120 mapping must use its fixed centered geometry")

    @property
    def roi_width(self) -> float:
        return self.pixel_right - self.pixel_left

    @property
    def window_indices(self) -> np.ndarray:
        return _readonly(np.arange(self.window_start, self.window_start + WINDOW_SIZE, dtype=np.int64))

    @property
    def pixel_centers(self) -> np.ndarray:
        return _readonly(np.arange(self.canvas_width, dtype=np.float64) + 0.5)

    @property
    def valid_pixel_columns(self) -> np.ndarray:
        centers = self.pixel_centers
        return _readonly((centers >= self.pixel_left) & (centers < self.pixel_right))

    @property
    def pixel_to_original_time(self) -> np.ndarray:
        """Source-index coordinate for each pixel center; blank columns are NaN."""
        values = np.full(self.canvas_width, np.nan, dtype=np.float64)
        valid = self.valid_pixel_columns
        values[valid] = (
            (self.pixel_centers[valid] - self.first_point_x)
            / self.x_pixels_per_sample
            + self.window_start
        )
        return _readonly(values)

    @property
    def observed_time_mask(self) -> np.ndarray:
        """The 28 source observations represented in this rendered window."""
        # All three declared renderers draw every input point. The projection
        # method may still mark a score unobserved if supplied support is lost.
        return _readonly(np.ones(WINDOW_SIZE, dtype=bool))

    @property
    def raw_point_x(self) -> np.ndarray:
        return _readonly(
            self.first_point_x
            + self.x_pixels_per_sample * np.arange(WINDOW_SIZE, dtype=np.float64)
        )

    def raw_index_to_pixel(self, original_index: int | float) -> float:
        """Map an absolute source index to its rendered continuous x position."""
        value = float(original_index)
        local = value - self.window_start
        if not np.isfinite(value) or local < 0 or local > WINDOW_SIZE - 1:
            raise ValueError("source index lies outside this 28-point window")
        return float(self.first_point_x + self.x_pixels_per_sample * local)

    def pixel_to_raw_index(self, pixel_center: float) -> float:
        """Map an in-ROI pixel-center coordinate back to an absolute index."""
        value = float(pixel_center)
        if not np.isfinite(value):
            raise ValueError("pixel coordinate must be finite")
        if value < 0 or value >= self.canvas_width:
            raise ValueError("pixel center lies outside the canvas")
        column = min(int(np.floor(value)), self.canvas_width - 1)
        if not self.valid_pixel_columns[column]:
            return float("nan")
        return float((value - self.first_point_x) / self.x_pixels_per_sample + self.window_start)


@dataclass(frozen=True, slots=True)
class TimeProjection:
    values: np.ndarray
    observed_mask: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        mask = np.asarray(self.observed_mask, dtype=bool)
        if values.shape != (WINDOW_SIZE,) or mask.shape != (WINDOW_SIZE,):
            raise ValueError("time projection must have exactly 28 local positions")
        if np.isfinite(values[~mask]).any() or not np.isfinite(values[mask]).all():
            raise ValueError("time projection finite support differs from observed mask")
        object.__setattr__(self, "values", _readonly(values))
        object.__setattr__(self, "observed_mask", _readonly(mask))


@dataclass(frozen=True, slots=True)
class AggregatedTimeScores:
    values: np.ndarray
    observed_mask: np.ndarray
    support_count: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        mask = np.asarray(self.observed_mask, dtype=bool)
        count = np.asarray(self.support_count, dtype=np.int64)
        if values.ndim != 1 or mask.shape != values.shape or count.shape != values.shape:
            raise ValueError("aggregated scores, support, and counts must be aligned vectors")
        if np.isfinite(values[~mask]).any() or not np.isfinite(values[mask]).all():
            raise ValueError("aggregated score finite support differs from observed mask")
        if np.any(count < 0) or not np.array_equal(mask, count > 0):
            raise ValueError("support counts differ from observed mask")
        object.__setattr__(self, "values", _readonly(values))
        object.__setattr__(self, "observed_mask", _readonly(mask))
        object.__setattr__(self, "support_count", _readonly(count))


@dataclass(frozen=True, slots=True)
class RenderedWindow:
    image_rgb: np.ndarray
    mapping: WindowMapping

    def __post_init__(self) -> None:
        image = np.asarray(self.image_rgb)
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or image.dtype != np.uint8:
            raise ValueError("rendered image must be RGB uint8 with shape 240×240×3")
        object.__setattr__(self, "image_rgb", _readonly(image))


def make_mapping(
    mode: str,
    placement: str,
    window_start: int = 0,
) -> WindowMapping:
    """Build analytical geometry; window length/canvas are fixed by protocol."""
    if mode not in MODES:
        raise ValueError(f"unsupported GX mode: {mode}")
    if placement not in PLACEMENTS:
        raise ValueError(f"unsupported placement: {placement}")
    if mode == GX_PARTIAL_120 and placement != "CENTER":
        raise ValueError("PARTIAL-120 has only the CENTER placement")
    start = _integer(window_start, "window_start")
    if mode == GX_FULL_240:
        if placement != "CENTER":
            raise ValueError("FULL-240 has only the CENTER placement")
        # Matplotlib x autoscale with zero margins maps data limits [0,27]
        # to the axes edges [0,240]. Pixel centers therefore lie at 0.5..239.5.
        return WindowMapping(mode, placement, start, 0.0, 240.0, 0.0, 240.0 / 27.0)
    width = 28.0 if mode == GX_PAD_28 else 120.0
    lefts = {"LEFT": 0.0, "CENTER": (240.0 - width) // 2, "RIGHT": 240.0 - width}
    left = float(lefts[placement])
    right = left + width
    point_x = left + 0.5
    step = (width - 1.0) / 27.0
    return WindowMapping(mode, placement, start, left, right, point_x, step)


def _validated_pixels(
    pixel_values: Sequence[float] | np.ndarray,
    valid_pixels: Sequence[bool] | np.ndarray,
    mapping: WindowMapping,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(pixel_values, dtype=np.float64)
    valid = np.asarray(valid_pixels, dtype=bool)
    if values.shape != (IMAGE_SIZE,) or valid.shape != (IMAGE_SIZE,):
        raise ValueError("pixel score and support vectors must both have width 240")
    if np.isinf(values).any():
        raise ValueError("pixel scores cannot contain infinity")
    if np.isfinite(values[~valid]).any() or not np.isfinite(values[valid]).all():
        raise ValueError("pixel score finite support differs from its validity mask")
    if np.any(valid & ~mapping.valid_pixel_columns):
        raise ValueError("score support includes pixels outside the renderer ROI")
    return values, valid


def project_pixel_scores(
    pixel_values: Sequence[float] | np.ndarray,
    valid_pixels: Sequence[bool] | np.ndarray,
    mapping: WindowMapping,
) -> TimeProjection:
    """Project one pixel-column score vector to its original 28 time indices.

    Interpolation only occurs between adjacent valid pixel centers. The FULL
    line's endpoint vertices fall on canvas edges, half a pixel beyond the
    first/last center; there we use the nearest supported edge column. An
    invalid hole never gets bridged, even if both distant sides are valid.
    """
    values, valid = _validated_pixels(pixel_values, valid_pixels, mapping)
    centers = mapping.pixel_centers
    out = np.full(WINDOW_SIZE, np.nan, dtype=np.float64)
    observed = np.zeros(WINDOW_SIZE, dtype=bool)
    target_x = mapping.raw_point_x
    if not np.any(mapping.valid_pixel_columns) or not np.any(valid):
        return TimeProjection(out, observed)

    valid_columns = np.flatnonzero(valid)
    for local, x in enumerate(target_x):
        insertion = int(np.searchsorted(centers[valid_columns], x, side="left"))
        if insertion < len(valid_columns) and centers[valid_columns[insertion]] == x:
            col = int(valid_columns[insertion])
            out[local], observed[local] = values[col], True
            continue

        # The first/last FULL points coincide with canvas edges. A half-pixel
        # one-sided extension is unambiguous only when that edge column is valid.
        if x < centers[valid_columns[0]]:
            col = int(valid_columns[0])
            if centers[col] - x <= 0.5 + 1e-12 and col == int(np.flatnonzero(mapping.valid_pixel_columns)[0]):
                out[local], observed[local] = values[col], True
            continue
        if x > centers[valid_columns[-1]]:
            col = int(valid_columns[-1])
            last_roi = int(np.flatnonzero(mapping.valid_pixel_columns)[-1])
            if x - centers[col] <= 0.5 + 1e-12 and col == last_roi:
                out[local], observed[local] = values[col], True
            continue

        right_pos = int(np.searchsorted(centers[valid_columns], x, side="right"))
        if right_pos == 0 or right_pos >= len(valid_columns):
            continue
        left_col = int(valid_columns[right_pos - 1])
        right_col = int(valid_columns[right_pos])
        if right_col != left_col + 1:
            continue
        weight = (x - centers[left_col]) / (centers[right_col] - centers[left_col])
        if not 0.0 <= weight <= 1.0:
            continue
        out[local] = (1.0 - weight) * values[left_col] + weight * values[right_col]
        observed[local] = True
    return TimeProjection(out, observed)


def aggregate_time_windows(
    windows: Iterable[tuple[WindowMapping, Sequence[float] | np.ndarray, Sequence[bool] | np.ndarray]],
    *,
    output_length: int,
) -> AggregatedTimeScores:
    """Mean overlapping window scores on original indices, preserving support.

    Windows must share one renderer mode and placement so the result has a
    common geometry. Sorting each source-index contribution makes output
    independent of input iteration order. Uncovered points stay NaN.
    """
    length = _integer(output_length, "output_length", minimum=1)
    prepared: list[tuple[int, bytes, bytes, np.ndarray, np.ndarray]] = []
    common_geometry: tuple[str, str] | None = None
    for mapping, raw_values, raw_mask in windows:
        if not isinstance(mapping, WindowMapping):
            raise ValueError("each contribution must carry a WindowMapping")
        geometry = (mapping.mode, mapping.placement)
        if common_geometry is None:
            common_geometry = geometry
        elif common_geometry != geometry:
            raise ValueError("overlapping windows must share one rendering mode and placement")
        values = np.asarray(raw_values, dtype=np.float64)
        mask = np.asarray(raw_mask, dtype=bool)
        if values.shape != (WINDOW_SIZE,) or mask.shape != (WINDOW_SIZE,):
            raise ValueError("each time contribution must contain exactly 28 positions")
        if np.isinf(values).any() or not np.isfinite(values[mask]).all() or np.isfinite(values[~mask]).any():
            raise ValueError("window finite support differs from its observed mask")
        if mapping.window_start + WINDOW_SIZE > length:
            raise ValueError("window exceeds the fixed source-series length")
        prepared.append((mapping.window_start, mask.tobytes(), values.tobytes(), values, mask))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))
    total = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int64)
    for start, _mask_key, _value_key, values, mask in prepared:
        indices = start + np.flatnonzero(mask)
        total[indices] += values[mask]
        count[indices] += 1
    observed = count > 0
    result = np.full(length, np.nan, dtype=np.float64)
    result[observed] = total[observed] / count[observed]
    return AggregatedTimeScores(result, observed, count)


def reduce_score_map(
    score_map: Sequence[Sequence[float]] | np.ndarray,
    valid_pixels: Sequence[bool] | np.ndarray,
    *,
    top_fraction: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-fraction row mean per column; invalid columns never acquire scores.

    A column is scoreable only if every contributing row in that column is
    valid. This avoids letting an unrendered blank background enter top-k.
    """
    scores = np.asarray(score_map, dtype=np.float64)
    valid = np.asarray(valid_pixels, dtype=bool)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] != IMAGE_SIZE:
        raise ValueError("score map must be [positive rows,240]")
    if valid.shape == (IMAGE_SIZE,):
        support = np.broadcast_to(valid[None, :], scores.shape)
    elif valid.shape == scores.shape:
        support = valid
    else:
        raise ValueError("valid pixel support must be width240 or match the score map")
    if np.isinf(scores).any() or not np.isfinite(scores[support]).all():
        raise ValueError("supported score map entries must be finite")
    if np.isfinite(scores[~support]).any():
        raise ValueError("unsupported score map entries must remain unobserved")
    valid_columns = support.all(axis=0)
    output = np.full(IMAGE_SIZE, np.nan, dtype=np.float64)
    try:
        fraction = float(top_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_fraction must be finite and in (0,1]") from exc
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("top_fraction must lie in (0,1]")
    k = max(1, int(np.ceil(scores.shape[0] * fraction)))
    for column in np.flatnonzero(valid_columns):
        output[column] = np.sort(scores[:, column])[-k:].mean()
    return _readonly(output), _readonly(valid_columns)
