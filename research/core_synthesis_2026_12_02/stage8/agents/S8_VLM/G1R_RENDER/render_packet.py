"""Deterministic label-free PNG renderer for frozen Stage 8 packets."""
from __future__ import annotations

from io import BytesIO
import math
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GLOBAL_SIZE = (1024, 512)
LOCAL_SIZE = (512, 256)
BACKGROUND = (250, 250, 250)
GRID = (225, 229, 234)
TRACE = (36, 76, 112)
CANDIDATE_FILL = (255, 224, 214)
CANDIDATE_EDGE = (195, 62, 38)
AXIS = (70, 76, 84)
PLOT_MARGIN = (48, 18, 18, 34)  # left, top, right, bottom


def _pixel_y(value: float, low: float, high: float, top: int, bottom: int) -> int:
    if not math.isfinite(value):
        return (top + bottom) // 2
    if high <= low:
        return (top + bottom) // 2
    fraction = min(1.0, max(0.0, (value - low) / (high - low)))
    return int(round(bottom - fraction * (bottom - top)))


def _pixel_x(index: int, length: int, left: int, right: int) -> int:
    if length <= 1:
        return left
    return int(round(left + index * (right - left) / (length - 1)))


def _normalize_candidate(candidate: Mapping | object) -> dict:
    if isinstance(candidate, Mapping):
        candidate_id = str(candidate["candidate_id"])
        start, end = int(candidate["start"]), int(candidate["end"])
    else:
        candidate_id = str(candidate.candidate_id)
        start, end = int(candidate.start), int(candidate.end)
    if not candidate_id or start < 0 or end <= start:
        raise ValueError("candidate marker has an invalid ID or interval")
    return {"candidate_id": candidate_id, "start": start, "end": end}


def render_chart_png(
    values: Sequence[float],
    candidates: Sequence[Mapping | object],
    *,
    width: int,
    height: int,
    y_range: tuple[float, float] | None = None,
    index_offset: int | None = None,
) -> bytes:
    """Render fixed-size overview/crop PNG bytes without labels or timestamps.

    Each horizontal pixel summarizes the min/max of its source bin. Candidate
    intervals are shaded and annotated by their frozen candidate IDs.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError("chart values must be a nonempty finite vector")
    if width < 128 or height < 96:
        raise ValueError("chart dimensions are too small for the frozen renderer")
    markers = [_normalize_candidate(item) for item in candidates]
    if any(item["end"] > len(data) for item in markers):
        raise ValueError("candidate marker lies outside the rendered data span")

    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    left, top, right_margin, bottom_margin = PLOT_MARGIN
    right = width - right_margin - 1
    bottom = height - bottom_margin - 1
    if right <= left or bottom <= top:
        raise ValueError("chart dimensions leave no plotting area")

    low = float(np.min(data))
    high = float(np.max(data))
    if y_range is not None:
        low, high = y_range
    if high <= low:
        padding = max(abs(low) * 0.05, 1.0)
        low, high = low - padding, high + padding

    for tick in range(5):
        y = top + round(tick * (bottom - top) / 4)
        draw.line((left, y, right, y), fill=GRID, width=1)

    for marker in markers:
        x0 = _pixel_x(marker["start"], len(data), left, right)
        x1 = _pixel_x(
            min(marker["end"] - 1, len(data) - 1), len(data), left, right
        )
        if x1 < x0:
            x1 = x0
        draw.rectangle((x0, top, x1, bottom), fill=CANDIDATE_FILL)
        draw.line((x0, top, x0, bottom), fill=CANDIDATE_EDGE, width=2)
        draw.line((x1, top, x1, bottom), fill=CANDIDATE_EDGE, width=2)
        label_y = max(0, top - 12)
        draw.text((min(max(x0, left), right - 42), label_y), marker["candidate_id"], fill=CANDIDATE_EDGE, font=font)

    plot_width = right - left + 1
    trace_points = []
    for pixel in range(plot_width):
        start = (pixel * len(data)) // plot_width
        end = max(start + 1, ((pixel + 1) * len(data)) // plot_width)
        end = min(end, len(data))
        sample = data[start:end]
        x = left + pixel
        y_min = _pixel_y(float(np.min(sample)), low, high, top, bottom)
        y_max = _pixel_y(float(np.max(sample)), low, high, top, bottom)
        draw.line((x, y_min, x, y_max), fill=TRACE, width=1)
        trace_points.append(
            (x, _pixel_y(float(np.mean(sample)), low, high, top, bottom))
        )
    if len(trace_points) > 1:
        draw.line(trace_points, fill=TRACE, width=1)

    draw.rectangle((left, top, right, bottom), outline=AXIS, width=1)
    if index_offset is not None:
        for i in range(5):
            index = round((len(data) - 1) * i / 4)
            x = _pixel_x(index, len(data), left, right)
            draw.line((x, bottom, x, bottom + 5), fill=AXIS)
            draw.text((x, bottom + 8), str(index_offset + index), anchor="mt", fill=AXIS, font=font)
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=9)
    return buffer.getvalue()


def render_packet_images(
    values: Sequence[float],
    candidates: Sequence[Mapping],
    *,
    segment_start: int,
    segment_end: int,
) -> dict:
    """Return deterministic global/candidate PNG bytes for one packet."""
    data = np.asarray(values, dtype=np.float64)
    if segment_start < 0 or segment_end <= segment_start or segment_end > len(data):
        raise ValueError("packet segment is outside the source sequence")
    segment = data[segment_start:segment_end]
    segment_candidates = []
    for item in candidates:
        start, end = int(item["start"]), int(item["end"])
        if start < segment_start or end > segment_end or end <= start:
            raise ValueError("packet segment does not contain a complete candidate")
        segment_candidates.append(
            {
                "candidate_id": str(item["candidate_id"]),
                "start": start - segment_start,
                "end": end - segment_start,
            }
        )
    global_png = render_chart_png(
        segment,
        segment_candidates,
        width=GLOBAL_SIZE[0],
        height=GLOBAL_SIZE[1],
    )
    crops = {}
    for item in candidates:
        candidate_id = str(item["candidate_id"])
        start, end = int(item["start"]), int(item["end"])
        crop_start = max(0, start - 240)
        crop_end = min(len(data), end + 240)
        crop_values = data[crop_start:crop_end]
        local_candidate = {
            "candidate_id": candidate_id,
            "start": start - crop_start,
            "end": end - crop_start,
        }
        crops[candidate_id] = render_chart_png(
            crop_values,
            [local_candidate],
            width=LOCAL_SIZE[0],
            height=LOCAL_SIZE[1],
        )
    return {"global_chart_png": global_png, "candidate_crop_pngs": crops}

