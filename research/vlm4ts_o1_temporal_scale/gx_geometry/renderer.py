"""Independent CPU renderer for fixed GX X-axis geometry interventions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import matplotlib

# Select a non-interactive backend before pyplot is imported. No model package
# or image encoder is imported anywhere in this module.
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.transforms import IdentityTransform
from PIL import Image
from io import BytesIO

from .geometry import (
    GX_FULL_240,
    GX_PAD_28,
    GX_PARTIAL_120,
    MODES,
    PLACEMENTS,
    RenderedWindow,
    WINDOW_SIZE,
    make_mapping,
)


_FIXED_RC = {
    "figure.dpi": 100.0,
    "savefig.dpi": 100.0,
    "savefig.bbox": None,
    "savefig.transparent": False,
    "figure.facecolor": "white",
    "figure.edgecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "axes.spines.left": True,
    "axes.spines.right": True,
    "axes.spines.top": True,
    "axes.spines.bottom": True,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False,
    "lines.antialiased": True,
    # Match the pinned source environment's Matplotlib default while fixing it
    # explicitly for reproducible CPU rendering.
    "path.simplify": True,
    "font.family": "DejaVu Sans",
}


def _fixed_render_rc() -> dict:
    """Reset all ambient rc state before applying the GX-pinned parameters."""
    settings = dict(matplotlib.rcParamsDefault)
    settings.update(_FIXED_RC)
    return settings


def canvas_background() -> np.ndarray:
    """Return the common no-signal RGB canvas, including source axes spines.

    All three GX modes use this exact saved background for unobserved columns.
    The outer Matplotlib frame is therefore held constant across renderers.
    """
    buffer = BytesIO()
    with matplotlib.rc_context(_fixed_render_rc()):
        plt.figure(figsize=(2.4, 2.4), dpi=100)
        try:
            plt.ylim((0.0, 1.0))
            plt.xticks([])
            plt.yticks([])
            plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            plt.margins(0, 0)
            # Empty axes do not establish x autoscale limits, so explicitly
            # use the same data limits as FULL: 0..27 at the 240px edges.
            plt.xlim((0.0, 27.0))
            plt.savefig(buffer, format="png", pad_inches=0)
        finally:
            plt.close()
    buffer.seek(0)
    with Image.open(buffer) as rendered:
        result = np.asarray(rendered.convert("RGB"), dtype=np.uint8).copy()
    result.setflags(write=False)
    return result


def _normalized_window(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate a globally normalized, label-free window payload."""
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("window values must be a numeric 28-point vector") from exc
    if result.shape != (WINDOW_SIZE,):
        raise ValueError("GX accepts exactly 28 normalized input values")
    if not np.isfinite(result).all():
        raise ValueError("GX input values must be finite")
    if np.any(result < 0.0) or np.any(result > 1.0):
        raise ValueError("GX input must already use the fixed global [0,1] Y scale")
    return result


def render_window(
    values: Sequence[float] | np.ndarray,
    *,
    mode: Literal["GX-FULL-240", "GX-PAD-28", "GX-PARTIAL-120-CENTER"] = GX_FULL_240,
    placement: Literal["LEFT", "CENTER", "RIGHT"] = "CENTER",
    window_start: int = 0,
) -> RenderedWindow:
    """Draw one fixed 28-point, globally normalized line plot on a 240px canvas.

    Pinned plotting arguments follow upstream ``draw_image``'s effective
    ViT4TS line profile: 240×240 at 100 DPI, line ``-``/1, marker ``*``/0.1,
    black, global ``ylim=(0,1)``, no ticks, no margins, axes flush to canvas.
    FULL retains source x autoscaling from 0..27 to axes edges 0..240. PAD and
    PARTIAL position their vertices at pixel centers in a clipped 28px or 120px
    region; untouched canvas pixels remain white and have no time support.
    """
    if mode not in MODES:
        raise ValueError(f"unsupported GX mode: {mode}")
    if placement not in PLACEMENTS:
        raise ValueError(f"unsupported placement: {placement}")
    series = _normalized_window(values)
    mapping = make_mapping(mode, placement, window_start)

    if mode == GX_FULL_240:
        xlim = (0.0, 27.0)
    else:
        # Figure x pixel = 240 * (x_data - xlim_left) / data_width.
        # Derive limits from the requested first-point center and sample step.
        left_limit = -mapping.first_point_x / mapping.x_pixels_per_sample
        data_span = 240.0 / mapping.x_pixels_per_sample
        xlim = (left_limit, left_limit + data_span)

    buffer = BytesIO()
    with matplotlib.rc_context(_fixed_render_rc()):
        # Keep the same pyplot draw/save path as the pinned renderer. All state
        # is enclosed in rc_context and the figure closes even on save failure.
        plt.figure(figsize=(2.4, 2.4), dpi=100)
        try:
            line, = plt.plot(
                np.arange(WINDOW_SIZE, dtype=np.float64),
                series,
                linestyle="-",
                linewidth=1,
                marker="*",
                markersize=0.1,
                color="black",
            )
            plt.ylim((0.0, 1.0))
            plt.xticks([])
            plt.yticks([])
            plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            plt.margins(0, 0)
            # Set explicit limits after zero margins. This leaves FULL at the
            # pinned source transform and encodes PAD/PARTIAL positions exactly.
            plt.xlim(xlim)

            if mode != GX_FULL_240:
                clip = Rectangle(
                    (mapping.pixel_left, 0.0),
                    mapping.roi_width,
                    240.0,
                    transform=IdentityTransform(),
                    facecolor="none",
                    edgecolor="none",
                )
                line.set_clip_path(clip)
            plt.savefig(buffer, format="png", pad_inches=0)
        finally:
            plt.close()
    buffer.seek(0)
    with Image.open(buffer) as rendered:
        rgb = np.asarray(rendered.convert("RGB"), dtype=np.uint8).copy()
    # Keep the fixed outer axes frame identical while replacing all plot
    # signal outside this mode's time support with the common empty canvas.
    background = canvas_background()
    rgb[:, ~mapping.valid_pixel_columns, :] = background[:, ~mapping.valid_pixel_columns, :]
    return RenderedWindow(rgb, mapping)


__all__ = ["render_window"]
