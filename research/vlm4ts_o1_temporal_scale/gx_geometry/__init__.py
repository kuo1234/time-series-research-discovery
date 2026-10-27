"""CPU-only ViT4TS rendering geometry and time-support primitives.

These utilities create images and map pixel support to source time indices.
They do not score images, load labels, or run a model.
"""

from .geometry import (
    GX_FULL_240,
    GX_PAD_28,
    GX_PARTIAL_120,
    AggregatedTimeScores,
    RenderedWindow,
    TimeProjection,
    WindowMapping,
    aggregate_time_windows,
    project_pixel_scores,
    reduce_score_map,
)
from .renderer import canvas_background, render_window

__all__ = [
    "GX_FULL_240",
    "GX_PAD_28",
    "GX_PARTIAL_120",
    "AggregatedTimeScores",
    "RenderedWindow",
    "TimeProjection",
    "WindowMapping",
    "aggregate_time_windows",
    "canvas_background",
    "project_pixel_scores",
    "reduce_score_map",
    "render_window",
]
