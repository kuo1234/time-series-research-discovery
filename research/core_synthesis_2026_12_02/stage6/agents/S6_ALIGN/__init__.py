"""Stage 6 label-free temporal-reference alignment pilot."""

from .alignment import (
    AlignmentCache,
    AlignmentConfig,
    AlignmentEstimate,
    PairFeatureView,
    PairFeatureViews,
    build_pair_view,
    build_pair_views,
    estimate_alignment,
)
from .align_inference import predict_alignment_windows

__all__ = [
    "AlignmentCache",
    "AlignmentConfig",
    "AlignmentEstimate",
    "PairFeatureView",
    "PairFeatureViews",
    "build_pair_view",
    "build_pair_views",
    "estimate_alignment",
    "predict_alignment_windows",
]
