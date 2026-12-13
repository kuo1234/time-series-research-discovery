"""Analytical S6_ALIGN compute/storage budget relative to W2-R C."""
from __future__ import annotations

try:
    from .alignment import AlignmentConfig
except ImportError:  # direct script/test invocation from this directory
    from alignment import AlignmentConfig

TOKEN_DIM = 896
PAIR_K = 8
PAIR_ENCODER_MACS_PER_PAIR = 2 * TOKEN_DIM * 64 + 138 * 64 + 64


def estimate_arm_cost(bandwidth: int = 1) -> dict:
    """Return operation-count ratios; not a measured training-time receipt.

    Every arm has W2-R's same parameter count, batch shape, 10 epochs, and
    optimizer steps. A bounded match adds per valid pair one similarity dot and
    one weighted-vector accumulation for each candidate in its band. Raw
    correlation is an additional one-time-per-query/reference estimate when
    cached; its wall cost depends on signal channel count and cache hit rate.
    """
    config = AlignmentConfig(bandwidth=bandwidth)
    config.validate()
    candidate_count = 2 * bandwidth + 1
    added_macs_per_pair = 2 * candidate_count * TOKEN_DIM
    encoder_ratio = 1.0 + added_macs_per_pair / PAIR_ENCODER_MACS_PER_PAIR
    return {
        "status": "ANALYTICAL_ESTIMATE_NOT_PROFILED",
        "bandwidth": bandwidth,
        "candidate_positions_per_pair": candidate_count,
        "w2r_pair_encoder_macs_per_pair": PAIR_ENCODER_MACS_PER_PAIR,
        "soft_match_added_macs_per_valid_pair": added_macs_per_pair,
        "pair_encoder_compute_ratio_vs_c": float(encoder_ratio),
        "full_content_model_graph_ratio_vs_c": 1.0,
        "estimated_full_arm_walltime_budget_ratio_vs_c": 1.20,
        "walltime_budget_note": (
            "Conservative planning cap: includes CPU batch materialization, "
            "raw-signal alignment, and bounded LRU misses; it is not a measured "
            "speed claim. Global argmax and time-distance arms add no "
            "soft-match candidate computation; aligned-scalar still prepares "
            "the band distance but uses the scalar-only model graph."
        ),
        "raw_alignment_cache": "per-sequence bounded LRU; labels are not key inputs",
        "reference_count_and_mask_multiplier": 1.0,
    }


__all__ = ["estimate_arm_cost"]
