"""Shared, dependency-light names for the S6_ALIGN arms."""

ALIGNMENT_ARMS = (
    "C-global",
    "C-aligned",
    "C-misaligned",
    "C-aligned-scalar",
    "C-time-distance",
)

ARM_MATCH_MODE = {
    "C-global": "global_argmax",
    "C-aligned": "aligned",
    "C-misaligned": "misaligned",
    "C-aligned-scalar": "aligned",
    "C-time-distance": "global_argmax",
}
ARM_FEATURE_MODE = {
    "C-global": "full",
    "C-aligned": "full",
    "C-misaligned": "full",
    "C-aligned-scalar": "scalar",
    "C-time-distance": "time_distance",
}

__all__ = ["ALIGNMENT_ARMS", "ARM_FEATURE_MODE", "ARM_MATCH_MODE"]
