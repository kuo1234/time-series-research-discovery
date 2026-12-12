"""Shared, dependency-light names for the preregistered S6_ALIGN arms."""

ALIGNMENT_ARMS = ("B", "C-full", "C-align", "C-misalign")
NEW_ALIGNMENT_ARMS = ("C-align", "C-misalign")
W2R_REUSED_ARM_MAP = {"B": "B", "C-full": "C"}
W2R_PRIMARY_ARMS = ("C", "C-shuffle")
W2R_REQUIRED_FIT_ARMS = ("B", "C", "C-shuffle")

ARM_MATCH_MODE = {
    "B": "none",
    "C-full": "global_argmax",
    "C-align": "aligned",
    "C-misalign": "misaligned",
}

# All arms retain the W2-R architecture and parameter inventory. B omits the
# pair-set input exactly as W2-R B does; all C arms use full pair features.
ARM_FEATURE_MODE = {
    "B": "summary",
    "C-full": "full",
    "C-align": "full",
    "C-misalign": "full",
}

__all__ = [
    "ALIGNMENT_ARMS",
    "ARM_FEATURE_MODE",
    "ARM_MATCH_MODE",
    "NEW_ALIGNMENT_ARMS",
    "W2R_PRIMARY_ARMS",
    "W2R_REQUIRED_FIT_ARMS",
    "W2R_REUSED_ARM_MAP",
]
