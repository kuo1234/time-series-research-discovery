"""Shared, dependency-light names for the preregistered S6_ALIGN arms."""

ALIGNMENT_ARMS = ("B", "C-full", "C-align", "C-misalign")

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

__all__ = ["ALIGNMENT_ARMS", "ARM_FEATURE_MODE", "ARM_MATCH_MODE"]
