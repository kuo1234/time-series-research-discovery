"""Small, deterministic operations for the proposed Route A representation.

These functions accept encoder patch features only. They do not load models,
images, or datasets and are intended to make index and scoring contracts
testable on CPU with synthetic arrays.
"""

from __future__ import annotations

import numpy as np


GRID_SIDE = 14
PANEL_ROWS = 7
PANEL_COUNT = 2


def _unit_rows(values: np.ndarray, *, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError(f"{name} contains a zero descriptor")
    return values / norms


def pool_aligned_columns(patch_tokens: np.ndarray) -> np.ndarray:
    """Pool a (196, D) CLS-free ViT grid into (2, 14, D) unit descriptors.

    ViT patch tokens are laid out row-major as a 14 by 14 grid. The two
    vertically stacked time-series panels each occupy seven rows. Averaging
    rows retains each of the 14 horizontal token positions per panel.
    """
    tokens = np.asarray(patch_tokens, dtype=np.float64)
    if tokens.ndim != 2 or tokens.shape[0] != GRID_SIDE * GRID_SIDE or tokens.shape[1] < 1:
        raise ValueError("patch_tokens must have shape (196, D) with D >= 1")
    if not np.isfinite(tokens).all():
        raise ValueError("patch_tokens must contain only finite values")
    grid = tokens.reshape(GRID_SIDE, GRID_SIDE, tokens.shape[-1])
    panels = np.stack(
        [grid[:PANEL_ROWS].mean(axis=0), grid[PANEL_ROWS:].mean(axis=0)],
        axis=0,
    )
    return _unit_rows(panels, name="pooled panel columns")


def _validate_query_references(query: np.ndarray, references: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    query = np.asarray(query, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)
    if query.ndim != 3 or query.shape[:2] != (PANEL_COUNT, GRID_SIDE):
        raise ValueError("query must have shape (2, 14, D)")
    if references.ndim != 4 or references.shape[1:3] != (PANEL_COUNT, GRID_SIDE):
        raise ValueError("references must have shape (R, 2, 14, D)")
    if references.shape[0] < 1 or references.shape[-1] != query.shape[-1]:
        raise ValueError("references need at least one row and the same descriptor width")
    return (
        _unit_rows(query, name="query"),
        _unit_rows(references, name="references"),
    )


def score_paired_columns(query: np.ndarray, references: np.ndarray, *, independent: bool = False) -> float:
    """Return mean cosine distance to normal references at matching columns.

    Shared mode chooses one normal reference row jointly for both panels at
    each column. Independent mode chooses a reference row separately for
    each panel, a control that removes paired co-occurrence while retaining
    column-conditioned marginal comparisons.
    """
    query, references = _validate_query_references(query, references)
    similarities = np.clip(np.einsum("ijd,rijd->rij", query, references), -1.0, 1.0)
    distances = 1.0 - similarities
    # Distances have shape reference, panel, position after summing features.
    if independent:
        return float(distances.min(axis=0).mean())
    paired = distances.mean(axis=1)
    return float(paired.min(axis=0).mean())


def score_marginal_unpositioned(query: np.ndarray, references: np.ndarray) -> float:
    """Shape-only control: independently match descriptors across all columns.

    Flattening the column axis intentionally discards position, so a column
    permutation within a panel leaves this score unchanged.
    """
    query, references = _validate_query_references(query, references)
    # R, panel, reference-column, feature; query panel, column, feature.
    similarities = np.clip(np.einsum("ijd,rikd->rijk", query, references), -1.0, 1.0)
    nearest = (1.0 - similarities.max(axis=(0, 3))).mean()
    return float(nearest)
