"""Metric-free inference for an S6_ALIGN arm."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
if str(W2R_DIR) not in sys.path:
    sys.path.insert(0, str(W2R_DIR))

from w2r_selection import PairSelection  # noqa: E402

try:
    from .alignment import AlignmentCache, AlignmentConfig, build_pair_views
    from .align_contract import ALIGNMENT_ARMS
except ImportError:  # direct script/test invocation from this directory
    from alignment import AlignmentCache, AlignmentConfig, build_pair_views
    from align_contract import ALIGNMENT_ARMS


def predict_alignment_windows(
    model,
    query_tokens: np.ndarray,
    e_features_scaled: np.ndarray,
    selection: PairSelection,
    reference_tokens: np.ndarray,
    query_starts: Sequence[int],
    raw_signal: np.ndarray,
    *,
    reference_window_indices: Sequence[int] | None = None,
    config: AlignmentConfig = AlignmentConfig(),
    device: str = "cpu",
) -> dict:
    """Return window probabilities and fallback receipts; never reads labels.

    One query is materialized at a time to keep the temporary global/aligned/
    misaligned views bounded. This function deliberately stops before metric
    calculation or sequence-level evaluation.
    """
    import torch

    if getattr(model, "arm", None) not in ALIGNMENT_ARMS:
        raise ValueError("model must be a registered S6_ALIGN arm")
    config.validate()
    query = np.asarray(query_tokens, dtype=np.float32)
    e_values = np.asarray(e_features_scaled, dtype=np.float32)
    starts = np.asarray(query_starts, dtype=np.int64)
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    if query.shape != (selection.n_queries, 225, 896):
        raise ValueError("query_tokens must have shape [Q,225,896]")
    if e_values.shape != (selection.n_queries, 15, 42):
        raise ValueError("e_features_scaled must have shape [Q,15,42]")
    if starts.shape != (selection.n_queries,):
        raise ValueError("query_starts must match selection rows")
    if not np.isfinite(query).all() or not np.isfinite(e_values).all():
        raise ValueError("inference query/e inputs must be finite")
    if not np.isfinite(raw_signal).all():
        raise ValueError("inference raw signal must be finite")

    from w2r_selection import gather_selected_reference_tokens, slice_pair_selection

    target = torch.device(device)
    model = model.to(target).eval()
    probabilities = np.empty((selection.n_queries, 240), dtype=np.float32)
    attention_rows = []
    cache = AlignmentCache()
    fallback_entries = 0
    valid_entries = 0
    pair_records = []

    with torch.no_grad():
        for qi in range(selection.n_queries):
            row = slice_pair_selection(selection, [qi])
            if model.match_mode == "global_argmax":
                refs = gather_selected_reference_tokens(
                    row, reference_tokens, reference_window_indices
                )
                distances = row.distances
                fallback_mask = np.zeros_like(row.mask)
            else:
                views = build_pair_views(
                    query[qi : qi + 1],
                    reference_tokens,
                    row,
                    [int(starts[qi])],
                    raw_signal,
                    reference_window_indices=reference_window_indices,
                    config=config,
                    alignment_cache=cache,
                )
                view = (
                    views.aligned
                    if model.match_mode == "aligned"
                    else views.misaligned
                )
                refs = view.reference_tokens
                distances = view.distances
                fallback_mask = view.fallback_mask
                pair_records.append(views.diagnostics)
            q_tensor = torch.as_tensor(query[qi : qi + 1], device=target)
            e_tensor = torch.as_tensor(e_values[qi : qi + 1], device=target)
            ref_tensor = torch.as_tensor(
                np.asarray(refs, dtype=np.float32), device=target
            )
            distance_tensor = torch.as_tensor(
                np.asarray(distances, dtype=np.float32), device=target
            )
            delta_t_tensor = torch.as_tensor(row.delta_t, dtype=torch.float32, device=target)
            mask_tensor = torch.as_tensor(row.mask, dtype=torch.bool, device=target)
            pair_columns, attention = model.encode_pair(
                q_tensor,
                ref_tensor,
                distance_tensor,
                delta_t_tensor,
                mask_tensor,
            )
            logits = model(q_tensor, e_tensor, pair_columns)
            probability = torch.sigmoid(logits)[0].cpu().numpy()
            if not np.isfinite(probability).all():
                raise FloatingPointError("S6_ALIGN inference produced nonfinite probabilities")
            probabilities[qi] = probability
            attention_rows.append(attention[0].cpu().numpy())
            fallback_entries += int(fallback_mask.sum())
            valid_entries += int(row.mask.sum())

    return {
        "arm": model.arm,
        "window_probabilities": probabilities,
        "pair_attention": np.stack(attention_rows),
        "alignment_fallback_entries": fallback_entries,
        "alignment_valid_entries": valid_entries,
        "alignment_fallback_fraction": (
            fallback_entries / valid_entries if valid_entries else 0.0
        ),
        "alignment_batch_receipts": pair_records,
        "metric_or_label_reads": 0,
    }


__all__ = ["predict_alignment_windows"]
