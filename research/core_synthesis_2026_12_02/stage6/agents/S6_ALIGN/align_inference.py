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
    from .alignment import AlignmentCache, AlignmentConfig, build_pair_view
    from .align_contract import ALIGNMENT_ARMS
except ImportError:  # direct script/test invocation from this directory
    from alignment import AlignmentCache, AlignmentConfig, build_pair_view
    from align_contract import ALIGNMENT_ARMS


def predict_alignment_windows(
    model,
    query_tokens: np.ndarray,
    e_features_scaled: np.ndarray,
    selection: PairSelection,
    reference_tokens: np.ndarray,
    query_starts: Sequence[int],
    raw_signal: np.ndarray | None,
    *,
    reference_window_indices: Sequence[int] | None = None,
    config: AlignmentConfig = AlignmentConfig(),
    alignment_cache: AlignmentCache | None = None,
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
    if model.match_mode in ("aligned", "misaligned"):
        if raw_signal is None or not np.isfinite(raw_signal).all():
            raise ValueError("aligned inference requires finite raw signal")

    from w2r_selection import gather_selected_reference_tokens, slice_pair_selection

    target = torch.device(device)
    model = model.to(target).eval()
    probabilities = np.empty((selection.n_queries, 240), dtype=np.float32)
    attention_rows = []
    cache = alignment_cache or AlignmentCache()
    fallback_entries = 0
    valid_entries = 0
    same_patch_entries = 0
    no_control_candidate_entries = 0
    shift_counts: dict[str, int] = {}
    pair_records = []

    with torch.no_grad():
        for qi in range(selection.n_queries):
            row = slice_pair_selection(selection, [qi])
            if model.arm == "B":
                refs = None
                distances = None
                fallback_mask = np.zeros_like(row.mask)
                pair_columns = torch.zeros(
                    (1, 15, 128), dtype=torch.float32, device=target
                )
                attention = None
            elif model.match_mode == "global_argmax":
                refs = gather_selected_reference_tokens(
                    row, reference_tokens, reference_window_indices
                )
                distances = row.distances
                fallback_mask = np.zeros_like(row.mask)
            else:
                view, estimates, diagnostics = build_pair_view(
                    query[qi : qi + 1],
                    reference_tokens,
                    row,
                    [int(starts[qi])],
                    raw_signal,
                    mode=model.match_mode,
                    reference_window_indices=reference_window_indices,
                    config=config,
                    alignment_cache=cache,
                )
                refs = view.reference_tokens
                distances = view.distances
                fallback_mask = view.fallback_mask
                flat_estimates = [
                    estimate
                    for estimate_row in estimates
                    for estimate in estimate_row
                ]
                pair_records.append(
                    {
                        **diagnostics,
                        "estimated_shift_columns": [
                            int(estimate.shift_columns)
                            for estimate in flat_estimates
                        ],
                        "alignment_confidence": [
                            float(estimate.confidence)
                            for estimate in flat_estimates
                        ],
                    }
                )
                for estimate in flat_estimates:
                    key = str(int(estimate.shift_columns))
                    shift_counts[key] = shift_counts.get(key, 0) + 1
            q_tensor = torch.as_tensor(query[qi : qi + 1], device=target)
            e_tensor = torch.as_tensor(e_values[qi : qi + 1], device=target)
            if model.arm != "B":
                ref_tensor = torch.as_tensor(
                    np.asarray(refs, dtype=np.float32), device=target
                )
                distance_tensor = torch.as_tensor(
                    np.asarray(distances, dtype=np.float32), device=target
                )
                delta_t_tensor = torch.as_tensor(
                    row.delta_t, dtype=torch.float32, device=target
                )
                mask_tensor = torch.as_tensor(
                    row.mask, dtype=torch.bool, device=target
                )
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
            if attention is not None:
                attention_rows.append(attention[0].cpu().numpy())
            if model.match_mode in ("aligned", "misaligned"):
                fallback_entries += int(fallback_mask.sum())
                valid_entries += int(row.mask.sum())
                same_patch_entries += int(
                    pair_records[-1]["selected_patch_same_as_global_entries"]
                )
                no_control_candidate_entries += int(
                    pair_records[-1][
                        "fallback_no_control_candidate_entries"
                    ]
                )

    return {
        "arm": model.arm,
        "window_probabilities": probabilities,
        "pair_attention": np.stack(attention_rows) if attention_rows else None,
        "alignment_fallback_entries": fallback_entries,
        "alignment_valid_entries": valid_entries,
        "alignment_no_control_candidate_entries": no_control_candidate_entries,
        "selected_patch_same_as_global_entries": same_patch_entries,
        "selected_patch_same_as_global_fraction": (
            same_patch_entries / valid_entries if valid_entries else 0.0
        ),
        "alignment_shift_column_counts": shift_counts,
        "alignment_fallback_fraction": (
            fallback_entries / valid_entries if valid_entries else 0.0
        ),
        "alignment_batch_receipts": pair_records,
        "metric_or_label_reads": 0,
    }


__all__ = ["predict_alignment_windows"]
