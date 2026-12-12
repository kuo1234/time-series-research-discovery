"""Seed/fold inference and score stitching; no metric/label reads."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from w2r_data import W2RSequenceFeatures, selected_pair_batch, stitch_window_probabilities
from w2r_model import ARM_NAMES, W2RModel, N_COLS
from w2r_preflight import WINDOW
from w2r_selection import PairSelection, gather_selected_reference_tokens
from w2r_training import W2RFoldStandardizer

INFERENCE_BATCH_SIZE = 32


def predict_selected_windows(
    model: W2RModel,
    query_tokens: np.ndarray,
    e_features_scaled: np.ndarray,
    selection: PairSelection,
    reference_tokens: np.ndarray,
    *,
    reference_window_indices: Sequence[int] | None = None,
    device: str = "cpu",
) -> dict:
    """Score supplied query windows and selected blocks (P-REF/shuffle primitive)."""
    q_np = np.asarray(query_tokens, dtype=np.float32)
    e_np = np.asarray(e_features_scaled, dtype=np.float32)
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    if q_np.shape != (selection.n_queries, 225, 896):
        raise ValueError("query token shape does not match selection block count")
    if e_np.shape != (selection.n_queries, N_COLS, 42):
        raise ValueError("scaled e feature shape does not match query windows")
    if not np.isfinite(q_np).all() or not np.isfinite(e_np).all():
        raise ValueError("query and e inputs must be finite")
    target = torch.device(device)
    model = model.to(target).eval()
    q = torch.as_tensor(q_np, dtype=torch.float32, device=target)
    e = torch.as_tensor(e_np, dtype=torch.float32, device=target)
    with torch.no_grad():
        if model.arm in ("A", "B"):
            pair = q.new_zeros((len(q), N_COLS, 128))
            attention = None
        else:
            pair_tokens = gather_selected_reference_tokens(
                selection, reference_tokens, reference_window_indices
            )
            refs = torch.as_tensor(pair_tokens, dtype=torch.float32, device=target)
            distances = torch.as_tensor(
                selection.distances, dtype=torch.float32, device=target
            )
            delta_t = torch.as_tensor(
                selection.delta_t, dtype=torch.float32, device=target
            )
            mask = torch.as_tensor(selection.mask, dtype=torch.bool, device=target)
            pair, attention_tensor = model.encode_pair(q, refs, distances, delta_t, mask)
            attention = attention_tensor.detach().cpu().numpy()
        probabilities = torch.sigmoid(model(q, e, pair)).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("W2-R selected-window prediction is nonfinite")
    return {
        "window_probabilities": probabilities,
        "pair_attention": attention,
    }


def predict_sequence(
    model: W2RModel,
    sequence: W2RSequenceFeatures,
    scaler: W2RFoldStandardizer,
    *,
    sequence_length: int,
    selection: PairSelection | None = None,
    reference_tokens: np.ndarray | None = None,
    reference_window_indices: Sequence[int] | None = None,
    device: str = "cpu",
    batch_size: int = INFERENCE_BATCH_SIZE,
) -> dict:
    """Score one sequence; seed ensembling is performed by average_seed_probabilities."""
    if model.arm not in ARM_NAMES:
        raise ValueError("model is not a registered W2-R arm")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    chosen = sequence.selection if selection is None else selection
    if model.arm not in ("A", "B"):
        chosen.validate(allow_empty_patch=True, allow_empty_query=True)
        if chosen.n_queries != len(sequence.starts):
            raise ValueError("intervention selection must cover every target window")
    transformed_e = scaler.transform(sequence.e_features, sequence.valid_windows)
    valid_indices = np.flatnonzero(sequence.valid_windows)
    if not len(valid_indices):
        raise ValueError("sequence has no valid inference windows")
    target = torch.device(device)
    model = model.to(target).eval()
    window_probabilities = np.full((len(sequence.starts), WINDOW), np.nan, dtype=np.float32)
    attention_rows = []
    with torch.no_grad():
        for begin in range(0, len(valid_indices), batch_size):
            indexes = valid_indices[begin : begin + batch_size]
            q = torch.as_tensor(
                sequence.query_tokens[indexes], dtype=torch.float32, device=target
            )
            e = torch.as_tensor(transformed_e[indexes], dtype=torch.float32, device=target)
            if model.arm in ("A", "B"):
                pair = q.new_zeros((len(q), N_COLS, 128))
            else:
                fields = selected_pair_batch(
                    sequence,
                    indexes,
                    selection=chosen,
                    reference_tokens=reference_tokens,
                    reference_window_indices=reference_window_indices,
                )
                refs = torch.as_tensor(fields["reference_tokens"], dtype=torch.float32, device=target)
                distances = torch.as_tensor(fields["distances"], dtype=torch.float32, device=target)
                delta_t = torch.as_tensor(fields["delta_t_points"], dtype=torch.float32, device=target)
                mask = torch.as_tensor(fields["mask"], dtype=torch.bool, device=target)
                pair, attention = model.encode_pair(q, refs, distances, delta_t, mask)
                attention_rows.append(attention.cpu().numpy())
            probabilities = torch.sigmoid(model(q, e, pair)).cpu().numpy()
            if not np.isfinite(probabilities).all():
                raise FloatingPointError("W2-R inference produced nonfinite probabilities")
            window_probabilities[indexes] = probabilities
    stitched = stitch_window_probabilities(
        window_probabilities, sequence.starts, sequence_length, sequence.valid_windows
    )
    return {
        "sequence": sequence.sequence,
        "arm": model.arm,
        "point_probabilities": stitched,
        "window_probabilities": window_probabilities,
        "valid_windows": sequence.valid_windows.copy(),
        "pair_attention": (
            np.concatenate(attention_rows, axis=0)
            if attention_rows
            else None
        ),
    }


def average_seed_probabilities(
    seed_outputs: Sequence[dict],
    *,
    expected_seeds: Sequence[int] = (20261208, 20261209, 20261210),
) -> dict:
    """Average point probabilities first and require identical finite coverage."""
    outputs = list(seed_outputs)
    if len(outputs) != len(expected_seeds):
        raise ValueError("W2-R requires exactly three seed predictions")
    scores = [np.asarray(row["point_probabilities"], dtype=np.float32) for row in outputs]
    if not scores or any(value.shape != scores[0].shape for value in scores):
        raise ValueError("seed prediction lengths disagree")
    masks = [np.isfinite(value) for value in scores]
    if any(not np.array_equal(masks[0], mask) for mask in masks[1:]):
        raise ValueError("seed point coverage differs; fail closed")
    common = masks[0]
    if not common.any():
        raise ValueError("no common finite point coverage across seeds")
    if any(not np.isfinite(value[common]).all() for value in scores):
        raise FloatingPointError("seed score array contains nonfinite common points")
    mean = np.full(scores[0].shape, np.nan, dtype=np.float32)
    mean[common] = np.mean(np.stack([value[common] for value in scores]), axis=0).astype(
        np.float32
    )
    return {
        "point_probabilities": mean,
        "finite_mask": common,
        "seed_count": len(outputs),
        "seed_order": [int(seed) for seed in expected_seeds],
        "average_before_metric": True,
    }


__all__ = [
    "average_seed_probabilities",
    "predict_selected_windows",
    "predict_sequence",
]
