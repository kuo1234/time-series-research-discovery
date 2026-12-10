"""Frozen-token feature preparation and overlap stitching for W2-R."""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from w2r_selection import (
    PairSelection,
    cross_sequence_shuffle_selection,
    gather_selected_reference_tokens,
    l2_normalize,
    natural_shuffle_selection,
    pack_selection_cache,
    slice_pair_selection,
    select_reference_pairs,
)
from w2r_model import E_DIM, N_COLS, TOKEN_DIM
from w2r_training import W2RFoldStandardizer

HERE = Path(__file__).resolve().parent
P5_RR_FEATURES_PATH = HERE.parents[2] / "stage5" / "agents" / "S5_P5" / "rr_features.py"
if not P5_RR_FEATURES_PATH.is_file():
    raise FileNotFoundError(f"frozen P5 RR implementation missing: {P5_RR_FEATURES_PATH}")
_SPEC = importlib.util.spec_from_file_location("s6_w2r_p5_rr_features", P5_RR_FEATURES_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load P5 RR module from {P5_RR_FEATURES_PATH}")
_P5_RR = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _P5_RR
_SPEC.loader.exec_module(_P5_RR)

WINDOW = 240
STRIDE = 60
REFERENCE_LIMIT = 400


@dataclass(frozen=True)
class W2RSequenceFeatures:
    sequence: str
    starts: np.ndarray
    query_tokens: np.ndarray  # [n,225,896], PCW whitened and per-patch L2 normed
    reference_tokens: np.ndarray  # [R,225,896], same sequence representation
    reference_starts: np.ndarray
    selection: PairSelection
    e_features: np.ndarray  # [n,15,42], unscaled
    valid_windows: np.ndarray
    pcw_state: tuple[np.ndarray, np.ndarray, np.ndarray]

    def validate(self) -> None:
        n = len(self.starts)
        if self.starts.shape != (n,) or self.query_tokens.shape != (n, 225, TOKEN_DIM):
            raise ValueError("malformed W2-R query token bank")
        if self.reference_tokens.shape != (len(self.reference_starts), 225, TOKEN_DIM):
            raise ValueError("malformed W2-R reference token bank")
        if self.selection.mask.shape != (n, 225, 8):
            raise ValueError("selection cache does not match query window count")
        if self.e_features.shape != (n, N_COLS, E_DIM):
            raise ValueError("W2-R e features must have shape [n,15,42]")
        if self.valid_windows.shape != (n,) or not self.valid_windows.any():
            raise ValueError("W2-R sequence has no valid training/scoring windows")
        if not np.isfinite(self.query_tokens).all() or not np.isfinite(
            self.reference_tokens
        ).all():
            raise ValueError("W2-R token features must be finite")
        if not np.isfinite(self.e_features[self.valid_windows]).all():
            raise ValueError("valid W2-R e features must be finite")
        self.selection.validate(allow_empty_patch=True, allow_empty_query=True)


def reference_pool_indices(n_windows: int, limit: int = REFERENCE_LIMIT) -> np.ndarray:
    if n_windows < 0 or limit < 1:
        raise ValueError("invalid reference pool size")
    if n_windows <= limit:
        return np.arange(n_windows, dtype=np.int64)
    return np.unique(np.linspace(0, n_windows - 1, limit).round().astype(np.int64))


def assemble_e_features(
    rr_features: np.ndarray,
    pcw_k3_grid: np.ndarray,
    pcw_x30_grid: np.ndarray,
) -> np.ndarray:
    """Concatenate P5's 40 RR column summaries with PCW k3/x30 column maxima."""
    rr = np.asarray(rr_features, dtype=np.float32)
    k3 = np.asarray(pcw_k3_grid, dtype=np.float32)
    x30 = np.asarray(pcw_x30_grid, dtype=np.float32)
    if rr.ndim != 3 or rr.shape[1:] != (N_COLS, 40):
        raise ValueError("RR features must have shape [n,15,40]")
    expected = (len(rr), 225)
    if k3.shape != expected or x30.shape != expected:
        raise ValueError("PCW k3/x30 grids must have shape [n,225]")
    k3_columns = k3.reshape(len(rr), 15, 15).max(axis=1)
    x30_columns = x30.reshape(len(rr), 15, 15).max(axis=1)
    result = np.concatenate(
        (rr, k3_columns[..., None], x30_columns[..., None]), axis=-1
    ).astype(np.float32)
    return result


def prepare_sequence_features(
    sequence: str,
    layer12_tokens: np.ndarray,
    starts: Sequence[int],
    sequence_length: int,
    *,
    device: str = "cpu",
) -> W2RSequenceFeatures:
    """Fit sequence-local PCW once, compute P5 RR and W2-R pair selections."""
    tokens = np.asarray(layer12_tokens, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        tokens.ndim != 3
        or tokens.shape[1:] != (225, TOKEN_DIM)
        or len(tokens) != len(start_array)
        or not len(tokens)
        or not np.isfinite(tokens).all()
        or start_array.ndim != 1
        or np.any(np.diff(start_array) < 0)
    ):
        raise ValueError("sequence needs finite [n,225,896] tokens and sorted starts")
    pcw_state = _P5_RR.fit_pcw_transform(tokens)
    pcw = _P5_RR.apply_pcw_transform(tokens, pcw_state)
    rr = _P5_RR.compute_rr_features(
        {"RAW": tokens, "PCW": pcw},
        start_array,
        int(sequence_length),
        device=device,
        batch_windows=2,
    )
    grids = _P5_RR.e21_k3_x30_grids(
        pcw, start_array, device=device, batch_windows=2
    )
    e_features = assemble_e_features(
        rr.features, grids["k3"], grids["x30"]
    )

    pool = reference_pool_indices(len(tokens))
    reference_tokens = l2_normalize(pcw[pool])
    query_tokens = l2_normalize(pcw)
    selection = select_reference_pairs(
        query_tokens,
        reference_tokens,
        start_array[pool],
        start_array,
        device=device,
    )
    valid = rr.valid & selection.mask.reshape(len(tokens), -1).any(axis=1)
    result = W2RSequenceFeatures(
        sequence=str(sequence),
        starts=start_array.astype(np.int32),
        query_tokens=query_tokens,
        reference_tokens=reference_tokens,
        reference_starts=start_array[pool].astype(np.int32),
        selection=selection,
        e_features=e_features,
        valid_windows=valid.astype(bool),
        pcw_state=pcw_state,
    )
    result.validate()
    return result


def selected_pair_batch(
    sequence: W2RSequenceFeatures,
    window_indices: Sequence[int],
    *,
    selection: PairSelection | None = None,
    reference_tokens: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Materialize only a sampled batch; q-r remains computed by the model."""
    source = sequence.selection if selection is None else selection
    indexes = np.asarray(window_indices, dtype=np.int64)
    if indexes.ndim != 1 or not len(indexes) or np.any(indexes < 0) or np.any(
        indexes >= len(sequence.starts)
    ):
        raise ValueError("selected batch indices are empty or outside the sequence")
    source.validate(allow_empty_patch=True, allow_empty_query=True)
    batch_selection = slice_pair_selection(source, indexes)
    reference_bank = (
        sequence.reference_tokens
        if reference_tokens is None
        else np.asarray(reference_tokens, dtype=np.float32)
    )
    ref_tokens = gather_selected_reference_tokens(batch_selection, reference_bank)
    return {
        "query_tokens": sequence.query_tokens[indexes].astype(np.float32, copy=False),
        "reference_tokens": ref_tokens,
        "distances": batch_selection.distances.astype(np.float32, copy=False),
        "delta_t_points": batch_selection.delta_t.astype(np.float32, copy=False),
        "mask": batch_selection.mask,
        "e_features": sequence.e_features[indexes].astype(np.float32, copy=False),
    }


def window_column_targets(
    point_labels: Sequence[int], starts: Sequence[int]
) -> np.ndarray:
    labels = np.asarray(point_labels)
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        labels.ndim != 1
        or not len(labels)
        or not np.isin(labels, (0, 1)).all()
        or start_array.ndim != 1
        or np.any(start_array < 0)
        or np.any(start_array + WINDOW > len(labels))
    ):
        raise ValueError("point labels and starts cannot define 240-point windows")
    windows = np.stack(
        [labels[int(start) : int(start) + WINDOW] for start in start_array]
    ).astype(np.float32)
    return windows.reshape(len(windows), N_COLS, 16).mean(axis=-1, dtype=np.float32)


def stitch_window_probabilities(
    window_probabilities: np.ndarray,
    starts: Sequence[int],
    sequence_length: int,
    valid_windows: Sequence[bool] | None = None,
) -> np.ndarray:
    probabilities = np.asarray(window_probabilities, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    valid = (
        np.ones(len(start_array), dtype=bool)
        if valid_windows is None
        else np.asarray(valid_windows, dtype=bool)
    )
    if (
        probabilities.shape != (len(start_array), WINDOW)
        or valid.shape != (len(start_array),)
        or sequence_length < 1
        or not np.isfinite(probabilities[valid]).all()
        or np.any(probabilities[valid] < 0)
        or np.any(probabilities[valid] > 1)
    ):
        raise ValueError("stitching requires finite [n,240] probabilities and valid mask")
    total = np.zeros(int(sequence_length), dtype=np.float64)
    count = np.zeros(int(sequence_length), dtype=np.int32)
    for index in np.flatnonzero(valid):
        start = int(start_array[index])
        stop = start + WINDOW
        if start < 0 or stop > sequence_length:
            raise ValueError("valid scoring window extends outside the sequence")
        total[start:stop] += probabilities[index]
        count[start:stop] += 1
    if not count.any():
        raise ValueError("no valid query windows to stitch")
    stitched = np.full(int(sequence_length), np.nan, dtype=np.float32)
    covered = count > 0
    stitched[covered] = (total[covered] / count[covered]).astype(np.float32)
    return stitched


def selection_cache_arrays(sequence: W2RSequenceFeatures) -> dict[str, np.ndarray]:
    """Cache only selection indices/distances plus starts needed for time offsets."""
    sequence.validate()
    return {
        **pack_selection_cache(sequence.selection),
        "starts": sequence.starts.astype(np.int32),
        "reference_starts": sequence.reference_starts.astype(np.int32),
        "sequence": np.asarray(sequence.sequence),
    }


def cyclic_sequence_donors(sequence_names: Sequence[str]) -> dict[str, str]:
    """A deterministic sequence-level derangement within a single fold."""
    names = sorted(str(name) for name in sequence_names)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("cross-sequence shuffle requires at least two unique sequences")
    return {name: names[(index + 1) % len(names)] for index, name in enumerate(names)}


def build_selection_interventions(
    feature_by_sequence: dict[str, W2RSequenceFeatures],
    arm: str,
    *,
    sequence_indices: dict[str, int] | None = None,
    donor_by_sequence: dict[str, str] | None = None,
) -> tuple[dict[str, PairSelection], dict[str, np.ndarray], dict[str, dict]]:
    """Freeze C, natural C-shuffle, or same-fold C-xshuffle selection blocks."""
    from w2r_model import ARM_NAMES

    if arm not in ARM_NAMES:
        raise ValueError(f"unknown W2-R arm: {arm}")
    names = sorted(feature_by_sequence)
    if not names:
        raise ValueError("selection intervention needs at least one sequence")
    selection_by_sequence: dict[str, PairSelection] = {}
    reference_bank_by_sequence: dict[str, np.ndarray] = {}
    receipts: dict[str, dict] = {}
    if arm in ("A", "B"):
        return selection_by_sequence, reference_bank_by_sequence, receipts
    if arm in ("C", "C-scalar"):
        for name in names:
            feature = feature_by_sequence[name]
            feature.validate()
            selection_by_sequence[name] = feature.selection
            reference_bank_by_sequence[name] = feature.reference_tokens
            receipts[name] = {"status": "CORRECT_PAIRING"}
        return selection_by_sequence, reference_bank_by_sequence, receipts

    donors = donor_by_sequence or cyclic_sequence_donors(names)
    if set(donors) != set(names) or any(
        donor not in feature_by_sequence or donor == target
        for target, donor in donors.items()
    ):
        raise ValueError("shuffle donors must be a same-fold sequence derangement")
    if len(set(donors.values())) != len(names):
        raise ValueError("shuffle donor map must be one-to-one within the fold")
    if arm == "C-shuffle" and sequence_indices is None:
        raise ValueError(
            "C-shuffle requires frozen P5 sequence indices for preregistered seeds"
        )
    indices = sequence_indices or {name: index for index, name in enumerate(names)}
    if set(indices) != set(names):
        raise ValueError("natural shuffle sequence indices do not match fold sequences")
    if arm == "C-shuffle" and (
        any(int(value) < 0 for value in indices.values())
        or len({int(value) for value in indices.values()}) != len(names)
    ):
        raise ValueError("C-shuffle sequence indices must be unique nonnegative integers")

    for name in names:
        feature = feature_by_sequence[name]
        feature.validate()
        if arm == "C-shuffle":
            selection, receipt = natural_shuffle_selection(
                feature.selection,
                feature.starts,
                feature.valid_windows,
                int(indices[name]),
            )
            if selection is not None:
                selection_by_sequence[name] = selection
                reference_bank_by_sequence[name] = feature.reference_tokens
                receipts[name] = receipt
                continue
            receipt = {**receipt, "fallback_to": "C-xshuffle"}
        else:
            receipt = {"status": "C-XSHUFFLE"}

        donor_name = donors[name]
        donor = feature_by_sequence[donor_name]
        transferred, mapping = cross_sequence_shuffle_selection(
            donor.selection, len(feature.starts)
        )
        selection_by_sequence[name] = transferred
        reference_bank_by_sequence[name] = donor.reference_tokens
        receipts[name] = {
            **receipt,
            "donor_sequence": donor_name,
            "source_window_mapping": mapping.tolist(),
        }
    return selection_by_sequence, reference_bank_by_sequence, receipts


class W2RBatchSource:
    """Fold-local, group-equal sample source with on-demand pair-token gathering."""

    def __init__(
        self,
        feature_by_sequence: dict[str, W2RSequenceFeatures],
        labels_by_sequence: dict[str, Sequence[int]],
        group_by_sequence: dict[str, str],
        arm: str,
        *,
        sequence_indices: dict[str, int] | None = None,
        donor_by_sequence: dict[str, str] | None = None,
        standardizer: W2RFoldStandardizer | None = None,
    ):
        if str(arm) not in ("A", "B", "C", "C-shuffle", "C-xshuffle", "C-scalar"):
            raise ValueError(f"unknown W2-R arm: {arm}")
        if arm != "A" and not isinstance(standardizer, W2RFoldStandardizer):
            raise ValueError("all non-A training arms require the training-fold e scaler")
        if set(feature_by_sequence) != set(labels_by_sequence) or set(
            feature_by_sequence
        ) != set(group_by_sequence):
            raise ValueError("fold features, labels, and group map must match")
        self.features = dict(feature_by_sequence)
        self.arm = str(arm)
        self.groups = {str(key): str(value) for key, value in group_by_sequence.items()}
        self.targets: dict[str, np.ndarray] = {}
        self.e_features: dict[str, np.ndarray] = {}
        self.samples_by_group: dict[str, list[tuple[str, int]]] = {}
        for name in sorted(self.features):
            feature = self.features[name]
            feature.validate()
            labels = np.asarray(labels_by_sequence[name])
            targets = window_column_targets(labels, feature.starts)
            self.targets[name] = targets
            self.e_features[name] = (
                feature.e_features
                if arm == "A"
                else standardizer.transform(
                    feature.e_features, feature.valid_windows
                )
            )
            valid = np.flatnonzero(feature.valid_windows)
            self.samples_by_group.setdefault(self.groups[name], []).extend(
                (name, int(index)) for index in valid
            )
        if not self.samples_by_group or any(
            not samples for samples in self.samples_by_group.values()
        ):
            raise ValueError("every training source group needs valid labeled windows")
        (
            self.selection_by_sequence,
            self.reference_bank_by_sequence,
            self.intervention_receipts,
        ) = build_selection_interventions(
            self.features,
            self.arm,
            sequence_indices=sequence_indices,
            donor_by_sequence=donor_by_sequence,
        )

    def _build_batch(self, samples: Sequence[tuple[str, int]], weights: np.ndarray) -> dict:
        queries = []
        e_values = []
        targets = []
        refs = []
        distances = []
        delta_t = []
        masks = []
        use_pairs = self.arm not in ("A", "B")
        for sequence, window_index in samples:
            feature = self.features[sequence]
            index = int(window_index)
            queries.append(feature.query_tokens[index])
            e_values.append(self.e_features[sequence][index])
            targets.append(self.targets[sequence][index])
            if use_pairs:
                row_selection = slice_pair_selection(
                    self.selection_by_sequence[sequence], [index]
                )
                refs.append(
                    gather_selected_reference_tokens(
                        row_selection,
                        self.reference_bank_by_sequence[sequence],
                    )[0]
                )
                distances.append(row_selection.distances[0])
                delta_t.append(row_selection.delta_t[0])
                masks.append(row_selection.mask[0])
        batch = {
            "query_tokens": np.stack(queries).astype(np.float32, copy=False),
            "e_features": np.stack(e_values).astype(np.float32, copy=False),
            "targets": np.stack(targets).astype(np.float32, copy=False),
            "weights": np.asarray(weights, dtype=np.float32),
        }
        if use_pairs:
            batch.update(
                {
                    "reference_tokens": np.stack(refs).astype(np.float32, copy=False),
                    "distances": np.stack(distances).astype(np.float32, copy=False),
                    "delta_t_points": np.stack(delta_t).astype(
                        np.float32, copy=False
                    ),
                    "mask": np.stack(masks).astype(bool, copy=False),
                }
            )
        return batch

    def batches_for_seed(self, seed: int):
        """Return retry-safe epoch callback with P5's sequential seeded draws."""
        from w2r_training import group_epoch_batches

        seed = int(seed)
        rng = np.random.default_rng(seed)
        last_epoch = -1

        def batches_for_epoch(epoch: int):
            nonlocal rng, last_epoch
            if epoch <= last_epoch:
                rng = np.random.default_rng(seed)
                last_epoch = -1
            if epoch != last_epoch + 1:
                raise ValueError("W2-R epochs must be requested in order from zero")
            last_epoch = epoch
            return group_epoch_batches(
                self.samples_by_group,
                rng,
                self._build_batch,
            )

        return batches_for_epoch


__all__ = [
    "W2RBatchSource",
    "W2RSequenceFeatures",
    "assemble_e_features",
    "build_selection_interventions",
    "cyclic_sequence_donors",
    "prepare_sequence_features",
    "reference_pool_indices",
    "selected_pair_batch",
    "selection_cache_arrays",
    "stitch_window_probabilities",
    "window_column_targets",
]
