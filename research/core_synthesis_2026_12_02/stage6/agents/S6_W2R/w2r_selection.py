"""Stage 6 W2-R pair selection and fixed shuffle interventions.

Selection is deliberately label-free. Inputs are layer-12 tokens after the
sequence-local PCW transform and per-patch L2 normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

WINDOW = 240
K_REFERENCES = 8
PATCH_COUNT = 225
TOKEN_DIM = 896
PAIR_PARITY_ATOL = 2e-3  # P5 §3 float16-grid parity tolerance.
NATURAL_SHUFFLE_SEED = 20261216
PREF_COMMON_ANCHOR_SLOTS = (0, 2, 3, 4, 6, 15, 16, 18, 19, 20, 21)


@dataclass(frozen=True)
class PairSelection:
    """Per-query-patch selected references; -1 indices denote masked padding."""

    reference_indices: np.ndarray  # [query, 225, K], indices in reference bank
    reference_starts: np.ndarray  # [query, 225, K], absolute starts
    patch_indices: np.ndarray  # [query, 225, K], argmax patch in each ref
    distances: np.ndarray  # [query, 225, K], cosine distances
    delta_t: np.ndarray  # [query, 225, K], reference_start - query_start
    mask: np.ndarray  # [query, 225, K], True for real entries

    @property
    def n_queries(self) -> int:
        return int(self.mask.shape[0])

    @property
    def mean_valid_count(self) -> float:
        counts = self.mask.sum(axis=-1)
        if not counts.size:
            raise ValueError("empty PairSelection")
        return float(counts.mean())

    def validate(
        self,
        *,
        allow_empty_patch: bool = False,
        allow_empty_query: bool = False,
    ) -> None:
        shape = self.mask.shape
        if self.mask.dtype != np.bool_ or len(shape) != 3 or shape[1:] != (
            PATCH_COUNT,
            K_REFERENCES,
        ):
            raise ValueError("PairSelection.mask must have shape [Q,225,8]")
        for name, values in (
            ("reference_indices", self.reference_indices),
            ("reference_starts", self.reference_starts),
            ("patch_indices", self.patch_indices),
            ("distances", self.distances),
            ("delta_t", self.delta_t),
        ):
            if values.shape != shape:
                raise ValueError(f"PairSelection.{name} shape mismatch")
        if not np.isfinite(self.distances).all() or not np.isfinite(
            self.delta_t
        ).all():
            raise ValueError("pair distances and time offsets must all be finite")
        if not allow_empty_patch and not self.mask.any(axis=-1).all():
            raise ValueError("every query patch must have at least one selected reference")
        if (
            not allow_empty_query
            and not self.mask.reshape(shape[0], -1).any(axis=1).all()
        ):
            raise ValueError("every query needs at least one valid pair after masking")
        if not np.isfinite(self.distances[self.mask]).all() or not np.isfinite(
            self.delta_t[self.mask]
        ).all():
            raise ValueError("valid pair distances and time offsets must be finite")
        if np.any(self.distances[self.mask] < 0) or np.any(
            self.distances[self.mask] > 1
        ):
            raise ValueError("valid cosine distances must lie in [0,1]")
        if np.any(self.reference_indices[self.mask] < 0) or np.any(
            self.patch_indices[self.mask] < 0
        ):
            raise ValueError("valid pair entries need nonnegative indices")
        if np.any(self.reference_starts[self.mask] < 0):
            raise ValueError("valid pair entries need nonnegative reference starts")
        if np.any(self.reference_indices[~self.mask] != -1) or np.any(
            self.patch_indices[~self.mask] != -1
        ):
            raise ValueError("masked pair entries must use -1 indices")
        if np.any(self.reference_starts[~self.mask] != -1):
            raise ValueError("masked pair entries must use -1 reference starts")
        if np.any(self.distances[~self.mask] != 0) or np.any(
            self.delta_t[~self.mask] != 0
        ):
            raise ValueError("masked pair scalar padding must be exactly zero")


def _finite_tokens(tokens: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (PATCH_COUNT, TOKEN_DIM):
        raise ValueError(f"{name} must have shape [N,225,896], got {values.shape}")
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be nonempty and finite")
    return values


def l2_normalize(tokens: np.ndarray) -> np.ndarray:
    values = _finite_tokens(tokens, "tokens")
    norms = np.linalg.norm(values, axis=-1, keepdims=True).astype(np.float32)
    return (values / np.maximum(norms, np.float32(1e-12))).astype(np.float32)


def best_window_distances(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Return [query, patch, reference] distances and argmax reference patches."""
    query = _finite_tokens(query_tokens, "query_tokens")
    references = _finite_tokens(reference_tokens, "reference_tokens")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    q = l2_normalize(query)
    r = l2_normalize(references)
    distances = np.empty((len(q), PATCH_COUNT, len(r)), dtype=np.float32)
    patch_indices = np.empty_like(distances, dtype=np.int16)
    # Small query batches bound temporary memory for long natural sequences.
    if device == "cpu":
        flat = r.reshape(-1, TOKEN_DIM)
        for qi, q_window in enumerate(q):
            similarities = q_window @ flat.T
            similarities = similarities.reshape(PATCH_COUNT, len(r), PATCH_COUNT)
            argmax = np.argmax(similarities, axis=-1)
            best = np.take_along_axis(similarities, argmax[..., None], axis=-1)[..., 0]
            distances[qi] = np.clip(
                np.float32(0.5) * (np.float32(1.0) - best), 0.0, 1.0
            )
            patch_indices[qi] = argmax.astype(np.int16)
    else:
        import torch
        import torch.nn.functional as F

        target = torch.device("cuda")
        r_tensor = F.normalize(torch.from_numpy(r).to(target), dim=-1)
        flat = r_tensor.reshape(-1, TOKEN_DIM)
        with torch.no_grad():
            for qi in range(len(q)):
                q_tensor = F.normalize(torch.from_numpy(q[qi]).to(target), dim=-1)
                similarities = (q_tensor @ flat.T).view(
                    PATCH_COUNT, len(r), PATCH_COUNT
                )
                best, argmax = similarities.max(dim=-1)
                d = (0.5 * (1.0 - best)).clamp(0.0, 1.0)
                distances[qi] = d.cpu().numpy()
                patch_indices[qi] = argmax.to(torch.int16).cpu().numpy()
    if not np.isfinite(distances).all():
        raise FloatingPointError("best-window distances are nonfinite")
    return distances, patch_indices


def select_reference_pairs(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    reference_starts: Sequence[int],
    query_starts: Sequence[int],
    *,
    min_start_distance: int = WINDOW,
    k: int = K_REFERENCES,
    device: str = "cpu",
) -> PairSelection:
    """Distance-ordered greedy temporal de-duplication with deterministic ties."""
    query = _finite_tokens(query_tokens, "query_tokens")
    references = _finite_tokens(reference_tokens, "reference_tokens")
    starts = np.asarray(reference_starts, dtype=np.int64)
    qstarts = np.asarray(query_starts, dtype=np.int64)
    if len(starts) != len(references) or starts.ndim != 1:
        raise ValueError("reference_starts must match the reference bank")
    if qstarts.shape != (len(query),):
        raise ValueError("query_starts must match the query bank")
    if (
        np.any(starts < 0)
        or np.any(qstarts < 0)
        or len(np.unique(starts)) != len(starts)
    ):
        raise ValueError("window starts must be unique and nonnegative")
    if k != K_REFERENCES or min_start_distance != WINDOW:
        raise ValueError("W2-R fixes K=8 and strict <240-point de-duplication")

    distances, best_patches = best_window_distances(
        query, references, device=device
    )
    shape = (len(query), PATCH_COUNT, k)
    indices_out = np.full(shape, -1, dtype=np.int32)
    starts_out = np.full(shape, -1, dtype=np.int64)
    patches_out = np.full(shape, -1, dtype=np.int16)
    d_out = np.zeros(shape, dtype=np.float32)
    dt_out = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)

    for qi in range(len(query)):
        legal = np.flatnonzero(np.abs(starts - qstarts[qi]) >= min_start_distance)
        if not len(legal):
            continue
        for patch in range(PATCH_COUNT):
            order = legal[
                np.lexsort((starts[legal], distances[qi, patch, legal]))
            ]
            kept: list[int] = []
            kept_starts: list[int] = []
            for ref_i in order:
                ref_start = int(starts[ref_i])
                if all(
                    abs(ref_start - selected_start) >= min_start_distance
                    for selected_start in kept_starts
                ):
                    kept.append(int(ref_i))
                    kept_starts.append(ref_start)
                    if len(kept) == k:
                        break
            count = len(kept)
            if count == 0:
                raise ValueError(f"query {qi}, patch {patch} has no selected references")
            refs = np.asarray(kept, dtype=np.int64)
            indices_out[qi, patch, :count] = refs
            starts_out[qi, patch, :count] = starts[refs]
            patches_out[qi, patch, :count] = best_patches[qi, patch, refs]
            d_out[qi, patch, :count] = distances[qi, patch, refs]
            dt_out[qi, patch, :count] = (
                starts[refs].astype(np.float32) - np.float32(qstarts[qi])
            )
            mask[qi, patch, :count] = True

    result = PairSelection(
        indices_out, starts_out, patches_out, d_out, dt_out, mask
    )
    result.validate(allow_empty_patch=True, allow_empty_query=True)
    return result


def gather_selected_reference_tokens(
    selection: PairSelection,
    reference_tokens: np.ndarray,
    reference_window_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Gather argmax-matched r_j tokens, using exact zeros for masked padding.

    `reference_window_indices` maps the cached selection-bank index to the
    supplied token bank. It lets disk-backed callers keep only one full
    float32 token memmap per sequence instead of duplicating a sampled bank.
    """
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    references = np.asanyarray(reference_tokens)
    if (
        references.ndim != 3
        or references.shape[1:] != (PATCH_COUNT, TOKEN_DIM)
        or references.dtype not in (np.dtype(np.float32), np.dtype(np.float16))
        or not len(references)
    ):
        raise ValueError(
            "reference token bank must be a nonempty float32/float16 [N,225,896] array"
        )
    out = np.zeros(
        (*selection.mask.shape, TOKEN_DIM),
        dtype=np.float32,
    )
    valid = selection.mask
    ref_indices = selection.reference_indices[valid]
    patch_indices = selection.patch_indices[valid]
    if reference_window_indices is None:
        mapped_indices = ref_indices
    else:
        mapping = np.asarray(reference_window_indices, dtype=np.int64)
        if (
            mapping.ndim != 1
            or np.any(mapping < 0)
            or np.any(mapping >= len(references))
            or np.any(ref_indices >= len(mapping))
        ):
            raise IndexError("reference-bank mapping is malformed or out of range")
        mapped_indices = mapping[ref_indices]
    if (
        np.any(mapped_indices >= len(references))
        or np.any(patch_indices >= PATCH_COUNT)
    ):
        raise IndexError("selection references a token outside the supplied bank")
    # Reading sorted unique token rows improves mmap locality and avoids
    # refetching a token when multiple query patches selected the same pair.
    # The inverse map restores the exact frozen [query, patch, rank] ordering.
    flat_rows = mapped_indices * PATCH_COUNT + patch_indices
    unique_rows, inverse = np.unique(flat_rows, return_inverse=True)
    flat_references = references.reshape(-1, TOKEN_DIM)
    unique_tokens = flat_references[unique_rows]
    out[valid] = unique_tokens[inverse]
    if not np.isfinite(out).all():
        raise FloatingPointError("gathered pair tokens are nonfinite")
    return out


def pack_selected_reference_candidates(
    selection: PairSelection,
    reference_tokens: np.ndarray,
    reference_window_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack unique reference rows; leave the final pair gather to the device."""
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    references = np.asanyarray(reference_tokens)
    if (
        references.ndim != 3
        or references.shape[1:] != (PATCH_COUNT, TOKEN_DIM)
        or references.dtype not in (np.dtype(np.float32), np.dtype(np.float16))
        or not len(references)
    ):
        raise ValueError(
            "reference token bank must be a nonempty float32/float16 [N,225,896] array"
        )

    candidate_ids = np.zeros(selection.mask.shape, dtype=np.int32)
    valid = selection.mask
    if not valid.any():
        return np.zeros((1, TOKEN_DIM), dtype=references.dtype), candidate_ids

    ref_indices = selection.reference_indices[valid]
    patch_indices = selection.patch_indices[valid]
    if reference_window_indices is None:
        mapped_indices = ref_indices
    else:
        mapping = np.asarray(reference_window_indices, dtype=np.int64)
        if (
            mapping.ndim != 1
            or np.any(mapping < 0)
            or np.any(mapping >= len(references))
            or np.any(ref_indices >= len(mapping))
        ):
            raise IndexError("reference-bank mapping is malformed or out of range")
        mapped_indices = mapping[ref_indices]
    if (
        np.any(mapped_indices >= len(references))
        or np.any(patch_indices < 0)
        or np.any(patch_indices >= PATCH_COUNT)
    ):
        raise IndexError("selection references a token outside the supplied bank")

    flat_rows = mapped_indices * PATCH_COUNT + patch_indices
    unique_rows, inverse = np.unique(flat_rows, return_inverse=True)
    candidates = np.ascontiguousarray(
        references.reshape(-1, TOKEN_DIM)[unique_rows]
    )
    if not np.isfinite(candidates).all():
        raise FloatingPointError("selected reference candidates are nonfinite")
    candidate_ids[valid] = inverse.astype(np.int32, copy=False)
    return candidates, candidate_ids


def selected_reference_file_offsets(
    selection: PairSelection,
    reference_window_indices: Sequence[int] | None,
    *,
    sequence_window_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map valid pairs to sorted-file coordinates without reading token data."""
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    if int(sequence_window_offset) < 0:
        raise ValueError("sequence_window_offset must be nonnegative")
    query_i, query_patch_i, rank_i = np.nonzero(selection.mask)
    reference_i = selection.reference_indices[
        query_i, query_patch_i, rank_i
    ].astype(np.int64, copy=False)
    reference_patch_i = selection.patch_indices[
        query_i, query_patch_i, rank_i
    ].astype(np.int64, copy=False)
    if reference_window_indices is None:
        mapped_i = reference_i
    else:
        mapping = np.asarray(reference_window_indices, dtype=np.int64)
        if (
            mapping.ndim != 1
            or np.any(mapping < 0)
            or np.any(reference_i < 0)
            or np.any(reference_i >= len(mapping))
        ):
            raise IndexError("reference-bank mapping is malformed or out of range")
        mapped_i = mapping[reference_i]
    if np.any(reference_patch_i < 0) or np.any(reference_patch_i >= PATCH_COUNT):
        raise IndexError("selection references a patch outside the token bank")
    file_rows = (
        (int(sequence_window_offset) + mapped_i) * PATCH_COUNT
        + reference_patch_i
    )
    return (
        query_i.astype(np.int64, copy=False),
        query_patch_i.astype(np.int64, copy=False),
        rank_i.astype(np.int64, copy=False),
        file_rows.astype(np.int64, copy=False),
    )


def slice_pair_selection(
    selection: PairSelection,
    query_indices: Sequence[int],
    *,
    validate_source: bool = True,
) -> PairSelection:
    if validate_source:
        selection.validate(allow_empty_patch=True, allow_empty_query=True)
    indices = np.asarray(query_indices, dtype=np.int64)
    if indices.ndim != 1 or not len(indices) or np.any(indices < 0) or np.any(
        indices >= selection.n_queries
    ):
        raise ValueError("query_indices must be a nonempty valid index vector")
    result = PairSelection(
        selection.reference_indices[indices].copy(),
        selection.reference_starts[indices].copy(),
        selection.patch_indices[indices].copy(),
        selection.distances[indices].copy(),
        selection.delta_t[indices].copy(),
        selection.mask[indices].copy(),
    )
    result.validate(allow_empty_patch=True, allow_empty_query=True)
    return result


def pack_selection_cache(selection: PairSelection) -> dict[str, np.ndarray]:
    """Compact cache contract: selection indices plus float32 distances only."""
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    if np.any(selection.reference_indices[selection.mask] > np.iinfo(np.int16).max):
        raise ValueError("reference bank exceeds compact int16 cache capacity")
    ref_index = selection.reference_indices.astype(np.int16)
    patch_index = np.where(
        selection.mask, selection.patch_indices, np.int16(255)
    ).astype(np.uint8)
    distance = selection.distances.astype(np.float32, copy=True)
    distance[~selection.mask] = 0.0
    return {
        "reference_index": ref_index,
        "argmax_patch_index": patch_index,
        "distance": distance,
    }


def unpack_selection_cache(
    packed: dict[str, np.ndarray],
    reference_starts: Sequence[int],
    query_starts: Sequence[int],
) -> PairSelection:
    required = {"reference_index", "argmax_patch_index", "distance"}
    if set(packed) != required:
        raise ValueError("selection cache must contain only indices and distances")
    ref_index = np.asarray(packed["reference_index"])
    patch_index = np.asarray(packed["argmax_patch_index"])
    distance = np.asarray(packed["distance"])
    if (
        ref_index.dtype != np.int16
        or patch_index.dtype != np.uint8
        or distance.dtype != np.float32
    ):
        raise ValueError("selection cache dtypes must be int16/uint8/float32")
    if ref_index.ndim != 3 or ref_index.shape[1:] != (PATCH_COUNT, K_REFERENCES):
        raise ValueError("packed reference index must have shape [Q,225,8]")
    if patch_index.shape != ref_index.shape or distance.shape != ref_index.shape:
        raise ValueError("packed selection cache arrays disagree in shape")
    starts = np.asarray(reference_starts, dtype=np.int64)
    qstarts = np.asarray(query_starts, dtype=np.int64)
    if starts.ndim != 1 or qstarts.shape != (len(ref_index),):
        raise ValueError("query starts do not match packed selection count")
    mask = ref_index >= 0
    if (
        np.any(ref_index < -1)
        or np.any(patch_index[mask] >= PATCH_COUNT)
        or np.any(patch_index[~mask] != np.uint8(255))
    ):
        raise ValueError("packed selection indices use invalid padding or patch values")
    if np.any(ref_index[mask] >= len(starts)) or np.any(patch_index[mask] >= PATCH_COUNT):
        raise IndexError("packed selection cache points outside reference bank")
    starts_out = np.full(ref_index.shape, -1, dtype=np.int64)
    starts_out[mask] = starts[ref_index[mask]]
    patch_out = np.full(ref_index.shape, -1, dtype=np.int16)
    patch_out[mask] = patch_index[mask].astype(np.int16)
    dt = np.zeros(ref_index.shape, dtype=np.float32)
    for query_index in range(len(qstarts)):
        dt[query_index][mask[query_index]] = (
            starts_out[query_index][mask[query_index]].astype(np.float32)
            - np.float32(qstarts[query_index])
        )
    result = PairSelection(
        ref_index.astype(np.int32),
        starts_out,
        patch_out,
        distance.copy(),
        dt,
        mask,
    )
    result.validate(allow_empty_patch=True, allow_empty_query=True)
    return result


def knn_grid_selection_parity(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    excluded: np.ndarray,
    knn_grid: Callable,
    *,
    atol: float = PAIR_PARITY_ATOL,
    device: str = "cpu",
) -> dict:
    """Compare exact per-reference matching to the registered ``knn_grid``."""
    query = _finite_tokens(query_tokens, "query_tokens")
    references = _finite_tokens(reference_tokens, "reference_tokens")
    exclusion = np.asarray(excluded, dtype=bool)
    if exclusion.shape != (len(query), len(references)):
        raise ValueError("excluded must have shape [query windows, reference windows]")
    actual = best_window_distances(query, references, device=device)[0]
    expected = np.asarray(
        knn_grid(query, references, exclusion, k=1, mode="cross"),
        dtype=np.float32,
    )
    if expected.shape != (len(query), PATCH_COUNT):
        raise ValueError("knn_grid returned an unexpected shape")
    allowed = ~exclusion
    if not allowed.any(axis=1).all():
        raise ValueError("parity fixture contains a query with no legal references")
    minimum = np.min(np.where(allowed[:, None, :], actual, np.inf), axis=-1)
    finite = np.isfinite(minimum) & np.isfinite(expected)
    if not finite.all():
        raise FloatingPointError("selection parity encountered empty/nonfinite matches")
    max_abs = float(np.max(np.abs(minimum - expected)))
    if max_abs > atol:
        raise AssertionError(f"knn_grid parity failed: max |Δ|={max_abs:.7g} > {atol}")
    return {
        "status": "PASS_KNN_GRID_PARITY",
        "device": device,
        "queries": int(len(query)),
        "references": int(len(references)),
        "max_abs_difference": max_abs,
        "atol": float(atol),
    }


def natural_shuffle_permutation(
    valid_windows: Sequence[bool],
    sequence_index: int,
) -> tuple[np.ndarray, dict]:
    """Fixed within-sequence derangement over valid windows, or xshuffle fallback."""
    valid = np.asarray(valid_windows, dtype=bool)
    if valid.ndim != 1:
        raise ValueError("valid_windows must be one-dimensional")
    indices = np.flatnonzero(valid)
    permutation = np.arange(len(valid), dtype=np.int64)
    if len(indices) < 8:
        return permutation, {
            "status": "CROSS_SEQUENCE_FALLBACK",
            "valid_count": int(len(indices)),
            "seed": NATURAL_SHUFFLE_SEED + int(sequence_index),
            "attempts": 0,
            "fallback": "valid-window count < 8",
        }
    rng = np.random.default_rng(NATURAL_SHUFFLE_SEED + int(sequence_index))
    candidate = None
    for attempt in range(1, 1001):
        proposal = rng.permutation(indices)
        if np.all(proposal != indices) and np.all(np.abs(proposal - indices) >= 4):
            candidate = proposal
            break
    fallback = False
    if candidate is None:
        candidate = np.roll(indices, -(len(indices) // 2))
        fallback = True
        if np.any(candidate == indices) or np.any(np.abs(candidate - indices) < 4):
            raise RuntimeError(
                "registered circular-shift fallback cannot meet the ≥4-window constraint"
            )
    permutation[indices] = candidate
    if np.any(permutation[~valid] != np.flatnonzero(~valid)):
        raise AssertionError("invalid windows must remain untouched by natural shuffle")
    return permutation, {
        "status": "WITHIN_SEQUENCE_DERANGEMENT",
        "valid_count": int(len(indices)),
        "seed": NATURAL_SHUFFLE_SEED + int(sequence_index),
        "attempts": 1000 if fallback else attempt,
        "fallback": "circular shift floor(n/2)" if fallback else None,
    }


def natural_shuffle_selection(
    selection: PairSelection,
    query_starts: Sequence[int],
    valid_windows: Sequence[bool],
    sequence_index: int,
) -> tuple[PairSelection | None, dict]:
    """Apply the fixed natural shuffle; ``None`` requests the registered xshuffle fallback."""
    valid = np.asarray(valid_windows, dtype=bool)
    if valid.shape != (selection.n_queries,):
        raise ValueError("valid_windows must match selection query count")
    permutation, receipt = natural_shuffle_permutation(valid, sequence_index)
    if receipt["status"] == "CROSS_SEQUENCE_FALLBACK":
        return None, receipt
    shuffled, masking = shuffle_selection_blocks(
        selection,
        permutation,
        query_starts,
        valid_windows=valid,
    )
    return shuffled, {**receipt, **masking}


def cross_sequence_source_indices(
    target_window_count: int, source_window_count: int
) -> np.ndarray:
    """Fixed W2-R C-xshuffle map i → floor(i·n′/n)."""
    if target_window_count < 1 or source_window_count < 1:
        raise ValueError("C-xshuffle requires nonempty target and source sequences")
    indices = np.floor(
        np.arange(target_window_count, dtype=np.float64)
        * source_window_count
        / target_window_count
    ).astype(np.int64)
    if np.any(indices < 0) or np.any(indices >= source_window_count):
        raise AssertionError("C-xshuffle mapping escaped source window range")
    return indices


def cross_sequence_shuffle_inputs(
    source_selection: PairSelection,
    source_reference_tokens: np.ndarray,
    target_window_count: int,
    *,
    source_reference_window_indices: Sequence[int] | None = None,
) -> tuple[PairSelection, np.ndarray, np.ndarray]:
    """Materialize C-xshuffle's fixed donor blocks without a time-overlap mask."""
    selection, mapping = cross_sequence_shuffle_selection(
        source_selection, target_window_count
    )
    reference_pairs = gather_selected_reference_tokens(
        selection, source_reference_tokens, source_reference_window_indices
    )
    return selection, reference_pairs, mapping


def cross_sequence_shuffle_selection(
    source_selection: PairSelection,
    target_window_count: int,
) -> tuple[PairSelection, np.ndarray]:
    """Map fixed donor selection blocks without materializing token tensors."""
    source_selection.validate(allow_empty_patch=True, allow_empty_query=True)
    mapping = cross_sequence_source_indices(
        target_window_count, source_selection.n_queries
    )
    selection = PairSelection(
        source_selection.reference_indices[mapping].copy(),
        source_selection.reference_starts[mapping].copy(),
        source_selection.patch_indices[mapping].copy(),
        source_selection.distances[mapping].copy(),
        source_selection.delta_t[mapping].copy(),
        source_selection.mask[mapping].copy(),
    )
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    return selection, mapping


def shuffle_selection_blocks(
    selection: PairSelection,
    permutation: Sequence[int],
    query_starts: Sequence[int],
    *,
    min_start_distance: int = WINDOW,
    valid_windows: Sequence[bool] | None = None,
) -> tuple[PairSelection, dict]:
    """Move whole selection blocks, masking moved refs too close to the target query."""
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    permutation = np.asarray(permutation, dtype=np.int64)
    qstarts = np.asarray(query_starts, dtype=np.int64)
    if min_start_distance != WINDOW:
        raise ValueError("W2-R shuffle overlap masking fixes the 240-point boundary")
    if permutation.shape != (selection.n_queries,) or qstarts.shape != permutation.shape:
        raise ValueError("permutation and query_starts must match selection query count")
    valid = (
        np.ones(selection.n_queries, dtype=bool)
        if valid_windows is None
        else np.asarray(valid_windows, dtype=bool)
    )
    if valid.shape != permutation.shape:
        raise ValueError("valid_windows must match the selection query count")
    if not np.array_equal(np.sort(permutation), np.arange(len(permutation))):
        raise ValueError("permutation must be a complete query-index permutation")
    out = PairSelection(
        selection.reference_indices[permutation].copy(),
        selection.reference_starts[permutation].copy(),
        selection.patch_indices[permutation].copy(),
        selection.distances[permutation].copy(),
        selection.delta_t[permutation].copy(),
        selection.mask[permutation].copy(),
    )
    overlap = (
        out.mask
        & (np.abs(out.reference_starts - qstarts[:, None, None]) < min_start_distance)
    )
    out.mask[overlap] = False
    out.reference_indices[overlap] = -1
    out.patch_indices[overlap] = -1
    out.reference_starts[overlap] = -1
    out.distances[overlap] = 0.0
    out.delta_t[overlap] = 0.0
    out.validate(allow_empty_patch=True, allow_empty_query=True)
    count_before = int(selection.mask[valid].sum())
    count_after = int(out.mask[valid].sum())
    return out, {
        "masked_entries": count_before - count_after,
        "masked_fraction": (
            (count_before - count_after) / count_before if count_before else 0.0
        ),
        "valid_entries_before": count_before,
        "valid_entries_after": count_after,
    }


def pref_shuffle_sources(anchor_slots: Sequence[int]) -> dict:
    """P-REF query averaging and A-condition anchor σ cyclic permutation."""
    anchors = tuple(sorted(int(value) for value in anchor_slots))
    if anchors != PREF_COMMON_ANCHOR_SLOTS:
        raise ValueError("P-REF shuffle fixes the preregistered common-anchor slots")
    return {
        "query_sources": anchors,
        "anchor_sources": {
            anchor: anchors[(index + 1) % len(anchors)]
            for index, anchor in enumerate(anchors)
        },
    }


def build_pref_shuffle_interventions(
    anchor_selections: PairSelection,
    anchor_query_starts: Sequence[int],
    *,
    query_start: int = 1500,
    anchor_slots: Sequence[int] = PREF_COMMON_ANCHOR_SLOTS,
) -> dict:
    """Build P-REF's 11 query transfers and cyclic A-condition anchor transfers.

    ``anchor_selections`` must contain the 11 common-anchor rows, ordered by
    slot, computed against that same condition's 22 reference slots.
    """
    anchor_selections.validate(allow_empty_patch=True, allow_empty_query=True)
    anchors = tuple(sorted(int(value) for value in anchor_slots))
    if anchors != PREF_COMMON_ANCHOR_SLOTS:
        raise ValueError("P-REF shuffle fixes the preregistered common-anchor slots")
    starts = np.asarray(anchor_query_starts, dtype=np.int64)
    slot_starts = np.arange(22, dtype=np.int64) * 60
    expected_starts = slot_starts[np.asarray(anchors, dtype=np.int64)]
    if (
        anchor_selections.n_queries != len(anchors)
        or starts.shape != expected_starts.shape
        or not np.array_equal(starts, expected_starts)
        or int(query_start) != 1500
    ):
        raise ValueError("P-REF shuffle requires the 11 fixed common-anchor queries")
    valid_starts = anchor_selections.reference_starts[anchor_selections.mask]
    if not np.isin(valid_starts, slot_starts).all():
        raise ValueError("P-REF anchor selection contains a non-slot reference")
    expected_delta = (
        anchor_selections.reference_starts.astype(np.float32)
        - starts.astype(np.float32)[:, None, None]
    )
    if not np.array_equal(
        anchor_selections.delta_t[anchor_selections.mask],
        expected_delta[anchor_selections.mask],
    ):
        raise ValueError("P-REF anchor selection rows do not match their fixed slots")
    sources = pref_shuffle_sources(anchor_slots)
    row_by_slot = {slot: index for index, slot in enumerate(anchors)}
    query_blocks = {
        anchor: transfer_selection_block(
            anchor_selections,
            row_by_slot[anchor],
            int(query_start),
        )[0]
        for anchor in sources["query_sources"]
    }
    anchor_blocks = {
        anchor: transfer_selection_block(
            anchor_selections,
            row_by_slot[source],
            int(slot_starts[anchor]),
        )[0]
        for anchor, source in sources["anchor_sources"].items()
    }
    return {
        "query_selection_by_anchor": query_blocks,
        "anchor_selection_by_anchor": anchor_blocks,
        "source_receipt": sources,
    }


def transfer_selection_block(
    selection: PairSelection,
    source_query_index: int,
    target_query_start: int,
    *,
    min_start_distance: int = WINDOW,
) -> tuple[PairSelection, dict]:
    """Copy one fixed selection block to a target query and mask overlaps."""
    if min_start_distance != WINDOW:
        raise ValueError("P-REF shuffle overlap masking fixes the 240-point boundary")
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    source = int(source_query_index)
    if not 0 <= source < selection.n_queries:
        raise IndexError("source query index is outside PairSelection")
    block = PairSelection(
        selection.reference_indices[source : source + 1].copy(),
        selection.reference_starts[source : source + 1].copy(),
        selection.patch_indices[source : source + 1].copy(),
        selection.distances[source : source + 1].copy(),
        selection.delta_t[source : source + 1].copy(),
        selection.mask[source : source + 1].copy(),
    )
    starts = np.asarray([int(target_query_start)], dtype=np.int64)
    overlap = block.mask & (
        np.abs(block.reference_starts - starts[:, None, None]) < min_start_distance
    )
    before = int(block.mask.sum())
    block.mask[overlap] = False
    block.reference_indices[overlap] = -1
    block.patch_indices[overlap] = -1
    block.reference_starts[overlap] = -1
    block.distances[overlap] = 0.0
    block.delta_t[overlap] = 0.0
    block.validate(allow_empty_patch=True, allow_empty_query=True)
    after = int(block.mask.sum())
    return block, {
        "masked_entries": before - after,
        "masked_fraction": (before - after) / before if before else 0.0,
        "valid_entries_before": before,
        "valid_entries_after": after,
    }


def shuffle_marginal_diagnostics(
    correct: PairSelection,
    shuffled: PairSelection,
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
) -> dict:
    """Report post-mask d, Δt, mask and cos(q,r) distribution differences."""
    from scipy.stats import ks_2samp

    correct.validate(allow_empty_patch=True, allow_empty_query=True)
    shuffled.validate(allow_empty_patch=True, allow_empty_query=True)
    if correct.mask.shape != shuffled.mask.shape:
        raise ValueError("C and C-shuffle blocks must have identical shapes")
    query = _finite_tokens(query_tokens, "query_tokens")
    references = _finite_tokens(reference_tokens, "reference_tokens")
    if query.shape[0] != correct.n_queries:
        raise ValueError("query token count does not match selection blocks")

    def valid_values(selection: PairSelection, values: np.ndarray) -> np.ndarray:
        result = np.asarray(values)[selection.mask]
        if not len(result) or not np.isfinite(result).all():
            raise ValueError("shuffle diagnostic has an empty/nonfinite valid set")
        return result.astype(np.float64)

    def cos_values(selection: PairSelection) -> np.ndarray:
        query_index, patch_index, rank_index = np.nonzero(selection.mask)
        reference_index = selection.reference_indices[
            query_index, patch_index, rank_index
        ].astype(np.int64, copy=False)
        reference_patch = selection.patch_indices[
            query_index, patch_index, rank_index
        ].astype(np.int64, copy=False)
        if (
            not len(query_index)
            or np.any(reference_index < 0)
            or np.any(reference_index >= len(references))
            or np.any(reference_patch < 0)
            or np.any(reference_patch >= PATCH_COUNT)
        ):
            raise ValueError("selection points outside token reference bank")
        q = query[query_index, patch_index].astype(np.float64, copy=False)
        r = references[reference_index, reference_patch].astype(
            np.float64, copy=False
        )
        numerator = np.einsum("ij,ij->i", q, r, optimize=True)
        denominator = np.maximum(
            np.linalg.norm(q, axis=1) * np.linalg.norm(r, axis=1), 1e-12
        )
        values = numerator / denominator
        if not np.isfinite(values).all():
            raise ValueError("cos(q,r) diagnostic is empty or nonfinite")
        return values

    comparisons = (
        ("distance", correct.distances, shuffled.distances),
        ("delta_t_points", correct.delta_t, shuffled.delta_t),
    )
    summaries = {}
    for name, left, right in comparisons:
        a = valid_values(correct, left)
        b = valid_values(shuffled, right)
        test = ks_2samp(a, b, alternative="two-sided", method="auto")
        summaries[name] = {
            "n_correct": int(len(a)),
            "n_shuffled": int(len(b)),
            "ks_statistic": float(test.statistic),
            "ks_pvalue": float(test.pvalue),
            "mean_correct": float(np.mean(a)),
            "mean_shuffled": float(np.mean(b)),
        }
    mask_a = correct.mask.astype(np.float32).reshape(-1)
    mask_b = shuffled.mask.astype(np.float32).reshape(-1)
    mask_test = ks_2samp(mask_a, mask_b, alternative="two-sided", method="auto")
    summaries["mask"] = {
        "n_correct": int(len(mask_a)),
        "n_shuffled": int(len(mask_b)),
        "ks_statistic": float(mask_test.statistic),
        "ks_pvalue": float(mask_test.pvalue),
        "mean_correct": float(mask_a.mean()),
        "mean_shuffled": float(mask_b.mean()),
    }
    cos_a = cos_values(correct)
    cos_b = cos_values(shuffled)
    cos_test = ks_2samp(cos_a, cos_b, alternative="two-sided", method="auto")
    summaries["cos_q_r"] = {
        "n_correct": int(len(cos_a)),
        "n_shuffled": int(len(cos_b)),
        "ks_statistic": float(cos_test.statistic),
        "ks_pvalue": float(cos_test.pvalue),
        "mean_correct": float(cos_a.mean()),
        "mean_shuffled": float(cos_b.mean()),
    }
    return {
        "status": "PASS_SHUFFLE_MARGINALS_COMPUTED",
        "post_overlap_masking": True,
        "marginals": summaries,
    }


def descriptive_label_agreement(
    permutation: Sequence[int], labels_by_window: Sequence[int]
) -> float:
    permutation = np.asarray(permutation, dtype=np.int64)
    labels = np.asarray(labels_by_window)
    if (
        permutation.ndim != 1
        or permutation.shape != labels.shape
        or not np.isin(permutation, np.arange(len(permutation))).all()
        or not np.array_equal(np.sort(permutation), np.arange(len(permutation)))
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("label agreement requires a full binary label per window")
    return float(np.mean(labels == labels[permutation]))

