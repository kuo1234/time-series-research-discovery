"""Label/geometry-only checks required before any W2-R fit."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from w2r_selection import K_REFERENCES, WINDOW

PREF_COPY_SLOTS = {
    "A": (),
    "B1": (9,),
    "C5": (1, 5, 9, 13, 17),
    "D5": (1, 5, 9, 13, 17),
    "F5": (8, 9, 10, 11, 12),
    "DF5": (8, 9, 10, 11, 12),
    "F8": tuple(range(7, 15)),
    "E5": (1, 5, 9, 13, 17),
    "A0": (),
}
PREF_REFERENCE_STARTS = np.arange(22, dtype=np.int64) * 60
PREF_QUERY_START = 1500
N1_EVENT_SEED = 20261220
N1_EVENTS_PER_SEQUENCE = 5
N1_RANDOM_REPEATS = 5
NATURAL_REFERENCE_LIMIT = 400
N_W2R_ARMS = 6
W2R_EPOCHS = 10


def event_intervals(labels: Sequence[int]) -> list[tuple[int, int]]:
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) == 0 or not np.isin(values, (0, 1)).all():
        raise ValueError("N1 labels must be a nonempty binary point-label vector")
    positive = values.astype(bool)
    changes = np.diff(np.r_[False, positive, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def uniform_reference_indices(
    n_windows: int, limit: int = NATURAL_REFERENCE_LIMIT
) -> np.ndarray:
    if n_windows < 0 or limit < 1:
        raise ValueError("invalid reference-pool size")
    if n_windows <= limit:
        return np.arange(n_windows, dtype=np.int64)
    return np.unique(np.linspace(0, n_windows - 1, limit).round().astype(np.int64))


@dataclass(frozen=True)
class N1SequenceCount:
    sequence: str
    group: str
    stratum: str
    fold: int
    n_windows: int
    n_events: int
    applicable_events: tuple[dict, ...]


def count_n1_sequence(
    labels: Sequence[int],
    starts: Sequence[int],
    *,
    sequence: str,
    group: str,
    stratum: str,
    fold: int,
) -> N1SequenceCount:
    """Count eligible natural-copy removal events without computing any scores."""
    y = np.asarray(labels)
    starts_array = np.asarray(starts, dtype=np.int64)
    if (
        y.ndim != 1
        or not len(y)
        or not np.isin(y, (0, 1)).all()
        or starts_array.ndim != 1
        or not len(starts_array)
        or np.any(np.diff(starts_array) < 0)
        or starts_array[0] < 0
        or starts_array[-1] + WINDOW > len(y)
    ):
        raise ValueError(f"{sequence}: invalid labels or window starts")
    events = event_intervals(y)
    intervals = [(start, end) for start, end in events]
    ref_starts = starts_array[uniform_reference_indices(len(starts_array))]
    any_event_overlap = np.asarray(
        [
            any(max(int(ref), begin) < min(int(ref) + WINDOW, end) for begin, end in intervals)
            for ref in ref_starts
        ],
        dtype=bool,
    )
    applicable = []
    # The preregistered limit is the earliest five labeled events, not the first
    # five that happen to survive eligibility checks.
    for event_index, (begin, end) in enumerate(events[:N1_EVENTS_PER_SEQUENCE]):
        if not any(i != event_index for i in range(len(events))):
            continue
        other_event_overlap = np.asarray(
            [
                any(
                    other_index != event_index
                    and max(int(ref), other_begin)
                    < min(int(ref) + WINDOW, other_end)
                    for other_index, (other_begin, other_end) in enumerate(intervals)
                )
                for ref in ref_starts
            ],
            dtype=bool,
        )
        covering_query_starts = starts_array[
            (starts_array < end) & (starts_array + WINDOW > begin)
        ]
        if not len(covering_query_starts):
            continue
        legal_union = np.zeros(len(ref_starts), dtype=bool)
        legal_all = np.ones(len(ref_starts), dtype=bool)
        for query_start in covering_query_starts:
            legal = np.abs(ref_starts - int(query_start)) >= WINDOW
            legal_union |= legal
            legal_all &= legal
        event_refs = other_event_overlap & legal_union
        event_ref_count = int(event_refs.sum())
        if event_ref_count < 3:
            continue
        normal_refs = (~any_event_overlap) & legal_all
        random_pool_count = int(normal_refs.sum())
        if random_pool_count < event_ref_count:
            continue
        applicable.append(
            {
                "event_index": int(event_index),
                "event_span": [int(begin), int(end)],
                "covering_query_count": int(len(covering_query_starts)),
                "eligible_event_reference_count": event_ref_count,
                "matched_normal_reference_pool_count": random_pool_count,
                "random_repeats": N1_RANDOM_REPEATS,
                "seed_base": N1_EVENT_SEED,
            }
        )
    return N1SequenceCount(
        sequence=str(sequence),
        group=str(group),
        stratum=str(stratum),
        fold=int(fold),
        n_windows=int(len(starts_array)),
        n_events=len(events),
        applicable_events=tuple(applicable),
    )


def summarize_n1_counts(counts: Sequence[N1SequenceCount]) -> dict:
    rows = list(counts)
    event_rows = [
        (row.group, event)
        for row in rows
        for event in row.applicable_events
    ]
    groups = {group for group, _ in event_rows}
    return {
        "applicable_event_count": len(event_rows),
        "applicable_group_count": len(groups),
        "by_stratum": {
            stratum: {
                "applicable_event_count": sum(
                    row.stratum == stratum for row in rows for _ in row.applicable_events
                ),
                "applicable_group_count": len(
                    {
                        row.group
                        for row in rows
                        if row.stratum == stratum and row.applicable_events
                    }
                ),
            }
            for stratum in ("UCR", "MULTI", "NONUCR")
        },
        "minimum_group_count_for_group_bootstrap": 8,
        "aggregation": (
            "If fewer than 8 applicable groups, report counts only; otherwise "
            "average events within group before group bootstrap."
        ),
        "sequences": [
            {
                "sequence": row.sequence,
                "group": row.group,
                "stratum": row.stratum,
                "fold": row.fold,
                "n_windows": row.n_windows,
                "n_events": row.n_events,
                "applicable_events": list(row.applicable_events),
            }
            for row in rows
        ],
    }


def count_n1_pool(
    index: pd.DataFrame,
    label_loader: Callable[[pd.Series], Sequence[int]],
    starts_loader: Callable[[pd.Series], Sequence[int]] | None = None,
) -> dict:
    """Run label-only N1 eligibility counts over the frozen 511-row pool."""
    required = {"series", "group", "stratum", "fold", "n_windows"}
    if not required.issubset(index.columns):
        raise ValueError(f"P5 pool lacks N1 fields: {sorted(required - set(index.columns))}")
    rows = index.copy()
    rows["series"] = rows.series.astype(str)
    rows["group"] = rows.group.astype(str)
    rows["stratum"] = rows.stratum.astype(str)
    rows["fold"] = rows.fold.astype(int)
    rows["n_windows"] = rows.n_windows.astype(int)
    if rows.series.duplicated().any() or len(rows) != 511 or rows.group.nunique() != 381:
        raise ValueError("N1 preflight requires the frozen 511-sequence/381-group pool")
    if rows.groupby("group").fold.nunique().max() != 1:
        raise ValueError("N1 preflight found a source group crossing outer folds")
    counts = []
    for row in rows.sort_values("series", kind="stable").itertuples(index=False):
        record = pd.Series(row._asdict())
        labels = np.asarray(label_loader(record))
        starts = np.asarray(
            np.arange(int(row.n_windows), dtype=np.int64) * 60
            if starts_loader is None
            else starts_loader(record),
            dtype=np.int64,
        )
        if starts.shape != (int(row.n_windows),):
            raise ValueError(
                f"{row.series}: frozen starts do not match P5 n_windows"
            )
        counts.append(
            count_n1_sequence(
                labels,
                starts,
                sequence=str(row.series),
                group=str(row.group),
                stratum=str(row.stratum),
                fold=int(row.fold),
            )
        )
    return {
        "status": "PASS_N1_LABEL_ONLY_PREFLIGHT",
        "label_or_geometry_only": True,
        "sequence_count": len(counts),
        "group_count": int(rows.group.nunique()),
        **summarize_n1_counts(counts),
    }


def estimate_w2r_cost(
    pool: pd.DataFrame,
    *,
    total_windows: int,
    p5_seconds_per_3020_steps: float = 61.66,
    pair_compute_factor_bounds: tuple[float, float] = (3.0, 15.0),
) -> dict:
    """Heuristic pre-training GPU/storage budget, anchored to frozen P5 receipts."""
    required = {"group", "fold"}
    if not required.issubset(pool.columns):
        raise ValueError(f"cost estimate pool lacks {sorted(required - set(pool.columns))}")
    if (
        len(pool) != 511
        or pool.group.astype(str).nunique() != 381
        or total_windows < 1
        or not np.isfinite(p5_seconds_per_3020_steps)
        or p5_seconds_per_3020_steps <= 0
    ):
        raise ValueError("cost estimate requires frozen P5 pool sizes and positive baseline")
    groups_by_fold = pool.assign(
        group=pool.group.astype(str), fold=pool.fold.astype(int)
    ).groupby("fold").group.nunique()
    if set(groups_by_fold.index.astype(int)) != {1, 2, 3, 4, 5}:
        raise ValueError("cost estimate requires all five frozen folds")
    total_groups = int(pool.group.astype(str).nunique())
    train_groups_by_fold = {
        str(fold): total_groups - int(groups_by_fold.loc[fold])
        for fold in range(1, 6)
    }
    total_optimizer_steps = (
        sum(train_groups_by_fold.values()) * W2R_EPOCHS * N_W2R_ARMS * 3
    )
    reference_steps = 3020
    p5_seconds = (
        total_optimizer_steps / reference_steps * p5_seconds_per_3020_steps
    )
    low_factor, high_factor = map(float, pair_compute_factor_bounds)
    if (
        not np.isfinite([low_factor, high_factor]).all()
        or low_factor <= 0
        or high_factor < low_factor
    ):
        raise ValueError("pair compute factor bounds must be positive and ordered")
    selection_bytes = total_windows * 225 * 8 * 7
    e_feature_bytes = total_windows * 15 * 42 * np.dtype(np.float32).itemsize
    pcw_query_token_bytes = total_windows * 225 * 896 * np.dtype(np.float32).itemsize
    storage = {
        "selection_cache_bytes_compact": int(selection_bytes),
        "e_feature_cache_bytes_float32": int(e_feature_bytes),
        "pcw_query_token_cache_bytes_float32": int(pcw_query_token_bytes),
        "pcw_reference_token_cache_bytes_float32": None,
        "pcw_state_bytes_float32": None,
        "selection_arrays_bytes_expanded_in_memory": int(
            total_windows * 225 * 8 * (4 + 8 + 2 + 4 + 4 + 1)
        ),
        "full_materialized_feature_bytes_float32": None,
    }
    if "n_windows" in pool.columns:
        window_counts = pool.n_windows.astype(int).to_numpy()
        if int(window_counts.sum()) != int(total_windows):
            raise ValueError("cost estimate total_windows disagrees with P5 inventory")
        reference_windows = int(
            np.minimum(window_counts, NATURAL_REFERENCE_LIMIT).sum()
        )
        reference_bytes = (
            reference_windows * 225 * 896 * np.dtype(np.float32).itemsize
        )
        pcw_state_bytes = len(pool) * (
            (225 * 896) + 896 + (896 * 896)
        ) * np.dtype(np.float32).itemsize
        storage.update(
            {
                "pcw_reference_token_cache_bytes_float32": int(reference_bytes),
                "pcw_state_bytes_float32": int(pcw_state_bytes),
                "full_materialized_feature_bytes_float32": int(
                    pcw_query_token_bytes
                    + reference_bytes
                    + e_feature_bytes
                    + pcw_state_bytes
                    + storage["selection_arrays_bytes_expanded_in_memory"]
                ),
            }
        )
        fold_materialized_bytes = {}
        for heldout_fold in range(1, 6):
            training_rows = pool[pool.fold.astype(int) != heldout_fold]
            train_windows = training_rows.n_windows.astype(int).to_numpy()
            train_reference_windows = int(
                np.minimum(train_windows, NATURAL_REFERENCE_LIMIT).sum()
            )
            train_query_bytes = (
                int(train_windows.sum())
                * 225
                * 896
                * np.dtype(np.float32).itemsize
            )
            train_reference_bytes = (
                train_reference_windows
                * 225
                * 896
                * np.dtype(np.float32).itemsize
            )
            train_e_bytes = (
                int(train_windows.sum())
                * 15
                * 42
                * np.dtype(np.float32).itemsize
            )
            train_selection_bytes = (
                int(train_windows.sum()) * 225 * 8 * (4 + 8 + 2 + 4 + 4 + 1)
            )
            train_state_bytes = len(training_rows) * (
                (225 * 896) + 896 + (896 * 896)
            ) * np.dtype(np.float32).itemsize
            fold_materialized_bytes[str(heldout_fold)] = int(
                train_query_bytes
                + train_reference_bytes
                + train_e_bytes
                + train_selection_bytes
                + train_state_bytes
            )
        storage["materialized_training_bytes_by_heldout_fold"] = (
            fold_materialized_bytes
        )
        storage["peak_training_materialization_bytes"] = max(
            fold_materialized_bytes.values()
        )
    return {
        "status": "HEURISTIC_PRETRAINING_ESTIMATE",
        "model_fits": 5 * N_W2R_ARMS * 3,
        "arms": N_W2R_ARMS,
        "seeds": 3,
        "epochs": W2R_EPOCHS,
        "train_groups_by_heldout_fold": train_groups_by_fold,
        "optimizer_steps_total": int(total_optimizer_steps),
        "p5_reference_seconds_per_3020_steps": float(p5_seconds_per_3020_steps),
        "pair_compute_factor_bounds_vs_p5_receipt": [low_factor, high_factor],
        "estimated_training_gpu_hours": [
            p5_seconds * low_factor / 3600.0,
            p5_seconds * high_factor / 3600.0,
        ],
        **storage,
        "total_windows": int(total_windows),
        "storage_note": (
            "The full materialized estimate includes query/reference PCW tokens, "
            "42-D features, PCW states, and expanded in-memory PairSelection arrays; "
            "it excludes Python/runtime overhead. Compact selection storage is "
            "7 bytes/entry. Use disk-backed/mmap features to avoid holding the "
            "full pool resident. Frozen L12 source tokens are pre-existing."
        ),
    }


def pref_geometry_bounds() -> dict:
    """Exact strict-<240 geometry bounds; no tokens or learned outputs are read."""
    legal = PREF_REFERENCE_STARTS[
        np.abs(PREF_REFERENCE_STARTS - PREF_QUERY_START) >= WINDOW
    ]
    if not np.array_equal(legal, PREF_REFERENCE_STARTS):
        raise AssertionError("P-REF query must have all 22 legal reference slots")
    rows = {}
    for condition, slots in PREF_COPY_SLOTS.items():
        copy_starts = PREF_REFERENCE_STARTS[np.asarray(slots, dtype=np.int64)]
        if not len(copy_starts):
            max_copies = 0
        else:
            max_copies = 0
            for start in copy_starts:
                chosen = [int(start)]
                for candidate in copy_starts:
                    if all(abs(int(candidate) - item) >= WINDOW for item in chosen):
                        chosen.append(int(candidate))
                max_copies = max(max_copies, len(chosen))
        # Distances determine which maximal separated set is selected. Geometry
        # gives a hard upper bound, but cannot promise any copy will be retained.
        min_copies = 0
        rows[condition] = {
            "copy_slot_count": int(len(slots)),
            "copy_slots": list(slots),
            "copy_positions_retained_min_geometry": min_copies,
            "copy_positions_retained_max_geometry": int(max_copies),
            "pair_block_valid_count_min_geometry": 4,
            "pair_block_valid_count_max_geometry": 6,
            "pair_block_mask_count_min_geometry": 2,
            "pair_block_mask_count_max_geometry": 4,
            "total_legal_reference_slots": 22,
            "max_separated_reference_positions": 6,
            "selection_dependent_exact_mean_requires_cached_layer12_tokens": True,
        }
    return {
        "status": "PASS_PREF_GEOMETRY_ONLY",
        "dedup_rule": "distance-ordered greedy; reject start differences <240",
        "query_start": PREF_QUERY_START,
        "reference_starts": PREF_REFERENCE_STARTS.tolist(),
        "conditions": rows,
        "note": (
            "These are geometry bounds only. Exact copies-per-block means are "
            "computed from the frozen layer-12 token cache by pref_selection_counts."
        ),
    }


def pref_selection_counts(
    selections_by_condition: dict,
    condition_copy_slots: dict[str, Sequence[int]] | None = None,
    *,
    allow_empty_patch: bool = False,
    allow_empty_query: bool = False,
) -> dict:
    """Count selected copies/padding from each condition's frozen-token selection."""
    slots_by_condition = condition_copy_slots or PREF_COPY_SLOTS
    if set(selections_by_condition) != set(slots_by_condition):
        raise ValueError("P-REF selections must cover the exact condition inventory")
    rows = {}
    for condition, slots in slots_by_condition.items():
        selection = selections_by_condition[condition]
        selection.validate(
            allow_empty_patch=allow_empty_patch,
            allow_empty_query=allow_empty_query,
        )
        if selection.n_queries < 1:
            raise ValueError("P-REF selection counts require at least one query")
        starts = np.asarray(selection.reference_starts, dtype=np.int64)
        mask = np.asarray(selection.mask, dtype=bool)
        if not np.all(
            np.isin(starts[mask], PREF_REFERENCE_STARTS)
        ) or set(starts[mask].ravel().tolist()) - set(
            PREF_REFERENCE_STARTS.tolist()
        ):
            raise ValueError("P-REF selection includes a non-slot reference start")
        copied_starts = set(
            PREF_REFERENCE_STARTS[np.asarray(tuple(slots), dtype=np.int64)].tolist()
        )
        selected_copy = mask & np.isin(starts, np.asarray(sorted(copied_starts), dtype=np.int64))
        per_patch = selected_copy.sum(axis=-1)
        masked = (~mask).sum(axis=-1)
        deduplicated_starts_by_query = [
            sorted(
                int(value)
                for value in np.unique(starts[query_index][selected_copy[query_index]])
            )
            for query_index in range(selection.n_queries)
        ]
        selected_copy_starts = sorted(
            int(value) for value in np.unique(starts[selected_copy])
        )
        deduplicated_counts = [
            len(values) for values in deduplicated_starts_by_query
        ]
        rows[condition] = {
            "mean_copy_positions_per_patch_block": float(per_patch.mean()),
            "mean_masked_slots_per_patch_block": float(masked.mean()),
            "min_copy_positions": int(per_patch.min()),
            "max_copy_positions": int(per_patch.max()),
            "k_references": int(K_REFERENCES),
            "available_copy_slot_count": int(len(copied_starts)),
            "deduplicated_selected_copy_slot_count": len(selected_copy_starts),
            "deduplicated_selected_copy_slots": selected_copy_starts,
            "deduplicated_copy_slot_support_fraction": (
                float(len(selected_copy_starts) / len(copied_starts))
                if copied_starts
                else None
            ),
            "mean_deduplicated_copy_slots_per_query": float(
                np.mean(deduplicated_counts)
            ),
            "min_deduplicated_copy_slots_per_query": int(min(deduplicated_counts)),
            "max_deduplicated_copy_slots_per_query": int(max(deduplicated_counts)),
            "deduplicated_copy_slots_by_query": deduplicated_starts_by_query,
            "query_count": int(mask.shape[0]),
            "patch_count": int(mask.shape[1]),
        }
    return rows


def validate_pref_fold_membership(
    p_ref_group_rows: pd.DataFrame,
    pool_rows: pd.DataFrame,
) -> dict:
    """Check all primary P-REF groups use their unique held-out P5 fold."""
    required_probe = {"group_id", "series_id", "group_status"}
    required_pool = {"series", "group", "fold"}
    if not required_probe.issubset(p_ref_group_rows.columns):
        raise ValueError(f"P-REF table lacks {sorted(required_probe - set(p_ref_group_rows))}")
    if not required_pool.issubset(pool_rows.columns):
        raise ValueError(f"P5 pool lacks {sorted(required_pool - set(pool_rows))}")
    probe = p_ref_group_rows[
        p_ref_group_rows.group_status.eq("PRIMARY_LINEAGE_CLEAN")
    ][["group_id", "series_id"]].drop_duplicates()
    if probe.group_id.nunique() != len(probe) or len(probe) != 16:
        raise ValueError("P-REF primary probe must contain exactly 16 unique groups/series")
    pool = pool_rows.copy()
    pool["series"] = pool.series.astype(str)
    pool["group"] = pool.group.astype(str)
    pool["fold"] = pool.fold.astype(int)
    outputs = []
    for row in probe.itertuples(index=False):
        matches = pool[pool.series.eq(str(row.series_id))]
        if len(matches) != 1 or str(matches.iloc[0].group) != str(row.group_id):
            raise ValueError(
                f"P-REF sequence {row.series_id} is not a unique P5 pool member"
            )
        fold = int(matches.iloc[0].fold)
        if pool.loc[pool.group.eq(str(row.group_id)), "fold"].nunique() != 1:
            raise ValueError(f"P5 group {row.group_id} crosses folds")
        outputs.append(
            {
                "group_id": str(row.group_id),
                "series_id": str(row.series_id),
                "held_out_fold": fold,
                "training_fold_excludes_group": True,
            }
        )
    return {
        "status": "PASS_PREF_FOLD_MEMBERSHIP",
        "group_count": len(outputs),
        "sequence_count": len(outputs),
        "groups": outputs,
        "lineage_note": (
            "The P5 pool already applies the frozen lineage-exclusion manifest; "
            "the outer fold additionally excludes the full source group."
        ),
    }


def load_label_array(path: str | Path) -> np.ndarray:
    target = Path(path)
    if target.suffix == ".npz":
        with np.load(target, allow_pickle=False) as archive:
            for key in ("labels", "label", "y", "Y"):
                if key in archive:
                    values = np.asarray(archive[key])
                    break
            else:
                raise ValueError(f"{target}: no recognized point-label array")
    else:
        values = np.asarray(np.load(target, mmap_mode="r", allow_pickle=False))
    if values.ndim != 1 or not len(values) or not np.isin(values, (0, 1)).all():
        raise ValueError(f"{target}: point labels must be a nonempty binary vector")
    return values.astype(np.uint8, copy=False)


__all__ = [
    "N1SequenceCount",
    "PREF_COPY_SLOTS",
    "N_W2R_ARMS",
    "count_n1_sequence",
    "count_n1_pool",
    "estimate_w2r_cost",
    "event_intervals",
    "load_label_array",
    "pref_geometry_bounds",
    "pref_selection_counts",
    "summarize_n1_counts",
    "uniform_reference_indices",
    "validate_pref_fold_membership",
]
