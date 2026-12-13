#!/usr/bin/env python3
"""Count P-REF selected copies from existing P5 L12 caches, without inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from w2r_preflight import PREF_COPY_SLOTS, pref_selection_counts
from w2r_selection import (
    PairSelection,
    build_pref_shuffle_interventions,
    l2_normalize,
    select_reference_pairs,
    shuffle_marginal_diagnostics,
)


def _image_key(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).view(np.uint8)).hexdigest()


def _concat_selections(rows: list[PairSelection]) -> PairSelection:
    if not rows:
        raise ValueError("cannot aggregate an empty P-REF selection inventory")
    return PairSelection(
        *(np.concatenate([getattr(row, field) for row in rows], axis=0)
          for field in (
              "reference_indices",
              "reference_starts",
              "patch_indices",
              "distances",
              "delta_t",
              "mask",
          ))
    )


def compute_pref_selection_preflight() -> dict:
    """Render approved P-REF inputs and read only pre-existing L12 cache files.

    This function intentionally never calls ``lab.tokens`` or any encoder. If
    any cache batch is absent or malformed, it fails before computing counts.
    Labels, checkpoints, and score/metric artifacts are not read.
    """
    import p5_probe
    from p5_pref import (
        PREF_LENGTH,
        COMMON_ANCHOR_SLOTS,
        QUERY_START,
        REFERENCE_STARTS,
        apply_pcw_transform,
        clean_pcw_state,
        render_clean_pcw_fit_windows,
        render_pref_arm,
        transform_pref_tokens,
    )

    selected, inventory = p5_probe._load_probe_groups()
    primary = selected[
        selected.lineage_status.eq("PRIMARY_LINEAGE_CLEAN")
    ].sort_values("group", kind="stable")
    if len(primary) != 16 or primary.group.nunique() != 16:
        raise ValueError("P-REF requires the frozen 16-group primary inventory")

    condition_selections: dict[str, list[PairSelection]] = {
        condition: [] for condition in PREF_COPY_SLOTS
    }
    exact_selections: dict[str, list[PairSelection]] = {
        arm: [] for arm in ("C5", "D5", "F5", "DF5", "F8")
    }
    shuffle_query_selections: dict[str, list[PairSelection]] = {
        condition: [] for condition in PREF_COPY_SLOTS
    }
    shuffled_a_anchor_selections: list[PairSelection] = []
    token_cache_hits = 0
    cache_batches = 0
    unique_image_count = 0
    per_group: dict[str, dict] = {}

    for row in primary.itertuples(index=False):
        signal = p5_probe._data_only(str(row.name))
        if len(signal) < PREF_LENGTH:
            raise ValueError(f"{row.name}: P-REF signal is shorter than {PREF_LENGTH}")

        clean_images, _ = render_clean_pcw_fit_windows(signal, p5_probe.lab.draw)
        rendered = {}
        images_by_key: dict[str, np.ndarray] = {}

        def add_image(image: np.ndarray) -> None:
            image = np.asarray(image)
            images_by_key.setdefault(_image_key(image), image)

        for image in clean_images:
            add_image(image)
        for shape in ("spike", "level", "frequency"):
            for arm in p5_probe.PREF_ARMS:
                modes = (
                    ("perturbed",)
                    if arm not in p5_probe.COPY_MODES["exact"]
                    else ("perturbed", "exact")
                )
                for mode in modes:
                    item = render_pref_arm(
                        signal,
                        arm=arm,
                        query_shape=shape,
                        group_index=int(row.group_index),
                        draw=p5_probe.lab.draw,
                        copy_mode=mode,
                    )
                    rendered[(shape, arm, mode)] = item
                    add_image(item.query_image)
                    for image in item.reference_images:
                        add_image(image)

        ordered_keys = sorted(images_by_key)
        token_by_key: dict[str, np.ndarray] = {}
        cache_paths = []
        for begin in range(0, len(ordered_keys), 64):
            keys = ordered_keys[begin : begin + 64]
            batch = np.ascontiguousarray(
                np.stack([images_by_key[key] for key in keys])
            )
            digest = p5_probe.lab._sha(batch)[:24]
            cache_path = p5_probe.lab.CACHE / f"tok_{digest}_12.npz"
            cache_paths.append((cache_path, keys))

        missing = [str(path) for path, _ in cache_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "P-REF preflight is cache-only; missing L12 cache batches: "
                + ", ".join(missing[:5])
            )

        # Read verified cache batches directly. Never invoke the encoder.
        for cache_path, keys in cache_paths:
            with np.load(cache_path, allow_pickle=False) as archive:
                if "L12" not in archive:
                    raise ValueError(f"{cache_path}: missing L12 array")
                tokens = np.asarray(archive["L12"])
            if (
                tokens.dtype != np.float16
                or tokens.shape != (len(keys), 225, 896)
                or not np.isfinite(tokens).all()
            ):
                raise ValueError(f"{cache_path}: malformed frozen L12 cache")
            for key, value in zip(keys, tokens):
                token_by_key[key] = value.astype(np.float32)
        token_cache_hits += len(cache_paths)
        cache_batches += len(cache_paths)
        unique_image_count += len(ordered_keys)

        clean_tokens = np.stack(
            [token_by_key[_image_key(image)] for image in clean_images]
        ).astype(np.float32)
        pcw_state = clean_pcw_state(clean_tokens)

        def selection_for(arm: str, mode: str) -> PairSelection:
            item = rendered[("spike", arm, mode)]
            query_raw = token_by_key[_image_key(item.query_image)][None, ...]
            references_raw = np.stack(
                [token_by_key[_image_key(image)] for image in item.reference_images]
            ).astype(np.float32)
            transformed = transform_pref_tokens(
                query_raw, references_raw, pcw_state
            )
            query, references = transformed["PCW"]
            return select_reference_pairs(
                l2_normalize(query),
                l2_normalize(references),
                REFERENCE_STARTS,
                [QUERY_START],
                device="cpu",
            )

        for condition in PREF_COPY_SLOTS:
            condition_selections[condition].append(
                selection_for(condition, "perturbed")
            )
        for arm in exact_selections:
            exact_selections[arm].append(selection_for(arm, "exact"))

        current_shuffle_query = {}
        current_shuffle_marginals = {}
        anchor_rows = []
        current_anchor_marginals = None
        for condition in PREF_COPY_SLOTS:
            item = rendered[("spike", condition, "perturbed")]
            reference_raw = np.stack(
                [token_by_key[_image_key(image)] for image in item.reference_images]
            ).astype(np.float32)
            reference_pcw = apply_pcw_transform(reference_raw, pcw_state)
            anchor_queries = l2_normalize(
                reference_pcw[np.asarray(COMMON_ANCHOR_SLOTS, dtype=np.int64)]
            )
            normalized_references = l2_normalize(reference_pcw)
            anchor_selection = select_reference_pairs(
                anchor_queries,
                normalized_references,
                REFERENCE_STARTS,
                REFERENCE_STARTS[
                    np.asarray(COMMON_ANCHOR_SLOTS, dtype=np.int64)
                ],
                device="cpu",
            )
            interventions = build_pref_shuffle_interventions(
                anchor_selection,
                REFERENCE_STARTS[
                    np.asarray(COMMON_ANCHOR_SLOTS, dtype=np.int64)
                ],
            )
            query_blocks = interventions["query_selection_by_anchor"]
            current_shuffle_query[condition] = _concat_selections(
                [query_blocks[anchor] for anchor in COMMON_ANCHOR_SLOTS]
            )
            shuffle_query_selections[condition].append(
                current_shuffle_query[condition]
            )
            correct_repeated = _concat_selections(
                [condition_selections[condition][-1]]
                * len(COMMON_ANCHOR_SLOTS)
            )
            query_raw = token_by_key[_image_key(item.query_image)][None, ...]
            query_pcw = l2_normalize(
                apply_pcw_transform(query_raw, pcw_state)
            )
            current_shuffle_marginals[condition] = shuffle_marginal_diagnostics(
                correct_repeated,
                current_shuffle_query[condition],
                np.repeat(query_pcw, len(COMMON_ANCHOR_SLOTS), axis=0),
                normalized_references,
            )
            if condition == "A":
                correct_anchor_rows = [
                    PairSelection(
                        anchor_selection.reference_indices[index : index + 1].copy(),
                        anchor_selection.reference_starts[index : index + 1].copy(),
                        anchor_selection.patch_indices[index : index + 1].copy(),
                        anchor_selection.distances[index : index + 1].copy(),
                        anchor_selection.delta_t[index : index + 1].copy(),
                        anchor_selection.mask[index : index + 1].copy(),
                    )
                    for index in range(len(COMMON_ANCHOR_SLOTS))
                ]
                anchor_rows = [
                    interventions["anchor_selection_by_anchor"][anchor]
                    for anchor in COMMON_ANCHOR_SLOTS
                ]
                current_anchor_marginals = shuffle_marginal_diagnostics(
                    _concat_selections(correct_anchor_rows),
                    _concat_selections(anchor_rows),
                    l2_normalize(
                        reference_pcw[
                            np.asarray(COMMON_ANCHOR_SLOTS, dtype=np.int64)
                        ]
                    ),
                    normalized_references,
                )
                shuffled_a_anchor_selections.append(
                    _concat_selections(anchor_rows)
                )

        per_group[str(row.group)] = {
            "series": str(row.name),
            "group_index": int(row.group_index),
            "unique_rendered_images": len(ordered_keys),
            "cache_batches": len(cache_paths),
            "perturbed": pref_selection_counts(
                {
                    condition: condition_selections[condition][-1]
                    for condition in PREF_COPY_SLOTS
                }
            ),
            "exact": pref_selection_counts(
                {
                    **{
                        condition: condition_selections[condition][-1]
                        for condition in ("A", "B1", "E5", "A0")
                    },
                    **{
                        arm: exact_selections[arm][-1]
                        for arm in exact_selections
                    },
                },
                condition_copy_slots=PREF_COPY_SLOTS,
            ),
            "c_shuffle_query_blocks": pref_selection_counts(
                {condition: current_shuffle_query[condition] for condition in PREF_COPY_SLOTS},
                allow_empty_patch=True,
                allow_empty_query=True,
            ),
            "c_shuffle_marginals": current_shuffle_marginals,
            "a_condition_shuffled_anchor_blocks": pref_selection_counts(
                {"A": _concat_selections(anchor_rows)},
                condition_copy_slots={"A": ()},
                allow_empty_patch=True,
                allow_empty_query=True,
            )["A"],
            "a_condition_shuffled_anchor_marginals": current_anchor_marginals,
        }

    perturbed_total = pref_selection_counts(
        {
            condition: _concat_selections(condition_selections[condition])
            for condition in PREF_COPY_SLOTS
        }
    )
    exact_slots = {
        **{condition: PREF_COPY_SLOTS[condition] for condition in ("A", "B1", "E5", "A0")},
        **{arm: PREF_COPY_SLOTS[arm] for arm in exact_selections},
    }
    exact_total = pref_selection_counts(
        {
            **{
                condition: _concat_selections(condition_selections[condition])
                for condition in ("A", "B1", "E5", "A0")
            },
            **{
                arm: _concat_selections(exact_selections[arm])
                for arm in exact_selections
            },
        },
        condition_copy_slots=exact_slots,
    )
    c_shuffle_query_total = pref_selection_counts(
        {
            condition: _concat_selections(shuffle_query_selections[condition])
            for condition in PREF_COPY_SLOTS
        },
        allow_empty_patch=True,
        allow_empty_query=True,
    )
    a_anchor_total = pref_selection_counts(
        {"A": _concat_selections(shuffled_a_anchor_selections)},
        condition_copy_slots={"A": ()},
        allow_empty_patch=True,
        allow_empty_query=True,
    )["A"]
    return {
        "status": "PASS_PREF_SELECTION_COUNTS_CACHE_ONLY",
        "label_or_metric_reads": False,
        "encoder_invocations": 0,
        "selection_device": "cpu",
        "selected_inventory": {
            "groups": int(primary.group.nunique()),
            "sequences": int(len(primary)),
            "source_receipt": inventory,
        },
        "cache": {
            "directory": str(p5_probe.lab.CACHE),
            "existing_l12_batches_read": token_cache_hits,
            "cache_batches_required": cache_batches,
            "unique_rendered_images": unique_image_count,
            "all_batches_present_before_read": True,
        },
        "perturbed_copy_mode": perturbed_total,
        "exact_copy_mode_supplement": exact_total,
        "p_ref_c_shuffle": {
            "query_selection_counts": c_shuffle_query_total,
            "a_condition_cyclic_anchor_selection_counts": a_anchor_total,
            "post_masking_diagnostics_by_group": {
                group: receipt["c_shuffle_marginals"]
                for group, receipt in per_group.items()
            },
            "a_condition_anchor_diagnostics_by_group": {
                group: receipt["a_condition_shuffled_anchor_marginals"]
                for group, receipt in per_group.items()
            },
            "diagnostic_fields": ["distance", "delta_t_points", "mask", "cos_q_r"],
            "score_dependent_unreliable_flag": (
                "PREF_SHUFFLE_UNRELIABLE is determined after model scores by "
                "the registered >0.25 z masking-amount difference."
            ),
        },
        "per_group": per_group,
        "selection_contract": (
            "clean-fit PCW; whitened and L2-normalized query/reference tokens; "
            "greedy distance order; lower reference start breaks ties; "
            "strict <240 start-distance de-duplication; K=8"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compute_pref_selection_preflight()
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
