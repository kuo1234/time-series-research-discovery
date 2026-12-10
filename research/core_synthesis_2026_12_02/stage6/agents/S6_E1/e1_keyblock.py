"""Key-block diagnostic (S6-A6 item 3, S6-A7 item 1, S6-A8 items 2-4), one procedure
for every backbone (CLIP, random ViT seed 20261213, DINOv1).

Per backbone, pipeline contract (PCW fitted on the backbone's own clean 22 windows;
anchors on [105,135); eps_M over all groups, S6-A2), for every W1a target:

* footprint F = pixel columns changed between the Q0 and Q1 renderings (oracle).
* conditions (all 12 layers):
    ``KB_TARGET``  primary: only queries in the scored columns 6-8 are blocked from F
                   (indirect, multi-hop paths stay open);
    ``KB_S2_ALL``  sanity check only: every non-F query is blocked from F, so the scored
                   columns cannot depend on F and Delta_Q is 0 by construction.
* keys: F itself ("spike") and K = 8 random column sets of the same size, disjoint from F
  and from the scored columns, seed 20261216 ("control sets"; S6-A8 item 2).
* two versions (S6-A8 item 4), identical encoding, different scoring inputs:
    ``query_only``  masked queries, unmasked references (Q/R independence design);
    ``symmetric``   every image of the target (queries and references) is encoded under
                    the same mask (descriptive Delta_R check).
  PCW state is the unblocked clean-reference state in both versions.
* readings: Delta_Q, Delta_R, I, DF-R1 under none / spike / control sets, the
  specific reduction (spike reduction - mean control reduction) with the K per-set
  reductions, their min/max and bootstrap CIs.

Oracle mechanism diagnostic, not a deployable method.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from e1_analysis import (
    KB_ESTIMANDS,
    W1A_ESTIMANDS,
    key_block_version_report,
    summarize_rows,
    w1a_estimand_rows,
)
from e1_scoring import clean_reference_keys, group_anchors, score_w1a_group
from e1_variants import (
    KB_CONDITIONS,
    KB_CONTROL_SEED,
    KB_CONTROL_SETS,
    TARGET_COLUMNS,
    mask_for_key_columns,
    raster_diff_columns,
    random_control_column_sets,
)
from s6_analysis import fit_method_scale_floor
from s6_scoring import compare_pcw_states, fit_pcw_state, state_sha256

DEFAULT_CONDITIONS = ("KB_TARGET", "KB_S2_ALL")
SANITY_CONDITIONS = ("KB_S2_ALL",)  # spike keys only, no control sets
ZERO_TOLERANCE = 1e-6  # raw-score scale (anchor IQRs are ~0.04-0.06)


def _log_ledger(ledger: Path | None, backbone: str, purpose: str, images: np.ndarray, seconds: float):
    if ledger is None:
        return
    digest = hashlib.sha256(np.ascontiguousarray(images).view(np.uint8)).hexdigest()[:16]
    record = {
        "agent": "S6_E1",
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": f"{purpose} [{backbone}]",
        "model": backbone,
        "n_forward": int(len(images)),
        "gpu_seconds": round(float(seconds), 6),
        "device": "cuda",
        "inputs_sha256": digest,
        "status": "ok",
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _timed_encode(backbone, images, *, batch_size, blocked, purpose, ledger, device) -> np.ndarray:
    import torch

    cuda = str(device).startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    tokens = backbone.encode(images, batch_size=batch_size, blocked=blocked)
    if cuda:
        torch.cuda.synchronize()
    _log_ledger(ledger, backbone.name, purpose, images, time.perf_counter() - started)
    return tokens


def _distinct(named: Mapping[str, np.ndarray]) -> tuple[list[str], np.ndarray, dict[str, int]]:
    digests, unique = {}, {}
    for key, image in named.items():
        image = np.asarray(image)
        digest = hashlib.sha256(np.ascontiguousarray(image).view(np.uint8)).hexdigest()
        digests[key] = digest
        unique.setdefault(digest, image)
    order = list(unique)
    index = {d: i for i, d in enumerate(order)}
    return order, np.stack([unique[d] for d in order]), {k: index[d] for k, d in digests.items()}


def _encode_distinct(named, backbone, *, blocked_columns=None, condition=None, **kwargs) -> dict:
    """Encode the distinct images of ``named``; with ``blocked_columns`` every image gets
    the same key-block mask for ``condition``."""
    _order, images, lookup = _distinct(named)
    blocked = None
    if blocked_columns is not None:
        blocked = mask_for_key_columns([blocked_columns] * len(images), condition)
    tokens = _timed_encode(backbone, images, blocked=blocked, **kwargs).reshape(len(images), 225, -1)
    return {key: tokens[lookup[key]] for key in named}


def _footprints(named: Mapping, arm_keys: Mapping) -> dict[str, np.ndarray]:
    """Pixel columns changed between the Q0 and Q1 renderings, per target."""
    out = {}
    for target in ("normal", "weak"):
        q0 = named[arm_keys[target]["A"]["query"]]
        q1 = named[arm_keys[target]["C"]["query"]]
        columns = raster_diff_columns(q0, q1)
        if not len(columns):
            raise ValueError(f"{target}: empty spike footprint")
        if set(int(c) for c in columns) & set(TARGET_COLUMNS):
            raise ValueError(f"{target}: spike footprint {columns.tolist()} overlaps scored columns")
        out[target] = columns
    return out


def run_key_block_study(
    groups,
    images_by_group: Mapping[str, tuple],
    backbone,
    *,
    readout: Callable,
    device: str,
    batch_size: int = 8,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    n_control_sets: int = KB_CONTROL_SETS,
    control_seed: int = KB_CONTROL_SEED,
    ledger: Path | None = None,
    replicates: int = 10_000,
    expected_groups: int | None = 40,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Full key-block study for one backbone.  ``images_by_group[group_id]`` is
    ``(named_images, arm_keys, info, eligible)`` from ``e1_scoring.prepare_group_images``."""
    for condition in conditions:
        if condition not in KB_CONDITIONS:
            raise ValueError(f"unknown key-block condition {condition!r}")
    common = {"batch_size": batch_size, "ledger": ledger, "device": device}

    # ------------------------------------------------------------ pass 1: anchors / eps_M
    anchors, states = {}, {}
    for group in groups:
        named, arm_keys, _info, _eligible = images_by_group[group.group_id]
        ref_keys = clean_reference_keys(arm_keys)
        tokens = _timed_encode(
            backbone,
            np.stack([named[k] for k in ref_keys]),
            blocked=None,
            purpose=f"E1 key-block clean anchors {group.group_id}",
            **common,
        ).reshape(len(ref_keys), 225, -1)
        state = fit_pcw_state(tokens)
        states[group.group_id] = (state, state_sha256(state))
        anchors[group.group_id] = group_anchors(tokens, state, readout, device=device)
    calibration = fit_method_scale_floor(
        anchors, method=f"{backbone.name}|keyblock", expected_groups=expected_groups
    )
    log(f"[{backbone.name}] anchors done")

    # ------------------------------------------------------------ pass 2
    none_records: list = []
    versions = ("query_only", "symmetric")
    # (condition, version) -> {"spike": records, "controls": [records per set]}
    store = {
        (c, v): {"spike": [], "controls": [[] for _ in range(n_control_sets)]}
        for c in conditions
        for v in versions
    }
    sanity = {c: [] for c in conditions if c in SANITY_CONDITIONS}
    invalid: dict[str, str] = {}
    footprints_log: dict[str, dict] = {}
    for group in groups:
        named, arm_keys, info, _eligible = images_by_group[group.group_id]
        w1a_named = {k: v for k, v in named.items() if k.startswith("w1a/")}
        token_map = _encode_distinct(
            w1a_named, backbone, purpose=f"E1 key-block W1a images {group.group_id}", **common
        )
        state, _hash = states[group.group_id]
        ref_keys = clean_reference_keys(arm_keys)
        refit = fit_pcw_state(np.stack([token_map[k] for k in ref_keys]))
        if not compare_pcw_states(state, refit)["pass"]:
            raise AssertionError(f"{backbone.name}/{group.group_id}: PCW state drift")
        score_args = dict(
            arm_keys=arm_keys,
            state=state,
            calibration=calibration,
            group_id=group.group_id,
            clean=group.clean,
            w1a_q1_clipping=info["w1a_q1_clipping"],
            readout=readout,
            device=device,
        )
        records, _ = score_w1a_group(token_map=token_map, **score_args)
        none_records.extend(records)
        if not conditions:
            continue
        try:
            footprint = _footprints(named, arm_keys)
            control_sets = {
                t: random_control_column_sets(
                    footprint[t], group_id=group.group_id, n_sets=n_control_sets, seed=control_seed
                )
                for t in ("normal", "weak")
            }
        except ValueError as error:
            invalid[group.group_id] = str(error)
            continue
        footprints_log[group.group_id] = {
            t: {
                "spike_columns": footprint[t].tolist(),
                "control_sets": [c.tolist() for c in control_sets[t]],
            }
            for t in footprint
        }
        for condition in conditions:
            labels = [("spike", None)]
            if condition not in SANITY_CONDITIONS:
                labels += [("control", k) for k in range(n_control_sets)]
            for label, k in labels:
                masked_maps, query_override = {}, {}
                for target in ("normal", "weak"):
                    columns = footprint[target] if k is None else control_sets[target][k]
                    target_named = {
                        key: v for key, v in w1a_named.items() if key.startswith(f"w1a/{target}/")
                    }
                    tag = "spike" if k is None else f"control{k}"
                    masked_maps[target] = _encode_distinct(
                        target_named,
                        backbone,
                        blocked_columns=columns,
                        condition=condition,
                        purpose=f"E1 key-block {condition}/{tag} {target} {group.group_id}",
                        **common,
                    )
                    for level, arm in ((0, "A"), (1, "C")):
                        query_override[(target, level)] = masked_maps[target][
                            arm_keys[target][arm]["query"]
                        ]
                symmetric_map = {**masked_maps["normal"], **masked_maps["weak"]}
                recs_q, _ = score_w1a_group(
                    token_map=token_map, query_override=query_override, **score_args
                )
                recs_s, _ = score_w1a_group(token_map=symmetric_map, **score_args)
                for version, recs in (("query_only", recs_q), ("symmetric", recs_s)):
                    bucket = store[(condition, version)]
                    (bucket["spike"] if k is None else bucket["controls"][k]).extend(recs)
                if condition in SANITY_CONDITIONS and k is None:
                    sanity[condition].append(
                        {
                            "group_id": group.group_id,
                            **{
                                target: _sanity_row(
                                    masked_maps[target], arm_keys[target], recs_q, target
                                )
                                for target in ("normal", "weak")
                            },
                        }
                    )
        log(f"[{backbone.name}] key-block scored {group.group_id}")

    # ------------------------------------------------------------ analysis
    none_rows = w1a_estimand_rows(none_records)
    results: dict = {}
    for condition in conditions:
        entry: dict = {"scope_cls_mode": list(KB_CONDITIONS[condition]), "versions": {}}
        for version in versions:
            bucket = store[(condition, version)]
            spike_rows = w1a_estimand_rows(bucket["spike"])
            control_rows = (
                []
                if condition in SANITY_CONDITIONS
                else [w1a_estimand_rows(rec) for rec in bucket["controls"]]
            )
            valid = sorted(set(spike_rows).intersection(*(set(c) for c in control_rows)))
            pick = lambda rows: {g: rows[g] for g in valid if g in rows}  # noqa: E731
            entry["versions"][version] = {
                "n_valid_groups": len(valid),
                "report": (
                    key_block_version_report(
                        pick(none_rows),
                        pick(spike_rows),
                        [pick(c) for c in control_rows],
                        calibration,
                        replicates=replicates,
                    )
                    if valid
                    else None
                ),
            }
        results[condition] = entry
    sanity_report = {}
    for condition, rows in sanity.items():
        token_max = max((r[t]["max_token_difference_scored_columns"] for r in rows for t in ("normal", "weak")), default=None)
        dq_max = max((r[t]["abs_delta_q_raw"] for r in rows for t in ("normal", "weak")), default=None)
        sanity_report[condition] = {
            "n_groups": len(rows),
            "max_token_difference_scored_columns_q1_vs_q0": token_max,
            "max_abs_delta_q_raw": dq_max,
            "tolerance_raw": ZERO_TOLERANCE,
            "scored_columns_delta_q_is_zero": (
                None if dq_max is None else bool(dq_max <= ZERO_TOLERANCE)
            ),
            "scored_column_tokens_bitwise_equal": (
                None if token_max is None else bool(token_max == 0.0)
            ),
            "groups": rows,
        }
    return {
        "backbone": backbone.name,
        "contract": {
            "control_sets": n_control_sets,
            "control_seed": control_seed,
            "conditions": list(conditions),
            "sanity_only_conditions": [c for c in conditions if c in SANITY_CONDITIONS],
            "layers": "all 12",
            "versions": {
                "query_only": "masked queries, unblocked references",
                "symmetric": "queries and references all encoded under the same mask",
            },
            "pcw_state": "unblocked clean-reference state in both versions",
        },
        "calibration": {
            "epsilon_m": calibration["epsilon_m"],
            "low_iqr_group_count": calibration["low_iqr_group_count"],
            "group_count": calibration["group_count"],
        },
        "unblocked_summary": summarize_rows(
            none_rows, W1A_ESTIMANDS, calibration, calibration, replicates=replicates
        ),
        "invalid_groups": invalid,
        "footprints": footprints_log,
        "sanity_checks": sanity_report,
        "conditions": results,
        "_records": {
            "none": none_records,
            "store": store,
            "calibration": calibration,
            "states": states,
        },
    }


def _sanity_row(masked_tokens: Mapping, target_arm_keys: Mapping, query_only_records, target: str) -> dict:
    """Q1 vs Q0 under the same all-outside mask: tokens in the scored columns and raw Delta_Q."""
    q0 = masked_tokens[target_arm_keys["A"]["query"]].reshape(15, 15, -1)
    q1 = masked_tokens[target_arm_keys["C"]["query"]].reshape(15, 15, -1)
    columns = list(TARGET_COLUMNS)
    token_diff = float(np.abs(q1[:, columns] - q0[:, columns]).max())
    record = next(r for r in query_only_records if r["target"] == target)
    # records are for one group (both targets) only when called per group
    dq = abs(record["scores"]["C"] - record["scores"]["A"])
    return {"max_token_difference_scored_columns": token_diff, "abs_delta_q_raw": float(dq)}


__all__ = ["DEFAULT_CONDITIONS", "SANITY_CONDITIONS", "run_key_block_study"]
