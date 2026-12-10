"""Key-block diagnostic (S6-A6 item 3 + S6-A7 item 1), one procedure for every backbone.

For each backbone (CLIP, random ViT seed 20261213, DINOv1) and each key-block
condition (KB_S2_ALL = Stage 2 KB_ALL, KB_S2_CLSOPEN, KB_TARGET):

1. pipeline contract: PCW fitted on the backbone's own clean 22-window tokens; A-arm
   anchors, IQR and eps_M over all groups of that backbone (S6-A2);
2. W1a queries Q0/Q1 of both targets are re-encoded with ALL layers blocked from the
   spike footprint tokens (keys), and again with the matched mirrored control columns;
   references and the PCW state stay the unblocked ones;
3. A/B/C/D/DF arms are re-scored with the blocked queries -> Delta_Q, Delta_R, I, DF-R1
   under {none, spike keys blocked, matched control blocked};
4. descriptive contrasts spike-none, control-none, spike-control and reduction fractions.

Oracle diagnostic (footprints come from the pixel difference between Q0 and Q1);
not a deployable method.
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
    key_block_comparison,
    summarize_rows,
    w1a_estimand_rows,
    W1A_ESTIMANDS,
)
from e1_scoring import clean_reference_keys, group_anchors, score_w1a_group
from e1_variants import KB_CONDITIONS, key_block_condition_masks, raster_diff_columns
from s6_analysis import fit_method_scale_floor
from s6_scoring import apply_pcw_state, compare_pcw_states, fit_pcw_state, state_sha256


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


def _encode_distinct(named: Mapping[str, np.ndarray], backbone, **kwargs) -> dict[str, np.ndarray]:
    digests, unique = {}, {}
    for key, image in named.items():
        image = np.asarray(image)
        digest = hashlib.sha256(np.ascontiguousarray(image).view(np.uint8)).hexdigest()
        digests[key] = digest
        unique.setdefault(digest, image)
    order = list(unique)
    tokens = _timed_encode(backbone, np.stack([unique[d] for d in order]), blocked=None, **kwargs)
    index = {d: i for i, d in enumerate(order)}
    return {key: tokens[index[digests[key]]] for key in named}


def run_key_block_study(
    groups,
    images_by_group: Mapping[str, tuple],
    backbone,
    *,
    readout: Callable,
    device: str,
    batch_size: int = 8,
    conditions: Sequence[str] = tuple(KB_CONDITIONS),
    ledger: Path | None = None,
    replicates: int = 10_000,
    expected_groups: int | None = 40,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Run the full key-block study for one backbone.  ``images_by_group[group_id]`` is
    ``(named_images, arm_keys, info, eligible)`` from ``e1_scoring.prepare_group_images``."""
    common = {"batch_size": batch_size, "ledger": ledger, "device": device}
    # ---------------------------------------------------------------- pass 1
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
        )
        tokens = tokens.reshape(len(ref_keys), 225, -1)
        state = fit_pcw_state(tokens)
        states[group.group_id] = (state, state_sha256(state))
        anchors[group.group_id] = group_anchors(tokens, state, readout, device=device)
    calibration = fit_method_scale_floor(
        anchors, method=f"{backbone.name}|keyblock", expected_groups=expected_groups
    )
    log(f"[{backbone.name}] anchors done")

    # ---------------------------------------------------------------- pass 2
    none_records = []
    kb_records = {(c, f): [] for c in conditions for f in ("spike", "control")}
    invalid = {}
    for group in groups:
        named, arm_keys, info, _eligible = images_by_group[group.group_id]
        w1a_named = {k: v for k, v in named.items() if k.startswith("w1a/")}
        token_map = {
            k: v.reshape(225, -1)
            for k, v in _encode_distinct(
                w1a_named,
                backbone,
                purpose=f"E1 key-block W1a images {group.group_id}",
                **common,
            ).items()
        }
        state, _hash = states[group.group_id]
        ref_keys = clean_reference_keys(arm_keys)
        refit = fit_pcw_state(np.stack([token_map[k] for k in ref_keys]))
        if not compare_pcw_states(state, refit)["pass"]:
            raise AssertionError(f"{backbone.name}/{group.group_id}: PCW state drift")
        records, _ = score_w1a_group(
            token_map=token_map,
            arm_keys=arm_keys,
            state=state,
            calibration=calibration,
            group_id=group.group_id,
            clean=group.clean,
            w1a_q1_clipping=info["w1a_q1_clipping"],
            readout=readout,
            device=device,
        )
        none_records.extend(records)
        if not conditions:
            continue
        order = [(t, lvl) for t in ("normal", "weak") for lvl in (0, 1)]
        query_key = {
            (t, lvl): arm_keys[t][arm]["query"]
            for t in ("normal", "weak")
            for lvl, arm in ((0, "A"), (1, "C"))
        }
        try:
            columns = {
                t: raster_diff_columns(named[query_key[(t, 0)]], named[query_key[(t, 1)]])
                for t in ("normal", "weak")
            }
            for t, cols in columns.items():
                if not len(cols):
                    raise ValueError(f"{t}: empty spike footprint")
            per_image = [columns[t] for (t, _lvl) in order]
            masks = {
                (cond, flag): key_block_condition_masks(
                    per_image, cond, control=(flag == "control")
                )[0]
                for cond in conditions
                for flag in ("spike", "control")
            }
        except ValueError as error:
            invalid[group.group_id] = str(error)
            continue
        query_images = np.stack([named[query_key[item]] for item in order])
        for (cond, flag), blocked in masks.items():
            tokens = _timed_encode(
                backbone,
                query_images,
                blocked=blocked,
                purpose=f"E1 key-block {cond}/{flag} {group.group_id}",
                **common,
            ).reshape(len(order), 225, -1)
            override = {item: tokens[i] for i, item in enumerate(order)}
            records, _ = score_w1a_group(
                token_map=token_map,
                arm_keys=arm_keys,
                state=state,
                calibration=calibration,
                group_id=group.group_id,
                clean=group.clean,
                w1a_q1_clipping=info["w1a_q1_clipping"],
                readout=readout,
                device=device,
                query_override=override,
            )
            kb_records[(cond, flag)].extend(records)
        log(f"[{backbone.name}] key-block scored {group.group_id}")

    # ---------------------------------------------------------------- analysis
    none_rows = w1a_estimand_rows(none_records)
    results = {}
    for cond in conditions:
        spike_rows = w1a_estimand_rows(kb_records[(cond, "spike")])
        control_rows = w1a_estimand_rows(kb_records[(cond, "control")])
        valid = sorted(set(spike_rows) & set(control_rows))
        pick = lambda rows: {g: rows[g] for g in valid if g in rows}  # noqa: E731
        results[cond] = {
            "scope_cls_mode": list(KB_CONDITIONS[cond]),
            "n_valid_groups": len(valid),
            "comparison": (
                key_block_comparison(
                    pick(none_rows),
                    pick(spike_rows),
                    pick(control_rows),
                    calibration,
                    replicates=replicates,
                )
                if valid
                else None
            ),
        }
    return {
        "backbone": backbone.name,
        "calibration": {
            "epsilon_m": calibration["epsilon_m"],
            "low_iqr_group_count": calibration["low_iqr_group_count"],
            "group_count": calibration["group_count"],
        },
        "unblocked_summary": summarize_rows(
            none_rows, W1A_ESTIMANDS, calibration, calibration, replicates=replicates
        ),
        "invalid_groups": invalid,
        "conditions": results,
        "_records": {"none": none_records, "kb": kb_records, "calibration": calibration, "states": states},
    }


__all__ = ["run_key_block_study"]
