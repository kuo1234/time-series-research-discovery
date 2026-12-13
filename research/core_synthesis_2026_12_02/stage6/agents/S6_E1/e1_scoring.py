"""Stage 6 E1 scoring plumbing (new file; reuses S6_W0 primitives unchanged).

Nothing here loads a model or data: callers pass token maps, rendered images and
the frozen Stage 4 readout.  Contracts (S6-A6 item 3):

* pipeline contract    - each variant refits PCW on its own clean 22-window token bank;
* attribution contract - variant tokens are transformed with the PCW statistics fitted
                         on the *standard CLIP* (variant a) tokens of the same clean bank.

Scales: ``z = (s_arm - s_A) / max(IQR_A, eps_M)`` with IQR_A / eps_M computed from the
A-arm common anchors of that (variant, contract) over all 40 W1 groups (S6-A2 item 1).
``z_std`` additionally divides by the standard-CLIP (variant a) scale of the same
contract so variants share one ruler (descriptive sensitivity; not specified in S6-A6).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

W0_DIR = Path(__file__).resolve().parents[1] / "S6_W0"
if str(W0_DIR) not in sys.path:
    sys.path.insert(0, str(W0_DIR))
E1_DIR = Path(__file__).resolve().parent
if str(E1_DIR) not in sys.path:
    sys.path.insert(0, str(E1_DIR))

from s6_analysis import W1_COMMON_ANCHOR_SLOTS, W1A_TARGET_ZONE  # noqa: E402
from s6_scoring import (  # noqa: E402
    apply_pcw_state,
    compare_pcw_states,
    fit_pcw_state,
    fixed_state_assertion,
    k3_patch_grid,
    readout_point_scores,
    score_common_anchors,
    score_probe,
    state_sha256,
    w1b_reference_offsets,
)
from w1_probes import (  # noqa: E402
    QUERY_START,
    REFERENCE_STARTS,
    SIMILAR_SLOTS,
    apply_fixed_renderer_fit,
    build_w1a,
    fit_fixed_renderer,
)

from e1_probes import (  # noqa: E402
    W1BP_ZONE,
    local_and_seam_detectors,
    seam_jump_amounts,
)
from e1_variants import TARGET_COLUMNS  # noqa: E402

ARM_Q_LEVEL = {"A": 0, "B": 0, "C": 1, "D": 1, "DF_Q0": 0, "DF_Q1": 1, "DELETE": 0}
CONTRACTS = ("pipeline", "attribution")


def scored_value(result: Mapping, where: str) -> float:
    """``score_probe`` returns score=None with a non-SCORED status when a query has no
    legal reference; E1 never expects that (all 22 references are legal), so fail loudly."""
    if result.get("status") != "SCORED" or result.get("score") is None:
        raise RuntimeError(f"{where}: score_probe status {result.get('status')!r}")
    return float(result["score"])


def _render_checked(draw, values: np.ndarray) -> np.ndarray:
    image = np.asarray(draw(values))
    if image.shape != (240, 240) or image.dtype != np.uint8:
        raise ValueError("Stage 4 renderer must return a 240x240 uint8 image")
    return image


# --------------------------------------------------------------------------- images
def prepare_group_images(
    clean: np.ndarray,
    group_index: int,
    draw: Callable,
    w1bp: Mapping | None,
) -> tuple[dict, dict, dict]:
    """W1a images for both targets and (optionally) the W1b' cells and masked cells.

    Returns ``(named_images, arm_image_keys, info)``; ``info`` carries the Q1 spike
    clipping record (diagnostic) and the W1b' cell keys.  Mirrors
    ``run_s6_w1._prepare_group`` for W1a; W1b' images come pre-rendered from
    ``e1_probes.audit_group`` so the pixel check and the scored images are the same arrays.
    """
    named: dict[str, np.ndarray] = {}
    arm_keys: dict[str, dict] = {}
    clipping = {}
    fit = fit_fixed_renderer(clean)
    for target in ("normal", "weak"):
        arms = build_w1a(clean, group_index=group_index, target=target)
        q1_values = apply_fixed_renderer_fit(arms["C"].query, absolute_start=QUERY_START, fit=fit)
        outside = (q1_values < 0.0) | (q1_values > 1.0)
        clipping[target] = {
            "clipped_point_count": int(np.count_nonzero(outside)),
            "point_count": int(q1_values.size),
            "clipped_fraction": float(np.mean(outside)),
        }
        arm_keys[target] = {}
        for arm_name, arm in arms.items():
            query_key = f"w1a/{target}/{arm_name}/query"
            named[query_key] = _render_checked(
                draw,
                apply_fixed_renderer_fit(arm.query, absolute_start=QUERY_START, fit=fit),
            )
            reference_keys = []
            for index, (window, start) in enumerate(zip(arm.references, arm.reference_starts)):
                key = f"w1a/{target}/{arm_name}/reference/{index}"
                named[key] = _render_checked(
                    draw,
                    apply_fixed_renderer_fit(window, absolute_start=int(start), fit=fit),
                )
                reference_keys.append(key)
            arm_keys[target][arm_name] = {"query": query_key, "references": reference_keys}
    info = {"w1a_q1_clipping": clipping, "w1bp_cell_keys": None, "w1bp_masked_keys": None}
    if w1bp is not None:
        info["w1bp_cell_keys"] = {}
        info["w1bp_masked_keys"] = {}
        for cell, image in w1bp["images"].items():
            named[f"w1bp/{cell}"] = np.asarray(image)
            info["w1bp_cell_keys"][cell] = f"w1bp/{cell}"
        for cell, image in w1bp["masked_images"].items():
            named[f"w1bp_masked/{cell}"] = np.asarray(image)
            info["w1bp_masked_keys"][cell] = f"w1bp_masked/{cell}"
    return named, arm_keys, info


def clean_reference_keys(arm_keys: Mapping) -> list[str]:
    return list(arm_keys["normal"]["A"]["references"])


# --------------------------------------------------------------------------- PCW states / anchors
def contract_state(
    contract: str,
    own_clean_tokens: np.ndarray,
    standard_clean_tokens: np.ndarray,
) -> tuple:
    """PCW state for a contract (see module docstring)."""
    if contract == "pipeline":
        return fit_pcw_state(own_clean_tokens)
    if contract == "attribution":
        return fit_pcw_state(standard_clean_tokens)
    raise ValueError(f"unknown contract {contract!r}")


def group_anchors(clean_tokens: np.ndarray, state, readout, *, device: str) -> list[float]:
    transformed = apply_pcw_state(clean_tokens, state)
    return list(
        score_common_anchors(transformed, REFERENCE_STARTS, readout, device=device)["scores"]
    )


def group_anchors_two_zones(
    clean_tokens: np.ndarray, state, readout, *, device: str
) -> dict[str, list[float]]:
    """The 11 common A-arm anchors read out on both zones from one k3 grid per slot.

    ``w1a``: [105,135) (W1a calibration, S6-A2); ``w1bp``: [104,136) (S6-A8 item 6:
    W1b' anchors use the W1b' scoring range).  Equal to ``score_common_anchors`` run
    once per zone (tested).
    """
    refs = apply_pcw_state(clean_tokens, state)
    starts = np.asarray(REFERENCE_STARTS, dtype=np.int64)
    zones = {"w1a": W1A_TARGET_ZONE, "w1bp": W1BP_ZONE}
    out: dict[str, list[float]] = {name: [] for name in zones}
    for slot in W1_COMMON_ANCHOR_SLOTS:
        allowed = np.abs(starts - starts[slot]) >= 240
        allowed[slot] = False
        grid = k3_patch_grid(
            refs[slot], refs, allowed_references=allowed[None, :], device=device
        )[0]
        points = readout_point_scores(grid, readout)
        for name, (begin, end) in zones.items():
            out[name].append(float(points[begin:end].mean()))
    return out


# --------------------------------------------------------------------------- nearest-reference identity
def reference_profile(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    *,
    columns: Sequence[int] = TARGET_COLUMNS,
    k: int = 3,
    device: str = "cpu",
) -> dict:
    """Identity and distance of the nearest / k-th nearest reference window for the
    query patches in the scored columns (all 15 rows).

    Distances are the cosine/2 values the k3 statistic uses (min over reference
    patches inside each window); ``k3`` equals the scored statistic (tested against
    ``s6_scoring.k3_patch_grid``).  Ties break toward the lower reference index.
    """
    q = np.asarray(query_tokens, dtype=np.float32)
    r = np.asarray(reference_tokens, dtype=np.float32)
    if q.ndim != 2 or r.ndim != 3 or q.shape[1] != r.shape[2] or q.shape[0] != r.shape[1]:
        raise ValueError("expected query [P,D] and references [R,P,D]")
    patches = np.asarray([row * 15 + int(c) for row in range(15) for c in columns], dtype=int)
    if device == "cpu":
        qn = q[patches] / np.maximum(np.linalg.norm(q[patches], axis=-1, keepdims=True), 1e-12)
        rn = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12)
        sim = np.einsum("pd,rjd->prj", qn, rn).max(axis=-1)  # [patches, R]
        dist = 0.5 * (1.0 - sim)
    else:
        import torch
        import torch.nn.functional as F

        target = torch.device(device)
        qt = F.normalize(torch.from_numpy(np.ascontiguousarray(q[patches])).to(target), dim=-1)
        rt = F.normalize(torch.from_numpy(np.ascontiguousarray(r)).to(target), dim=-1)
        flat = rt.reshape(-1, rt.shape[-1])
        sim = (qt @ flat.T).reshape(len(patches), r.shape[0], r.shape[1]).amax(dim=-1)
        dist = (0.5 * (1.0 - sim)).detach().cpu().numpy()
    order = np.argsort(dist, axis=1, kind="stable")
    rank = min(int(k), dist.shape[1])
    sorted_dist = np.take_along_axis(dist, order, axis=1)
    return {
        "patch_ids": patches,
        "k1_ref": order[:, 0].astype(np.int64),
        "k3_ref": order[:, rank - 1].astype(np.int64),
        "d1": sorted_dist[:, 0].astype(np.float64),
        "d3": sorted_dist[:, rank - 1].astype(np.float64),
        "top3_refs": order[:, :rank].astype(np.int64),
    }


def profile_summary(profile: Mapping, *, n_refs: int) -> dict:
    """JSON-safe summary of one profile (identity histograms, mean distances,
    share of patches whose nearest / any top-3 window is one of the pasted copy slots)."""
    similar = np.asarray(SIMILAR_SLOTS)
    return {
        "mean_d1": float(np.mean(profile["d1"])),
        "mean_d3": float(np.mean(profile["d3"])),
        "k1_hist": np.bincount(profile["k1_ref"], minlength=n_refs).astype(int).tolist(),
        "k3_hist": np.bincount(profile["k3_ref"], minlength=n_refs).astype(int).tolist(),
        "k1_similar_slot_fraction": float(np.mean(np.isin(profile["k1_ref"], similar))),
        "k3_similar_slot_fraction": float(np.mean(np.isin(profile["k3_ref"], similar))),
        "top3_any_similar_slot_fraction": float(
            np.mean(np.isin(profile["top3_refs"], similar).any(axis=1))
        ),
    }


def switch_summary(left: Mapping, right: Mapping) -> dict:
    """Identity switch frequency and distance change between two profiles."""
    return {
        "k1_switch_fraction": float(np.mean(left["k1_ref"] != right["k1_ref"])),
        "k3_switch_fraction": float(np.mean(left["k3_ref"] != right["k3_ref"])),
        "mean_abs_d1_change": float(np.mean(np.abs(left["d1"] - right["d1"]))),
        "mean_abs_d3_change": float(np.mean(np.abs(left["d3"] - right["d3"]))),
        "mean_d3_change": float(np.mean(right["d3"] - left["d3"])),
    }


SWITCH_PAIRS = (("A", "B"), ("A", "C"), ("C", "D"), ("B", "D"), ("A", "DF_Q0"))


# --------------------------------------------------------------------------- W1a scoring
def score_w1a_group(
    *,
    token_map: Mapping[str, np.ndarray],
    arm_keys: Mapping,
    state,
    calibration: Mapping,
    group_id: str,
    clean: np.ndarray,
    w1a_q1_clipping: Mapping,
    readout: Callable,
    device: str,
    query_override: Mapping[tuple[str, int], np.ndarray] | None = None,
    with_identity: bool = False,
    pretransformed: bool = False,
    arm_hook: Callable | None = None,
) -> tuple[list[dict], dict]:
    """Score every W1a arm for both targets (S6_W0 ``_score_method_group`` semantics).

    ``query_override[(target, q_level)]`` replaces the PCW-untransformed query tokens
    of all arms with that Q level (key-block diagnostic; references and the PCW
    state stay the unblocked standard ones).  DELETE uses x30, every other arm k3.

    S6-A12 additions (defaults leave every earlier number unchanged): ``pretransformed`` means
    ``token_map`` / ``query_override`` already hold the cell's transformed tokens (``state`` is
    then only recorded); ``arm_hook(target, arm, q_pcw, refs_pcw, result)`` is called for every
    non-DELETE arm with the transformed inputs and the ``score_probe`` result.
    """
    state_hash = state_sha256(state)
    anchor = calibration["groups"][str(group_id)]
    records, identity = [], {}
    cache: dict = {}

    def pcw(array: np.ndarray) -> np.ndarray:
        """PCW transform of one [225,D] token map, memoized by memory identity (arms
        share the same reference images; each array is transformed alone)."""
        array = np.asarray(array)
        if pretransformed:
            return np.asarray(array, dtype=np.float32)
        key = (array.__array_interface__["data"][0], array.shape, array.strides)
        if key not in cache:
            cache[key] = (array, apply_pcw_state(array[None, ...], state)[0])
        return cache[key][1]

    for target in ("normal", "weak"):
        arm_scores, arm_states, profiles = {}, {}, {}
        for arm_name, keys in arm_keys[target].items():
            q_raw = token_map[keys["query"]]
            if query_override is not None and (target, ARM_Q_LEVEL[arm_name]) in query_override:
                q_raw = query_override[(target, ARM_Q_LEVEL[arm_name])]
            q_pcw = pcw(q_raw)
            refs_pcw = np.stack([pcw(token_map[key]) for key in keys["references"]])
            result = score_probe(
                q_pcw,
                refs_pcw,
                readout,
                statistic="x30" if arm_name == "DELETE" else "k3",
                device=device,
            )
            arm_scores[arm_name] = scored_value(result, f"{group_id}/{target}/{arm_name}")
            arm_states[arm_name] = state
            if arm_hook is not None and arm_name != "DELETE":
                arm_hook(target, arm_name, q_pcw, refs_pcw, result)
            if with_identity and arm_name != "DELETE":
                profiles[arm_name] = reference_profile(q_pcw, refs_pcw, device=device)
        anchor_keys = arm_keys[target]["A"]
        a_query = (
            query_override[(target, 0)]
            if query_override is not None and (target, 0) in query_override
            else token_map[anchor_keys["query"]]
        )
        a_q_pcw = pcw(a_query)
        a_refs_pcw = np.stack([pcw(token_map[key]) for key in anchor_keys["references"]])
        x30 = score_probe(a_q_pcw, a_refs_pcw, readout, statistic="x30", device=device)
        arm_scores["A_X30"] = scored_value(x30, f"{group_id}/{target}/A_X30")
        arm_states["A_X30"] = state
        fixed = fixed_state_assertion(arm_states)
        if not fixed["pass"]:
            raise AssertionError(f"{group_id}/{target}: PCW refit detected")
        required = (
            ("A", "B", "C", "D", "DF_Q0", "DF_Q1") if target == "weak" else ("A", "B", "C", "D")
        )
        records.append(
            {
                "group_id": str(group_id),
                "target": target,
                "sigma_seg": float(np.std(clean, ddof=0)),
                "q1_spike_clipped_fraction": float(w1a_q1_clipping[target]["clipped_fraction"]),
                "q1_spike_truncated": bool(w1a_q1_clipping[target]["clipped_fraction"] > 0.0),
                "a_score": arm_scores["A"],
                "iqr_a": float(anchor["iqr"]),
                "mad_a": float(anchor["mad_scaled"]),
                "epsilon_m": float(calibration["epsilon_m"]),
                "scores": {
                    name: arm_scores[name] for name in (*required, "A_X30", "DELETE")
                },
                "raw_scores": arm_scores,
                "pcw_state_sha256": state_hash,
                "fixed_state_check": fixed,
            }
        )
        if with_identity:
            n_refs = len(arm_keys[target]["A"]["references"])
            identity[target] = {
                "arms": {
                    name: profile_summary(profile, n_refs=n_refs)
                    for name, profile in profiles.items()
                },
                "switches": {
                    f"{left}->{right}": switch_summary(profiles[left], profiles[right])
                    for left, right in SWITCH_PAIRS
                    if left in profiles and right in profiles
                },
            }
    return records, identity


# --------------------------------------------------------------------------- W1b' scoring
def score_w1bp_group(
    *,
    token_map: Mapping[str, np.ndarray],
    cell_keys: Mapping[str, str],
    masked_keys: Mapping[str, str],
    clean_tokens: np.ndarray,
    state,
    calibration: Mapping,
    group_id: str,
    audit: Mapping,
    clean: np.ndarray,
    readout: Callable,
    device: str,
    with_identity: bool = False,
    pretransformed: bool = False,
) -> dict:
    """W1b' record (S6_W0 W1b record schema; zone [104,136); same z baseline/scale)."""
    anchor = calibration["groups"][str(group_id)]
    baseline = float(np.mean(anchor["anchor_scores"]))
    iqr_scale = max(float(anchor["iqr"]), float(calibration["epsilon_m"]))
    mad_scale = max(float(anchor["mad_scaled"]), float(calibration["epsilon_m"]))
    refs = (
        np.asarray(clean_tokens, dtype=np.float32)
        if pretransformed
        else apply_pcw_state(clean_tokens, state)
    )
    cells = {"z": {}, "mad": {}, "raw": {}}
    masked = {"z": {}, "mad": {}, "raw": {}}
    profiles = {}
    for store, keys in ((cells, cell_keys), (masked, masked_keys)):
        for cell, key in keys.items():
            query = (
                np.asarray(token_map[key], dtype=np.float32)
                if pretransformed
                else apply_pcw_state(np.asarray(token_map[key])[None, ...], state)[0]
            )
            result = score_probe(query, refs, readout, zone=W1BP_ZONE, device=device)
            value = scored_value(result, f"{group_id}/w1bp/{cell}")
            store["raw"][cell] = value
            store["z"][cell] = (value - baseline) / iqr_scale
            store["mad"][cell] = (value - baseline) / mad_scale
            if with_identity and store is cells:
                profiles[cell] = reference_profile(query, refs, device=device)
    material = audit["material"]
    detectors = local_and_seam_detectors(material, clean)
    record = {
        "group_id": str(group_id),
        "period": int(material.period),
        "quality_pass": bool(audit["seam_quality"]["pass"]),
        "render_clipping_fractions": dict(audit["render_clipping_fractions"]["unmasked"]),
        "masked_render_clipping_fractions": dict(audit["render_clipping_fractions"]["masked"]),
        "z_cells": cells["z"],
        "z_masked_cells": masked["z"],
        "raw_cells": cells["raw"],
        "raw_masked_cells": masked["raw"],
        "mad_cells": cells["mad"],
        "mad_masked_cells": masked["mad"],
        "local_cells": detectors,
        "seam_jumps": seam_jump_amounts(material),
        "nearest_reference_offsets": w1b_reference_offsets(
            material.context_starts, REFERENCE_STARTS
        ),
        "quality": audit["seam_quality"],
    }
    if with_identity:
        n_refs = len(refs)
        record["identity"] = {
            "cells": {c: profile_summary(p, n_refs=n_refs) for c, p in profiles.items()},
            "switches": {
                f"{a}->{b}": switch_summary(profiles[a], profiles[b])
                for a, b in (("u0_c0", "u0_c1"), ("u1_c0", "u1_c1"))
                if a in profiles and b in profiles
            },
        }
    return record


__all__ = [
    "ARM_Q_LEVEL",
    "CONTRACTS",
    "SWITCH_PAIRS",
    "clean_reference_keys",
    "contract_state",
    "group_anchors",
    "group_anchors_two_zones",
    "prepare_group_images",
    "profile_summary",
    "reference_profile",
    "score_w1a_group",
    "scored_value",
    "score_w1bp_group",
    "switch_summary",
]
