#!/usr/bin/env python3
"""Score and analyze the frozen W1 probes.

This is the real-data entry point.  It is intentionally not run during the
implementation/review pass; tests use synthetic token/image fixtures only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
STAGE2 = REPO / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
STAGE4 = REPO / "research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN"
for source in (STAGE2, STAGE4):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from clearclip import clearclip_visual_tokens
from prepare_materials import sha256_file
from s6_analysis import (
    analyze_w1a,
    analyze_w1b,
    fit_method_scale_floor,
    route_from_analyses,
)
from s6_scoring import (
    apply_pcw_state,
    compare_pcw_states,
    encode_unique_images,
    fixed_state_assertion,
    fit_pcw_state,
    score_common_anchors,
    score_probe,
    state_sha256,
    w1b_reference_offsets,
)
from s6_runtime import kuo_gpu_slot_guard
from w1_probes import (
    PREF_LENGTH,
    QUERY_START,
    REFERENCE_STARTS,
    acf_period,
    apply_fixed_renderer_fit,
    build_w1a,
    build_w1b,
    denoise_reference_patch_mask,
    fit_fixed_renderer,
    local_detector_features,
    render_w1b_images,
    seam_quality,
    w1b_renderer_clip_fractions,
)

METHODS = ("pcw_k3", "denoise_pcw_k3", "clear_pcw_k3")
W1_CLASSES = ("UCR", "MULTI")


def _array_sha(values: np.ndarray, dtype: str = "<f8") -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _load_clean(data_dir: Path, row: pd.Series) -> np.ndarray:
    source = data_dir / f"{str(row.series_id).removesuffix('.csv')}.csv"
    frame = pd.read_csv(source, usecols=["Data", "Label"])
    data = frame["Data"].to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.int64)
    begin, end = int(row.interval_start), int(row.interval_end)
    clean = data[begin:end]
    if (
        len(clean) != PREF_LENGTH
        or np.any(labels[begin:end] != 0)
        or _array_sha(clean) != str(row.segment_sha256_le_f64)
    ):
        raise RuntimeError(f"{row.series_id}: W1 clean-material oracle/hash failed")
    return clean


def _render_query(arm, clean: np.ndarray, draw) -> np.ndarray:
    fit = fit_fixed_renderer(clean)
    rendered = draw(
        apply_fixed_renderer_fit(
            arm.query, absolute_start=QUERY_START, fit=fit
        )
    )
    image = np.asarray(rendered)
    if image.shape != (240, 240) or image.dtype != np.uint8:
        raise ValueError("Stage 4 renderer must return a 240x240 uint8 image")
    return image


def _render_references(arm, clean: np.ndarray, draw) -> list[np.ndarray]:
    fit = fit_fixed_renderer(clean)
    result = []
    for window, start in zip(arm.references, arm.reference_starts):
        image = np.asarray(
            draw(
                apply_fixed_renderer_fit(
                    window, absolute_start=int(start), fit=fit
                )
            )
        )
        if image.shape != (240, 240) or image.dtype != np.uint8:
            raise ValueError("Stage 4 renderer must return 240x240 uint8 images")
        result.append(image)
    return result


def _prepare_group(
    clean: np.ndarray, group_index: int, draw
) -> tuple[dict, dict, dict]:
    named_images: dict[str, np.ndarray] = {}
    arm_image_keys: dict[str, dict] = {}
    arms_by_target = {}
    w1a_q1_clipping = {}
    for target in ("normal", "weak"):
        arms = build_w1a(clean, group_index=group_index, target=target)
        arms_by_target[target] = arms
        fit = fit_fixed_renderer(clean)
        q1_values = apply_fixed_renderer_fit(
            arms["C"].query, absolute_start=QUERY_START, fit=fit
        )
        w1a_q1_clipping[target] = {
            "clipped_point_count": int(
                np.count_nonzero((q1_values < 0.0) | (q1_values > 1.0))
            ),
            "point_count": int(q1_values.size),
            "clipped_fraction": float(
                np.mean((q1_values < 0.0) | (q1_values > 1.0))
            ),
        }
        arm_image_keys[target] = {}
        for arm_name, arm in arms.items():
            query_key = f"w1a/{target}/{arm_name}/query"
            reference_keys = [
                f"w1a/{target}/{arm_name}/reference/{index}"
                for index in range(len(arm.references))
            ]
            named_images[query_key] = _render_query(arm, clean, draw)
            named_images.update(
                dict(zip(reference_keys, _render_references(arm, clean, draw)))
            )
            arm_image_keys[target][arm_name] = {
                "query": query_key,
                "references": reference_keys,
            }

    acf = acf_period(clean)
    w1b_info = {"applicable": bool(acf["applicable"]), "acf": acf}
    if acf["applicable"]:
        material = build_w1b(
            clean,
            period=int(acf["period"]),
            acf_at_period=float(acf["acf_at_period"]),
        )
        images = render_w1b_images(material, clean, draw)
        masked_images = render_w1b_images(material, clean, draw, masked=True)
        cell_keys = {}
        for name, image in images.items():
            key = f"w1b/{name}"
            named_images[key] = np.asarray(image)
            cell_keys[name] = key
        masked_keys = {}
        for name, image in masked_images.items():
            key = f"w1b_masked/{name}"
            named_images[key] = np.asarray(image)
            masked_keys[name] = key
        w1b_info.update(
            {
                "material": material,
                "cell_keys": cell_keys,
                "masked_keys": masked_keys,
                "quality": seam_quality(material, clean),
                "render_clipping_fractions": w1b_renderer_clip_fractions(
                    material, clean
                ),
                "local_features": local_detector_features(material, clean),
                "nearest_reference_offsets": w1b_reference_offsets(
                    material.context_starts, REFERENCE_STARTS
                ),
            }
        )
    w1b_info["w1a_q1_clipping"] = w1a_q1_clipping
    return named_images, arm_image_keys, w1b_info


def _encoder_for_method(
    encoder,
    method: str,
    *,
    ledger: Path,
    purpose: str,
):
    if method == "clear_pcw_k3":
        device = str(getattr(encoder, "device", os.environ.get("S4LAB_DEVICE", "cuda")))

        def encode(images):
            import torch

            _sync_cuda()
            started = time.perf_counter()
            with torch.inference_mode():
                result = clearclip_visual_tokens(
                    encoder.visual, images, device=device
                )
            return _finish_encode(result, images, ledger, purpose, started)

        return encode

    def encode(images):
        import torch

        _sync_cuda()
        started = time.perf_counter()
        with torch.inference_mode():
            result = encoder.tokens(images, layers=(12,))[12]
        return _finish_encode(result, images, ledger, purpose, started)

    return encode


def _sync_cuda() -> None:
    import torch

    torch.cuda.synchronize()


def _finish_encode(result, images, ledger: Path, purpose: str, started: float):
    import datetime

    import torch

    _sync_cuda()
    elapsed = time.perf_counter() - started
    tokens = result.detach().float().cpu().numpy()
    record = {
        "agent": "S6_W1",
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "purpose": purpose,
        "n_forward": int(len(images)),
        "gpu_seconds": round(float(elapsed), 6),
        "device": "cuda",
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_sha256": _array_sha(images, "|u1")[:16],
        "status": "ok",
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return tokens


def _flatten_tokens(tokens: np.ndarray) -> np.ndarray:
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim != 4 or values.shape[1:3] != (15, 15):
        raise ValueError(f"expected [N,15,15,D] tokens, got {values.shape}")
    return values.reshape(len(values), 225, values.shape[-1])


def _tokens_by_key(
    named_images: dict[str, np.ndarray], encode
) -> tuple[dict[str, np.ndarray], dict]:
    tokens, audit = encode_unique_images(named_images, encode)
    return {key: value.reshape(225, -1) for key, value in tokens.items()}, audit


def _state_file(output: Path, method: str, group_id: str) -> Path:
    safe_group = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(group_id))
    return output / "pcw_states" / method / f"{safe_group}.npz"


def _save_state(path: Path, state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        position_mean=np.asarray(state[0], dtype=np.float64),
        mean=np.asarray(state[1], dtype=np.float64),
        whitening=np.asarray(state[2], dtype=np.float64),
    )


def _load_state(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        return (
            archive["position_mean"],
            archive["mean"],
            archive["whitening"],
        )


def _clean_base_tokens(
    clean: np.ndarray, group_index: int, draw, encode
) -> tuple[np.ndarray, dict]:
    arm = build_w1a(clean, group_index=group_index, target="normal")["A"]
    images = _render_references(arm, clean, draw)
    names = {f"clean_reference/{index}": image for index, image in enumerate(images)}
    tokens, audit = _tokens_by_key(names, encode)
    return np.stack([tokens[f"clean_reference/{index}"] for index in range(22)]), audit


def _method_anchor(
    clean_tokens: np.ndarray, method: str, readout, group_id: str
) -> tuple[dict, tuple, dict]:
    state = fit_pcw_state(clean_tokens)
    state_hash = state_sha256(state)
    transformed = apply_pcw_state(clean_tokens, state)
    keep = None
    if method == "denoise_pcw_k3":
        keep, _scores = denoise_reference_patch_mask(
            transformed, device="cuda"
        )
    anchors = score_common_anchors(
        transformed,
        REFERENCE_STARTS,
        readout,
        keep_mask=keep,
        device="cuda",
    )
    return anchors, state, {
        "group_id": str(group_id),
        "state_sha256": state_hash,
        "clean_reference_sha256": _array_sha(clean_tokens, "<f4"),
        "denoise_kept_patch_count": (
            int(keep.sum()) if keep is not None else None
        ),
    }


def _score_method_group(
    *,
    method: str,
    clean: np.ndarray,
    group_index: int,
    group_id: str,
    draw,
    readout,
    encode,
    state,
    expected_state_hash: str,
    calibration: dict,
) -> tuple[list[dict], dict | None, dict]:
    named_images, arm_keys, w1b_info = _prepare_group(clean, group_index, draw)
    token_map, image_audit = _tokens_by_key(named_images, encode)
    base_keys = arm_keys["normal"]["A"]["references"]
    clean_tokens = np.stack([token_map[key] for key in base_keys])
    actual_state = fit_pcw_state(clean_tokens)
    state_comparison = compare_pcw_states(state, actual_state)
    if not state_comparison["pass"]:
        raise AssertionError(
            f"{method}/{group_id}: clean PCW state differs between passes "
            f"(max_abs={state_comparison['max_abs_difference']:.9g}, "
            f"tolerance={state_comparison['tolerance']:.9g})"
        )
    saved_state_hash = state_sha256(state)
    if saved_state_hash != expected_state_hash:
        raise AssertionError(f"{method}/{group_id}: saved PCW state hash mismatch")

    method_records = []
    for target in ("normal", "weak"):
        arm_scores = {}
        arm_states = {}
        for arm_name, keys in arm_keys[target].items():
            q_tokens = token_map[keys["query"]][None, ...]
            ref_tokens = np.stack([token_map[key] for key in keys["references"]])
            q_pcw = apply_pcw_state(q_tokens, state)
            refs_pcw = apply_pcw_state(ref_tokens, state)
            keep = None
            if method == "denoise_pcw_k3":
                keep, _outlier_scores = denoise_reference_patch_mask(
                    refs_pcw, device="cuda"
                )
            result = score_probe(
                q_pcw[0],
                refs_pcw,
                readout,
                keep_mask=keep,
                statistic="x30" if arm_name == "DELETE" else "k3",
                device="cuda",
            )
            arm_scores[arm_name] = float(result["score"])
            arm_states[arm_name] = state
        anchor_keys = arm_keys[target]["A"]
        anchor_query = apply_pcw_state(
            token_map[anchor_keys["query"]][None, ...], state
        )[0]
        anchor_references = apply_pcw_state(
            np.stack([token_map[key] for key in anchor_keys["references"]]),
            state,
        )
        anchor_keep = None
        if method == "denoise_pcw_k3":
            anchor_keep, _ = denoise_reference_patch_mask(
                anchor_references, device="cuda"
            )
        x30_anchor = score_probe(
            anchor_query,
            anchor_references,
            readout,
            keep_mask=anchor_keep,
            statistic="x30",
            device="cuda",
        )
        arm_scores["A_X30"] = float(x30_anchor["score"])
        arm_states["A_X30"] = state
        fixed_state = fixed_state_assertion(arm_states)
        if not fixed_state["pass"]:
            raise AssertionError(f"{method}/{group_id}/{target}: PCW refit detected")
        anchor = calibration["groups"][str(group_id)]
        required = (
            ("A", "B", "C", "D", "DF_Q0", "DF_Q1")
            if target == "weak"
            else ("A", "B", "C", "D")
        )
        analysis_arms = (*required, "A_X30", "DELETE")
        method_records.append(
            {
                "group_id": str(group_id),
                "target": target,
                "sigma_seg": float(np.std(clean, ddof=0)),
                "sigma_window": float(
                    np.std(clean[QUERY_START : QUERY_START + 240], ddof=0)
                ),
                "target_sigma_definition": (
                    "sigma_seg is the 1740-point clean-segment population SD "
                    "used by the intervention; sigma_window is diagnostic only"
                ),
                "q1_spike_clipped_fraction": float(
                    w1b_info["w1a_q1_clipping"][target]["clipped_fraction"]
                ),
                "q1_spike_truncated": bool(
                    w1b_info["w1a_q1_clipping"][target]["clipped_fraction"] > 0.0
                ),
                "a_score": arm_scores["A"],
                "iqr_a": float(anchor["iqr"]),
                "mad_a": float(anchor["mad_scaled"]),
                "epsilon_m": float(calibration["epsilon_m"]),
                "scores": {
                    name: arm_scores[name]
                    for name in analysis_arms
                    if name in arm_scores
                },
                "raw_scores": arm_scores,
                "pcw_state_sha256": expected_state_hash,
                "fixed_state_check": fixed_state,
            }
        )

    w1b_record = None
    if w1b_info["applicable"]:
        anchor = calibration["groups"][str(group_id)]
        baseline = float(np.mean(anchor["anchor_scores"]))
        iqr_scale = max(float(anchor["iqr"]), float(calibration["epsilon_m"]))
        mad_scale = max(float(anchor["mad_scaled"]), float(calibration["epsilon_m"]))
        scores = {}
        masked_scores = {}
        raw_cells = {}
        raw_masked = {}
        mad_cells = {}
        mad_masked = {}
        transformed_refs = apply_pcw_state(clean_tokens, state)
        keep = None
        if method == "denoise_pcw_k3":
            keep, _ = denoise_reference_patch_mask(transformed_refs)
        for cell, key in w1b_info["cell_keys"].items():
            query = apply_pcw_state(token_map[key][None, ...], state)[0]
            result = score_probe(
                query,
                transformed_refs,
                readout,
                keep_mask=keep,
                zone=(108, 132),
                device="cuda",
            )
            value = float(result["score"])
            scores[cell] = (value - baseline) / iqr_scale
            mad_cells[cell] = (value - baseline) / mad_scale
            raw_cells[cell] = value
        for cell, key in w1b_info["masked_keys"].items():
            query = apply_pcw_state(token_map[key][None, ...], state)[0]
            result = score_probe(
                query,
                transformed_refs,
                readout,
                keep_mask=keep,
                zone=(108, 132),
                device="cuda",
            )
            value = float(result["score"])
            masked_scores[cell] = (value - baseline) / iqr_scale
            mad_masked[cell] = (value - baseline) / mad_scale
            raw_masked[cell] = value
        local = {
            feature: {
                cell: float(values[feature])
                for cell, values in w1b_info["local_features"].items()
            }
            for feature in next(iter(w1b_info["local_features"].values()))
        }
        w1b_record = {
            "group_id": str(group_id),
            "period": int(w1b_info["acf"]["period"]),
            "quality_pass": bool(w1b_info["quality"]["pass"]),
            "render_clipping_fractions": dict(
                w1b_info["render_clipping_fractions"]["unmasked"]
            ),
            "masked_render_clipping_fractions": dict(
                w1b_info["render_clipping_fractions"]["masked"]
            ),
            "z_cells": scores,
            "z_masked_cells": masked_scores,
            "raw_cells": raw_cells,
            "raw_masked_cells": raw_masked,
            "mad_cells": mad_cells,
            "mad_masked_cells": mad_masked,
            "local_cells": local,
            "nearest_reference_offsets": w1b_info["nearest_reference_offsets"],
            "quality": w1b_info["quality"],
        }
    return method_records, w1b_record, {
        "image_dedup": image_audit,
        "pcw_state_sha256": expected_state_hash,
        "pcw_state_pass_comparison": state_comparison,
        "w1b_applicable": bool(w1b_info["applicable"]),
        "w1b_quality_pass": (
            bool(w1b_info["quality"]["pass"])
            if w1b_info["applicable"]
            else False
        ),
        "w1b_render_clipping_fractions": (
            w1b_info.get("render_clipping_fractions")
            if w1b_info["applicable"]
            else None
        ),
        "w1a_q1_clipping": w1b_info["w1a_q1_clipping"],
    }


def _clear_parity_check(
    encoder, images: np.ndarray, *, ledger: Path
) -> dict:
    import torch

    with torch.inference_mode():
        _sync_cuda()
        started = time.perf_counter()
        standard = encoder.tokens(images, layers=(12,))[12]
    standard_array = _finish_encode(
        standard, images, ledger, "S6 W1 CLEAR-disabled standard parity", started
    )
    _sync_cuda()
    started = time.perf_counter()
    with torch.inference_mode():
        clear_disabled = clearclip_visual_tokens(
            encoder.visual,
            images,
            device=str(getattr(encoder, "device", os.environ.get("S4LAB_DEVICE", "cuda"))),
            clear_last=False,
        )
    disabled_array = _finish_encode(
        clear_disabled,
        images,
        ledger,
        "S6 W1 CLEAR-disabled parity",
        started,
    )
    exact = np.array_equal(standard_array, disabled_array)
    return {
        "pass": bool(exact),
        "standard_sha256": _array_sha(standard_array, "<f4"),
        "clear_disabled_sha256": _array_sha(disabled_array, "<f4"),
        "max_abs_difference": float(
            np.max(np.abs(standard_array - disabled_array))
        ),
        "comparison": "bitwise equality",
    }


def _run_unlocked(args) -> dict:
    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    w1 = manifest.loc[manifest.material_class.isin(W1_CLASSES)].copy()
    if len(w1) != 40 or w1.group_id.nunique() != 40:
        raise RuntimeError(f"W1 scoring requires 40 distinct groups; got {len(w1)}")
    class_counts = w1.material_class.value_counts().to_dict()
    if class_counts != {"MULTI": 24, "UCR": 16}:
        raise RuntimeError(f"W1 requires 16 UCR and 24 MULTI groups, got {class_counts}")

    import lab

    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("real W1 scoring requires S4LAB_DEVICE=cuda")
    encoder = lab.enc()
    encoder.bs = min(int(encoder.bs), 8)
    readout = lab.readout
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    args.output.mkdir(parents=True, exist_ok=True)
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # Pass 1: clean-only calibration, per method and group. No intervention
    # score is computed until each method's ε_M is frozen across all 40 groups.
    anchor_records = {method: {} for method in METHODS}
    calibration_hashes = {}
    first_clean = _load_clean(args.data_dir, w1.iloc[0])
    parity_images = np.stack(
        [
            np.asarray(
                lab.draw(
                    apply_fixed_renderer_fit(
                        first_clean[QUERY_START : QUERY_START + 240],
                        absolute_start=QUERY_START,
                        fit=fit_fixed_renderer(first_clean),
                    )
                )
            )
        ]
    )
    clear_parity = _clear_parity_check(
        encoder, parity_images, ledger=ledger
    )
    if not clear_parity["pass"]:
        raise RuntimeError("CLEAR disabled modification failed standard parity")

    for _, row in w1.iterrows():
        clean = _load_clean(args.data_dir, row)
        group_id = str(row.group_id)
        group_index = int(float(row.copy_group_index))
        for method in METHODS:
            encode = _encoder_for_method(
                encoder,
                "clear_pcw_k3" if method == "clear_pcw_k3" else "pcw_k3",
                ledger=ledger,
                purpose=f"W1 clean anchor calibration {group_id}/{method}",
            )
            raw_tokens, _audit = _clean_base_tokens(
                clean, group_index, lab.draw, encode
            )
            anchors, state, diagnostic = _method_anchor(
                raw_tokens, method, readout, group_id
            )
            anchor_records[method][group_id] = anchors["scores"]
            calibration_hashes[(method, group_id)] = diagnostic
            _save_state(_state_file(args.output, method, group_id), state)

    calibrations = {
        method: fit_method_scale_floor(
            anchor_records[method], method=method, expected_groups=40
        )
        for method in METHODS
    }

    # Pass 2: interventions reuse the stored clean PCW states and their hashes.
    method_w1a = {method: [] for method in METHODS}
    method_w1b = {method: [] for method in METHODS}
    method_group_diagnostics = {method: {} for method in METHODS}
    for _, row in w1.iterrows():
        clean = _load_clean(args.data_dir, row)
        group_id = str(row.group_id)
        group_index = int(float(row.copy_group_index))
        for method in METHODS:
            encode = _encoder_for_method(
                encoder,
                "clear_pcw_k3" if method == "clear_pcw_k3" else "pcw_k3",
                ledger=ledger,
                purpose=f"W1 interventions {group_id}/{method}",
            )
            state = _load_state(_state_file(args.output, method, group_id))
            expected_hash = calibration_hashes[(method, group_id)]["state_sha256"]
            records, w1b_record, diagnostic = _score_method_group(
                method=method,
                clean=clean,
                group_index=group_index,
                group_id=group_id,
                draw=lab.draw,
                readout=readout,
                encode=encode,
                state=state,
                expected_state_hash=expected_hash,
                calibration=calibrations[method],
            )
            method_w1a[method].extend(records)
            if w1b_record is not None:
                method_w1b[method].append(w1b_record)
            method_group_diagnostics[method][group_id] = diagnostic

    results = {}
    for method in METHODS:
        w1a = analyze_w1a(method_w1a[method])
        w1b = (
            analyze_w1b(method_w1b[method])
            if method_w1b[method]
            else {
                "primary": {
                    "n_groups": 0,
                    "estimates": {
                        "c_ctx": None,
                        "c_ctx_mask": None,
                        "c_ctx_minus_mask": None,
                    },
                    "groups": [],
                },
                "all_applicable": {"n_groups": 0, "groups": []},
                "quality_pass_groups": 0,
            }
        )
        # Routing is defined only for the preregistered PCW-k3 primary method.
        # Descriptive arms do not create alternate data-dependent routes.
        if method == "pcw_k3":
            route = (
                route_from_analyses(w1a, w1b)
                if w1b["primary"]["n_groups"] > 0
                else {"status": "W1B_NOT_ESTIMABLE"}
            )
        else:
            route = {"status": "DESCRIPTIVE_ONLY_NO_ROUTING"}
        results[method] = {
            "epsilon_m_calibration": calibrations[method],
            "w1a": w1a,
            "w1b": w1b,
            "routing": route,
            "group_diagnostics": method_group_diagnostics[method],
        }

    report = {
        "status": "SCORED",
        "contract": {
            "methods": list(METHODS),
            "epsilon_m_source": "method-specific A-arm clean anchor IQRs from all 40 W1 groups",
            "anchor_slots": [0, 2, 3, 4, 6, 15, 16, 18, 19, 20, 21],
            "anchor_query_zone": [105, 135],
            "w1a_query_zone": [105, 135],
            "w1b_query_zone": [108, 132],
            "w1b_render_clipping_rule": (
                "each of the four unmasked 2x2 cells must have <=0.5 of "
                "points outside fixed ylim [0,1]; primary requires both seam "
                "quality and render criteria; all applicable groups are sensitivity"
            ),
            "w1a_q1_spike_truncation": (
                "reported per target/group; no exclusion; delta_q on "
                "untruncated groups is descriptive sensitivity only"
            ),
            "bootstrap_replicates": 10_000,
            "p5_inputs": (
                "none; Stage 5 is excluded from this runner's import paths and "
                "no P5 result files are referenced"
            ),
            "clear_parity": clear_parity,
            "material_manifest_sha256": sha256_file(args.materials),
            "runner_sha256": code_sha,
        },
        "results": results,
    }
    args.output.joinpath("S6_W1_scores_analysis.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


def run(args) -> dict:
    with kuo_gpu_slot_guard(
        agent="S6_W1",
        purpose="W1 clean calibration and intervention scoring",
    ):
        return _run_unlocked(args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
