#!/usr/bin/env python3
"""Descriptive S6-A3 W1a/W1b scoring across visual and raw representations.

This real-data entry point is gated by the same READY_TO_RUN review as the
primary W1 pipeline. It does not feed W1 routing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
STAGE4 = REPO / "research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN"
STAGE2 = REPO / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
for source in (HERE, STAGE4, STAGE2):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from prepare_materials import sha256_file
from run_s6_w1 import _load_clean, _prepare_group, _render_references
from s6_probe_backbones import (
    fit_probe_epsilon,
    score_common_anchor_bank,
    score_probe_tokens,
    w1a_effects_from_scores,
    w1b_context_effects,
)
from s6_scoring import encode_unique_images
from w1_probes import (
    QUERY_START,
    REFERENCE_STARTS,
    build_w1a,
)
from s6_w3_scoring import raw_window_tokens
from s6_runtime import kuo_gpu_slot_guard

PROBE_METHODS = (
    "clip",
    "dino_v1",
    "random_vit_seed20261213",
    "random_vit_seed20261214",
    "raw",
)
EXPECTED_CLASS_COUNTS = {"MULTI": 24, "UCR": 16}


def _array_sha(values: np.ndarray, dtype: str = "<f8") -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _write_encode_ledger(
    *,
    ledger: Path,
    method: str,
    images: np.ndarray,
    seconds: float,
) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "agent": "S6_W1_CROSS_BACKBONES",
        "host": "kuo",
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": f"S6-A3 W1 probe representation {method}",
        "model": method,
        "n_forward": int(len(images)),
        "gpu_seconds": round(float(seconds), 6),
        "device": "cuda",
        "inputs_sha256": _array_sha(images, "|u1")[:16],
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "status": "ok",
    }
    with ledger.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")


def _visual_encoder(method: str, clip_encoder, device: str):
    import torch

    from profile_backbones import (
        _clip_random_visual,
        _clip_tokens,
        _dino_encode,
        _dino_hub_model,
    )

    if method == "clip":
        def encode(images):
            with torch.inference_mode():
                result = clip_encoder.tokens(images, layers=(12,))[12]
            values = result.detach().float().cpu().numpy()
            if values.ndim == 4 and values.shape[1:3] == (15, 15):
                return values
            if values.ndim == 3 and values.shape[1] == 225:
                return values.reshape(len(images), 15, 15, -1)
            raise ValueError(f"CLIP returned invalid patch-token geometry {values.shape}")

        return encode, None

    if method == "dino_v1":
        model = _dino_hub_model(
            "facebookresearch/dino:main", "dino_vitb16", device
        )

        def encode(images):
            with torch.inference_mode():
                result = _dino_encode(
                    model, images, size=240, patch_size=16, device=device
                )
            return result.detach().float().cpu().numpy().reshape(len(images), 15, 15, -1)

        return encode, model

    if method.startswith("random_vit_seed"):
        seed = int(method.removeprefix("random_vit_seed"))
        model, visual = _clip_random_visual(seed, device)

        def encode(images):
            with torch.inference_mode():
                result = _clip_tokens(visual, images, device)
            return result.detach().float().cpu().numpy()

        return encode, model
    raise ValueError(f"unsupported visual representation {method}")


def _encode_named_images(
    named_images: dict[str, np.ndarray],
    *,
    encode,
    method: str,
    ledger: Path,
) -> tuple[dict[str, np.ndarray], dict]:
    import torch

    def encode_batched(images: np.ndarray) -> np.ndarray:
        outputs = []
        for begin in range(0, len(images), 8):
            batch = np.ascontiguousarray(images[begin : begin + 8])
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = encode(batch)
            torch.cuda.synchronize()
            _write_encode_ledger(
                ledger=ledger,
                method=method,
                images=batch,
                seconds=time.perf_counter() - started,
            )
            outputs.append(np.asarray(output, dtype=np.float32))
        return np.concatenate(outputs, axis=0)

    image_tokens, audit = encode_unique_images(named_images, encode_batched)
    flattened = {
        key: np.asarray(value, dtype=np.float32).reshape(225, -1)
        for key, value in image_tokens.items()
    }
    return flattened, audit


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


def _state_path(output: Path, method: str, group_id: str) -> Path:
    safe = "".join(character if character.isalnum() or character in "_.-" else "_" for character in group_id)
    return output / "pcw_states_cross_backbone" / method / f"{safe}.npz"


def _raw_reference_tokens(references: np.ndarray) -> np.ndarray:
    return np.stack([raw_window_tokens(window) for window in np.asarray(references)])


def _encode_group(
    *,
    method: str,
    clean: np.ndarray,
    group_index: int,
    draw,
    encode,
    ledger: Path,
) -> tuple[dict, dict, dict, dict]:
    named_images, arm_keys, w1b_info = _prepare_group(clean, group_index, draw)
    token_map, audit = _encode_named_images(
        named_images,
        encode=encode,
        method=method,
        ledger=ledger,
    )
    return token_map, arm_keys, w1b_info, audit


def _raw_group(
    clean: np.ndarray, group_index: int, draw
) -> tuple[dict, dict, dict, dict]:
    _named_images, arm_keys, w1b_info = _prepare_group(clean, group_index, draw)
    token_map = {}
    for target in ("normal", "weak"):
        arms = build_w1a(clean, group_index=group_index, target=target)
        for name, arm in arms.items():
            keys = arm_keys[target][name]
            token_map[keys["query"]] = raw_window_tokens(arm.query)
            for key, window in zip(keys["references"], arm.references):
                token_map[key] = raw_window_tokens(window)
    if w1b_info["applicable"]:
        material = w1b_info["material"]
        for name, key in w1b_info["cell_keys"].items():
            token_map[key] = raw_window_tokens(material.windows[name])
        for name, key in w1b_info["masked_keys"].items():
            token_map[key] = raw_window_tokens(material.masked_windows[name])
    return token_map, arm_keys, w1b_info, {"raw_token_windows": len(token_map)}


def _references_from_map(token_map: dict, keys: list[str]) -> np.ndarray:
    return np.stack([token_map[key] for key in keys])


def _score_group(
    *,
    method: str,
    clean: np.ndarray,
    group_id: str,
    group_index: int,
    draw,
    readout,
    encode,
    ledger: Path,
    state,
    calibration: dict,
) -> tuple[list[dict], dict | None, dict]:
    if method == "raw":
        token_map, arm_keys, w1b_info, audit = _raw_group(
            clean, group_index, draw
        )
    else:
        token_map, arm_keys, w1b_info, audit = _encode_group(
            method=method,
            clean=clean,
            group_index=group_index,
            draw=draw,
            encode=encode,
            ledger=ledger,
        )
    group_calibration = calibration["groups"][str(group_id)]
    epsilon = float(calibration["epsilon_m"])
    anchor_iqr = float(group_calibration["iqr"])
    method_records = []
    for target in ("normal", "weak"):
        scores = {}
        for arm_name in ("A", "B", "C", "D"):
            keys = arm_keys[target][arm_name]
            query = token_map[keys["query"]]
            references = _references_from_map(token_map, keys["references"])
            scores[arm_name] = score_probe_tokens(
                query,
                references,
                REFERENCE_STARTS,
                query_start=QUERY_START,
                state=state,
                readout=readout,
                zone=(105, 135),
                device="cuda",
            )["score"]
        method_records.append(
            {
                **w1a_effects_from_scores(
                str(group_id),
                target,
                scores,
                epsilon_m=epsilon,
                anchor_iqr=anchor_iqr,
                ),
                "q1_spike_clipped_fraction": float(
                    w1b_info["w1a_q1_clipping"][target]["clipped_fraction"]
                ),
                "q1_spike_truncated": bool(
                    w1b_info["w1a_q1_clipping"][target]["clipped_fraction"] > 0
                ),
            }
        )

    w1b_record = None
    if w1b_info["applicable"]:
        references = _references_from_map(
            token_map, arm_keys["normal"]["A"]["references"]
        )
        anchor_scores = np.asarray(group_calibration["anchor_scores"], dtype=np.float64)
        baseline = float(anchor_scores.mean())
        cells = {}
        masked_cells = {}
        for cell, key in w1b_info["cell_keys"].items():
            cells[cell] = score_probe_tokens(
                token_map[key],
                references,
                REFERENCE_STARTS,
                query_start=QUERY_START,
                state=state,
                readout=readout,
                zone=(108, 132),
                device="cuda",
            )["score"]
        for cell, key in w1b_info["masked_keys"].items():
            masked_cells[cell] = score_probe_tokens(
                token_map[key],
                references,
                REFERENCE_STARTS,
                query_start=QUERY_START,
                state=state,
                readout=readout,
                zone=(108, 132),
                device="cuda",
            )["score"]
        w1b_record = w1b_context_effects(
            str(group_id),
            cells,
            masked_cells,
            anchor_mean=baseline,
            anchor_iqr=anchor_iqr,
            epsilon_m=epsilon,
        )
        w1b_record["quality_pass"] = bool(w1b_info["quality"]["pass"])
        w1b_record["render_clipping_fractions"] = dict(
            w1b_info["render_clipping_fractions"]["unmasked"]
        )
        w1b_record["masked_render_clipping_fractions"] = dict(
            w1b_info["render_clipping_fractions"]["masked"]
        )
        w1b_record["rendering_quality_pass"] = bool(
            all(
                fraction <= 0.50
                for fraction in w1b_record["render_clipping_fractions"].values()
            )
        )
        w1b_record["primary_quality_pass"] = bool(
            w1b_record["quality_pass"] and w1b_record["rendering_quality_pass"]
        )
        w1b_record["period"] = int(w1b_info["acf"]["period"])
    return method_records, w1b_record, {
        "image_or_raw_audit": audit,
        "w1b_applicable": bool(w1b_info["applicable"]),
        "w1b_quality_pass": (
            bool(w1b_info["quality"]["pass"]) if w1b_info["applicable"] else False
        ),
    }


def _clean_tokens(
    *,
    method: str,
    clean: np.ndarray,
    group_index: int,
    draw,
    encode,
    ledger: Path,
) -> tuple[np.ndarray, dict]:
    arm = build_w1a(clean, group_index=group_index, target="normal")["A"]
    if method == "raw":
        return _raw_reference_tokens(arm.references), {
            "raw_token_windows": len(arm.references)
        }
    images = _render_references(arm, clean, draw)
    named = {f"clean_reference/{index}": image for index, image in enumerate(images)}
    token_map, audit = _encode_named_images(
        named,
        encode=encode,
        method=method,
        ledger=ledger,
    )
    return np.stack([token_map[f"clean_reference/{index}"] for index in range(22)]), audit


def _run_unlocked(args) -> dict:
    if str(args.host) != "kuo":
        raise RuntimeError("S6-A3 W1 cross-backbone probes must remain on kuo")
    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("cross-backbone W1 probes require S4LAB_DEVICE=cuda")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("cross-backbone W1 probes require CUDA")
    import lab

    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    selected = manifest.loc[manifest.material_class.isin(EXPECTED_CLASS_COUNTS)].copy()
    if len(selected) != 40 or selected.group_id.nunique() != 40:
        raise RuntimeError("cross-backbone W1 requires the frozen 40-group manifest")
    counts = selected.material_class.value_counts().to_dict()
    if counts != EXPECTED_CLASS_COUNTS:
        raise RuntimeError(f"cross-backbone W1 material counts changed: {counts}")
    selected = selected.sort_values("group_id", kind="stable")
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    clip_encoder = lab.enc()
    clip_encoder.bs = min(int(clip_encoder.bs), 8)
    device = str(clip_encoder.device)
    anchor_scores = {method: {} for method in PROBE_METHODS}
    anchor_audits = {method: {} for method in PROBE_METHODS}

    for method in PROBE_METHODS:
        encode, model = (
            (None, None)
            if method == "raw"
            else _visual_encoder(method, clip_encoder, device)
        )
        for _, row in selected.iterrows():
            clean = _load_clean(args.data_dir, row)
            group_id = str(row.group_id)
            group_index = int(float(row.copy_group_index))
            clean_tokens, audit = _clean_tokens(
                method=method,
                clean=clean,
                group_index=group_index,
                draw=lab.draw,
                encode=encode,
                ledger=ledger,
            )
            anchors, state = score_common_anchor_bank(
                clean_tokens,
                REFERENCE_STARTS,
                readout=lab.readout,
                device="cuda",
            )
            anchor_scores[method][group_id] = anchors["scores"]
            anchor_audits[method][group_id] = audit
            _save_state(_state_path(args.output, method, group_id), state)
        del model, encode
        if method != "clip" and method != "raw":
            torch.cuda.empty_cache()

    calibrations = {
        method: fit_probe_epsilon(anchor_scores[method], method=method)
        for method in PROBE_METHODS
    }
    w1a_records = {method: [] for method in PROBE_METHODS}
    w1b_records = {method: [] for method in PROBE_METHODS}
    group_audits = {method: {} for method in PROBE_METHODS}
    for method in PROBE_METHODS:
        encode, model = (
            (None, None)
            if method == "raw"
            else _visual_encoder(method, clip_encoder, device)
        )
        for _, row in selected.iterrows():
            clean = _load_clean(args.data_dir, row)
            group_id = str(row.group_id)
            group_index = int(float(row.copy_group_index))
            records, w1b, audit = _score_group(
                method=method,
                clean=clean,
                group_id=group_id,
                group_index=group_index,
                draw=lab.draw,
                readout=lab.readout,
                encode=encode,
                ledger=ledger,
                state=_load_state(_state_path(args.output, method, group_id)),
                calibration=calibrations[method],
            )
            w1a_records[method].extend(records)
            if w1b is not None:
                w1b_records[method].append(w1b)
            group_audits[method][group_id] = audit
        del model, encode
        if method != "clip" and method != "raw":
            torch.cuda.empty_cache()

    method_results = {}
    for method in PROBE_METHODS:
        by_target = {
            target: [row for row in w1a_records[method] if row["target"] == target]
            for target in ("normal", "weak")
        }
        w1b = w1b_records[method]
        method_results[method] = {
            "epsilon_m_calibration": calibrations[method],
            "w1a": {
                target: {
                    "group_count": len(rows),
                    "group_effects": rows,
                    "mean_delta_q": float(np.mean([row["delta_q"] for row in rows])),
                    "mean_delta_r": float(np.mean([row["delta_r"] for row in rows])),
                    "mean_interaction": float(
                        np.mean([row["interaction"] for row in rows])
                    ),
                    "q1_spike_truncation": {
                        "group_target_count": sum(
                            row["q1_spike_clipped_fraction"] is not None
                            for row in rows
                        ),
                        "truncated_group_target_count": sum(
                            row["q1_spike_truncated"] for row in rows
                        ),
                        "truncated_group_target_fraction": (
                            float(np.mean([
                                row["q1_spike_truncated"] for row in rows
                            ]))
                            if rows
                            else None
                        ),
                        "untruncated_group_count": sum(
                            not row["q1_spike_truncated"] for row in rows
                        ),
                        "untruncated_delta_q_mean": (
                            float(np.mean([
                                row["delta_q"]
                                for row in rows
                                if not row["q1_spike_truncated"]
                            ]))
                            if any(not row["q1_spike_truncated"] for row in rows)
                            else None
                        ),
                    },
                }
                for target, rows in by_target.items()
            },
            "w1b": {
                "applicable_group_count": len(w1b),
                "quality_pass_group_count": sum(row["quality_pass"] for row in w1b),
                "rendering_pass_group_count": sum(
                    row["rendering_quality_pass"] for row in w1b
                ),
                "primary_group_count": sum(
                    row["primary_quality_pass"] for row in w1b
                ),
                "group_effects": w1b,
                "mean_c_ctx": float(np.mean([row["c_ctx"] for row in w1b]))
                if w1b
                else None,
                "mean_c_ctx_mask": float(
                    np.mean([row["c_ctx_mask"] for row in w1b])
                )
                if w1b
                else None,
            },
            "group_diagnostics": group_audits[method],
        }

    report = {
        "status": "DESCRIPTIVE_ONLY",
        "host": args.host,
        "routing": "not computed; these representation comparisons never enter W1 routing",
        "contract": {
            "methods": list(PROBE_METHODS),
            "probe_arms": "W1a A/B/C/D; W1b context and context-mask cells",
            "score": "PCW-k3, W240/stride 60, legal |delta start|>=240, P-only visual readout",
            "raw_tokens": "per 16-point column: 16 z-values plus 4 morphology and 4 FFT values",
            "epsilon_m": "separate clean A-anchor IQR 10th percentile for every representation/seed over all 40 W1 groups",
            "bootstrap_or_routing": "none; descriptive means only",
            "material_manifest_sha256": sha256_file(args.materials),
        },
        "methods": method_results,
    }
    args.output.joinpath("S6_W1_cross_backbone_descriptive.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


def run(args) -> dict:
    with kuo_gpu_slot_guard(
        agent="S6_W1_CROSS_BACKBONES",
        purpose="descriptive W1 cross-backbone scoring",
    ):
        return _run_unlocked(args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", choices=("kuo",), default="kuo")
    args = parser.parse_args()
    report = run(args)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "methods"},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
