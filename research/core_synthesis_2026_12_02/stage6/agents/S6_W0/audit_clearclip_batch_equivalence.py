#!/usr/bin/env python3
"""Verify batched CLEAR tokens and scores against completed W1 outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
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

from clearclip import (
    _clearclip_visual_tokens_single_batch,
    clearclip_visual_tokens,
)
from run_s6_w1 import (
    _load_clean,
    _load_state,
    _prepare_group,
    _score_method_group,
    _state_file,
)
from s6_runtime import kuo_gpu_slot_guard
from s6_scoring import encode_unique_images, state_sha256


GROUP_IDS = ("G013b81115915", "G3cc650798f69")
TOKEN_ATOL = 1e-5
SCORE_ATOL = 1e-6


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encode(visual, images: np.ndarray, *, device: str, batched: bool, batch_size: int):
    import torch

    with torch.inference_mode():
        if batched:
            tokens = clearclip_visual_tokens(
                visual,
                images,
                device=device,
                clear_last=True,
                batch_size=batch_size,
            )
        else:
            tokens = _clearclip_visual_tokens_single_batch(
                visual, images, device=device, clear_last=True
            )
    return tokens.detach().float().cpu().numpy().reshape(len(images), 15, 15, -1)


def _max_named_token_difference(left: dict, right: dict) -> float:
    if set(left) != set(right):
        raise AssertionError("reference and batched token maps have different keys")
    return max(
        float(np.max(np.abs(left[key] - right[key])))
        for key in left
    )


def _max_score_difference(left: dict, right: dict) -> float:
    if set(left) != set(right):
        raise AssertionError(
            f"reference and regenerated score arms differ: {set(left)} != {set(right)}"
        )
    return max(abs(float(left[key]) - float(right[key])) for key in left)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--w1-scores", type=Path, required=True)
    parser.add_argument("--w1-output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite equivalence audit: {args.output}")
    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("CLEAR equivalence audit requires S4LAB_DEVICE=cuda")

    w1_scores = json.loads(args.w1_scores.read_text())
    if w1_scores.get("status") != "SCORED":
        raise RuntimeError("W1 score output is not complete")
    material_sha = _sha256(args.materials)
    if w1_scores["contract"]["material_manifest_sha256"] != material_sha:
        raise RuntimeError("W1 scores and material manifest SHA-256 differ")

    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    selected = manifest.loc[manifest.group_id.isin(GROUP_IDS)].copy()
    if set(selected.group_id) != set(GROUP_IDS) or len(selected) != 2:
        raise RuntimeError("the two frozen W1 equivalence-test groups are unavailable")
    diagnostics = w1_scores["results"]["clear_pcw_k3"]["group_diagnostics"]
    for group_id in GROUP_IDS:
        if group_id not in diagnostics:
            raise RuntimeError(f"{group_id}: W1 CLEAR diagnostic is missing")

    import torch
    import lab

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CLEAR equivalence verification")

    report = {
        "status": "IN_PROGRESS",
        "purpose": (
            "effect-blind numerical parity: old full-batch CLEAR versus "
            "memory-bounded CLEAR; reproduce completed W1 CLEAR-k3 scores"
        ),
        "material_manifest_sha256": material_sha,
        "w1_scores_sha256": _sha256(args.w1_scores),
        "w1_runner_sha256": w1_scores["contract"]["runner_sha256"],
        "clearclip_source_sha256": _sha256(HERE / "clearclip.py"),
        "audit_script_sha256": _sha256(Path(__file__).resolve()),
        "batch_size": args.batch_size,
        "token_max_abs_tolerance": TOKEN_ATOL,
        "score_max_abs_tolerance": SCORE_ATOL,
        "group_ids": list(GROUP_IDS),
        "groups": [],
    }
    failures = []

    with kuo_gpu_slot_guard(
        agent="S6_CLEAR_BATCH_EQUIVALENCE",
        purpose="two-group CLEAR token/score parity before W1c or W3 scoring",
    ):
        encoder = lab.enc()
        encoder.bs = min(int(encoder.bs), 8)
        device = str(encoder.device)
        if device != "cuda":
            raise RuntimeError(f"expected CUDA encoder, got {device}")
        method_result = w1_scores["results"]["clear_pcw_k3"]
        calibration = method_result["epsilon_m_calibration"]
        expected_w1a = {
            target: {
                row["group_id"]: row["raw_scores"]
                for row in method_result["w1a"]["targets"][target]["groups"]
            }
            for target in ("normal", "weak")
        }
        expected_w1b = {
            row["group_id"]: row
            for row in method_result["w1b"]["all_applicable"]["groups"]
        }

        for _, row in selected.sort_values("group_id", kind="stable").iterrows():
            group_id = str(row.group_id)
            clean = _load_clean(args.data_dir, row)
            named_images, _, prepared_w1b = _prepare_group(
                clean, int(float(row.copy_group_index)), lab.draw
            )
            old_tokens, old_audit = encode_unique_images(
                named_images,
                lambda batch: _encode(
                    encoder.visual,
                    batch,
                    device=device,
                    batched=False,
                    batch_size=args.batch_size,
                ),
            )
            new_tokens, new_audit = encode_unique_images(
                named_images,
                lambda batch: _encode(
                    encoder.visual,
                    batch,
                    device=device,
                    batched=True,
                    batch_size=args.batch_size,
                ),
            )
            if old_audit != new_audit:
                raise AssertionError(f"{group_id}: reference image dedup changed")
            token_difference = _max_named_token_difference(old_tokens, new_tokens)

            state_path = _state_file(
                args.w1_output_dir, "clear_pcw_k3", group_id
            )
            state = _load_state(state_path)
            expected_hash = state_sha256(state)
            w1a_records, w1b_record, diagnostics_out = _score_method_group(
                method="clear_pcw_k3",
                clean=clean,
                group_index=int(float(row.copy_group_index)),
                group_id=group_id,
                draw=lab.draw,
                readout=lab.readout,
                encode=lambda batch: _encode(
                    encoder.visual,
                    batch,
                    device=device,
                    batched=True,
                    batch_size=args.batch_size,
                ),
                state=state,
                expected_state_hash=expected_hash,
                calibration=calibration,
            )
            if not diagnostics_out["pcw_state_pass_comparison"]["pass"]:
                raise AssertionError(f"{group_id}: the saved W1 PCW state did not reproduce")

            score_differences = {}
            for record in w1a_records:
                target = record["target"]
                reference_scores = expected_w1a[target].get(group_id)
                if reference_scores is None:
                    raise RuntimeError(
                        f"{group_id}/{target}: completed W1 CLEAR scores are missing"
                    )
                score_differences[f"w1a_{target}"] = _max_score_difference(
                    reference_scores, record["raw_scores"]
                )

            w1b_difference = None
            if prepared_w1b["applicable"]:
                reference_w1b = expected_w1b.get(group_id)
                if reference_w1b is None or w1b_record is None:
                    raise RuntimeError(f"{group_id}: W1b score comparison is missing")
                w1b_difference = max(
                    _max_score_difference(
                        reference_w1b["cells"], w1b_record["z_cells"]
                    ),
                    _max_score_difference(
                        reference_w1b["masked_cells"],
                        w1b_record["z_masked_cells"],
                    ),
                )
                score_differences["w1b_cells_and_masked_cells"] = w1b_difference

            score_difference = max(score_differences.values())
            group_report = {
                "group_id": group_id,
                "unique_image_count": int(old_audit["unique_image_count"]),
                "w1b_applicable": bool(prepared_w1b["applicable"]),
                "token_max_abs_difference": token_difference,
                "score_max_abs_difference": score_difference,
                "score_max_abs_difference_by_part": score_differences,
                "pcw_state_reproduced": True,
            }
            report["groups"].append(group_report)
            if token_difference > TOKEN_ATOL:
                failures.append(
                    f"{group_id}: token difference {token_difference:.9g} > {TOKEN_ATOL}"
                )
            if score_difference > SCORE_ATOL:
                failures.append(
                    f"{group_id}: score difference {score_difference:.9g} > {SCORE_ATOL}"
                )
            del old_tokens, new_tokens, named_images, clean
            torch.cuda.empty_cache()

    report["status"] = (
        "PASS_CLEAR_BATCH_EQUIVALENCE" if not failures else "FAIL_CLEAR_BATCH_EQUIVALENCE"
    )
    report["failures"] = failures
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
