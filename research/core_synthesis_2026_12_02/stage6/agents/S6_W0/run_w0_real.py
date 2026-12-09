#!/usr/bin/env python3
"""Run W0 technical checks on the frozen W1 material manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from clearclip import clearclip_visual_tokens
from w0_checks import (
    central_patch_pixel_check,
    readout_parity_fixture,
    renderer_clip_check,
    sham_input_check,
    token_independence_check,
    w1a_target_pixel_check,
)
from s6_scoring import fit_pcw_state, state_sha256
from w1_probes import (
    PREF_LENGTH,
    QUERY_START,
    acf_period,
    apply_fixed_renderer_fit,
    build_w1a,
    build_w1b,
    fit_fixed_renderer,
    outside_window_sham,
    render_w1b_images,
    seam_quality,
)


def _sha256_array(values: np.ndarray, dtype: str | None = None) -> str:
    array = np.ascontiguousarray(
        np.asarray(values, dtype=dtype) if dtype is not None else np.asarray(values)
    )
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _manifest_integer(value, name: str) -> int:
    numeric = float(value)
    if not np.isfinite(numeric) or numeric != int(numeric):
        raise ValueError(f"{name} must be a finite integer, got {value!r}")
    return int(numeric)


def _load_material(data_dir: Path, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    path = data_dir / f"{str(row.series_id).removesuffix('.csv')}.csv"
    frame = pd.read_csv(path, usecols=["Data", "Label"])
    data = frame["Data"].to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.int64)
    begin, end = int(row.interval_start), int(row.interval_end)
    segment = data[begin:end]
    segment_labels = labels[begin:end]
    if len(segment) != PREF_LENGTH or np.any(segment_labels != 0):
        raise RuntimeError(f"{row.series_id}: W1 clean interval failed label oracle")
    actual_sha = _sha256_array(segment, "<f8")
    expected_sha = str(row.segment_sha256_le_f64)
    if actual_sha != expected_sha:
        raise RuntimeError(f"{row.series_id}: segment SHA does not match manifest")
    return segment, segment_labels


def _render_w1a_query(arm, clean: np.ndarray, draw) -> np.ndarray:
    fit = fit_fixed_renderer(clean)
    return np.asarray(draw(
        apply_fixed_renderer_fit(
            arm.query, absolute_start=QUERY_START, fit=fit
        )
    ))


def _render_w1a_references(arm, clean: np.ndarray, draw) -> np.ndarray:
    fit = fit_fixed_renderer(clean)
    return np.stack(
        [
            draw(
                apply_fixed_renderer_fit(
                    window, absolute_start=int(start), fit=fit
                )
            )
            for window, start in zip(arm.references, arm.reference_starts)
        ]
    )


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def _append_ledger(
    *,
    ledger: Path,
    agent: str,
    purpose: str,
    images: np.ndarray,
    seconds: float,
    layers: tuple[int, ...],
    code_sha: str,
) -> None:
    import datetime

    record = {
        "agent": agent,
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "purpose": purpose,
        "n_forward": int(len(images)),
        "gpu_seconds": round(float(seconds), 6),
        "device": "cuda",
        "code_sha256": code_sha,
        "inputs_sha256": _sha256_array(images)[:16],
        "layers": list(layers),
        "status": "ok",
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _encode_tokens(encoder, images: np.ndarray, *, ledger: Path, purpose: str) -> np.ndarray:
    import torch

    batch_size = int(getattr(encoder, "bs", 8))
    output = []
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for begin in range(0, len(images), batch_size):
        batch = np.ascontiguousarray(images[begin : begin + batch_size])
        _sync("cuda")
        start = time.perf_counter()
        with torch.inference_mode():
            values = encoder.tokens(batch, layers=(12,))[12]
        _sync("cuda")
        elapsed = time.perf_counter() - start
        tokens = values.detach().float().cpu().numpy().reshape(len(batch), 225, -1)
        output.append(tokens)
        _append_ledger(
            ledger=ledger,
            agent="S6_W0",
            purpose=purpose,
            images=batch,
            seconds=elapsed,
            layers=(12,),
            code_sha=code_sha,
        )
    return np.concatenate(output, axis=0)


def run(args) -> dict:
    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    w1 = manifest.loc[manifest.material_class.isin(("UCR", "MULTI"))].copy()
    if len(w1) != 40 or w1.group_id.nunique() != 40:
        raise RuntimeError(f"W0 requires exactly 40 W1 groups; got {len(w1)}")

    # S4_MAIN lab path and its fixed renderer/encoder are configured by the
    # remote launcher using the documented S4LAB_* environment variables.
    import lab

    real_root = Path(os.environ.get("S4LAB_SP", ""))
    if not real_root.is_dir():
        raise RuntimeError("S4LAB_SP must point to the remote S4 lab scratchpad")
    if args.encode_token_contract and os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("real token-contract checks require S4LAB_DEVICE=cuda")
    encoder = None
    if args.encode_token_contract:
        encoder = lab.enc()
        encoder.bs = min(int(encoder.bs), 8)
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )

    central_checks = {}
    sham_checks = {}
    quality_checks = {}
    token_checks = {}
    w1a_pixel_checks = {}
    renderer_clipping = {}
    group_diagnostics = []
    applicable_groups = 0
    quality_pass_groups = 0

    for _, row in w1.iterrows():
        clean, _labels = _load_material(args.data_dir, row)
        period = acf_period(clean)
        stored_applicable = str(row.w1b_applicable).lower() in ("true", "1")
        if bool(period["applicable"]) != stored_applicable:
            raise RuntimeError(f"{row.series_id}: manifest ACF applicability mismatch")

        if period["period"] is not None:
            w1b = build_w1b(
                clean,
                period=int(period["period"]),
                acf_at_period=float(period["acf_at_period"]),
            )
            w1b_images = render_w1b_images(w1b, clean, lab.draw)
            central = central_patch_pixel_check(w1b_images)
            central_checks[str(row.group_id)] = central
            quality = seam_quality(w1b, clean)
            quality_checks[str(row.group_id)] = quality
            w1b_fit = fit_fixed_renderer(clean)
            clipped_values = {
                f"w1b:{name}": apply_fixed_renderer_fit(
                    values, absolute_start=QUERY_START, fit=w1b_fit
                )
                for name, values in w1b.windows.items()
            }
            clipped_values.update(
                {
                    f"w1b_masked:{name}": apply_fixed_renderer_fit(
                        values, absolute_start=QUERY_START, fit=w1b_fit
                    )
                    for name, values in w1b.masked_windows.items()
                }
            )
            if bool(period["applicable"]):
                applicable_groups += 1
                quality_pass_groups += int(bool(quality["pass"]))
        else:
            central_checks[str(row.group_id)] = {
                "pass": None,
                "reason": "no_acf_period",
            }
            quality_checks[str(row.group_id)] = {
                "pass": False,
                "reason": "no_acf_period",
            }
            clipped_values = {}

        group_index = _manifest_integer(
            row.copy_group_index, "copy_group_index"
        )
        pixel_results = {}
        for target in ("normal", "weak"):
            arms = build_w1a(clean, group_index=group_index, target=target)
            q0_image = _render_w1a_query(arms["A"], clean, lab.draw)
            q1_image = _render_w1a_query(arms["C"], clean, lab.draw)
            pixel_results[target] = w1a_target_pixel_check(q0_image, q1_image)
            fit = fit_fixed_renderer(clean)
            clipped_values[f"w1a:{target}:Q0"] = apply_fixed_renderer_fit(
                arms["A"].query, absolute_start=QUERY_START, fit=fit
            )
            clipped_values[f"w1a:{target}:Q1"] = apply_fixed_renderer_fit(
                arms["C"].query, absolute_start=QUERY_START, fit=fit
            )
        w1a_pixel_checks[str(row.group_id)] = {
            "pass": bool(all(value["pass"] for value in pixel_results.values())),
            "targets": pixel_results,
        }
        renderer_clipping[str(row.group_id)] = renderer_clip_check(clipped_values)

        fit = fit_fixed_renderer(clean)
        query_raw = clean[QUERY_START : QUERY_START + 240].copy()
        baseline_image = lab.draw(
            apply_fixed_renderer_fit(
                query_raw, absolute_start=QUERY_START, fit=fit
            )
        )
        sham_series = outside_window_sham(
            clean, query_start=QUERY_START, sham_start=900
        )
        sham_image = lab.draw(
            apply_fixed_renderer_fit(
                sham_series[QUERY_START : QUERY_START + 240],
                absolute_start=QUERY_START,
                fit=fit,
            )
        )
        sham_checks[str(row.group_id)] = sham_input_check(
            baseline_image, sham_image
        )

        if encoder is not None:
            per_target = {}
            for target in ("normal", "weak"):
                arms = build_w1a(
                    clean, group_index=group_index, target=target
                )
                image_pairs = {}
                for query_level, left_arm, right_arm in (
                    (0, arms["A"], arms["B"]),
                    (1, arms["C"], arms["D"]),
                ):
                    left_query = _render_w1a_query(left_arm, clean, lab.draw)
                    right_query = _render_w1a_query(right_arm, clean, lab.draw)
                    if not np.array_equal(left_query, right_query):
                        raise AssertionError("W1a query rendering changed across R")
                    pair_images = np.stack([left_query, right_query])
                    pair_tokens = _encode_tokens(
                        encoder,
                        pair_images,
                        ledger=ledger,
                        purpose=f"W0 token independence query {row.group_id} {target} Q{query_level}",
                    )
                    image_pairs[f"q{query_level}"] = pair_tokens

                ref_pair_tokens = {}
                for r_level, q0_arm, q1_arm in (
                    ("r0", arms["A"], arms["C"]),
                    ("r1", arms["B"], arms["D"]),
                ):
                    q0_ref_images = _render_w1a_references(q0_arm, clean, lab.draw)
                    q1_ref_images = _render_w1a_references(q1_arm, clean, lab.draw)
                    if not np.array_equal(q0_ref_images, q1_ref_images):
                        raise AssertionError(
                            f"W1a reference rendering changed across Q for {r_level}"
                        )
                    duplicated = np.stack(
                        [q0_ref_images, q1_ref_images], axis=1
                    ).reshape(-1, *q0_ref_images.shape[1:])
                    ref_pair_tokens[r_level] = _encode_tokens(
                        encoder,
                        duplicated,
                        ledger=ledger,
                        purpose=f"W0 token independence reference {row.group_id} {target} {r_level}",
                    )
                per_target[target] = token_independence_check(
                    query_tokens_q0_r0=image_pairs["q0"][0],
                    query_tokens_q0_r1=image_pairs["q0"][1],
                    query_tokens_q1_r0=image_pairs["q1"][0],
                    query_tokens_q1_r1=image_pairs["q1"][1],
                    reference_tokens_q0_r0=ref_pair_tokens["r0"][0::2],
                    reference_tokens_q1_r0=ref_pair_tokens["r0"][1::2],
                    reference_tokens_q0_r1=ref_pair_tokens["r1"][0::2],
                    reference_tokens_q1_r1=ref_pair_tokens["r1"][1::2],
                )
                clean_a_references = ref_pair_tokens["r0"][0::2]
                fitted_state = fit_pcw_state(clean_a_references)
                per_target[target]["pcw_clean_a_fit"] = {
                    "reference_token_sha256": _sha256_array(
                        clean_a_references, "<f4"
                    ),
                    "state_sha256": state_sha256(fitted_state),
                    "reference_count": int(len(clean_a_references)),
                    "patch_count": int(clean_a_references.shape[1]),
                    "feature_dimension": int(clean_a_references.shape[2]),
                    "fit_source": "actual encoded clean A-arm reference tokens",
                }
            token_checks[str(row.group_id)] = {
                "pass": bool(all(result["pass"] for result in per_target.values())),
                "targets": per_target,
                "pcw_state_status": "MEASURED_FROM_CLEAN_A_REFERENCE_TOKENS",
            }

        group_diagnostics.append(
            {
                "series_id": str(row.series_id),
                "group_id": str(row.group_id),
                "material_class": str(row.material_class),
                "w1b_period": period["period"],
                "w1b_acf_at_period": period["acf_at_period"],
                "w1b_applicable": bool(period["applicable"]),
                "w1b_quality_pass": quality_checks[str(row.group_id)]["pass"],
            }
        )

    parity = readout_parity_fixture(lab)
    token_pass = (
        bool(token_checks) and all(result["pass"] for result in token_checks.values())
        if args.encode_token_contract
        else None
    )
    report = {
        "status": "PASS_W0_TECHNICAL_CHECKS",
        "checks": {
            "q_r_token_independence": {
                "status": "PASS" if token_pass else "NOT_RUN",
                "groups_checked": int(len(token_checks)),
                "details": token_checks,
            },
            "w1b_central_column_7_pixels": {
                "status": (
                    "PASS"
                    if any(result["pass"] is not None for result in central_checks.values())
                    and all(
                        result["pass"]
                        for result in central_checks.values()
                        if result["pass"] is not None
                    )
                    else "NOT_APPLICABLE"
                    if all(result["pass"] is None for result in central_checks.values())
                    else "FAIL"
                ),
                "group_count": int(len(central_checks)),
                "details": central_checks,
            },
            "w1a_q_target_pixels": {
                "status": (
                    "PASS"
                    if all(result["pass"] for result in w1a_pixel_checks.values())
                    else "FAIL"
                ),
                "group_count": int(len(w1a_pixel_checks)),
                "columns_checked": [96, 144],
                "details": w1a_pixel_checks,
            },
            "renderer_ylim_clipping": {
                "status": "DIAGNOSTIC_ONLY_NO_MATERIAL_FILTERING",
                "ylim": [0.0, 1.0],
                "details": renderer_clipping,
            },
            "outside_window_sham": {
                "status": "PASS"
                if all(result["pass"] for result in sham_checks.values())
                else "FAIL",
                "group_count": int(len(sham_checks)),
                "details": sham_checks,
            },
            "p_only_lmp_readout_parity_fixture": {
                "status": "PASS" if parity["pass"] else "FAIL",
                "details": parity,
            },
            "w1b_quality_contract": {
                "status": (
                    "PASS"
                    if quality_pass_groups == applicable_groups
                    else "DIAGNOSTIC_FAILURES"
                ),
                "applicable_groups": int(applicable_groups),
                "passing_groups": int(quality_pass_groups),
                "details": quality_checks,
            },
        },
        "w1b_acf_applicable_groups": int(applicable_groups),
        "w1b_quality_pass_groups": int(quality_pass_groups),
        "groups": group_diagnostics,
        "material_manifest_sha256": hashlib.sha256(args.materials.read_bytes()).hexdigest(),
        "effect_metrics_computed": False,
        "delta_q_computed": False,
        "delta_r_computed": False,
        "c_ctx_computed": False,
        "vus_computed": False,
    }
    # Do not mark the overall run as passing when any requested technical
    # equality check fails; quality-contract misses are counts, not failures.
    technical_pass = (
        parity["pass"]
        and all(
            result["pass"]
            for result in central_checks.values()
            if result["pass"] is not None
        )
        and all(result["pass"] for result in sham_checks.values())
        and all(result["pass"] for result in w1a_pixel_checks.values())
        and (token_pass is None or token_pass)
    )
    report["status"] = "PASS_W0_TECHNICAL_CHECKS" if technical_pass else "FAIL_W0_TECHNICAL_CHECKS"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--encode-token-contract",
        action="store_true",
        help="encode real W1a images to verify exact Q/R token independence",
    )
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
