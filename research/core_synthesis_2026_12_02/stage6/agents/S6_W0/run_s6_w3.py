#!/usr/bin/env python3
"""Unexecuted real-data W3 whole-sequence scoring entry point."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
STAGE4 = REPO / "research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN"
STAGE2 = REPO / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
for source in (HERE, STAGE4, STAGE2):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from prepare_w1c_materials import fixed_view_starts
from s6_analysis import paired_w3_comparisons
from s6_evaluation import evaluate_w3_group
from s6_w3_scoring import score_w3_feature_banks

W3_METHODS = (
    "clip",
    "clear",
    "dino",
    "dino_v2",
    "random_vit_seed20261213",
    "random_vit_seed20261214",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha(values: np.ndarray, dtype: str) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def render_view_batch(
    normalized: np.ndarray,
    starts: np.ndarray,
    *,
    draw: Callable,
    resample: Callable,
) -> np.ndarray:
    """Render one frozen 240-point W3 view batch with the Stage 4 pipeline."""
    images = []
    for raw_start in starts:
        start = int(raw_start)
        window = normalized[start : start + 240]
        if window.shape != (240,):
            raise ValueError(f"W3 view at {start} falls outside its sequence")
        image = np.asarray(draw(resample(window)))
        if image.shape != (240, 240) or image.dtype != np.uint8:
            raise ValueError("Stage 4 renderer must return 240x240 uint8 images")
        images.append(image)
    if not images:
        raise ValueError("cannot render an empty W3 batch")
    return np.stack(images)


def _encode_to_memmap(
    *,
    group_id: str,
    method: str,
    normalized: np.ndarray,
    starts: np.ndarray,
    output: Path,
    batch_size: int,
    draw: Callable,
    resample: Callable,
    encode: Callable[[np.ndarray], np.ndarray],
    ledger: Path,
) -> np.ndarray:
    safe_group = re.sub(r"[^A-Za-z0-9_.-]+", "_", group_id)
    feature_dir = output / "features" / safe_group
    feature_dir.mkdir(parents=True, exist_ok=True)
    destination = feature_dir / f"{method}.npy"
    mapped = None
    image_count = len(starts)
    for begin in range(0, image_count, batch_size):
        end = min(image_count, begin + batch_size)
        images = render_view_batch(
            normalized,
            starts[begin:end],
            draw=draw,
            resample=resample,
        )
        started = time.perf_counter()
        tokens = np.asarray(encode(images), dtype=np.float32)
        if (
            tokens.ndim != 3
            or len(tokens) != len(images)
            or tokens.shape[1] != 225
            or not np.isfinite(tokens).all()
        ):
            raise ValueError(f"{method}: encoder returned invalid patch tokens")
        if mapped is None:
            mapped = np.lib.format.open_memmap(
                destination,
                mode="w+",
                dtype=np.float16,
                shape=(image_count, 225, tokens.shape[-1]),
            )
        elif tokens.shape[-1] != mapped.shape[-1]:
            raise ValueError(f"{method}: token dimension changed between batches")
        mapped[begin:end] = tokens.astype(np.float16)
        if os.environ.get("S4LAB_DEVICE") == "cuda":
            import torch

            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "agent": "S6_W3",
                        "utc": dt.datetime.now(dt.timezone.utc).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        ),
                        "purpose": f"W3 whole-sequence encoding {group_id}/{method}",
                        "n_forward": len(images),
                        "gpu_seconds": round(float(elapsed), 6),
                        "device": os.environ.get("S4LAB_DEVICE", "unknown"),
                        "code_sha256": hashlib.sha256(
                            Path(__file__).read_bytes()
                        ).hexdigest(),
                        "inputs_sha256": _sha(images, "|u1")[:16],
                        "status": "ok",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    if mapped is None:
        raise AssertionError("W3 encoder did not process any windows")
    mapped.flush()
    del mapped
    return np.load(destination, mmap_mode="r", allow_pickle=False)


def _load_w3_group(data_dir: Path, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    source = data_dir / f"{str(row.series_id).removesuffix('.csv')}.csv"
    frame = pd.read_csv(source, usecols=["Data", "Label"])
    values = frame["Data"].to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.uint8)
    if (
        values.ndim != 1
        or values.shape != labels.shape
        or not np.isfinite(values).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError(f"{row.series_id}: invalid full-sequence W3 source")
    expected_hash = str(row.source_data_sha256)
    if _sha(values, "<f8") != expected_hash:
        raise RuntimeError(f"{row.series_id}: W3 source data hash mismatch")
    if len(values) != int(row.interval_length):
        raise RuntimeError(f"{row.series_id}: W3 whole-sequence length changed")
    return values, labels


def _visual_encoders(encoder, device: str) -> dict[str, Callable]:
    import torch

    from clearclip import clearclip_visual_tokens
    from profile_backbones import (
        _clip_random_visual,
        _clip_tokens,
        _dino_encode,
        _dino_hub_model,
    )

    def standard(images):
        with torch.inference_mode():
            output = encoder.tokens(images, layers=(12,))[12]
        return output.detach().float().cpu().numpy().reshape(len(images), 225, -1)

    visual = encoder.visual

    def clear(images):
        with torch.inference_mode():
            output = clearclip_visual_tokens(
                visual, images, device=device, clear_last=True
            )
        return output.detach().float().cpu().numpy().reshape(len(images), 225, -1)

    dino = _dino_hub_model(
        "facebookresearch/dino:main", "dino_vitb16", device
    )
    dino_v2 = _dino_hub_model(
        "facebookresearch/dinov2:main", "dinov2_vitb14", device
    )
    random_models = {
        seed: _clip_random_visual(seed, device) for seed in (20261213, 20261214)
    }

    def dino_encode(images):
        with torch.inference_mode():
            return _dino_encode(
                dino, images, size=240, patch_size=16, device=device
            ).detach().float().cpu().numpy()

    def dino_v2_encode(images):
        with torch.inference_mode():
            return _dino_encode(
                dino_v2, images, size=210, patch_size=14, device=device
            ).detach().float().cpu().numpy()

    def random_encoder(seed):
        model, random_visual = random_models[seed]

        def encode(images):
            with torch.inference_mode():
                return _clip_tokens(random_visual, images, device).detach().float().cpu().numpy().reshape(
                    len(images), 225, -1
                )

        return encode

    return {
        "clip": standard,
        "clear": clear,
        "dino": dino_encode,
        "dino_v2": dino_v2_encode,
        "random_vit_seed20261213": random_encoder(20261213),
        "random_vit_seed20261214": random_encoder(20261214),
        "_models": {
            "dino": dino,
            "dino_v2": dino_v2,
            **{f"random_{seed}": model for seed, (model, _) in random_models.items()},
        },
    }


def run(args) -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("real W3 scoring requires S4LAB_DEVICE=cuda")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("real W3 scoring requires CUDA; CPU fallback is forbidden")
    import lab

    from s6_w3_scoring import score_w3_feature_banks

    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    selected = manifest.loc[manifest.material_class.eq("W3_EXTRA")].copy()
    if len(selected) != 30 or selected.group_id.nunique() != 30:
        raise RuntimeError("W3 requires the 30 frozen W3_EXTRA source groups")
    encoder = lab.enc()
    encoder.bs = min(int(encoder.bs), 8)
    device = str(encoder.device)
    if device != "cuda":
        raise RuntimeError(f"unexpected Stage 4 encoder device {device}")
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    excluded = []
    paired = {
        contract: {method: [] for method in ("clip", "dino", "random_vit", "raw")}
        for contract in (
            "same_time_support_head",
            "native_reference_pipeline",
        )
    }
    encoder_set = None
    try:
        for _, row in selected.sort_values("group_id", kind="stable").iterrows():
            values, labels = _load_w3_group(args.data_dir, row)
            if not labels.any() or labels.all():
                evaluated = evaluate_w3_group(
                    str(row.group_id), labels, {}, vus_pr=lab.vus_pr
                )
                evaluated["series_id"] = str(row.series_id)
                results.append(evaluated)
                excluded.append(evaluated)
                continue
            starts = fixed_view_starts(len(values))
            normalized = lab.own(values)
            if encoder_set is None:
                encoder_set = _visual_encoders(encoder, device)
            token_banks = {}
            for method in W3_METHODS:
                token_banks[method] = _encode_to_memmap(
                    group_id=str(row.group_id),
                    method=method,
                    normalized=normalized,
                    starts=starts,
                    output=args.output,
                    batch_size=8,
                    draw=lab.draw,
                    resample=lab.resample,
                    encode=encoder_set[method],
                    ledger=ledger,
                )
            result = score_w3_feature_banks(
                group_id=str(row.group_id),
                series=values,
                labels=labels,
                starts=starts,
                token_banks=token_banks,
                readout=lab.readout,
                vus_pr=lab.vus_pr,
                hydra_repo=args.hydra_repo,
                device="cuda",
            )
            result["series_id"] = str(row.series_id)
            result["source_data_sha256_le_f64"] = _sha(values, "<f8")
            result["source_label_sha256_u8"] = _sha(labels, "u1")
            result["window_count"] = int(len(starts))
            result["window_rule"] = "stride 60, whole sequence, terminal window included"
            result["feature_files"] = {
                method: {
                    "path": str(
                        args.output
                        / "features"
                        / re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row.group_id))
                        / f"{method}.npy"
                    ),
                    "sha256": _sha256_file(
                        args.output
                        / "features"
                        / re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row.group_id))
                        / f"{method}.npy"
                    ),
                }
                for method in W3_METHODS
            }
            results.append(result)
            for contract, methods in result["_paired_rows"].items():
                for method, rows in methods.items():
                    paired[contract][method].extend(rows)
            del token_banks
            del normalized
    finally:
        if encoder_set is not None:
            del encoder_set
        torch.cuda.empty_cache()

    for result in results:
        result.pop("_paired_rows", None)
    scored = [result for result in results if result["status"] == "SCORED"]
    output = {
        "status": "SCORED" if scored else "NO_ELIGIBLE_GROUPS",
        "contract": {
            "sequence_scope": "entire selected W3_EXTRA DEV series",
            "window": 240,
            "stride": 60,
            "terminal_window_included": True,
            "random_vit_seeds": [20261213, 20261214],
            "random_seed_unit": "mean point score within group before metrics",
            "primary_comparisons": [
                "CLIP minus DINO",
                "CLIP minus random ViT",
                "CLIP minus raw",
            ],
            "bootstrap_unit": "source group",
            "bootstrap_replicates": 10_000,
            "gpu_device": device,
            "feature_storage_dtype": "float16",
            "hydra_primary_role": "descriptive sensitivity only",
        },
        "material_manifest_sha256": _sha256_file(args.materials),
        "eligible_group_count": len(scored),
        "excluded_group_count": len(excluded),
        "excluded_groups": [
            {
                "group_id": group["group_id"],
                "series_id": group["series_id"],
                "reason": group["exclusion_reason"],
            }
            for group in excluded
        ],
        "groups": results,
        "hydra_status_counts": {
            status: sum(
                group.get("hydra", {}).get("status") == status
                for group in scored
            )
            for status in ("CALLED", "INFEASIBLE")
        },
        "paired_primary_comparisons": (
            paired_w3_comparisons(paired) if scored else {}
        ),
    }
    args.output.joinpath("S6_W3_scores_analysis.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--hydra-repo",
        type=Path,
        default=(
            Path(os.environ["HYDRA_REPO"])
            if os.environ.get("HYDRA_REPO")
            else None
        ),
    )
    args = parser.parse_args()
    report = run(args)
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("groups", "paired_primary_comparisons")
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
