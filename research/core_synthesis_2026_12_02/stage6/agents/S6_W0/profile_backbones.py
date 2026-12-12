#!/usr/bin/env python3
"""Remote profiler for CLIP, DINO v1/v2, random ViT, and CLEAR-k3."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from clearclip import clearclip_visual_tokens

PROFILE_REPEATS = 3
PROFILE_BATCH = 8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _sync() -> None:
    torch.cuda.synchronize()


def _ledger(
    *,
    ledger: Path,
    purpose: str,
    model: str,
    images: np.ndarray,
    seconds: float,
    code_sha: str,
) -> None:
    record = {
        "agent": "S6_W0",
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": purpose,
        "model": model,
        "n_forward": int(len(images)),
        "gpu_seconds": round(float(seconds), 6),
        "device": "cuda",
        "code_sha256": code_sha,
        "inputs_sha256": _sha256_array(images)[:16],
        "status": "ok",
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def _material_images(manifest: Path, data_dir: Path, lab) -> list[dict]:
    frame = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    selected = []
    for material_class in ("UCR", "MULTI"):
        rows = frame.loc[frame.material_class.eq(material_class)].sort_values(
            ["family", "group_id"], kind="stable"
        )
        if rows.empty:
            raise ValueError(f"material manifest lacks {material_class}")
        row = rows.iloc[0]
        source = data_dir / f"{str(row.series_id).removesuffix('.csv')}.csv"
        values = pd.read_csv(source, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
        lo, hi = int(row.interval_start), int(row.interval_end)
        clean = values[lo:hi]
        if len(clean) != 1740:
            raise ValueError(f"{row.series_id}: expected 1740-point material")
        normalized = lab.own(clean)
        images, starts = lab.render(normalized, W=240, S=60, px=240)
        if images.shape != (26, 240, 240) or len(starts) != 26:
            raise AssertionError("profiler material must produce 26 stride-60 windows")
        selected.append(
            {
                "material_class": material_class,
                "series_id": str(row.series_id),
                "group_id": str(row.group_id),
                "images": np.ascontiguousarray(images),
                "starts": starts.astype(int).tolist(),
            }
        )
    return selected


def _record_once(
    *,
    model: str,
    purpose: str,
    images: np.ndarray,
    encode_one_batch,
    ledger: Path,
    code_sha: str,
):
    elapsed = 0.0
    chunk_shapes = []
    for begin in range(0, len(images), PROFILE_BATCH):
        batch = np.ascontiguousarray(images[begin : begin + PROFILE_BATCH])
        _sync()
        start = time.perf_counter()
        with torch.inference_mode():
            result = encode_one_batch(batch)
        _sync()
        batch_seconds = time.perf_counter() - start
        elapsed += batch_seconds
        _ledger(
            ledger=ledger,
            purpose=purpose,
            model=model,
            images=batch,
            seconds=batch_seconds,
            code_sha=code_sha,
        )
        if isinstance(result, dict):
            geometry = {
                str(layer): list(value.shape)
                for layer, value in result.items()
            }
        else:
            geometry = list(result.shape)
        chunk_shapes.append(geometry)
        del result

    def combine_shapes(shapes):
        if not shapes:
            return []
        if isinstance(shapes[0], dict):
            combined = {}
            for layer in shapes[0]:
                first = shapes[0][layer]
                combined[layer] = [len(images), *first[1:]]
            return combined
        return [len(images), *shapes[0][1:]]

    return float(elapsed), {
        "combined": combine_shapes(chunk_shapes),
        "chunks": chunk_shapes,
    }


def _timed_model(
    *,
    model_name: str,
    model_tag: str,
    images: np.ndarray,
    encode_one_batch,
    ledger: Path,
    code_sha: str,
) -> dict:
    warm_seconds, warm_shape = _record_once(
        model=model_name,
        purpose=f"W0 profiler warmup {model_tag}",
        images=images,
        encode_one_batch=encode_one_batch,
        ledger=ledger,
        code_sha=code_sha,
    )
    trials = []
    output_shapes = []
    for repeat in range(PROFILE_REPEATS):
        elapsed, geometry = _record_once(
            model=model_name,
            purpose=f"W0 profiler trial {model_tag} {repeat + 1}",
            images=images,
            encode_one_batch=encode_one_batch,
            ledger=ledger,
            code_sha=code_sha,
        )
        trials.append(elapsed)
        output_shapes.append(geometry)
    median = float(np.median(trials))
    return {
        "model": model_name,
        "n_images": int(len(images)),
        "warmup_seconds": warm_seconds,
        "warmup_output_shape": warm_shape,
        "trial_seconds": trials,
        "trial_median_seconds": median,
        "seconds_per_image_median": median / len(images),
        "images_per_second_median": len(images) / median,
        "trial_output_shapes": output_shapes,
    }


def _clip_random_visual(seed: int, device: str):
    import open_clip

    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-16-plus-240",
        pretrained=None,
    )
    visual = model.visual
    if (
        tuple(visual.conv1.kernel_size) != (16, 16)
        or tuple(visual.conv1.stride) != (16, 16)
        or len(visual.transformer.resblocks) != 12
        or visual.positional_embedding.shape[0] != 226
        or visual.positional_embedding.shape[1] != 896
    ):
        raise RuntimeError("random CLIP control architecture differs from pinned ViT-B/16-plus-240")
    model.eval().to(device)
    return model, visual


def _clip_tokens(visual, images: np.ndarray, device: str):
    x = (
        torch.from_numpy(np.ascontiguousarray(images))
        .to(device)
        .float()
        .div_(255.0)
        .unsqueeze(1)
        .expand(-1, 3, -1, -1)
    )
    x = F.conv2d(x, visual.conv1.weight, visual.conv1.bias, stride=(16, 16))
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = visual.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(x.shape[0], -1, -1)
    x = torch.cat([cls, x], dim=1) + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)
    transformer = visual.transformer
    batch_first = bool(getattr(transformer, "batch_first", True))
    if not batch_first:
        x = x.transpose(0, 1)
    for block in transformer.resblocks:
        x = block(x)
    if not batch_first:
        x = x.transpose(0, 1)
    x = visual.ln_post(x)[:, 1:]
    return x.reshape(len(images), 15, 15, -1)


def _dino_input(images: np.ndarray, *, size: int) -> torch.Tensor:
    raw = torch.from_numpy(np.ascontiguousarray(images)).float().div_(255.0)
    raw = raw[:, None].expand(-1, 3, -1, -1)
    if size != 240:
        raw = F.interpolate(
            raw, size=(size, size), mode="bicubic", align_corners=False, antialias=True
        )
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=raw.dtype).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=raw.dtype).view(1, 3, 1, 1)
    return (raw - mean) / std


def _dino_encode(
    model,
    images: np.ndarray,
    *,
    size: int,
    patch_size: int,
    device: str,
):
    inputs = _dino_input(images, size=size).to(device)
    tokens = model.get_intermediate_layers(inputs, n=1)[0]
    expected_patches = (size // patch_size) ** 2
    if tokens.ndim != 3:
        raise RuntimeError(f"DINO returned non-sequence token geometry {tuple(tokens.shape)}")
    if tokens.shape[1] == expected_patches + 1:
        # facebookresearch/dino includes CLS in get_intermediate_layers; the
        # W3 representation contract is patch tokens only.
        tokens = tokens[:, 1:]
    if tokens.shape[1] != expected_patches:
        raise RuntimeError(
            f"DINO returned {tokens.shape[1]} tokens; expected "
            f"{expected_patches} patch tokens at {size}px / {patch_size}px"
        )
    return tokens


def _dino_hub_model(repo: str, entrypoint: str, device: str):
    model = torch.hub.load(repo, entrypoint, pretrained=True)
    model.eval().to(device)
    return model


def _hub_repo_revision(repo_dir: Path) -> str | None:
    if not repo_dir.is_dir():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return None


def _weight_artifacts() -> dict:
    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    result = {}
    candidates = {
        "dino_v1_vitb16": "dino_vitbase16_pretrain",
        "dinov2_vitb14": "dinov2_vitb14_pretrain",
    }
    for label, prefix in candidates.items():
        matches = sorted(checkpoints.glob(prefix + "*.pth"))
        if matches:
            path = matches[-1]
            result[label] = {
                "path": str(path),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        else:
            result[label] = {"status": "CHECKPOINT_FILE_NOT_FOUND"}
    return result


def _estimated_costs(seconds_per_image: dict[str, float]) -> dict:
    estimates = {}
    if "clip_l4_l8_l12" in seconds_per_image:
        estimates["W2_Q_101998_clip_layer4_8_12_minutes"] = (
            101_998 * seconds_per_image["clip_l4_l8_l12"] / 60.0
        )
    w3_models = {
        "DINOv1": "dino_v1",
        "random_seed_20261213": "random_vit_seed20261213",
        "random_seed_20261214": "random_vit_seed20261214",
        "DINOv2_sensitivity": "dinov2_vitb14",
    }
    for label, key in w3_models.items():
        if key in seconds_per_image:
            estimates[f"W3_12000_{label}_minutes"] = 12_000 * seconds_per_image[key] / 60.0
    if "clearclip_k3" in seconds_per_image:
        estimates["CLEAR_12000_extra_CLIP_forwards_minutes"] = (
            12_000 * seconds_per_image["clearclip_k3"] / 60.0
        )
    if "clip_l4_l8_l12" in seconds_per_image:
        estimates["W1_6000_CLIP_minutes"] = 6_000 * seconds_per_image["clip_l4_l8_l12"] / 60.0
    estimates["LEFT_k3_encoder_forwards"] = 0
    estimates["DENOISE_k3_encoder_forwards"] = 0
    estimates["HYDRA_model_download_bytes"] = 0
    estimates["VETime_inference"] = "not run by W0"
    return estimates


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("W0 profiler requires CUDA; no CPU fallback is permitted")
    torch.cuda.set_per_process_memory_fraction(0.08)
    device = "cuda"
    import lab

    encoder = lab.enc()
    encoder.bs = min(int(encoder.bs), 8)
    materials = _material_images(args.materials, args.data_dir, lab)
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ledger = args.ledger

    profiles = {}
    seconds_per_image = {}
    clip_visual = encoder.visual
    for material in materials:
        tag = material["material_class"]
        imgs = material["images"]
        profile = _timed_model(
            model_name="CLIP_ViT-B-16-plus-240",
            model_tag=f"{tag}_layer4_8_12",
            images=imgs,
            encode_one_batch=lambda batch: encoder.tokens(batch, layers=(4, 8, 12)),
            ledger=ledger,
            code_sha=code_sha,
        )
        profiles[f"{tag}/CLIP_layer4_8_12"] = profile
        seconds_per_image.setdefault("clip_l4_l8_l12", []).append(
            profile["seconds_per_image_median"]
        )

        clear_profile = _timed_model(
            model_name="CLIP_CLEAR_last_block",
            model_tag=f"{tag}_CLEAR_k3",
            images=imgs,
            encode_one_batch=lambda batch: clearclip_visual_tokens(
                clip_visual, batch, device=device
            ),
            ledger=ledger,
            code_sha=code_sha,
        )
        profiles[f"{tag}/CLEAR_k3"] = clear_profile
        seconds_per_image.setdefault("clearclip_k3", []).append(
            clear_profile["seconds_per_image_median"]
        )

        dino_model = _dino_hub_model(
            "facebookresearch/dino:main", "dino_vitb16", device
        )
        dino_profile = _timed_model(
            model_name="DINO_v1_ViT-B16",
            model_tag=f"{tag}_DINOv1_240",
            images=imgs,
            encode_one_batch=lambda batch: _dino_encode(
                dino_model, batch, size=240, patch_size=16, device=device
            ),
            ledger=ledger,
            code_sha=code_sha,
        )
        dino_profile["input_resolution"] = [240, 240]
        dino_profile["patch_grid"] = [15, 15]
        profiles[f"{tag}/DINOv1"] = dino_profile
        seconds_per_image.setdefault("dino_v1", []).append(
            dino_profile["seconds_per_image_median"]
        )
        del dino_model
        torch.cuda.empty_cache()

        dino2_model = _dino_hub_model(
            "facebookresearch/dinov2:main", "dinov2_vitb14", device
        )
        dino2_profile = _timed_model(
            model_name="DINOv2_ViT-B14_sensitivity",
            model_tag=f"{tag}_DINOv2_210",
            images=imgs,
            encode_one_batch=lambda batch: _dino_encode(
                dino2_model, batch, size=210, patch_size=14, device=device
            ),
            ledger=ledger,
            code_sha=code_sha,
        )
        dino2_profile["input_resolution"] = [210, 210]
        dino2_profile["patch_grid"] = [15, 15]
        dino2_profile["normalization"] = {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }
        profiles[f"{tag}/DINOv2_sensitivity"] = dino2_profile
        seconds_per_image.setdefault("dinov2_vitb14", []).append(
            dino2_profile["seconds_per_image_median"]
        )
        del dino2_model
        torch.cuda.empty_cache()

        for seed in (20261213, 20261214):
            random_model, random_visual = _clip_random_visual(seed, device)
            random_profile = _timed_model(
                model_name=f"Random_ViT-B-16-plus-240_seed{seed}",
                model_tag=f"{tag}_random_seed{seed}",
                images=imgs,
                encode_one_batch=lambda batch, visual=random_visual: _clip_tokens(
                    visual, batch, device
                ),
                ledger=ledger,
                code_sha=code_sha,
            )
            random_profile["seed"] = seed
            random_profile["patch_grid"] = [15, 15]
            profiles[f"{tag}/random_seed{seed}"] = random_profile
            seconds_per_image.setdefault(f"random_vit_seed{seed}", []).append(
                random_profile["seconds_per_image_median"]
            )
            del random_model, random_visual
            torch.cuda.empty_cache()

    seconds_per_image_median = {
        key: float(np.median(value)) for key, value in seconds_per_image.items()
    }
    repo_cache = Path(torch.hub.get_dir())
    report = {
        "status": "PASS_BACKBONE_PROFILE",
        "device": device,
        "torch_version": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0),
        "host_available_memory_gb_at_start": args.host_available_gb,
        "per_process_memory_fraction": 0.08,
        "profile_sequences": [
            {
                "material_class": row["material_class"],
                "series_id": row["series_id"],
                "group_id": row["group_id"],
                "n_images": int(len(row["images"])),
                "input_sha256": _sha256_array(row["images"]),
            }
            for row in materials
        ],
        "profiles": profiles,
        "median_seconds_per_image": seconds_per_image_median,
        "estimated_costs_from_profile": _estimated_costs(seconds_per_image_median),
        "dino_v1": {
            "official_source": "facebookresearch/dino",
            "entrypoint": "dino_vitb16",
            "input_resolution": [240, 240],
            "patch_grid_verified": all(
                item["warmup_output_shape"]["combined"] == [26, 225, 768]
                for key, item in profiles.items()
                if key.endswith("/DINOv1")
            ),
            "positional_interpolation": (
                "official DINO ViT interpolate_pos_encoding: bicubic, "
                "scale_factor from target 15/14 grid with +0.1 offset; "
                "no antialias argument in facebookresearch/dino"
            ),
            "input_normalization": {
                "grayscale": "replicate one channel to RGB",
                "scale": "uint8 / 255",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        },
        "dinov2_sensitivity": {
            "official_source": "facebookresearch/dinov2",
            "entrypoint": "dinov2_vitb14",
            "input_resolution": [210, 210],
            "patch_grid_verified": all(
                item["warmup_output_shape"]["combined"] == [26, 225, 768]
                for key, item in profiles.items()
                if key.endswith("/DINOv2_sensitivity")
            ),
            "positional_interpolation": (
                "official DINOv2 dynamic positional interpolation to the "
                "15x15 patch grid (repository implementation)"
            ),
        },
        "official_hub_revisions": {
            "dino": _hub_repo_revision(repo_cache / "facebookresearch_dino_main"),
            "dinov2": _hub_repo_revision(repo_cache / "facebookresearch_dinov2_main"),
        },
        "official_weight_artifacts": _weight_artifacts(),
        "compute_scope": "encoding time only; no W1/W3 scores or effect metrics",
        "effect_metrics_computed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl",
    )
    parser.add_argument("--host-available-gb", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
