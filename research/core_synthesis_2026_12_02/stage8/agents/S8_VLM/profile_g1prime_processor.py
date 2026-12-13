#!/usr/bin/env python3
"""CPU-only exact processor token profile for the frozen G1-prime packets.

This profiles prompt/image preprocessing only. It never loads model weights or
performs inference. Set CUDA_VISIBLE_DEVICES empty before importing torch.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import statistics

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import PIL
from PIL import Image

from build_packet_manifest import _read_signal
from g1prime_contract import make_request
from packet_contract import MAX_OUTPUT_TOKENS, MODEL_ID, MODEL_REVISION
from render_packet import GLOBAL_SIZE, render_chart_png

DEFAULT_LOCAL_RESOLUTIONS = ((512, 256), (384, 192), (256, 128))
PROFILE_SCHEMA = "g1prime-processor-profile-v1"


def _canonical_json(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _png_data_uri(payload: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def _decode_data_uri(uri: str) -> bytes:
    prefix, separator, encoded = uri.partition(",")
    if prefix != "data:image/png;base64" or not separator:
        raise ValueError("expected a PNG data URI")
    return base64.b64decode(encoded, validate=True)


def _numeric_evidence(signal: np.ndarray, candidates: list[dict]) -> dict:
    measurements = []
    for candidate in candidates:
        start, end = int(candidate["start"]), int(candidate["end"])
        left = signal[max(0, start - 240) : start]
        right = signal[end : min(len(signal), end + 240)]
        reference = np.concatenate((left, right))
        reference = reference[np.isfinite(reference)]
        candidate_values = signal[start:end]
        missing_fraction = 1.0 - (
            np.isfinite(candidate_values).sum() / max(1, len(candidate_values))
        )
        reference_n = int(reference.size)

        median = mad = iqr = max_abs_robust_z = None
        if reference_n >= 30:
            median_value = float(np.median(reference))
            mad_value = float(np.median(np.abs(reference - median_value)))
            q25, q75 = np.quantile(reference, (0.25, 0.75))
            iqr_value = float(q75 - q25)
            scale = 1.4826 * mad_value if mad_value > 0 else iqr_value / 1.349
            median = round(median_value, 3)
            mad = round(mad_value, 3)
            iqr = round(iqr_value, 3)
            if scale > 0 and candidate_values.size:
                valid = np.isfinite(candidate_values)
                if valid.any():
                    max_abs_robust_z = round(
                        float(
                            np.max(
                                np.abs(candidate_values[valid] - median_value) / scale
                            )
                        ),
                        3,
                    )

        measurements.append(
            {
                "candidate_id": str(candidate["candidate_id"]),
                "evidence_id": f"EV-{candidate['candidate_id']}",
                "reference_n": reference_n,
                "reference_median": median,
                "reference_mad": mad,
                "reference_iqr": iqr,
                "max_abs_robust_z": max_abs_robust_z,
                "missing_fraction": round(float(missing_fraction), 3),
            }
        )
    return {"measurements": measurements}


def _render_images(
    signal: np.ndarray, candidates: list[dict], local_size: tuple[int, int]
) -> tuple[str, dict[str, str]]:
    global_png = render_chart_png(
        signal,
        candidates,
        width=GLOBAL_SIZE[0],
        height=GLOBAL_SIZE[1],
    )
    crops = {}
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        start, end = int(candidate["start"]), int(candidate["end"])
        crop_start = max(0, start - 240)
        crop_end = min(len(signal), end + 240)
        local_candidate = {
            "candidate_id": candidate_id,
            "start": start - crop_start,
            "end": end - crop_start,
        }
        crop_png = render_chart_png(
            signal[crop_start:crop_end],
            [local_candidate],
            width=local_size[0],
            height=local_size[1],
        )
        crops[candidate_id] = _png_data_uri(crop_png)
    return _png_data_uri(global_png), crops


def _to_transformers_messages(messages: list[dict]) -> tuple[list[dict], list[Image.Image]]:
    converted = []
    opened_images = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            converted.append(
                {
                    "role": message["role"],
                    "content": [{"type": "text", "text": content}],
                }
            )
            continue
        converted_content = []
        for item in content:
            if item["type"] == "text":
                converted_content.append({"type": "text", "text": item["text"]})
            elif item["type"] == "image_url":
                encoded = item["image_url"]["url"].partition(",")[2]
                image = Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")
                opened_images.append(image)
                converted_content.append({"type": "image", "image": image})
            else:
                raise ValueError(f"unsupported request content type: {item['type']}")
        converted.append({"role": message["role"], "content": converted_content})
    return converted, opened_images


def _processor_count(processor, request: dict, torch) -> dict:
    messages, opened_images = _to_transformers_messages(request["messages"])
    try:
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        input_ids = encoded["input_ids"]
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise RuntimeError(f"expected one tokenized request, got {tuple(input_ids.shape)}")
        input_tokens = int(input_ids.shape[-1])
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        image_token_count = (
            int((input_ids == image_token_id).sum().item())
            if isinstance(image_token_id, int)
            else None
        )
        image_grid = encoded.get("image_grid_thw")
        image_grid_thw = (
            image_grid.tolist()
            if image_grid is not None and hasattr(image_grid, "tolist")
            else None
        )
        if torch.cuda.is_initialized():
            raise RuntimeError("processor unexpectedly initialized CUDA")
        return {
            "input_tokens": input_tokens,
            "reserved_output_tokens": MAX_OUTPUT_TOKENS,
            "total_context_tokens": input_tokens + MAX_OUTPUT_TOKENS,
            "image_count": len(opened_images),
            "image_token_count": image_token_count,
            "image_grid_thw": image_grid_thw,
        }
    finally:
        for image in opened_images:
            image.close()


def _summary(rows: list[dict], max_model_len: int) -> dict:
    totals = [row["total_context_tokens"] for row in rows]
    return {
        "packet_count": len(rows),
        "min_total_context_tokens": min(totals),
        "median_total_context_tokens": int(statistics.median(totals)),
        "p95_total_context_tokens": int(np.quantile(totals, 0.95, method="higher")),
        "max_total_context_tokens": max(totals),
        "over_limit_packet_count": sum(total > max_model_len for total in totals),
    }


def _parse_resolutions(value: str) -> tuple[tuple[int, int], ...]:
    parsed = []
    for raw in value.split(","):
        try:
            width, height = (int(part) for part in raw.lower().split("x", 1))
        except (ValueError, TypeError) as exc:
            raise argparse.ArgumentTypeError(
                "local resolutions must be comma-separated WIDTHxHEIGHT pairs"
            ) from exc
        if width < 128 or height < 96:
            raise argparse.ArgumentTypeError("local resolution is below renderer minimum")
        parsed.append((width, height))
    if not parsed or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("local resolutions must be nonempty and unique")
    return tuple(parsed)


def profile(
    *,
    manifest_path: Path,
    data_dir: Path,
    output_path: Path,
    max_model_len: int,
    resolutions: tuple[tuple[int, int], ...],
    expected_manifest_sha256: str | None,
) -> dict:
    import torch
    import transformers
    from transformers import AutoProcessor

    if max_model_len != 32768:
        raise ValueError("G1-prime profile is frozen to max_model_len=32768")
    if resolutions != DEFAULT_LOCAL_RESOLUTIONS:
        raise ValueError(
            "profile all frozen local resolutions in descending order: "
            "512x256,384x192,256x128"
        )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized before CPU-only profile")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty for CPU-only profiling")

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = sha256(manifest_bytes).hexdigest()
    if expected_manifest_sha256 and manifest_sha != expected_manifest_sha256:
        raise RuntimeError(
            f"manifest SHA mismatch: expected {expected_manifest_sha256}, got {manifest_sha}"
        )
    manifest = json.loads(manifest_bytes)
    packets = manifest["packetization"]["packets"]
    contract_path = Path(__file__).with_name("g1prime_contract.py")
    whitelist_path = Path(__file__).with_name("packet_contract.py")
    renderer_path = Path(__file__).with_name("render_packet.py")
    profile_driver_sha256 = sha256(Path(__file__).read_bytes()).hexdigest()
    g1prime_contract_sha256 = sha256(contract_path.read_bytes()).hexdigest()
    whitelist_sha256 = sha256(whitelist_path.read_bytes()).hexdigest()
    renderer_sha256 = sha256(renderer_path.read_bytes()).hexdigest()
    if len(packets) != 64:
        raise RuntimeError(f"expected 64 frozen packets, found {len(packets)}")
    if whitelist_sha256 != manifest["implementation"]["packet_contract_sha256"]:
        raise RuntimeError("packet_contract.py differs from the manifest receipt")
    if renderer_sha256 != manifest["implementation"]["renderer_sha256"]:
        raise RuntimeError("render_packet.py differs from the manifest receipt")
    if tuple(manifest["packetization"]["global_image_size_px"]) != GLOBAL_SIZE:
        raise RuntimeError("manifest global image size does not match frozen renderer")
    if manifest.get("manifest_status") not in {
        "RECALL_CANDIDATE_MANIFEST_V2_READY",
        "RECALL_CANDIDATE_MANIFEST_V2_READY_FOR_COMMIT",
    }:
        raise RuntimeError("manifest v2 is not in the frozen ready state")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=False,
    )
    resolved_hashes = {
        getattr(getattr(processor, member, None), "init_kwargs", {}).get("_commit_hash")
        for member in ("tokenizer", "image_processor")
        if getattr(getattr(processor, member, None), "init_kwargs", {}).get("_commit_hash")
    }
    if resolved_hashes and resolved_hashes != {MODEL_REVISION}:
        raise RuntimeError(f"processor did not resolve to the pinned revision: {resolved_hashes}")

    packet_rows_by_arm = defaultdict(list)
    packet_rows_by_resolution = {size: [] for size in resolutions}
    global_image_hashes_checked = 0
    local_image_hashes_checked = 0
    expected_local_size = tuple(manifest["packetization"]["local_image_size_px"])
    for packet in packets:
        signal = _read_signal(
            data_dir,
            str(packet["series_id"]),
            int(packet["source_sequence_length"]),
            bool(packet["crop"]),
        )
        candidates = [
            {
                "candidate_id": str(row["candidate_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
            }
            for row in packet["candidates"]
        ]
        baseline_ids = [
            str(row["candidate_id"]) for row in packet["tier1_candidates"]
        ]
        k = int(packet["k_fixed_output_count"])
        evidence = _numeric_evidence(signal, candidates)

        global_png, first_size_crops = _render_images(
            signal, candidates, resolutions[0]
        )
        image_artifacts = packet.get("image_artifacts", {})
        expected_global_hash = image_artifacts.get("global_chart_sha256")
        if not expected_global_hash:
            raise RuntimeError(f"{packet['packet_id']}: manifest has no global chart hash")
        if sha256(_decode_data_uri(global_png)).hexdigest() != expected_global_hash:
            raise RuntimeError(f"{packet['packet_id']}: global chart hash differs from manifest")
        global_image_hashes_checked += 1
        if resolutions[0] == expected_local_size:
            expected_crop_hashes = image_artifacts.get("candidate_crop_sha256", {})
            if set(expected_crop_hashes) != set(first_size_crops):
                raise RuntimeError(f"{packet['packet_id']}: manifest local crop hash set differs")
            for candidate_id, uri in first_size_crops.items():
                if sha256(_decode_data_uri(uri)).hexdigest() != expected_crop_hashes[candidate_id]:
                    raise RuntimeError(
                        f"{packet['packet_id']}/{candidate_id}: local crop hash differs from manifest"
                    )
                local_image_hashes_checked += 1
        b2 = make_request(
            "B2",
            candidates,
            baseline_candidate_ids=baseline_ids,
            k=k,
            numeric_evidence=evidence,
        )
        v0 = make_request(
            "V0",
            candidates,
            baseline_candidate_ids=baseline_ids,
            k=k,
            global_chart=global_png,
        )
        packet_rows_by_arm["B2"].append(
            {"packet_id": packet["packet_id"], **_processor_count(processor, b2, torch)}
        )
        packet_rows_by_arm["V0"].append(
            {"packet_id": packet["packet_id"], **_processor_count(processor, v0, torch)}
        )

        for resolution in resolutions:
            crops = (
                first_size_crops
                if resolution == resolutions[0]
                else _render_images(signal, candidates, resolution)[1]
            )
            v1 = make_request(
                "V1",
                candidates,
                baseline_candidate_ids=baseline_ids,
                k=k,
                numeric_evidence=evidence,
                global_chart=global_png,
                candidate_crops=crops,
            )
            packet_rows_by_resolution[resolution].append(
                {
                    "packet_id": packet["packet_id"],
                    "candidate_count": len(candidates),
                    "k": k,
                    **_processor_count(processor, v1, torch),
                }
            )
        del signal, global_png, first_size_crops, evidence, candidates

    base_summaries = {
        arm: _summary(packet_rows_by_arm[arm], max_model_len)
        for arm in ("B2", "V0")
    }
    resolution_summaries = {}
    for resolution in resolutions:
        key = f"{resolution[0]}x{resolution[1]}"
        resolution_summaries[key] = {
            **_summary(packet_rows_by_resolution[resolution], max_model_len),
            "common_resolution_fits_all_packets": all(
                row["total_context_tokens"] <= max_model_len
                for row in packet_rows_by_resolution[resolution]
            ),
        }

    selected_resolution = next(
        (
            f"{width}x{height}"
            for width, height in resolutions
            if resolution_summaries[f"{width}x{height}"][
                "common_resolution_fits_all_packets"
            ]
        ),
        None,
    )
    all_fixed_arms_fit = all(
        summary["over_limit_packet_count"] == 0 for summary in base_summaries.values()
    )
    if not all_fixed_arms_fit:
        decision = "STOP_FIXED_ARM_EXCEEDS_CONTEXT"
    elif selected_resolution is None:
        decision = "STOP_MINIMUM_LOCAL_RESOLUTION_EXCEEDS_CONTEXT"
    else:
        decision = "READY_FOR_FREEZE_REVIEW"

    profile_receipt = {
        "schema": PROFILE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile_scope": "processor-only CPU tokenization; no model weights or inference",
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "processor_class": type(processor).__name__,
        "image_processor_class": type(processor.image_processor).__name__,
        "tokenizer_class": type(processor.tokenizer).__name__,
        "resolved_processor_commit_hashes": sorted(resolved_hashes),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "pillow_version": PIL.__version__,
        "numpy_version": np.__version__,
        "manifest_path_name": manifest_path.name,
        "manifest_sha256": manifest_sha,
        "profile_driver_sha256": profile_driver_sha256,
        "g1prime_contract_sha256": g1prime_contract_sha256,
        "whitelist_packet_contract_sha256": whitelist_sha256,
        "renderer_sha256": renderer_sha256,
        "packet_count": len(packets),
        "candidate_count_total": sum(
            int(packet["candidate_count_union"]) for packet in packets
        ),
        "manifest_renderer_image_hashes_verified": {
            "global_chart_count": global_image_hashes_checked,
            "local_crop_count": local_image_hashes_checked,
            "global_all_match": global_image_hashes_checked == len(packets),
            "local_all_match": (
                resolutions[0] == expected_local_size
                and local_image_hashes_checked
                == sum(int(packet["candidate_count_union"]) for packet in packets)
            ),
        },
        "max_model_len": max_model_len,
        "max_output_tokens_reserved": MAX_OUTPUT_TOKENS,
        "global_image_size_px": list(GLOBAL_SIZE),
        "local_resolution_candidates_px": [
            list(resolution) for resolution in resolutions
        ],
        "fixed_arm_summaries": base_summaries,
        "v1_local_resolution_summaries": resolution_summaries,
        "selected_highest_common_local_resolution_px": (
            list(map(int, selected_resolution.split("x"))) if selected_resolution else None
        ),
        "decision": decision,
        "per_packet": {
            "B2": packet_rows_by_arm["B2"],
            "V0": packet_rows_by_arm["V0"],
            "V1_by_local_resolution": {
                f"{width}x{height}": packet_rows_by_resolution[(width, height)]
                for width, height in resolutions
            },
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_bytes(_canonical_json(profile_receipt) + b"\n")
    temporary.replace(output_path)
    return profile_receipt


def main() -> int:
    default_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_dir / "PACKET_MANIFEST_S8_VLM_v2.json",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home()
        / "geo_pilot/core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument(
        "--local-resolutions",
        type=_parse_resolutions,
        default=DEFAULT_LOCAL_RESOLUTIONS,
    )
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args()
    if args.max_model_len <= 0:
        parser.error("--max-model-len must be positive")
    receipt = profile(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        output_path=args.output,
        max_model_len=args.max_model_len,
        resolutions=args.local_resolutions,
        expected_manifest_sha256=args.expected_manifest_sha256,
    )
    print(
        json.dumps(
            {
                "decision": receipt["decision"],
                "selected_highest_common_local_resolution_px": receipt[
                    "selected_highest_common_local_resolution_px"
                ],
                "fixed_arm_summaries": receipt["fixed_arm_summaries"],
                "v1_local_resolution_summaries": receipt[
                    "v1_local_resolution_summaries"
                ],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
