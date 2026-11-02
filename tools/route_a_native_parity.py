"""Verify Route A's NumPy scorer against the pinned upstream ViT4TS functions.

This is CPU-only and uses random synthetic patch tokens. It imports official
pooling/scoring/aggregation functions but never constructs a CLIP model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


EXPECTED_SHA = "8ab8c16414eb2c1a861dfc3e76f458180035a879"
SEED = 20261024
REFERENCE_COUNT = 32
QUERY_COUNT = 2
DESCRIPTOR_DIM = 8
TOLERANCE = 1e-10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def official_score(query, memory, cls_name, masks):
    from models.model_utils import compute_patch_dissimilarity, harmonic_aggregation

    maps = []
    for bank, tokens, mask in zip(
        (memory["large"], memory["mid"]),
        (query["large"], query["mid"]),
        masks,
    ):
        dissimilarity = compute_patch_dissimilarity(
            {cls_name: bank}, tokens, [cls_name], row_wise=False
        )
        maps.append(
            harmonic_aggregation(
                (1, 14, 14), dissimilarity, mask
            )[0].cpu().numpy()
        )

    patch_dissimilarity = compute_patch_dissimilarity(
        {cls_name: memory["patch"]}, query["patch"], [cls_name], row_wise=False
    )[0]
    patch_map = patch_dissimilarity.reshape(14, 14).cpu().numpy()
    return np.nan_to_num((maps[0] + maps[1] + patch_map) / 3.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    official_src = source_root / "src"
    actual_sha = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_sha != EXPECTED_SHA:
        raise SystemExit(f"upstream SHA mismatch: expected {EXPECTED_SHA}, got {actual_sha}")

    sys.path.insert(0, str(official_src))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from models.clip_vision import multi_scale_aggregation
    from models.model_utils import aggregate_anomaly_map, patch_scale
    from tools.route_a_native import (
        _harmonic_aggregate,
        _memory_dissimilarity,
        _pool_windows,
        finish_native_score_window,
        prepare_native_memory,
        score_native_with_memory,
    )

    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    references = rng.standard_normal(
        (REFERENCE_COUNT, 196, DESCRIPTOR_DIM), dtype=np.float64
    )
    queries = rng.standard_normal(
        (QUERY_COUNT, 196, DESCRIPTOR_DIM), dtype=np.float64
    )
    helper = patch_scale(image_size=(224, 224))

    def official_tokens(array):
        patch_tokens = torch.from_numpy(array).to(device="cpu")
        large, mid, patch_mask, mid_mask = multi_scale_aggregation(
            patch_tokens, patch_size=16, mask_helper=helper
        )
        return {
            "large": large.cpu(),
            "mid": mid.cpu(),
            "patch": patch_tokens.cpu(),
        }, (patch_mask.cpu(), mid_mask.cpu())

    reference_scales, masks = official_tokens(references)
    query_scales, _ = official_tokens(queries)
    memory_bank = {
        "large": reference_scales["large"],
        "mid": reference_scales["mid"],
        "patch": reference_scales["patch"],
    }
    prepared = prepare_native_memory(references)

    score_errors = []
    finish_errors = []
    intermediate_errors = {
        "large_pool": [],
        "mid_pool": [],
        "patch_score": [],
        "large_map": [],
        "mid_map": [],
    }
    for index, query in enumerate(queries):
        for scale, kernel, prepared_bank, mask_idx in (
            ("large", 3, prepared.large, 0),
            ("mid", 2, prepared.mid, 1),
        ):
            pooled_query, local_mask = _pool_windows(query[None, ...], kernel)
            official_pooled = query_scales[scale][index : index + 1]
            intermediate_errors[f"{scale}_pool"].append(
                float(np.max(np.abs(pooled_query[0] - official_pooled[0].numpy())))
            )
            from models.model_utils import compute_patch_dissimilarity, harmonic_aggregation
            official_dissimilarity = compute_patch_dissimilarity(
                {"normal": reference_scales[scale]}, official_pooled, ["normal"]
            )[0].cpu().numpy()
            numpy_dissimilarity = _memory_dissimilarity(pooled_query[0], prepared_bank)
            official_scale_map = harmonic_aggregation(
                (1, 14, 14), torch.from_numpy(official_dissimilarity)[None], masks[mask_idx]
            )[0].cpu().numpy()
            numpy_scale_map = _harmonic_aggregate(numpy_dissimilarity, local_mask).reshape(14, 14)
            intermediate_errors[f"{scale}_map"].append(
                float(
                    np.max(
                        np.abs(
                            np.nan_to_num(official_scale_map)
                            - np.nan_to_num(numpy_scale_map)
                        )
                    )
                )
            )

        from models.model_utils import compute_patch_dissimilarity
        official_patch = compute_patch_dissimilarity(
            {"normal": reference_scales["patch"]},
            query_scales["patch"][index : index + 1],
            ["normal"],
        )[0].cpu().numpy()
        numpy_patch = _memory_dissimilarity(query, prepared.patch)
        intermediate_errors["patch_score"].append(float(np.max(np.abs(official_patch - numpy_patch))))

        upstream_map = official_score(
            {key: value[index : index + 1] for key, value in query_scales.items()},
            memory_bank,
            "normal",
            masks,
        )
        numpy_map = score_native_with_memory(query, prepared)
        score_errors.append(float(np.max(np.abs(upstream_map - numpy_map))))

        upstream_image = F.interpolate(
            torch.from_numpy(upstream_map)[None, None],
            size=(224, 224),
            mode="bilinear",
        )[0, 0].cpu().numpy()
        upstream_vector = aggregate_anomaly_map(upstream_image, top_percent=0.25)
        numpy_vector = finish_native_score_window(numpy_map, agg_percent=0.25)
        finish_errors.append(float(np.max(np.abs(upstream_vector - numpy_vector))))

    source_files = [
        official_src / "models" / "clip_vision.py",
        official_src / "models" / "model_utils.py",
        official_src / "models" / "vit4ts.py",
    ]
    tool_files = [Path(__file__).resolve().parent / "route_a_native.py", Path(__file__).resolve()]
    result = {
        "status": "PASS" if max(score_errors + finish_errors) <= TOLERANCE else "FAIL",
        "upstream": {
            "repository": "ZLHe0/VLM4TS",
            "commit": actual_sha,
            "source_sha256": {str(path.relative_to(source_root)): sha256(path) for path in source_files},
        },
        "tool_sha256": {path.name: sha256(path) for path in tool_files},
        "execution": {
            "device": "cpu",
            "model_created": False,
            "seed": SEED,
            "references": REFERENCE_COUNT,
            "queries": QUERY_COUNT,
            "descriptor_dim": DESCRIPTOR_DIM,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "tolerance": TOLERANCE,
        },
        "comparisons": {
            "native_14x14_map_max_abs_error_by_query": score_errors,
            "upsample_and_top56_224_vector_max_abs_error_by_query": finish_errors,
            "intermediate_max_abs_error_by_query": intermediate_errors,
            "source_functions": [
                "multi_scale_aggregation",
                "compute_patch_dissimilarity",
                "harmonic_aggregation",
                "torch.nn.functional.interpolate",
                "aggregate_anomaly_map",
            ],
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
