#!/usr/bin/env python3
"""Inventory existing layer-token caches without loading or scoring outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def image_key(images: np.ndarray, layers: tuple[int, ...] = (12,)) -> str:
    contiguous = np.ascontiguousarray(images)
    digest = hashlib.sha256(contiguous.view(np.uint8)).hexdigest()[:24]
    return f"tok_{digest}_{'-'.join(map(str, layers))}.npz"


def inspect_cache(cache_dir: Path) -> dict:
    files = sorted(cache_dir.glob("tok_*.npz"))
    layer_counts: dict[str, int] = {}
    shape_counts: dict[str, int] = {}
    total_bytes = 0
    malformed = []
    for path in files:
        total_bytes += path.stat().st_size
        suffix = path.stem.removeprefix("tok_").split("_", 1)[-1]
        layer_counts[suffix] = layer_counts.get(suffix, 0) + 1
        try:
            with np.load(path, allow_pickle=False) as archive:
                shapes = {
                    key: list(archive[key].shape)
                    for key in archive.files
                }
            shape_key = json.dumps(shapes, sort_keys=True)
            shape_counts[shape_key] = shape_counts.get(shape_key, 0) + 1
        except Exception as exc:
            malformed.append({"file": path.name, "error": str(exc)})
    return {
        "path": str(cache_dir),
        "exists": cache_dir.is_dir(),
        "file_count": len(files),
        "bytes": int(total_bytes),
        "layer_suffix_counts": layer_counts,
        "archive_shape_counts": shape_counts,
        "malformed_archives": malformed,
    }


def material_cache_matches(manifest: Path, data_dir: Path, lab) -> list[dict]:
    frame = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    result = []
    for _, row in frame.loc[
        frame.material_class.isin(("UCR", "MULTI"))
    ].sort_values(["material_class", "family", "group_id"], kind="stable").iterrows():
        path = data_dir / f"{str(row.series_id).removesuffix('.csv')}.csv"
        values = pd.read_csv(path, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
        segment = values[int(row.interval_start) : int(row.interval_end)]
        images, starts = lab.render(lab.own(segment), W=240, S=60, px=240)
        result.append(
            {
                "material_class": str(row.material_class),
                "series_id": str(row.series_id),
                "group_id": str(row.group_id),
                "n_images": int(len(images)),
                "expected_layer12_cache_filename": image_key(images),
                "cache_window_starts": starts.astype(int).tolist(),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import lab

    caches = [inspect_cache(path) for path in args.cache_dir]
    existing_names = {
        path.name
        for cache_dir in args.cache_dir
        if cache_dir.is_dir()
        for path in cache_dir.glob("tok_*.npz")
    }
    material_matches = material_cache_matches(args.materials, args.data_dir, lab)
    for row in material_matches:
        row["exact_layer12_cache_hit"] = (
            row["expected_layer12_cache_filename"] in existing_names
        )
    report = {
        "status": "PASS_CACHE_INVENTORY",
        "caches": caches,
        "w1_material_exact_layer12_cache_hits": int(
            sum(row["exact_layer12_cache_hit"] for row in material_matches)
        ),
        "w1_material_count": int(len(material_matches)),
        "materials": material_matches,
        "cache_key_contract": "SHA256(contiguous rendered image bytes)[:24] + layer tuple",
        "effect_metrics_computed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
