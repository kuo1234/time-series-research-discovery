#!/usr/bin/env python3
"""CPU/render comparison of S2B masks, repair raster, geometry, gold, and I1 c-tilde."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[5]
S2C = Path(__file__).resolve().parent
DEFAULT_I96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27/code"
DEFAULT_P1 = Path.home() / "i96_r1/p1/run"
DEFAULT_I1 = Path.home() / "i102/out/i1"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def raw_sha(series: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(series, dtype="<f8").view(np.uint8)
    ).hexdigest()


def partner(cond: str) -> str:
    parts = cond.split("|")
    return "N0" if parts[0] == "S" else f"W|{parts[1]}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mask-bundle",
        type=Path,
        default=S2C / "raster_footprint_masks.npz",
    )
    parser.add_argument("--i96-code", type=Path, default=DEFAULT_I96)
    parser.add_argument("--p1-run", type=Path, default=DEFAULT_P1)
    parser.add_argument("--i1-dir", type=Path, default=DEFAULT_I1)
    parser.add_argument("--out-dir", type=Path, default=S2C)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    i96_code = args.i96_code.resolve()
    sys.path[:0] = [str(i96_code), str(i96_code / "vendor_i94")]

    import i96_core as core  # noqa: PLC0415
    import i94_fixture as fx  # noqa: PLC0415
    import i94_pipeline as pl  # noqa: PLC0415
    from stageA_run import STRONG  # noqa: PLC0415
    from s2_fork_encoder import (  # noqa: PLC0415
        footprint,
        raster_diff_footprint,
        repair_render,
        view_overlaps_mask,
    )

    bundle_meta_path = args.mask_bundle.with_suffix(".json")
    bundle_meta = json.loads(bundle_meta_path.read_text())
    assert file_sha(args.mask_bundle) == bundle_meta["mask_bundle_sha256"]
    p1_plan = json.loads((args.p1_run / "plan.json").read_text())
    p1_manifest = json.loads((args.p1_run / "cache_manifest.json").read_text())
    p1_cases = {(row["base"], row["cond"]): row for row in p1_plan["cases"]}
    p1_entries = {(row["base"], row["cond"]): row for row in p1_manifest["entries"]}
    i1_rows = [
        json.loads(line)
        for line in (args.i1_dir / "ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    i1_entries = {row["key"]: row for row in i1_rows if row.get("key") != "smoke"}
    with np.load(args.mask_bundle, allow_pickle=False) as data:
        bases = [str(x) for x in data["bases"]]
        conditions = [str(x) for x in data["conditions"]]
        methods = [str(x) for x in data["methods"]]
        masks = np.asarray(data["masks"], dtype=bool)
    assert masks.shape == (len(bases), len(methods), core.T)
    assert len(set(zip(bases, conditions))) == len(bases)
    assert len(set(methods)) == len(methods)

    fixtures = {base.name: base for base in fx.bases("DEV", n_per_gen=2)}
    assert sorted(fixtures) == sorted(bundle_meta["bases"])
    raw_cases = {
        base: fx.conditions(fixtures[base], fx.WEAK_CORE, STRONG, fx.POS_CORE)
        for base in fixtures
    }
    condition_to_index = {
        (base, cond): i for i, (base, cond) in enumerate(zip(bases, conditions))
    }
    method_to_index = {method: i for i, method in enumerate(methods)}
    detail_fields = [
        "base", "cond", "method", "view", "mask_points", "mask_overlaps_view",
        "gold_spans", "gold_strong_spans", "gold_points", "gold_strong_points",
        "geometry_pixel_columns", "geometry_patch_columns",
        "repair_pixel_columns", "repair_patch_columns",
        "ctilde_pixel_columns", "ctilde_patch_columns",
        "raster_missing_geometry_patch_columns",
        "geometry_only_raster_patch_columns",
        "ctilde_missing_geometry_patch_columns",
        "ctilde_missing_repair_patch_columns",
    ]
    detail_path = args.out_dir / "raster_footprint_by_view.csv"
    summary_methods: dict[str, dict] = {
        method: {
            "n_masks": 0,
            "n_nonempty_masks": 0,
            "mask_points": 0,
            "gold_strong_points": 0,
            "mask_gold_strong_intersection": 0,
            "n_repaired_views": 0,
            "repair_pixel_columns": 0,
            "repair_patch_columns": 0,
            "repair_missed_geometry_patch_columns": 0,
            "geometry_only_raster_patch_columns": 0,
            "n_ctilde_views": 0,
            "ctilde_pixel_columns": 0,
            "ctilde_patch_columns": 0,
            "ctilde_missed_geometry_patch_columns": 0,
            "ctilde_missed_repair_patch_columns": 0,
        }
        for method in methods
    }
    n_gold_conditions = 0
    n_ctilde_conditions = 0
    n_raw_hash_exact = 0
    n_original_render_exact = 0
    n_ctilde_render_exact = 0
    n_detail_rows = 0

    with detail_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields)
        writer.writeheader()
        for base, cond in sorted(condition_to_index):
            ci = condition_to_index[(base, cond)]
            item = raw_cases[base][cond]
            raw = np.asarray(item["x"], dtype=np.float64)
            plan_case = p1_cases[(base, cond)]
            manifest_entry = p1_entries[(base, cond)]
            assert raw_sha(raw) == plan_case["raw_sha256"] == manifest_entry["raw_sha256"]
            n_raw_hash_exact += 1
            own = pl.Own()
            own_fit = own.fit(raw)
            normalized = own.apply(raw, own_fit)
            c_images = np.stack(
                [pl.draw(normalized[start:start + core.WIN], int(start)) for start in core.STARTS60]
            )
            assert array_sha(c_images) == manifest_entry["global_render_sha256"]
            n_original_render_exact += 1
            ct_images = None
            if cond.startswith(("S|", "WS|")):
                other_raw = np.asarray(raw_cases[base][partner(cond)]["x"], dtype=np.float64)
                other_normalized = own.apply(other_raw, own_fit)
                ct_images = np.stack(
                    [
                        pl.draw(other_normalized[start:start + core.WIN], int(start))
                        for start in core.STARTS60
                    ]
                )
                i1_key = f"{base}|{cond}"
                assert i1_key in i1_entries
                assert array_sha(ct_images) == i1_entries[i1_key]["render_sha256"]
                n_ctilde_render_exact += 1

            spans = [
                [int(event["start"]), int(event["end"]), str(event["cls"])]
                for event in item["labels"]["events"]
            ]
            strong_spans = [span for span in spans if span[2] == "strong"]
            gold_mask = np.zeros(len(raw), dtype=bool)
            strong_mask = np.zeros(len(raw), dtype=bool)
            for start, end, _cls in spans:
                gold_mask[start:end] = True
            for start, end, _cls in strong_spans:
                strong_mask[start:end] = True
            n_gold_conditions += int(bool(spans))
            n_ctilde_conditions += int(ct_images is not None)

            for method in methods:
                mi = method_to_index[method]
                mask = masks[ci, mi]
                stats = summary_methods[method]
                stats["n_masks"] += 1
                stats["n_nonempty_masks"] += int(mask.any())
                stats["mask_points"] += int(mask.sum())
                stats["gold_strong_points"] += int(strong_mask.sum())
                stats["mask_gold_strong_intersection"] += int(np.count_nonzero(mask & strong_mask))
                repaired = (
                    repair_render(
                        raw, own_fit, mask, own=own, starts=core.STARTS60, spill_px=1
                    )
                    if mask.any()
                    else None
                )
                repaired_by_view = {} if repaired is None else repaired.images_by_view

                for view, start in enumerate(core.STARTS60):
                    start = int(start)
                    geometry = footprint(mask, start, spill_px=1, rule="any")
                    repair_image = repaired_by_view.get(view)
                    repair_fp = (
                        raster_diff_footprint(c_images[view], repair_image)
                        if repair_image is not None
                        else None
                    )
                    ct_fp = (
                        raster_diff_footprint(c_images[view], ct_images[view])
                        if ct_images is not None
                        else None
                    )
                    geometry_cols = set(map(int, geometry.patch_columns))
                    repair_cols = (
                        set() if repair_fp is None else set(map(int, repair_fp.patch_columns))
                    )
                    ct_cols = set() if ct_fp is None else set(map(int, ct_fp.patch_columns))
                    stats["n_repaired_views"] += int(repair_fp is not None)
                    if repair_fp is not None:
                        stats["repair_pixel_columns"] += len(repair_fp.pixel_columns)
                        stats["repair_patch_columns"] += len(repair_cols)
                        stats["repair_missed_geometry_patch_columns"] += len(
                            repair_cols - geometry_cols
                        )
                        stats["geometry_only_raster_patch_columns"] += len(
                            geometry_cols - repair_cols
                        )
                    if ct_fp is not None:
                        stats["n_ctilde_views"] += 1
                        stats["ctilde_pixel_columns"] += len(ct_fp.pixel_columns)
                        stats["ctilde_patch_columns"] += len(ct_cols)
                        stats["ctilde_missed_geometry_patch_columns"] += len(
                            ct_cols - geometry_cols
                        )
                        stats["ctilde_missed_repair_patch_columns"] += len(
                            ct_cols - repair_cols
                        )

                    writer.writerow({
                        "base": base,
                        "cond": cond,
                        "method": method,
                        "view": view,
                        "mask_points": int(mask.sum()),
                        "mask_overlaps_view": view_overlaps_mask(mask, start, core.WIN),
                        "gold_spans": json.dumps(spans, separators=(",", ":")),
                        "gold_strong_spans": json.dumps(strong_spans, separators=(",", ":")),
                        "gold_points": int(gold_mask.sum()),
                        "gold_strong_points": int(strong_mask.sum()),
                        "geometry_pixel_columns": json.dumps(
                            geometry.pixel_columns.tolist(), separators=(",", ":")
                        ),
                        "geometry_patch_columns": json.dumps(
                            geometry.patch_columns.tolist(), separators=(",", ":")
                        ),
                        "repair_pixel_columns": (
                            "" if repair_fp is None else json.dumps(
                                repair_fp.pixel_columns.tolist(), separators=(",", ":")
                            )
                        ),
                        "repair_patch_columns": (
                            "" if repair_fp is None else json.dumps(
                                repair_fp.patch_columns.tolist(), separators=(",", ":")
                            )
                        ),
                        "ctilde_pixel_columns": (
                            "" if ct_fp is None else json.dumps(
                                ct_fp.pixel_columns.tolist(), separators=(",", ":")
                            )
                        ),
                        "ctilde_patch_columns": (
                            "" if ct_fp is None else json.dumps(
                                ct_fp.patch_columns.tolist(), separators=(",", ":")
                            )
                        ),
                        "raster_missing_geometry_patch_columns": json.dumps(
                            sorted(repair_cols - geometry_cols), separators=(",", ":")
                        ),
                        "geometry_only_raster_patch_columns": json.dumps(
                            sorted(geometry_cols - repair_cols), separators=(",", ":")
                        ),
                        "ctilde_missing_geometry_patch_columns": json.dumps(
                            sorted(ct_cols - geometry_cols), separators=(",", ":")
                        ),
                        "ctilde_missing_repair_patch_columns": json.dumps(
                            sorted(ct_cols - repair_cols), separators=(",", ":")
                        ),
                    })
                    n_detail_rows += 1

    summary = {
        "n_bases": len(fixtures),
        "bases": sorted(fixtures),
        "n_conditions": len(condition_to_index),
        "n_s2b_masks": int(masks.shape[0] * masks.shape[1]),
        "methods": methods,
        "n_gold_conditions": n_gold_conditions,
        "n_ctilde_conditions": n_ctilde_conditions,
        "n_detail_rows": n_detail_rows,
        "raw_h1_plan_manifest_exact": n_raw_hash_exact,
        "original_render_manifest_exact": n_original_render_exact,
        "ctilde_i1_ledger_render_exact": n_ctilde_render_exact,
        "label_free_candidate_mask_reconstruction_matches_s2b": bundle_meta[
            "label_free_candidate_mask_reconstruction_matches_s2b"
        ],
        "s2b_archive_comparison": {
            "mask_point_mismatch_rows": bundle_meta[
                "mask_point_mismatch_rows_vs_archived_s2b"
            ],
            "forward_view_mismatch_rows": bundle_meta[
                "forward_view_mismatch_rows_vs_archived_s2b"
            ],
            "current_rule_mask_point_mismatch_rows": bundle_meta[
                "current_rule_mask_point_mismatch_rows_vs_archived_s2b"
            ],
            "current_rule_forward_view_mismatch_rows": bundle_meta[
                "current_rule_forward_view_mismatch_rows_vs_archived_s2b"
            ],
            "s2b_manifest_harness_sha256": bundle_meta["s2b_artifacts"][
                "s2_manifest_harness.py"
            ],
            "current_harness_sha256": bundle_meta["s2b_artifacts"]["s2_harness.py"],
            "archive_rule_overrides": bundle_meta["archive_rule_overrides"],
        },
        "mask_export": {
            "bundle_sha256": file_sha(args.mask_bundle),
            "n_masks": bundle_meta["n_masks"],
            "mask_shape": bundle_meta["mask_shape"],
            "numpy": bundle_meta["numpy"],
            "s2b_artifacts": bundle_meta["s2b_artifacts"],
            "archive_rule_overrides": bundle_meta["archive_rule_overrides"],
        },
        "methods_summary": summary_methods,
        "renderer": {
            "i96_core_sha256": file_sha(i96_code / "i96_core.py"),
            "i94_pipeline_sha256": file_sha(i96_code / "vendor_i94" / "i94_pipeline.py"),
            "i94_fixture_sha256": file_sha(i96_code / "vendor_i94" / "i94_fixture.py"),
            "numpy": np.__version__,
        },
        "input_artifacts": {
            "p1_plan_sha256": file_sha(args.p1_run / "plan.json"),
            "p1_cache_manifest_sha256": file_sha(args.p1_run / "cache_manifest.json"),
            "i1_ledger_sha256": file_sha(args.i1_dir / "ledger.jsonl"),
        },
        "s2c_source_sha256": {
            "raster_footprint_audit.py": file_sha(Path(__file__)),
            "s2_fork_encoder.py": file_sha(Path(__file__).with_name("s2_fork_encoder.py")),
        },
        "detail_csv_sha256": file_sha(detail_path),
    }
    summary_path = args.out_dir / "raster_footprint_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
