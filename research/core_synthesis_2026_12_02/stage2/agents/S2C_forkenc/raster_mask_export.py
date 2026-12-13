#!/usr/bin/env python3
"""Export the archived S2B label-free candidate masks for raster replay."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[5]
S2B = ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing"
S2C = Path(__file__).resolve().parent
H3 = ROOT / "research/core_synthesis_2026_12_02/agents/H3_headroom"
sys.path[:0] = [str(S2B), str(H3)]

import s2_harness as h  # noqa: E402


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_views(value: str) -> list[int]:
    return [] if not value else [int(part) for part in value.split(";")]


def main() -> None:
    items, _labels, _cond_meta, _meta = h.build_data()
    thresholds = h.normal_calibrations(items)
    request_path = S2B / "forward_view_requests.csv"
    diagnostics_path = S2B / "mask_diagnostics.csv"
    with request_path.open(newline="") as handle:
        requests = list(csv.DictReader(handle))
    with diagnostics_path.open(newline="") as handle:
        diagnostics = {
            (row["base"], row["cond"], row["method"]): row
            for row in csv.DictReader(handle)
        }
    requests_by_key = {
        (row["base"], row["cond"], row["method"]): row for row in requests
    }
    assert len(requests_by_key) == len(requests)
    assert set(requests_by_key) == set(diagnostics)

    methods = sorted({row["method"] for row in requests})
    specs = h.candidate_specs()
    assert set(methods).issubset(specs)
    conditions = sorted(items)
    masks = np.zeros((len(conditions), len(methods), h.T), dtype=bool)
    view_ids: dict[str, list[int]] = {}
    comparison_rows = []
    n_verified = 0
    n_mask_point_mismatch = 0
    n_view_mismatch = 0
    n_current_rule_mask_point_mismatch = 0
    n_current_rule_view_mismatch = 0

    for ci, (base, cond) in enumerate(conditions):
        inp = h.make_cond_inputs(items[(base, cond)], thresholds[base])
        for mi, method in enumerate(methods):
            rule, branch, scoring = specs[method]
            _scores, current_diag = h.make_candidate(rule, branch, scoring)(inp)
            # The published S2B CP_SEGMENT rows predate the preregistered
            # in-gate correction. The retained PM32 post-hoc implementation is
            # the exact historical ±32 rule and is used only to reconstruct
            # those archived masks for this pixel audit.
            archive_rule = (
                "CP_SEGMENT_PM32" if rule == "CP_SEGMENT" else rule
            )
            _scores, diag = h.make_candidate(archive_rule, branch, scoring)(inp)
            mask = np.asarray(diag["mask"], dtype=bool)
            assert mask.shape == (h.T,)
            req_key = (base, cond, method)
            request = requests_by_key[req_key]
            saved = diagnostics[req_key]
            expected_views = parse_views(request["forward_view_ids"])
            actual_views = list(map(int, diag["need_forward_views"]))
            assert int(request["need_forward_views"]) == len(expected_views)
            saved_mask_points = int(saved["mask_points"])
            point_match = saved_mask_points == int(mask.sum())
            view_match = actual_views == expected_views
            n_mask_point_mismatch += int(not point_match)
            n_view_mismatch += int(not view_match)
            direct_mask_points = int(np.asarray(current_diag["mask"], dtype=bool).sum())
            direct_views = list(map(int, current_diag["need_forward_views"]))
            n_current_rule_mask_point_mismatch += int(direct_mask_points != saved_mask_points)
            n_current_rule_view_mismatch += int(direct_views != expected_views)
            comparison_rows.append({
                "base": base,
                "cond": cond,
                "method": method,
                "archived_mask_points": saved_mask_points,
                "reconstructed_mask_points": int(mask.sum()),
                "mask_points_match": point_match,
                "archived_forward_views": ";".join(map(str, expected_views)),
                "reconstructed_forward_views": ";".join(map(str, actual_views)),
                "forward_views_match": view_match,
                "current_rule_mask_points": direct_mask_points,
                "current_rule_forward_views": ";".join(map(str, direct_views)),
                "current_rule_mask_points_match": direct_mask_points == saved_mask_points,
                "current_rule_forward_views_match": direct_views == expected_views,
            })
            masks[ci, mi] = mask
            view_ids["|".join((base, cond, method))] = actual_views
            n_verified += 1

    comparison_path = S2C / "raster_mask_reconstruction_comparison.csv"
    with comparison_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    bundle_path = S2C / "raster_footprint_masks.npz"
    np.savez_compressed(
        bundle_path,
        bases=np.asarray([base for base, _ in conditions]),
        conditions=np.asarray([cond for _, cond in conditions]),
        methods=np.asarray(methods),
        masks=masks,
    )
    summary = {
        "n_bases": len(h.BASES),
        "bases": list(h.BASES),
        "n_conditions": len(conditions),
        "methods": methods,
        "n_masks": n_verified,
        "mask_shape": list(masks.shape),
        "mask_point_mismatch_rows_vs_archived_s2b": n_mask_point_mismatch,
        "forward_view_mismatch_rows_vs_archived_s2b": n_view_mismatch,
        "current_rule_mask_point_mismatch_rows_vs_archived_s2b": (
            n_current_rule_mask_point_mismatch
        ),
        "current_rule_forward_view_mismatch_rows_vs_archived_s2b": (
            n_current_rule_view_mismatch
        ),
        "archive_rule_overrides": {
            "GATE_CP_SEGMENT_TILE/NUM": (
                "CP_SEGMENT_PM32 historical ±32 search; reproduces archived S2B mask"
            )
        },
        "label_free_candidate_mask_reconstruction_matches_s2b": (
            n_mask_point_mismatch == 0 and n_view_mismatch == 0
        ),
        "s2b_artifacts": {
            "s2_harness.py": file_sha(S2B / "s2_harness.py"),
            "s2_manifest_harness.py": json.loads(
                (S2B / "s2_manifest.json").read_text()
            )["input_hashes"]["s2_harness.py"],
            "s2_manifest.json": file_sha(S2B / "s2_manifest.json"),
            "mask_diagnostics.csv": file_sha(diagnostics_path),
            "forward_view_requests.csv": file_sha(request_path),
            "mask_reconstruction_comparison.csv": file_sha(comparison_path),
        },
        "numpy": np.__version__,
        "mask_bundle_sha256": file_sha(bundle_path),
        "requested_view_ids": view_ids,
    }
    (S2C / "raster_footprint_masks.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key != "requested_view_ids"
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
