#!/usr/bin/env python3
"""Compare shared prereg point scores between old and rarity confirmation runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


COMPARE_KEYS = (
    "score_AP_k3_ovl_PCW_PONLY",
    "score_AP_k3_ovl_PONLY",
    "score_FIXED",
)


def _score_path(root: Path, key: str) -> list[Path]:
    return sorted(root.glob(f"**/{key}/vit4ts.npz"))


def compare(
    manifest_path: Path,
    old_roots: list[Path],
    output_path: Path,
    *,
    count: int = 3,
    tolerance: float = 1e-6,
) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("execution", {}).get("status") != "complete":
        raise ValueError("new confirmation manifest is not complete")
    expected = {
        row["series_id"]: row
        for row in manifest["series"]
    }
    selected = []
    skipped = []
    for sid, row in sorted(expected.items()):
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        new_path = Path(row["vit4ts"]["path"])
        old_path = None
        old_meta = None
        for root in old_roots:
            candidates = sorted(root.glob(f"**/{key}/vit4ts.npz"))
            for candidate in candidates:
                try:
                    with np.load(candidate, allow_pickle=False) as archive:
                        meta = json.loads(str(archive["meta_json"].item()))
                        keys = set(archive.files)
                    if (
                        meta.get("id") == sid
                        and meta.get("raw_sha256") == row["raw_values_sha256_le_f64"]
                        and meta.get("input_file_sha256") == row["input_file_sha256"]
                        and meta.get("weights_sha256") == manifest["weights_sha256"]
                        and meta.get("arm_profile") == "prereg"
                        and set(COMPARE_KEYS).issubset(keys)
                    ):
                        old_path = candidate
                        old_meta = meta
                        break
                except Exception:
                    continue
            if old_path is not None:
                break
        if old_path is None:
            skipped.append(sid)
            continue
        rows = []
        with np.load(old_path, allow_pickle=False) as old, \
                np.load(new_path, allow_pickle=False) as new:
            new_meta = json.loads(str(new["meta_json"].item()))
            if (
                new_meta.get("id") != sid
                or new_meta.get("raw_sha256") != row["raw_values_sha256_le_f64"]
                or new_meta.get("input_file_sha256") != row["input_file_sha256"]
                or new_meta.get("weights_sha256") != manifest["weights_sha256"]
                or new_meta.get("arm_profile") != "prereg_plus_rarity"
            ):
                raise ValueError(f"{sid}: new artifact provenance mismatch")
            for score_key in COMPARE_KEYS:
                a = np.asarray(old[score_key], dtype=np.float64)
                b = np.asarray(new[score_key], dtype=np.float64)
                if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError(f"{sid} {score_key}: invalid shape or nonfinite scores")
                max_abs = float(np.max(np.abs(a - b), initial=0.0))
                rows.append({
                    "score_key": score_key,
                    "n_points": int(a.size),
                    "max_abs_diff": max_abs,
                    "tolerance": tolerance,
                    "passed": max_abs <= tolerance,
                })
        selected.append({
            "id": sid,
            "old_artifact": str(old_path),
            "new_artifact": str(new_path),
            "old_code_sha256": old_meta.get("code_sha256"),
            "new_code_sha256": new_meta.get("code_sha256"),
            "input_sha256": row["raw_values_sha256_le_f64"],
            "score_comparisons": rows,
        })
        if len(selected) == count:
            break

    if len(selected) != count:
        raise RuntimeError(
            f"found only {len(selected)} old/new common completed series; need {count}"
        )
    failures = [
        f"{item['id']} {score['score_key']}: {score['max_abs_diff']}"
        for item in selected for score in item["score_comparisons"]
        if not score["passed"]
    ]
    result = {
        "schema": "stage4-confirm-prereg-consistency-v1",
        "created_utc": manifest.get("created_utc"),
        "old_roots": [str(path) for path in old_roots],
        "new_manifest": str(manifest_path),
        "series_count": len(selected),
        "score_keys": list(COMPARE_KEYS),
        "tolerance": tolerance,
        "maximum_point_difference": max(
            score["max_abs_diff"]
            for item in selected for score in item["score_comparisons"]
        ),
        "passed": not failures,
        "failures": failures,
        "series": selected,
        "skipped_without_valid_old_artifact": skipped,
        "metrics_computed": False,
        "labels_read": False,
        "sealed_paths_read": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if failures:
        raise AssertionError("point-score parity failed: " + "; ".join(failures))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--old-root", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    result = compare(
        args.manifest.expanduser().resolve(strict=True),
        [path.expanduser().resolve(strict=True) for path in args.old_root],
        args.out.expanduser().resolve(),
        count=args.count,
        tolerance=args.tolerance,
    )
    print(json.dumps({
        "status": "PASS" if result["passed"] else "FAIL",
        "series": result["series_count"],
        "score_arrays": result["series_count"] * len(COMPARE_KEYS),
        "maximum_point_difference": result["maximum_point_difference"],
        "tolerance": result["tolerance"],
        "report": str(args.out),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
