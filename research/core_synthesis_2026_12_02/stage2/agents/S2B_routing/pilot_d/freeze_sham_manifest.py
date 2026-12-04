#!/usr/bin/env python3
"""CPU-only, D-blind raster manifest and conditional-sham freeze."""
from __future__ import annotations

import hashlib
import json
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[6]
S2B = HERE.parent
S2C = ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
I96_CODE = ROOT / "research/i96_r1_temporal_refinement_2026_11_27/code"
MASK_NPZ = S2C / "manifests/d_fold_masks.npz"
MASK_SOURCE = S2C / "manifests/d_fold_masks_source.json"
P1_CACHE_MANIFEST = (
    I96_CODE.parent / "reviews/p1/results/cache_manifest.json"
)
D_MANIFEST = HERE / "d_manifest.json"
SHAM_MANIFEST = HERE / "sham_manifest.json"
SEED = 20261204
T, WIN = 1440, 240
SPILL_PX = 1
EXPECTED_MATPLOTLIB = "3.10.7"

sys.path[:0] = [str(S2B), str(I96_CODE), str(S2C)]
import s2_harness as h  # noqa: E402
import i96_core as core  # noqa: E402
from s2_fork_encoder import raster_diff_footprint, repair_render  # noqa: E402


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_array(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array).view(np.uint8)
    ).hexdigest()


def translate(mask: np.ndarray, shift: int) -> np.ndarray:
    points = np.flatnonzero(mask)
    moved = points + int(shift)
    if not len(points) or moved[0] < 0 or moved[-1] >= len(mask):
        raise ValueError("translation leaves the recording")
    out = np.zeros_like(mask, dtype=bool)
    out[moved] = True
    return out


def changed_views(
    item: dict,
    own,
    own_fit: dict,
    mask: np.ndarray,
    original_images: dict[int, np.ndarray],
) -> dict[int, dict]:
    repaired = repair_render(
        item["raw"], own_fit, mask, "linear_interp",
        own=own, starts=core.STARTS60, spill_px=SPILL_PX,
    )
    out = {}
    for view, image in repaired.images_by_view.items():
        original = original_images[int(view)]
        if np.array_equal(original, image):
            continue
        fp = raster_diff_footprint(original, image)
        out[int(view)] = {
            "patch_columns": [int(value) for value in fp.patch_columns],
            "key_tokens": [int(value) for value in fp.token_indices],
            "pixel_columns": [int(value) for value in fp.pixel_columns],
        }
    return out


def enumerate_case(task: tuple) -> dict:
    """Worker: render one held case and exhaustively enumerate legal shifts."""
    row_i, held, base, cond, raw, lmp, mask, lmp_hi, expected_render_sha = task
    item = {"raw": np.asarray(raw, dtype=float)}
    raw = item["raw"]
    lmp = np.asarray(lmp, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    own = core.pl.Own()
    fit = own.fit(raw)
    normalized = own.apply(raw, fit)
    original_images = {
        view: core.pl.draw(
            normalized[int(start):int(start) + WIN], int(start)
        )
        for view, start in enumerate(core.STARTS60)
    }
    render_sha = sha_array(np.stack([
        original_images[view] for view in range(len(core.STARTS60))
    ]))
    if render_sha != expected_render_sha:
        raise ValueError(
            f"original render parity failure at {base}/{cond}: "
            f"{render_sha} != {expected_render_sha}"
        )
    main = changed_views(item, own, fit, mask, original_images) if mask.any() else {}
    main_ids = sorted(main)
    row = {
        "fold": held,
        "base": base,
        "condition": cond,
        "mask_sha256": sha_array(mask),
        "original_global_render_sha256": render_sha,
        "mask_points": int(mask.sum()),
        "raster_nonempty_view_ids": main_ids,
        "view_key_manifest": [
            {"view": view, **main[view]} for view in main_ids
        ],
        "status": (
            "MASK_EMPTY" if not mask.any()
            else "RASTER_EMPTY" if not main_ids else "ELIGIBLE"
        ),
    }
    sham = {
        "fold": held,
        "base": base,
        "condition": cond,
        "main_raster_nonempty_view_count": len(main_ids),
        "eligible_shifts": [],
        "chosen_shift": None,
        "sham_raster_nonempty_view_ids": [],
        "pairable": False,
        "reason": "no main raster-nonempty view",
    }
    if not main_ids:
        return {"row_i": row_i, "main": row, "sham": sham}

    gate_segment = lmp > float(lmp_hi)
    points = np.flatnonzero(mask)
    legal_shifts = []
    for shift in range(-int(points[0]), T - int(points[-1])):
        if shift == 0:
            continue
        moved = translate(mask, shift)
        if np.any(moved & gate_segment):
            continue
        expanded = h.local.expand_points(moved, 16)
        geometric = [
            i for i, start in enumerate(core.STARTS60)
            if expanded[int(start):int(start) + WIN].any()
        ]
        if len(geometric) < len(main_ids):
            continue
        moved_views = changed_views(item, own, fit, moved, original_images)
        if len(moved_views) == len(main_ids):
            legal_shifts.append(int(shift))

    if legal_shifts:
        legal_shifts.sort()
        rng = np.random.default_rng(np.random.SeedSequence([SEED, row_i]))
        chosen_shift = legal_shifts[int(rng.integers(0, len(legal_shifts)))]
        moved = translate(mask, chosen_shift)
        chosen_views = changed_views(item, own, fit, moved, original_images)
        chosen_ids = sorted(chosen_views)
        if len(chosen_ids) != len(main_ids):
            raise AssertionError("chosen sham placement lost raster parity")
        sham = {
            "fold": held,
            "base": base,
            "condition": cond,
            "main_raster_nonempty_view_count": len(main_ids),
            "eligible_shifts": legal_shifts,
            "chosen_shift": chosen_shift,
            "chosen_mask_sha256": sha_array(moved),
            "sham_raster_nonempty_view_ids": chosen_ids,
            "view_key_manifest": [
                {"view": view, **chosen_views[view]} for view in chosen_ids
            ],
            "pairable": True,
            "reason": None,
            "selection_seed": [SEED, row_i],
        }
    else:
        sham["reason"] = "no gate-disjoint translation with equal raster count"
    return {"row_i": row_i, "main": row, "sham": sham}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    import matplotlib
    if matplotlib.__version__ != EXPECTED_MATPLOTLIB:
        raise RuntimeError(
            f"renderer requires Matplotlib {EXPECTED_MATPLOTLIB}; "
            f"found {matplotlib.__version__}"
        )
    if D_MANIFEST.exists() or SHAM_MANIFEST.exists():
        raise FileExistsError("refusing to overwrite a frozen manifest")

    source = json.loads(MASK_SOURCE.read_text())
    if sha_file(MASK_NPZ) != source["npz_sha256"]:
        raise ValueError("D fold-mask NPZ SHA-256 mismatch")
    if sha_file(S2B / "s2_harness.py") != source["s2b_v2_harness_sha256"]:
        raise ValueError("D fold-mask harness SHA-256 mismatch")

    with np.load(MASK_NPZ, allow_pickle=False) as archive:
        folds = [str(value) for value in archive["folds"]]
        bases = [str(value) for value in archive["bases"]]
        conditions = [str(value) for value in archive["conditions"]]
        masks = np.asarray(archive["masks"], dtype=bool)
    if folds != h.BASES or len(bases) != 144 or masks.shape != (6, 144, T):
        raise ValueError("unexpected fold-mask manifest dimensions/order")
    if len(set(zip(bases, conditions))) != 144:
        raise ValueError("duplicate base/condition entries")

    items, _labels, _cond_meta, _meta = h.build_data()
    if set(items) != set(zip(bases, conditions)):
        raise ValueError("D mask cases do not match the 144 cached DEV cases")
    gates = h.normal_calibrations(items)
    candidate = h.make_candidate("DET_TRIM", "NUM", "GATE")
    p1_manifest = json.loads(P1_CACHE_MANIFEST.read_text())
    p1_entries = {
        (row["base"], row["cond"]): row
        for row in p1_manifest["entries"]
    }
    if len(p1_entries) != 144 or set(p1_entries) != set(items):
        raise ValueError("P1 renderer manifest does not cover the 144 D cases")
    case_index = {(base, cond): i for i, (base, cond) in enumerate(zip(bases, conditions))}
    # Verify the full per-fold mask archive before rasterization.
    for fold_i, held in enumerate(folds):
        for base in bases:
            for cond in conditions:
                key = (base, cond)
                if key not in items:
                    continue
                _score, diag = candidate(
                    h.make_cond_inputs(items[key], gates[held])
                )
                if not np.array_equal(masks[fold_i, case_index[key]], diag["mask"]):
                    raise ValueError(f"fold mask mismatch at {held}/{base}/{cond}")
                if base != held and cond in ("N0", "N1") and masks[
                    fold_i, case_index[key]
                ].any():
                    raise ValueError(
                        f"repair mask on calibration normal: {held}/{base}/{cond}"
                    )

    tasks = []
    for fold_i, held in enumerate(folds):
        for row_i, (base, cond) in enumerate(zip(bases, conditions)):
            if base != held:
                continue
            item = items[(base, cond)]
            tasks.append((
                fold_i * 144 + row_i, held, base, cond,
                np.asarray(item["raw"], dtype=float),
                np.asarray(item["lmp"], dtype=float),
                masks[fold_i, row_i].copy(),
                float(gates[held]["lmp_hi"]),
                p1_entries[(base, cond)]["global_render_sha256"],
            ))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(enumerate_case, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if completed % 12 == 0 or completed == len(futures):
                print(f"raster/sham cases completed: {completed}/{len(futures)}", flush=True)
    results.sort(key=lambda result: result["row_i"])
    main_rows = [result["main"] for result in results]
    sham_rows = [result["sham"] for result in results]
    per_fold_counts = []
    for held in folds:
        fold_main = [row for row in main_rows if row["fold"] == held]
        per_fold_counts.append({
            "fold": held,
            "held_base_nonempty_masks": sum(
                row["mask_points"] > 0 for row in fold_main
            ),
            "held_base_nonempty_raster_views": sum(
                len(row["raster_nonempty_view_ids"]) for row in fold_main
            ),
        })
    main_views_total = sum(
        len(row["raster_nonempty_view_ids"]) for row in main_rows
    )
    sham_views_total = sum(
        len(row["sham_raster_nonempty_view_ids"]) for row in sham_rows
        if row["pairable"]
    )
    nonempty_mask_total = sum(row["mask_points"] > 0 for row in main_rows)
    unpairable = sum(
        row["main_raster_nonempty_view_count"] > 0 and not row["pairable"]
        for row in sham_rows
    )

    source_hashes = {
        "d_fold_masks_npz": sha_file(MASK_NPZ),
        "d_fold_masks_source": sha_file(MASK_SOURCE),
        "p1_cache_manifest": sha_file(P1_CACHE_MANIFEST),
        "p1_plan": sha_file(
            I96_CODE.parent / "reviews/p1/results/plan.json"
        ),
        "freeze_sham_manifest_py": sha_file(Path(__file__)),
        "s2_harness": sha_file(S2B / "s2_harness.py"),
        "s2_fork_encoder": sha_file(S2C / "s2_fork_encoder.py"),
        "renderer_i96_core": sha_file(I96_CODE / "i96_core.py"),
        "renderer_i94_pipeline": sha_file(
            I96_CODE / "vendor_i94/i94_pipeline.py"
        ),
        "renderer_matplotlib": EXPECTED_MATPLOTLIB,
    }
    d_manifest = {
        "format_version": 1,
        "status": "CPU_ONLY_FROZEN_BEFORE_D_OUTCOME_ACCESS",
        "protocol": (
            "six outer LOBO folds; all 144 cases represented in the verified "
            "fold mask archive; only each held base's 24 conditions are "
            "eligible for D repair forwards; calibration N0/N1 masks are "
            "verified empty"
        ),
        "n_bases": 6,
        "n_conditions": 144,
        "n_folds": 6,
        "folds": folds,
        "bases": bases,
        "conditions": conditions,
        "mask_shape": list(masks.shape),
        "mask_sha256_by_fold": {
            held: sha_array(masks[i]) for i, held in enumerate(folds)
        },
        "main_repair_rows": main_rows,
        "forward_count_per_arm": main_views_total,
        "forward_count_D_KB_plus_D_INTERP": 2 * main_views_total,
        "forward_cap_1400_pass": 2 * main_views_total <= 1400,
        "calibration_normal_masks_empty": True,
        "raster_definition": (
            "linear_interp with the frozen Own fit; exact RGB/grayscale pixel "
            "difference against the original view; only nonempty diffs are "
            "eligible; spill_px=1 selects redraw candidates but does not "
            "make an unchanged raster view eligible"
        ),
        "original_global_render_parity": (
            "all 144/144 exact against the frozen P1 cache manifest"
        ),
        "per_fold_counts": per_fold_counts,
        "total_nonempty_held_masks": nonempty_mask_total,
        "total_nonempty_held_raster_views_per_arm": main_views_total,
        "unpairable_sham_cases": unpairable,
        "inputs": source_hashes,
    }
    d_bytes = (json.dumps(d_manifest, indent=2, sort_keys=True) + "\n").encode()
    D_MANIFEST.write_bytes(d_bytes)
    d_sha = hashlib.sha256(d_bytes).hexdigest()
    (HERE / "d_manifest.sha256").write_text(f"{d_sha}  d_manifest.json\n")

    sham_manifest = {
        "format_version": 1,
        "status": "BLIND_FROZEN_BEFORE_D_OUTCOME_ACCESS",
        "seed": SEED,
        "placement_rule": (
            "translate the whole DET_TRIM mask by an integer offset without "
            "wrap; reject offset 0 and any translated mask intersecting the "
            "held-fold LMP gate segment (LMP > frozen lmp_hi); enumerate all "
            "remaining offsets and retain only exact raster-nonempty view "
            "count matches; choose one uniformly from the sorted feasible "
            "offset list using the seeded generator"
        ),
        "n_candidate_cases": len(sham_rows),
        "n_main_raster_eligible": sum(
            row["main_raster_nonempty_view_count"] > 0 for row in sham_rows
        ),
        "n_pairable": sum(row["pairable"] for row in sham_rows),
        "n_unpairable": sum(not row["pairable"] for row in sham_rows),
        "sham_forward_count_per_arm_pairable_subset": sham_views_total,
        "sham_forward_count_for_KB_plus_INTERP": 2 * sham_views_total,
        "sham_forward_cap_1400_pass": 2 * sham_views_total <= 1400,
        "comparison_subset": [
            f"{row['fold']}|{row['base']}|{row['condition']}"
            for row in sham_rows if row["pairable"]
        ],
        "main_manifest_sha256": d_sha,
        "d_mask_npz_sha256": source_hashes["d_fold_masks_npz"],
        "raster_and_renderer_sha256": {
            k: v for k, v in source_hashes.items()
            if k in {"s2_fork_encoder", "renderer_i96_core", "renderer_i94_pipeline"}
        },
        "blind_builder_sha256": source_hashes["freeze_sham_manifest_py"],
        "p1_cache_manifest_sha256": source_hashes["p1_cache_manifest"],
        "rows": sham_rows,
        "no_outcome_adaptive_rules": True,
    }
    sham_bytes = (json.dumps(sham_manifest, indent=2, sort_keys=True) + "\n").encode()
    SHAM_MANIFEST.write_bytes(sham_bytes)
    sham_sha = hashlib.sha256(sham_bytes).hexdigest()
    (HERE / "sham_manifest.sha256").write_text(
        f"{sham_sha}  sham_manifest.json\n"
    )
    print(
        json.dumps({
            "d_manifest_sha256": d_sha,
            "sham_manifest_sha256": sham_sha,
            "forward_count_per_arm": main_views_total,
            "d_kb_plus_interp_forwards": 2 * main_views_total,
            "sham_pairable": sham_manifest["n_pairable"],
            "sham_unpairable": sham_manifest["n_unpairable"],
            "sham_forwards_kb_plus_interp": 2 * sham_views_total,
            "main_cap_pass": d_manifest["forward_cap_1400_pass"],
            "sham_cap_pass": sham_manifest["sham_forward_cap_1400_pass"],
        }, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
