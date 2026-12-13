#!/usr/bin/env python3
"""Zero-encode Block D scorer; repaired view scores are an explicit input."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[6]
S2B = HERE.parent
STAGE2 = ROOT / "research/core_synthesis_2026_12_02/stage2"
S2C = ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
I96_ROOT = ROOT / "research/i96_r1_temporal_refinement_2026_11_27"
MASK_NPZ = S2C / "manifests/d_fold_masks.npz"
D_MASK_SOURCE = S2C / "manifests/d_fold_masks_source.json"
P1_CACHE_MANIFEST = I96_ROOT / "reviews/p1/results/cache_manifest.json"
P1_PLAN = I96_ROOT / "reviews/p1/results/plan.json"
D_MANIFEST = HERE / "d_manifest.json"
SHAM_MANIFEST = HERE / "sham_manifest.json"
PREREG_V1P = STAGE2 / "PREREG_V1P.md"
PREREG_V1P_SHA = STAGE2 / "PREREG_V1P.sha256"
FREEZE_BUNDLE = STAGE2 / "FREEZE_BUNDLE_V1P.json"
sys.path.insert(0, str(HERE))
from freeze_contract import (  # noqa: E402
    REQUIRED_BUNDLE_FILES,
    canonical_sha,
    verify_freeze_inputs,
)
T, WIN = 1440, 240
STARTS = np.arange(0, T - WIN + 1, 60)
BASE_METHODS = (
    "BASE_LMP", "BASE_P", "TILE_P", "NUM_knn1_m4", "ZFUSE", "ZFUSE_NUM",
    "JOINT_P",
)
ROUTING_METHODS = ("D_NONE", "D_VIEWEX", "D_GATE")
REPAIR_METHODS = ("D_KB", "D_INTERP")
SHAM_METHODS = ("D_KB_SHAM", "D_INTERP_SHAM")
ORACLE_METHODS = ("ORACLE_SAMEMASK_CT", "ORACLE_GOLD")

sys.path.insert(0, str(S2B))
import s2_harness as h  # noqa: E402


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_array(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype="<f8").view(np.uint8)
    ).hexdigest()


def sha_mask(mask: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(mask, dtype=np.bool_).view(np.uint8)
    ).hexdigest()


def robust_stats(values: np.ndarray) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    med = float(np.median(x))
    mad = float(1.4826 * np.median(np.abs(x - med)))
    scale = mad if mad > 1e-12 else float(np.std(x) + 1e-12)
    return med, scale


def rz_aligned_to(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Put robust-z(values) onto the reference series' location and scale."""
    med, scale = robust_stats(reference)
    return med + scale * h.h.robust_z(np.asarray(values, dtype=float))


def strict_score(
    lmp_source: np.ndarray,
    original_lmp: np.ndarray,
    num: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Frozen D steps 2–4: restore mask, full-series z-fuse, preserve clamp."""
    lmp_x = np.asarray(lmp_source, dtype=float).copy()
    original = np.asarray(original_lmp, dtype=float)
    numeric = np.asarray(num, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if lmp_x.shape != (T,) or original.shape != (T,) or numeric.shape != (T,):
        raise ValueError("D score inputs must all be length-1440 vectors")
    if mask.shape != (T,):
        raise ValueError("D mask must be a length-1440 boolean vector")
    lmp_x[mask] = original[mask]
    score = 0.5 * (h.h.robust_z(lmp_x) + h.h.robust_z(numeric))
    if mask.any():
        score[mask] = np.maximum(score[mask], h.h.robust_z(original)[mask])
    if not np.isfinite(score).all():
        raise ValueError("non-finite D score")
    return score


def _whitelist(item: dict, mask: np.ndarray) -> dict:
    """Candidate-only input. Deliberately excludes labels, type, and c-tilde."""
    return {
        "lmp_views": np.asarray(item["lmp_views"], dtype=float),
        "lmp": np.asarray(item["lmp"], dtype=float),
        "num": np.asarray(item["num"], dtype=float),
        "mask": np.asarray(mask, dtype=bool),
    }


def _stitch_views(views: np.ndarray) -> np.ndarray:
    x = np.asarray(views, dtype=float)
    if x.shape != (21, WIN):
        raise ValueError(f"view score matrix must have shape (21, 240), got {x.shape}")
    return h.h.stitch(x)


def _replace_views(
    inputs: dict,
    repaired_views: np.ndarray,
    raster_view_ids: list[int],
) -> np.ndarray:
    source = inputs["lmp_views"].copy()
    repaired = np.asarray(repaired_views, dtype=float)
    if repaired.shape != source.shape or not np.isfinite(repaired).all():
        raise ValueError("repair view-score matrix must be finite and shape (21,240)")
    ids = np.asarray(raster_view_ids, dtype=int)
    if ids.size and (ids.min() < 0 or ids.max() >= 21):
        raise ValueError("repair view id outside 0..20")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("duplicate repair view ids")
    source[ids] = repaired[ids]
    return source


def candidate_score(
    item: dict,
    mask: np.ndarray,
    method: str,
    *,
    repaired_views: np.ndarray | None = None,
    raster_view_ids: list[int] | None = None,
) -> np.ndarray:
    """Score one candidate using only the numeric whitelist and a mask.

    `item` may contain arbitrary extra metadata; this function reads only its
    `lmp_views`, `lmp`, and `num` fields. Labels, condition type, and c-tilde
    are not inputs to any D candidate.
    """
    x = _whitelist(item, mask)
    original = x["lmp"]
    num = x["num"]
    dmask = x["mask"]
    if method == "D_NONE":
        lmp_x = original
    elif method == "D_VIEWEX":
        aligned_num = rz_aligned_to(num, original)
        lmp_x = h.view_excluded_lmp(
            {"lmp": original, "lmp_views": x["lmp_views"]},
            dmask, aligned_num, footprint=16,
        )
    elif method == "D_GATE":
        lmp_x = original.copy()
        reach = h.context_reachable(h.local.expand_points(dmask, 16))
        eligible = (~dmask) & reach
        lmp_x[eligible] = rz_aligned_to(num, original)[eligible]
    elif method in (*REPAIR_METHODS, *SHAM_METHODS):
        if repaired_views is None or raster_view_ids is None:
            raise ValueError(f"{method} requires its manifest-listed view scores")
        source_views = _replace_views(x, repaired_views, raster_view_ids)
        lmp_x = _stitch_views(source_views)
    else:
        raise ValueError(f"unknown D candidate {method!r}")
    return strict_score(lmp_x, original, num, dmask)


def baseline_scores(item: dict) -> dict[str, np.ndarray]:
    lmp = np.asarray(item["lmp"], dtype=float)
    num = np.asarray(item["num"], dtype=float)
    tile = np.asarray(item["tile"], dtype=float)
    return {
        "BASE_LMP": lmp,
        "BASE_P": np.asarray(item["basep"], dtype=float),
        "TILE_P": tile,
        "NUM_knn1_m4": num,
        "ZFUSE": 0.5 * (h.h.robust_z(lmp) + h.h.robust_z(tile)),
        "ZFUSE_NUM": 0.5 * (h.h.robust_z(lmp) + h.h.robust_z(num)),
        "JOINT_P": np.asarray(item["joint"], dtype=float),
    }


def oracle_scores(
    item: dict, labels: dict, mask: np.ndarray
) -> dict[str, np.ndarray]:
    """Label-aware references only; never called by the candidate scorer."""
    ctilde = item.get("ctilde_lmp")
    if ctilde is None:
        return {}
    original = np.asarray(item["lmp"], dtype=float)
    num = np.asarray(item["num"], dtype=float)
    ctilde = np.asarray(ctilde, dtype=float)
    if ctilde.shape != (T,):
        raise ValueError("c-tilde LMP must be length 1440")
    same = original.copy()
    same[~mask] = ctilde[~mask]

    gold = np.zeros(T, dtype=bool)
    for event in labels.get("events", []):
        if event.get("cls") == "strong":
            gold[
                max(0, int(event["start"]) - 8):
                min(T, int(event["end"]) + 8)
            ] = True
    if not gold.any():
        return {}
    gold_lmp = original.copy()
    gold_lmp[~gold] = ctilde[~gold]
    return {
        "ORACLE_SAMEMASK_CT": strict_score(same, original, num, mask),
        "ORACLE_GOLD": strict_score(gold_lmp, original, num, gold),
    }


def _raw_array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _json_sha(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _packed_mask_sha(mask: np.ndarray) -> str:
    return hashlib.sha256(
        np.packbits(np.asarray(mask, dtype=np.uint8), bitorder="little").tobytes()
    ).hexdigest()


def _fit_sha(fit: dict) -> str:
    line = np.asarray(fit["line"], dtype="<f8")
    return _json_sha({
        "const": bool(fit.get("const", False)),
        "line_sha256": _raw_array_sha(line),
        "lo": None if fit.get("lo") is None else float(fit["lo"]),
        "hi": None if fit.get("hi") is None else float(fit["hi"]),
        "fallback": fit.get("fallback"),
    })


def _translate_mask(mask: np.ndarray, shift: int) -> np.ndarray:
    points = np.flatnonzero(mask)
    moved = points + int(shift)
    if not len(points) or moved[0] < 0 or moved[-1] >= len(mask):
        raise ValueError("sham translation leaves recording bounds")
    shifted = np.zeros_like(mask, dtype=bool)
    shifted[moved] = True
    return shifted


def _expected_main_provenance(d_manifest: dict) -> dict:
    source_manifest_path = S2C / "manifests/d_manifest.json"
    view_path = S2C / "manifests/d_fold_views.csv"
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("outputs", {}).get("d_fold_views.csv") != sha_file(view_path):
        raise ValueError("S2C D fold-view manifest SHA mismatch")
    if sum(
        len(row["raster_nonempty_view_ids"])
        for row in d_manifest["main_repair_rows"]
    ) != int(
        source_manifest["counts"]["outer_lobo_held_condition_raster_view_rows"]
    ):
        raise ValueError("S2B and S2C D repair-view counts differ")

    expected = {"D_KB": {}, "D_INTERP": {}}
    s2b_views = {
        (
            condition_row["fold"], condition_row["base"],
            condition_row["condition"], int(view_row["view"]),
        ): view_row
        for condition_row in d_manifest["main_repair_rows"]
        for view_row in condition_row["view_key_manifest"]
    }
    with view_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["used_for_outer_score_or_tau"] != "True":
                continue
            key = (
                row["held_base"], row["base"], row["condition"],
                int(row["view"]),
            )
            s2b_view = s2b_views.get(key)
            if s2b_view is None:
                raise ValueError(f"S2C repair view is absent from S2B manifest: {key}")
            if (
                json.loads(row["raster_changed_pixel_columns"])
                != s2b_view["pixel_columns"]
                or json.loads(row["raster_patch_columns"])
                != s2b_view["patch_columns"]
                or json.loads(row["D_KB_key_token_ids_row_major_ex_cls"])
                != s2b_view["key_tokens"]
            ):
                raise ValueError(f"S2B/S2C pixel/patch/key provenance mismatch: {key}")
            recipe_sha = row["repair_recipe_sha256"]
            expected["D_KB"][key] = {
                "original_pixel_sha256": row["original_image_bytes_sha256"],
                "pixel_sha256": row["original_image_bytes_sha256"],
                "recipe_sha256": recipe_sha,
            }
            expected["D_INTERP"][key] = {
                "original_pixel_sha256": row["original_image_bytes_sha256"],
                "pixel_sha256": row["repair_image_bytes_sha256"],
                "recipe_sha256": recipe_sha,
            }

    s2b_expected = {
        (row["fold"], row["base"], row["condition"], int(view))
        for row in d_manifest["main_repair_rows"]
        for view in row["raster_nonempty_view_ids"]
    }
    if set(expected["D_KB"]) != s2b_expected or len(s2b_expected) != 676:
        raise ValueError("S2B/S2C D score-view key sets differ")
    return expected


def _expected_sham_provenance(
    sham_manifest: dict,
    masks: np.ndarray,
    d_manifest: dict,
    items: dict,
) -> dict:
    i96_code = I96_ROOT / "code"
    sys.path.insert(0, str(i96_code))
    sys.path.insert(0, str(S2C))
    from i96_core import pl  # noqa: PLC0415
    from s2_fork_encoder import (  # noqa: PLC0415
        raster_diff_footprint,
        repair_render,
    )

    folds = d_manifest["folds"]
    bases, conditions = d_manifest["bases"], d_manifest["conditions"]
    case_index = {
        (base, cond): i for i, (base, cond) in enumerate(zip(bases, conditions))
    }
    expected = {"D_SHAM_KB": {}, "D_SHAM_INTERP": {}}
    pairable_rows = [row for row in sham_manifest["rows"] if row["pairable"]]
    if len(pairable_rows) != 114:
        raise ValueError("frozen sham manifest must contain 114 pairable cases")
    main_rows = {
        (row["fold"], row["base"], row["condition"]): row
        for row in d_manifest["main_repair_rows"]
    }
    for row in sham_manifest["rows"]:
        if not row["pairable"]:
            continue
        held, base, cond = row["fold"], row["base"], row["condition"]
        fold_i = folds.index(held)
        mask = masks[fold_i, case_index[(base, cond)]]
        shifted = _translate_mask(mask, int(row["chosen_shift"]))
        if sha_mask(shifted) != row["chosen_mask_sha256"]:
            raise ValueError(f"frozen chosen sham mask SHA mismatch at {held}/{cond}")
        if sorted(row["sham_raster_nonempty_view_ids"]) != sorted(
            int(view["view"]) for view in row["view_key_manifest"]
        ):
            raise ValueError(f"frozen sham view list disagrees at {held}/{cond}")
        if len(row["view_key_manifest"]) != len(
            main_rows[(held, base, cond)]["raster_nonempty_view_ids"]
        ):
            raise ValueError(f"frozen sham raster count differs from main at {held}/{cond}")
        item = items[(base, cond)]
        raw = np.asarray(item["raw"], dtype=float)
        own = pl.Own()
        fit = own.fit(raw)
        normalized = own.apply(raw, fit)
        original_images = {
            view: pl.draw(
                normalized[int(start):int(start) + WIN], int(start)
            )
            for view, start in enumerate(STARTS)
        }
        aggregate_sha = _raw_array_sha(np.stack([
            original_images[view] for view in range(len(STARTS))
        ]))
        if aggregate_sha != main_rows[
            (held, base, cond)
        ]["original_global_render_sha256"]:
            raise ValueError(f"sham renderer parity mismatch at {held}/{cond}")
        rendered = repair_render(
            raw, fit, shifted, "linear_interp", own=own,
            starts=STARTS, spill_px=1,
        )
        for view_row in row["view_key_manifest"]:
            view = int(view_row["view"])
            if view not in rendered.images_by_view:
                raise ValueError(f"frozen sham view {view} was not rendered")
            original_sha = _raw_array_sha(original_images[view])
            repaired_image = rendered.images_by_view[view]
            repaired_sha = _raw_array_sha(repaired_image)
            s2c_key = (held, base, cond, view)
            if original_sha == repaired_sha:
                raise ValueError(f"frozen sham view {view} is raster-empty")
            raster = raster_diff_footprint(original_images[view], repaired_image)
            if (
                raster.pixel_columns.tolist() != view_row["pixel_columns"]
                or raster.patch_columns.tolist() != view_row["patch_columns"]
                or raster.token_indices.tolist() != view_row["key_tokens"]
            ):
                raise ValueError(f"frozen sham raster/key provenance mismatch at {s2c_key}")
            recipe_sha = _json_sha({
                "mode": "linear_interp",
                "seed": 20261204,
                "chosen_shift": int(row["chosen_shift"]),
                "shifted_mask_sha256": sha_mask(shifted),
                "own_fit_sha256": _fit_sha(fit),
                "view": view,
                "original_pixel_sha256": original_sha,
                "repair_pixel_sha256": repaired_sha,
            })
            key = (held, base, cond, view)
            expected["D_SHAM_KB"][key] = {
                "original_pixel_sha256": original_sha,
                "pixel_sha256": original_sha,
                "recipe_sha256": recipe_sha,
            }
            expected["D_SHAM_INTERP"][key] = {
                "original_pixel_sha256": original_sha,
                "pixel_sha256": repaired_sha,
                "recipe_sha256": recipe_sha,
            }
    if len(expected["D_SHAM_KB"]) != 676 or (
        set(expected["D_SHAM_KB"]) != set(expected["D_SHAM_INTERP"])
    ):
        raise ValueError("frozen sham score-view set must contain 676 paired views")
    if set(sham_manifest["comparison_subset"]) != {
        "|".join((row["fold"], row["base"], row["condition"]))
        for row in pairable_rows
    }:
        raise ValueError("frozen sham comparison subset differs from pairable rows")
    return expected


def load_repair_cache(
    manifest_paths: list[Path],
    manifest_shas: list[str],
    *,
    d_manifest: dict,
    sham_manifest: dict,
    masks: np.ndarray,
    freeze_metadata: dict,
) -> tuple[dict, list[dict]]:
    """Load only runner-result-manifest score rows with complete provenance."""
    if (
        not freeze_metadata.get("verified")
        or not freeze_metadata.get("prereg_sha256")
        or not freeze_metadata.get("bundle_sha256")
    ):
        raise ValueError("repair cache access requires a verified frozen bundle")
    if len(manifest_paths) != len(manifest_shas):
        raise ValueError("each repair result manifest requires its runner SHA")
    if not manifest_paths:
        return {}, []

    arms = {"D_KB", "D_INTERP", "D_SHAM_KB", "D_SHAM_INTERP"}
    method_for_arm = {
        "D_KB": "D_KB", "D_INTERP": "D_INTERP",
        "D_SHAM_KB": "D_KB_SHAM", "D_SHAM_INTERP": "D_INTERP_SHAM",
    }
    parsed = []
    wanted_arms = set()
    for path, expected_sha in zip(manifest_paths, manifest_shas):
        if not path.is_file() or sha_file(path) != expected_sha:
            raise ValueError(f"runner result manifest SHA mismatch: {path}")
        manifest = json.loads(path.read_text())
        arm = manifest.get("arm")
        if manifest.get("format_version") != 1 or arm not in arms:
            raise ValueError(f"unsupported runner result arm: {arm!r}")
        if arm in wanted_arms:
            raise ValueError(f"multiple successful result manifests supplied for {arm}")
        phase = "D_main" if arm in ("D_KB", "D_INTERP") else "D_sham"
        if manifest.get("phase") != phase or manifest.get("status") != "ok":
            raise ValueError(f"runner result manifest phase/status mismatch for {arm}")
        if manifest.get("bundle_sha256") != freeze_metadata["bundle_sha256"]:
            raise ValueError(f"runner result manifest is not bound to frozen inputs: {path}")
        archive_name = "repair_view_scores.npz"
        archive_sha = manifest.get("output_sha256", {}).get(archive_name)
        archive_path = (path.parent / archive_name).resolve()
        if not archive_path.is_relative_to(path.parent.resolve()) or not archive_path.is_file():
            raise ValueError(f"score archive is missing/outside result directory: {path}")
        if not archive_sha or sha_file(archive_path) != archive_sha:
            raise ValueError(f"score archive SHA mismatch: {archive_path}")
        rows = manifest.get("score_outputs")
        if not isinstance(rows, list):
            raise ValueError(f"runner result manifest has no score_outputs[] rows: {path}")
        parsed.append((path, manifest, archive_path, rows, arm))
        wanted_arms.add(arm)

    expected_by_arm = {}
    if wanted_arms.intersection({"D_KB", "D_INTERP"}):
        main_expected = _expected_main_provenance(d_manifest)
        for arm in wanted_arms.intersection({"D_KB", "D_INTERP"}):
            expected_by_arm[arm] = main_expected[arm]
    if wanted_arms.intersection({"D_SHAM_KB", "D_SHAM_INTERP"}):
        items, _labels, _meta, _all_meta = h.build_data()
        sham_expected = _expected_sham_provenance(
            sham_manifest, masks, d_manifest, items
        )
        for arm in wanted_arms.intersection({"D_SHAM_KB", "D_SHAM_INTERP"}):
            expected_by_arm[arm] = sham_expected[arm]

    cache: dict = {}
    provenance = []
    observed_by_arm = {arm: set() for arm in wanted_arms}
    archive_cache = {}
    for path, manifest, archive_path, rows, arm in parsed:
        if archive_path not in archive_cache:
            archive_cache[archive_path] = np.load(archive_path, allow_pickle=False)
        archive = archive_cache[archive_path]
        method = method_for_arm[arm]
        for row in rows:
            if row.get("arm") != arm:
                raise ValueError("per-score arm differs from top-level result manifest")
            try:
                key = (
                    str(row["fold"]), str(row["base"]), str(row["condition"]),
                    int(row["view"]),
                )
                score_key = str(row["repair_view_score_cache_key"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"malformed score provenance row in {path}") from exc
            expected_cache_key = f"{method}|{key[0]}|{key[1]}|{key[2]}"
            if score_key != expected_cache_key:
                raise ValueError(f"score cache key does not bind its provenance row: {score_key}")
            if key in observed_by_arm[arm]:
                raise ValueError(f"duplicate {arm} fold/base/condition/view: {key}")
            observed_by_arm[arm].add(key)
            expected = expected_by_arm[arm].get(key)
            if expected is None:
                raise ValueError(f"unregistered score provenance row for {arm}: {key}")
            if row.get("ref") != "original_c_FINAL":
                raise ValueError(f"ref provenance mismatch for {arm}/{key}")
            if row.get("original_pixel_sha256") != expected["original_pixel_sha256"]:
                raise ValueError(f"original_pixel_sha256 provenance mismatch for {arm}/{key}")
            if row.get("pixel_sha256") != expected["pixel_sha256"]:
                raise ValueError(
                    "S2C result manifest pixel_sha256 missing or mismatched "
                    f"for {arm}/{key}"
                )
            if row.get("repair_recipe_sha256") != expected["recipe_sha256"]:
                raise ValueError(
                    f"repair_recipe_sha256 provenance mismatch for {arm}/{key}"
                )
            if score_key not in archive.files:
                raise ValueError(f"score archive key missing: {score_key}")
            matrix = np.asarray(archive[score_key])
            if matrix.shape != (21, WIN) or not np.isfinite(matrix).all():
                raise ValueError(f"score cache must be finite 21x{WIN}: {score_key}")
            cache_sha = hashlib.sha256(
                np.ascontiguousarray(matrix.astype("<f8")).view(np.uint8)
            ).hexdigest()
            if cache_sha != row.get("repair_view_score_cache_sha256"):
                raise ValueError(f"condition score-cache SHA mismatch: {score_key}")
            values = matrix[key[3]]
            values_sha = hashlib.sha256(
                np.ascontiguousarray(values.astype("<f8")).view(np.uint8)
            ).hexdigest()
            if values_sha != row.get("score_sha256"):
                raise ValueError(f"per-view score SHA mismatch: {score_key}")
            cache.setdefault((method, *key[:3]), {})[key[3]] = values.astype(float)
        provenance.append({
            "result_manifest": str(path.resolve()),
            "result_manifest_sha256": sha_file(path),
            "score_archive": str(archive_path),
            "score_archive_sha256": sha_file(archive_path),
            "arm": arm,
            "phase": manifest["phase"],
        })
    for arm in wanted_arms:
        if observed_by_arm[arm] != set(expected_by_arm[arm]):
            missing = len(set(expected_by_arm[arm]) - observed_by_arm[arm])
            extra = len(observed_by_arm[arm] - set(expected_by_arm[arm]))
            raise ValueError(f"{arm} result coverage mismatch: missing={missing}, extra={extra}")
    for archive in archive_cache.values():
        archive.close()
    return cache, provenance


def _read_frozen_manifests() -> tuple[dict, dict, np.ndarray]:
    for path in (D_MANIFEST, SHAM_MANIFEST):
        sidecar = path.with_suffix(".sha256")
        if not path.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"frozen manifest and SHA sidecar required: {path}")
        expected = sidecar.read_text().split()[0]
        if sha_file(path) != expected:
            raise ValueError(f"manifest SHA-256 mismatch: {path}")
    d_manifest = json.loads(D_MANIFEST.read_text())
    sham_manifest = json.loads(SHAM_MANIFEST.read_text())
    if d_manifest.get("status") != "CPU_ONLY_FROZEN_BEFORE_D_OUTCOME_ACCESS":
        raise ValueError("D manifest is not marked frozen before outcomes")
    if sham_manifest.get("status") != "BLIND_FROZEN_BEFORE_D_OUTCOME_ACCESS":
        raise ValueError("sham manifest is not marked blind-frozen")
    if sham_manifest.get("main_manifest_sha256") != sha_file(D_MANIFEST):
        raise ValueError("sham manifest does not bind the frozen D manifest")
    if sha_file(MASK_NPZ) != d_manifest["inputs"]["d_fold_masks_npz"]:
        raise ValueError("D mask archive differs from the frozen manifest")
    if sha_file(D_MASK_SOURCE) != d_manifest["inputs"]["d_fold_masks_source"]:
        raise ValueError("D mask source manifest differs from the frozen manifest")
    for path, key in (
        (P1_CACHE_MANIFEST, "p1_cache_manifest"),
        (P1_PLAN, "p1_plan"),
        (HERE / "freeze_sham_manifest.py", "freeze_sham_manifest_py"),
    ):
        if sha_file(path) != d_manifest["inputs"][key]:
            raise ValueError(f"frozen input drift: {path}")
    if sha_file(S2B / "s2_harness.py") != d_manifest["inputs"]["s2_harness"]:
        raise ValueError("routing harness differs from the frozen manifest")
    for path, name in (
        (S2C / "s2_fork_encoder.py", "s2_fork_encoder"),
        (
            I96_ROOT / "code/i96_core.py",
            "renderer_i96_core",
        ),
        (
            I96_ROOT / "code/vendor_i94/i94_pipeline.py",
            "renderer_i94_pipeline",
        ),
    ):
        if sha_file(path) != d_manifest["inputs"][name]:
            raise ValueError(f"frozen source drift: {path}")
    with np.load(MASK_NPZ, allow_pickle=False) as archive:
        masks = np.asarray(archive["masks"], dtype=bool)
        folds = [str(value) for value in archive["folds"]]
        bases = [str(value) for value in archive["bases"]]
        conditions = [str(value) for value in archive["conditions"]]
    if folds != d_manifest["folds"] or masks.shape != (6, 144, T):
        raise ValueError("mask archive order/dimensions differ from manifest")
    if bases != d_manifest["bases"] or conditions != d_manifest["conditions"]:
        raise ValueError("mask archive case order differs from manifest")
    for fold_i, fold in enumerate(folds):
        if sha_mask(masks[fold_i]) != d_manifest["mask_sha256_by_fold"][fold]:
            raise ValueError(f"per-fold mask hash mismatch for {fold}")
    if len(d_manifest["main_repair_rows"]) != 144:
        raise ValueError("D raster manifest does not cover all held cases")
    if len(sham_manifest["rows"]) != 144:
        raise ValueError("sham manifest does not cover all held cases")
    case_index = {
        (base, cond): index for index, (base, cond) in enumerate(zip(bases, conditions))
    }
    for row in d_manifest["main_repair_rows"]:
        i = case_index[(row["base"], row["condition"])]
        if sha_mask(masks[folds.index(row["fold"]), i]) != row["mask_sha256"]:
            raise ValueError(
                f"per-case mask hash mismatch for {row['fold']}/{row['base']}/{row['condition']}"
            )
    return d_manifest, sham_manifest, masks


def _repair_view_ids(
    d_manifest: dict, sham_manifest: dict, method: str,
    fold: str, base: str, cond: str,
) -> list[int]:
    key = (fold, base, cond)
    if method in REPAIR_METHODS:
        for row in d_manifest["main_repair_rows"]:
            if (row["fold"], row["base"], row["condition"]) == key:
                return row["raster_nonempty_view_ids"]
    else:
        for row in sham_manifest["rows"]:
            if (row["fold"], row["base"], row["condition"]) == key:
                return row["sham_raster_nonempty_view_ids"]
    raise KeyError(f"no frozen view list for {method}/{key}")


def _score_for(
    method: str,
    fold: str,
    base: str,
    cond: str,
    item: dict,
    mask: np.ndarray,
    repair_cache: dict,
    d_manifest: dict,
    sham_manifest: dict,
) -> np.ndarray:
    if method in BASE_METHODS:
        return baseline_scores(item)[method]
    if method in ROUTING_METHODS:
        return candidate_score(item, mask, method)
    if method in (*REPAIR_METHODS, *SHAM_METHODS):
        if not mask.any() and method in REPAIR_METHODS:
            return candidate_score(
                item, mask, method,
                repaired_views=np.asarray(item["lmp_views"], dtype=float),
                raster_view_ids=[],
            )
        key = (method, fold, base, cond)
        ids = _repair_view_ids(
            d_manifest, sham_manifest, method, fold, base, cond
        )
        if not ids:
            return candidate_score(
                item, mask, method,
                repaired_views=np.asarray(item["lmp_views"], dtype=float),
                raster_view_ids=[],
            )
        if key not in repair_cache:
            raise KeyError(f"missing required repaired view scores for {key}")
        view_scores = repair_cache[key]
        if set(view_scores) != set(ids):
            raise ValueError(f"repair cache view IDs differ from frozen manifest for {key}")
        repaired_views = np.asarray(item["lmp_views"], dtype=float).copy()
        for view, values in view_scores.items():
            repaired_views[int(view)] = np.asarray(values, dtype=float)
        return candidate_score(
            item, mask, method, repaired_views=repaired_views,
            raster_view_ids=ids,
        )
    raise ValueError(method)


def threshold_for_alarm_count(
    values: np.ndarray, target_alarm_points: int
) -> float:
    """Strict-> threshold allowing at most the integer target, ties conservative."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size:
        raise ValueError("matched-FP calibration requires a nonempty vector")
    if target_alarm_points < 0 or target_alarm_points >= len(x):
        raise ValueError("matched-FP target must be in [0, number of points)")
    if target_alarm_points == 0:
        return float(np.max(x))
    ordered = np.sort(x)
    return float(ordered[len(ordered) - target_alarm_points - 1])


def matched_fp_tables(
    eval_scores: dict,
    labels: dict,
    taus_by_fold: dict[str, dict[str, float]],
    methods: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Held-label WS event-exterior matched-FP diagnostic; not a legal tau."""
    target_rows, condition_rows = [], []
    for held in h.BASES:
        ws_keys = sorted(
            (base, cond) for (base, cond) in labels
            if base == held and cond.startswith("WS|")
        )
        exterior = {}
        for key in ws_keys:
            ext = np.ones(T, dtype=bool)
            for event in labels[key].get("events", []):
                ext[
                    max(0, int(event["start"]) - 8):
                    min(T, int(event["end"]) + 8)
                ] = False
            exterior[key] = ext
        reference_alarm = sum(
            int((
                eval_scores[(held, base, cond, "D_VIEWEX")]
                > taus_by_fold[held]["D_VIEWEX"]
            )[exterior[(base, cond)]].sum())
            for base, cond in ws_keys
        )
        n_exterior = sum(int(exterior[key].sum()) for key in ws_keys)
        for method in methods:
            samples = np.concatenate([
                eval_scores[(held, base, cond, method)][exterior[(base, cond)]]
                for base, cond in ws_keys
            ])
            tau = threshold_for_alarm_count(samples, reference_alarm)
            actual_alarm = 0
            for base, cond in ws_keys:
                ext = exterior[(base, cond)]
                score = eval_scores[(held, base, cond, method)]
                actual_alarm += int((score > tau)[ext].sum())
                values = h.h.metric_values(
                    score, labels[(base, cond)], tau, norm_iqr=1.0
                )
                for metric, value in values.items():
                    if np.isfinite(value):
                        condition_rows.append({
                            "fold": held, "base": base, "cond": cond,
                            "method": method, "metric": metric,
                            "value": float(value), "tau_matched_fp": tau,
                            "reference_alarm_points": reference_alarm,
                            "reference_exterior_points": n_exterior,
                        })
            target_rows.append({
                "fold": held, "reference_method": "D_VIEWEX",
                "method": method,
                "target_event_exterior_far": reference_alarm / max(n_exterior, 1),
                "reference_alarm_points": reference_alarm,
                "reference_exterior_points": n_exterior,
                "actual_alarm_points": actual_alarm,
                "actual_event_exterior_far": actual_alarm / max(n_exterior, 1),
                "alarm_count_shortfall": reference_alarm - actual_alarm,
                "tau_matched_fp": tau,
                "threshold_type": (
                    "held-label WS event-exterior matched-FP; diagnostic only"
                ),
            })
    raw = pd.DataFrame(condition_rows)
    summary_rows = []
    for (method, metric), sub in raw.groupby(["method", "metric"], sort=True):
        base_values = sub.groupby("base").value.mean().to_numpy(float)
        if len(base_values) < 2:
            continue
        rng = np.random.default_rng(20261204)
        indices = rng.integers(0, len(base_values), size=(10_000, len(base_values)))
        draws = base_values[indices].mean(axis=1)
        summary_rows.append({
            "method": method,
            "metric": metric,
            "mean": float(base_values.mean()),
            "ci95_lo": float(np.quantile(draws, 0.025)),
            "ci95_hi": float(np.quantile(draws, 0.975)),
            "n_base": len(base_values),
            "threshold_type": (
                "held-label WS event-exterior matched-FP; diagnostic only"
            ),
        })
    return raw, pd.DataFrame(target_rows), pd.DataFrame(summary_rows)


def _mask_label_metrics(mask: np.ndarray, labels: dict) -> dict:
    """Post-score diagnostic only; labels never enter candidate routing/scoring."""
    event = np.zeros(T, dtype=bool)
    strong = np.zeros(T, dtype=bool)
    strong_pm8 = np.zeros(T, dtype=bool)
    for span in labels.get("events", []):
        start, end = int(span["start"]), int(span["end"])
        event[start:end] = True
        if span.get("cls") == "strong":
            strong[start:end] = True
            strong_pm8[max(0, start - 8):min(T, end + 8)] = True
    mask = np.asarray(mask, dtype=bool)

    def counts(target: np.ndarray, prefix: str) -> dict:
        overlap = int(np.sum(mask & target))
        return {
            f"{prefix}_gold_points": int(target.sum()),
            f"{prefix}_overlap_points": overlap,
            f"{prefix}_precision": (
                overlap / int(mask.sum()) if mask.any() else float("nan")
            ),
            f"{prefix}_recall": (
                overlap / int(target.sum()) if target.any() else float("nan")
            ),
        }

    return {
        **counts(event, "event"),
        **counts(strong, "strong"),
        **counts(strong_pm8, "strong_pm8"),
    }


def ws_position_base_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Condition-averaged base rows for each WS SAME/NEAR/FAR secondary slice."""
    subset = metrics[
        (metrics.group == "WS")
        & metrics.position.isin(("SAME", "NEAR", "FAR"))
    ]
    if subset.empty:
        return pd.DataFrame(columns=(
            "position", "method", "metric", "base", "mean", "n_condition"
        ))
    return (
        subset.groupby(
            ["position", "method", "metric", "base"], sort=True, as_index=False
        )
        .agg(mean=("value", "mean"), n_condition=("value", "size"))
    )


def run_block_d(
    repair_cache: dict[tuple[str, str, str, str], dict[int, np.ndarray]],
    *,
    include_sham: tuple[str, ...] = (),
    freeze_metadata: dict | None = None,
) -> tuple[pd.DataFrame, ...]:
    if (
        not freeze_metadata
        or not freeze_metadata.get("verified")
        or not freeze_metadata.get("bundle_sha256")
    ):
        raise ValueError("run_block_d requires validated frozen prereg and bundle")
    d_manifest, sham_manifest, masks = _read_frozen_manifests()
    items, labels, _cond_meta, _meta = h.build_data()
    bases = d_manifest["bases"]
    conditions = d_manifest["conditions"]
    folds = d_manifest["folds"]
    keys = list(zip(bases, conditions))
    case_index = {key: i for i, key in enumerate(keys)}
    gates = h.normal_calibrations(items)
    candidate = h.make_candidate("DET_TRIM", "NUM", "GATE")
    main_rows = {
        (r["fold"], r["base"], r["condition"]): r
        for r in d_manifest["main_repair_rows"]
    }
    sham_rows = {
        (r["fold"], r["base"], r["condition"]): r
        for r in sham_manifest["rows"]
    }
    methods = [*BASE_METHODS, *ROUTING_METHODS, *ORACLE_METHODS]
    main_cache_presence = {
        method: any(k[0] == method for k in repair_cache)
        for method in REPAIR_METHODS
    }
    if any(main_cache_presence.values()) and not all(main_cache_presence.values()):
        raise ValueError("D_KB and D_INTERP provenance caches must be supplied together")
    repair_available = all(main_cache_presence.values())
    if repair_available:
        methods.extend(REPAIR_METHODS)
    for method in include_sham:
        if method not in SHAM_METHODS:
            raise ValueError(f"unsupported sham arm {method!r}")
        if not any(k[0] == method for k in repair_cache):
            raise ValueError(f"no score cache was supplied for {method}")
        methods.append(method)

    condition_rows, threshold_rows, hash_rows, mask_rows = [], [], [], []
    eval_scores: dict[tuple[str, str, str, str], np.ndarray] = {}
    taus_by_fold: dict[str, dict[str, float]] = {}
    for fold_i, held in enumerate(folds):
        eval_keys = [(held, cond) for base, cond in keys if base == held]
        calibration_keys = [
            (base, cond) for base in bases if base != held
            for cond in ("N0", "N1")
        ]
        fold_scores: dict[tuple[str, str, str], np.ndarray] = {}
        for base, cond in [*calibration_keys, *eval_keys]:
            item_key = (base, cond)
            item = items[item_key]
            i = case_index[item_key]
            mask = masks[fold_i, i]
            _candidate_score, diag = candidate(h.make_cond_inputs(item, gates[held]))
            if not np.array_equal(mask, diag["mask"]):
                raise ValueError(f"mask mismatch at {held}/{base}/{cond}")
            if base != held and cond in ("N0", "N1") and mask.any():
                raise ValueError("calibration normal mask is nonempty; manifest invalid")
            mask_rows.append({
                "fold": held, "base": base, "condition": cond,
                "mask_points": int(mask.sum()),
                "gate_triggered": bool(diag["gate_triggered"]),
                "raster_nonempty_views": (
                    len(main_rows[(held, base, cond)]["raster_nonempty_view_ids"])
                    if base == held else 0
                ),
                **_mask_label_metrics(mask, labels[item_key]),
            })
            active_methods = list(methods)
            # A conditional sham only exists on its predeclared pairable subset.
            for method in include_sham:
                if base != held:
                    active_methods.remove(method)
                    continue
                srow = sham_rows[(held, base, cond)]
                if not srow["pairable"]:
                    active_methods.remove(method)
            for method in active_methods:
                if method in ORACLE_METHODS:
                    if base != held:
                        # These label-aware references have no normal-side
                        # repair; their legal tau is the full-pipeline D_NONE tau.
                        fold_scores[(base, cond, method)] = _score_for(
                            "D_NONE", held, base, cond, item, mask,
                            repair_cache, d_manifest, sham_manifest,
                        )
                    else:
                        references = oracle_scores(item, labels[item_key], mask)
                        if method in references:
                            fold_scores[(base, cond, method)] = references[method]
                    continue
                score_mask = mask
                if method in SHAM_METHODS:
                    sham_row = sham_rows[(held, base, cond)]
                    if not sham_row["pairable"]:
                        raise ValueError("unpairable sham entered the active score set")
                    score_mask = _translate_mask(
                        mask, int(sham_row["chosen_shift"])
                    )
                    if sha_mask(score_mask) != sham_row["chosen_mask_sha256"]:
                        raise ValueError(
                            f"translated sham mask SHA mismatch at {held}/{cond}"
                        )
                fold_scores[(base, cond, method)] = _score_for(
                    method, held, base, cond, item, score_mask, repair_cache,
                    d_manifest, sham_manifest,
                )

        taus = {}
        for method in methods:
            if method in include_sham:
                # All pairable sham calibration normals are no-op; use the
                # method's full-pipeline scores, which are exactly D_NONE there.
                normal = [
                    fold_scores[(base, cond, "D_NONE")]
                    for base, cond in calibration_keys
                ]
            else:
                normal = [
                    fold_scores[(base, cond, method)]
                    for base, cond in calibration_keys
                ]
            taus[method] = h.h.threshold_from(normal, 0.01)
            threshold_rows.append({
                "fold": held, "method": method, "tau": float(taus[method]),
                "calibration_bases": 5, "calibration_conditions": 10,
            })
        taus_by_fold[held] = taus

        for base, cond in eval_keys:
            item = items[(base, cond)]
            lb = labels[(base, cond)]
            for method in methods:
                score_key = (base, cond, method)
                if score_key not in fold_scores:
                    continue
                score = fold_scores[score_key]
                eval_scores[(held, base, cond, method)] = score
                vals = h.h.metric_values(
                    score, lb, taus[method], norm_iqr=1.0
                )
                group = h.group_for(cond)
                position = h.position_for(cond)
                for metric, value in vals.items():
                    if np.isfinite(value):
                        condition_rows.append({
                            "fold": held, "base": base, "cond": cond,
                            "group": group, "position": position,
                            "method": method, "metric": metric,
                            "value": float(value), "tau": float(taus[method]),
                        })
                hash_rows.append({
                    "fold": held, "base": base, "cond": cond,
                    "method": method, "score_sha256": sha_array(score),
                })

    matched = matched_fp_tables(
        eval_scores, labels, taus_by_fold,
        [method for method in methods if method not in SHAM_METHODS],
    )
    return (
        pd.DataFrame(condition_rows), pd.DataFrame(threshold_rows),
        pd.DataFrame(hash_rows), pd.DataFrame(mask_rows), *matched,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair-result-manifest", action="append", type=Path, default=[])
    parser.add_argument("--repair-result-sha256", action="append", default=[])
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--prereg", type=Path, default=PREREG_V1P)
    parser.add_argument("--prereg-sha", type=Path, default=PREREG_V1P_SHA)
    parser.add_argument("--bundle", type=Path, default=FREEZE_BUNDLE)
    parser.add_argument("--bundle-sha", type=Path)
    parser.add_argument(
        "--test-only-no-bundle", action="store_true",
        help="test prereg verification only when the bundle is absent; reads no results",
    )
    parser.add_argument(
        "--include-sham", action="append", default=[],
        choices=SHAM_METHODS,
        help="include a sham score family only after its conditional run",
    )
    args = parser.parse_args()
    if args.test_only_no_bundle:
        if args.bundle.exists():
            parser.error("--test-only-no-bundle is only for an absent bundle")
        if args.repair_result_manifest or args.repair_result_sha256 or args.include_sham:
            parser.error("test-only no-bundle mode cannot accept any result inputs")
        freeze = verify_freeze_inputs(
            args.prereg, args.prereg_sha, args.bundle, args.bundle_sha,
            allow_missing_bundle_for_test=True,
        )
        print(json.dumps({
            "status": "TEST_ONLY_PREREG_VERIFIED_BUNDLE_ABSENT",
            **freeze,
            "result_inputs_read": False,
        }, indent=2, sort_keys=True))
        return

    # This gate must precede loading repair scores or building any outcome table.
    freeze = verify_freeze_inputs(
        args.prereg, args.prereg_sha, args.bundle, args.bundle_sha
    )
    if len(args.repair_result_manifest) != len(args.repair_result_sha256):
        parser.error("supply one --repair-result-sha256 for every result manifest")
    if args.out_dir.exists():
        raise FileExistsError(f"refusing to overwrite results directory {args.out_dir}")
    d_manifest, sham_manifest, masks = _read_frozen_manifests()
    repair_cache, repair_provenance = load_repair_cache(
        args.repair_result_manifest, args.repair_result_sha256,
        d_manifest=d_manifest, sham_manifest=sham_manifest, masks=masks,
        freeze_metadata=freeze,
    )
    included_shams = tuple(args.include_sham)
    expected_result_arms = {"D_KB", "D_INTERP"} | {
        "D_SHAM_KB" if method == "D_KB_SHAM" else "D_SHAM_INTERP"
        for method in included_shams
    }
    supplied_result_arms = {item["arm"] for item in repair_provenance}
    if supplied_result_arms != expected_result_arms:
        parser.error(
            "supply exactly one validated result manifest for D_KB, D_INTERP, "
            "and each included sham arm"
        )
    cached_shams = {
        key[0] for key in repair_cache if key[0] in SHAM_METHODS
    }
    if set(included_shams) != cached_shams:
        parser.error("include exactly the sham methods with verified result manifests")
    tables = run_block_d(
        repair_cache, include_sham=included_shams, freeze_metadata=freeze
    )
    ws_position_rows = ws_position_base_table(tables[0])
    args.out_dir.mkdir(parents=True, exist_ok=False)
    names = (
        "condition_metrics.csv", "thresholds.csv", "score_hashes.csv",
        "mask_diagnostics.csv", "matched_fp_conditions.csv",
        "matched_fp_targets.csv", "matched_fp_summary.csv",
        "ws_position_base_metrics.csv",
    )
    output_tables = (*tables, ws_position_rows)
    for table, name in zip(output_tables, names):
        table.to_csv(args.out_dir / name, index=False)
    input_archives = {
        base: sha_file(h.I102 / f"results/factorial/{base}.npz")
        for base in h.BASES
    }
    input_metadata = {
        base: sha_file(h.H3 / f"input_meta/{base}.json")
        for base in h.BASES
    }
    manifest = {
        "runner_sha256": sha_file(Path(__file__)),
        "d_manifest_sha256": sha_file(D_MANIFEST),
        "sham_manifest_sha256": sha_file(SHAM_MANIFEST),
        "prereg_sha256": freeze["prereg_sha256"],
        "freeze_bundle_sha256": freeze["bundle_sha256"],
        "repair_result_provenance": repair_provenance,
        "stage_a_score_archives_sha256": input_archives,
        "condition_metadata_sha256": input_metadata,
        "rows": {name: len(table) for name, table in zip(names, output_tables)},
        "methods": sorted(output_tables[0].method.unique().tolist()),
        "no_encode": True,
        "no_training": True,
    }
    manifest["output_sha256"] = {
        name: sha_file(args.out_dir / name) for name in names
    }
    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    manifest_sha = sha_file(args.out_dir / "run_manifest.json")
    (args.out_dir / "run_manifest.sha256").write_text(
        f"{manifest_sha}  run_manifest.json\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
