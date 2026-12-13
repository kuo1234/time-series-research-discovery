#!/usr/bin/env python3
"""S6-A12 items 1-3: residual x geometry decomposition, actual-match tracking and the
seam x remote-context cross control (descriptive; kuo; batch size 8).

Same materials, renderer, variants (a-f, e_proj), encoder and scoring code as ``run_e1.py``;
every (variant, preprocessing) cell recomputes its own anchors / eps_M over all 40 groups
before any intervention score is read.  The two E1 contracts are cells of the grid
(pipeline = own mean + own covariance, attribution = a mean + a covariance) and are
regression-checked against the main E1 result JSON.

Nothing here selects a "best" cell: every cell and both contracts are written out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from e1_env import get_draw  # noqa: F401  (fixes sys.path)

from e1_a12 import (
    COPY_SLOTS,
    CellSpec,
    attraction_rates,
    build_cells,
    build_seamx_windows,
    cell_for_contract,
    copy_shape_masks,
    geometry_stats,
    make_state,
    seamx_audit,
    seamx_contrasts,
    track_arm,
    transform_map,
)
from e1_analysis import (
    W1A_ESTIMANDS,
    W1BP_ESTIMANDS,
    summarize_rows,
    w1a_estimand_rows,
    w1bp_estimand_rows,
)
from e1_probes import W1BP_ZONE, audit_group
from e1_scoring import (
    clean_reference_keys,
    group_anchors_two_zones,
    prepare_group_images,
    score_w1a_group,
    score_w1bp_group,
    scored_value,
)
from e1_variants import CANONICAL_BATCH_SIZE, lock_batch_size, release_batch_size_lock
from run_e1 import DEFAULT_VARIANTS, GroupInput, VariantEncoder
from s6_analysis import BOOTSTRAP_SEED, bootstrap_mean, fit_method_scale_floor
from s6_scoring import fit_pcw_state, score_probe

TRACK_ARMS = (("weak", "A"), ("weak", "B"), ("weak", "DF_Q0"), ("normal", "A"), ("normal", "B"))
A_CELL = "a|full-mean:a-cov:a"


def _mean_ci(values: Sequence[float], seed: int, replicates: int) -> dict | None:
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return None
    s = bootstrap_mean(values, direction="two-sided", seed=seed, replicates=replicates)
    return {"estimate": s.estimate, "ci": [s.ci_low, s.ci_high], "n_groups": s.n_groups}


def lincomb(rows_by_cell: Mapping[str, Mapping[str, Mapping[str, float]]], coefs: Mapping[str, float]):
    """Per-group linear combination of cell-level estimand rows (groups present in all)."""
    groups = sorted(set.intersection(*(set(rows_by_cell[c]) for c in coefs)))
    return {
        g: {
            e: float(sum(k * rows_by_cell[c][g][e] for c, k in coefs.items()))
            for e in rows_by_cell[next(iter(coefs))][g]
        }
        for g in groups
    }


def decomposition(
    rows_by_cell: Mapping[str, Mapping[str, Mapping[str, float]]],
    calibration_a: Mapping,
    estimands: Sequence[str],
    *,
    replicates: int,
    seed: int,
) -> dict:
    """Variant x geometry contrasts around the (a mean, a covariance) corner, all raw and
    z on the standard-CLIP ruler.  Pure description of what moves with what."""
    out: dict = {}
    for k, v in enumerate(("b", "d")):
        cell = lambda m, c: f"{v}|full-mean:{m}-cov:{c}"  # noqa: E731
        needed = [cell(m, c) for m in ("own", "a") for c in ("own", "a")] + [A_CELL]
        if not all(n in rows_by_cell for n in needed):
            continue
        combos = {
            f"{v}: representation effect at fixed a-geometry [{v}(a,a) - a]": {cell("a", "a"): 1, A_CELL: -1},
            f"{v}: covariance-source only [{v}(mean a,cov own) - {v}(a,a)]": {cell("a", "own"): 1, cell("a", "a"): -1},
            f"{v}: mean-source only [{v}(mean own,cov a) - {v}(a,a)]": {cell("own", "a"): 1, cell("a", "a"): -1},
            f"{v}: both sources own [{v}(own,own) - {v}(a,a)] (geometry effect)": {cell("own", "own"): 1, cell("a", "a"): -1},
            f"{v}: mean x covariance interaction": {cell("own", "own"): 1, cell("a", "own"): -1, cell("own", "a"): -1, cell("a", "a"): 1},
            f"{v}: pipeline total [{v}(own,own) - a]": {cell("own", "own"): 1, A_CELL: -1},
            f"{v}: no PCW, variant effect [{v}|none - a|none]": {f"{v}|none": 1, "a|none": -1},
            f"{v}: centering only, a stats [{v}|center a - a|center a]": {f"{v}|center-mean:a": 1, "a|center-mean:a": -1},
            f"{v}: centering only, own vs a mean [{v}|center own - {v}|center a]": {f"{v}|center-mean:own": 1, f"{v}|center-mean:a": -1},
        }
        for j, (name, coefs) in enumerate(combos.items()):
            rows = lincomb(rows_by_cell, coefs)
            out[name] = summarize_rows(
                rows, estimands, calibration_a, calibration_a,
                seed=seed + 100 * k + 10 * j, replicates=replicates,
            )
    return out


def geometry_share(rows_by_cell, estimand: str, v: str, *, replicates: int, seed: int) -> dict | None:
    """geometry effect / pipeline total (ratio of group means; bootstrap over groups)."""
    cell = lambda m, c: f"{v}|full-mean:{m}-cov:{c}"  # noqa: E731
    if not all(n in rows_by_cell for n in (cell("own", "own"), cell("a", "a"), A_CELL)):
        return None
    geometry = lincomb(rows_by_cell, {cell("own", "own"): 1, cell("a", "a"): -1})
    total = lincomb(rows_by_cell, {cell("own", "own"): 1, A_CELL: -1})
    groups = sorted(set(geometry) & set(total))
    g = np.asarray([geometry[x][estimand] for x in groups])
    t = np.asarray([total[x][estimand] for x in groups])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(replicates, len(groups)))
    den = t[idx].mean(1)
    ok = den != 0
    samples = g[idx].mean(1)[ok] / den[ok]
    return {
        "estimand": estimand,
        "geometry_effect_mean": float(g.mean()),
        "pipeline_total_mean": float(t.mean()),
        "ratio": None if t.mean() == 0 else float(g.mean() / t.mean()),
        "ratio_ci": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))] if ok.mean() > 0.9 else None,
    }


def _flatten(d, prefix=""):
    for key, value in d.items():
        if isinstance(value, dict):
            yield from _flatten(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def score_seamx_cell(
    *, tmap, clean_t, record, windows_keys, calibration_bp, group_id, readout, device
) -> dict:
    """Raw / z scores and contrasts for the cross cells of one (cell, group)."""
    anchor = calibration_bp["groups"][str(group_id)]
    baseline = float(np.mean(anchor["anchor_scores"]))
    scale = max(float(anchor["iqr"]), float(calibration_bp["epsilon_m"]))
    raw: dict[tuple[str, int, int, int], float] = {}
    for u in (0, 1):
        for n in (0, 1):
            raw[("wave", u, n, n)] = float(record["raw_cells"][f"u{u}_c{n}"])
    for name in windows_keys:
        kind, ustr, nstr, rstr = name.split("_")
        key = (kind, int(ustr[1:]), int(nstr[1:]), int(rstr[1:]))
        result = score_probe(tmap[f"seamx/{name}"], clean_t, readout, zone=W1BP_ZONE, device=device)
        raw[key] = scored_value(result, f"{group_id}/seamx/{name}")
    out = {"raw": {}, "z": {}, "contrasts_raw": {}, "contrasts_z": {}}
    for kind in ("wave", "fill"):
        table_raw = {(u, n, r): raw[(kind, u, n, r)] for u in (0, 1) for n in (0, 1) for r in (0, 1) if (kind, u, n, r) in raw}
        if len(table_raw) != 8:
            continue
        table_z = {k: (v - baseline) / scale for k, v in table_raw.items()}
        out["raw"][kind] = {f"u{u}_n{n}_r{r}": v for (u, n, r), v in table_raw.items()}
        out["z"][kind] = {f"u{u}_n{n}_r{r}": v for (u, n, r), v in table_z.items()}
        out["contrasts_raw"][kind] = seamx_contrasts(table_raw)
        out["contrasts_z"][kind] = seamx_contrasts(table_z)
    return out


SEAMX_CONTRASTS = (
    "c_ctx_original",
    "remote_effect_seam_matching",
    "remote_effect_seam_mismatching",
    "near_effect_remote_matching",
    "near_effect_remote_mismatching",
    "remote_main",
    "near_main",
    "interaction",
)


def summarize_seamx(per_group: Mapping[str, Mapping], seam_ok: Mapping[str, bool], replicates: int, seed: int) -> dict:
    out = {}
    subsets = {
        "all_constructible": sorted(per_group),
        "seam_quality_subset": sorted(g for g in per_group if seam_ok.get(g)),
    }
    for sname, groups in subsets.items():
        entry = {"n_groups": len(groups), "group_ids": groups}
        for scale in ("raw", "z"):
            for kind in ("wave", "fill"):
                for j, name in enumerate(SEAMX_CONTRASTS):
                    vals = [per_group[g][f"contrasts_{scale}"][kind][name] for g in groups if kind in per_group[g][f"contrasts_{scale}"]]
                    stat = _mean_ci(vals, seed + 7 * j + (1 if scale == "z" else 0) + (50 if kind == "fill" else 0), replicates)
                    if stat is not None:
                        stat["n_positive"] = int(sum(v > 0 for v in vals))
                        stat["n_negative"] = int(sum(v < 0 for v in vals))
                    entry.setdefault(scale, {}).setdefault(kind, {})[name] = stat
            # waveform minus matched fill: the part of each remote effect not reproduced by
            # changing only the fill value and the boundary
            diff = {}
            for j, name in enumerate(("remote_main", "remote_effect_seam_matching", "remote_effect_seam_mismatching")):
                vals = [
                    per_group[g][f"contrasts_{scale}"]["wave"][name] - per_group[g][f"contrasts_{scale}"]["fill"][name]
                    for g in groups
                    if "fill" in per_group[g][f"contrasts_{scale}"]
                ]
                diff[name] = _mean_ci(vals, seed + 900 + j + (1 if scale == "z" else 0), replicates)
            entry[scale]["wave_minus_fill"] = diff
        out[sname] = entry
    return out


def execute_a12(
    groups: Sequence[GroupInput],
    *,
    visual,
    readout: Callable,
    draw: Callable,
    device: str,
    batch_size: int = CANONICAL_BATCH_SIZE,
    ledger: Path | None = None,
    replicates: int = 10_000,
    expected_groups: int | None = 40,
    tracking_path: Path | None = None,
    main_json: Mapping | None = None,
    log: Callable[[str], None] = lambda m: None,
    allow_noncanonical_batch_size: bool = False,
) -> dict:
    if int(batch_size) != CANONICAL_BATCH_SIZE and not allow_noncanonical_batch_size:
        raise ValueError("S6-A12 uses batch_size=8")
    lock_batch_size(batch_size)
    try:
        return _execute(
            groups, visual=visual, readout=readout, draw=draw, device=device,
            batch_size=batch_size, ledger=ledger, replicates=replicates,
            expected_groups=expected_groups, tracking_path=tracking_path,
            main_json=main_json, log=log,
        )
    finally:
        release_batch_size_lock()


def _execute(groups, *, visual, readout, draw, device, batch_size, ledger, replicates,
             expected_groups, tracking_path, main_json, log) -> dict:
    variants = DEFAULT_VARIANTS
    encoder = VariantEncoder(visual, device=device, batch_size=batch_size, ledger=ledger, variants=variants)
    cells = build_cells()
    names = [c.name for c in cells]
    assert len(set(names)) == len(names)
    t_start = time.perf_counter()

    # ------------------------------------------------------------- audit + images
    audits, images, seamx_info, masks = {}, {}, {}, {}
    for group in groups:
        audit = audit_group(group.clean, draw)
        audits[group.group_id] = audit
        eligible = bool(audit["period_applicable"] and audit["pixel_check_pass"])
        named, arm_keys, info = prepare_group_images(group.clean, group.group_index, draw, audit if eligible else None)
        sx = None
        if eligible:
            windows = build_seamx_windows(audit["material"], group.clean)
            sx = seamx_audit(audit["material"], group.clean, windows, audit["images"], draw)
            sx["window_names"] = sorted(windows)
            if sx["constructible"]:
                for name, image in sx["images"].items():
                    named[f"seamx/{name}"] = image
        images[group.group_id] = (named, arm_keys, info, eligible)
        seamx_info[group.group_id] = sx
        masks[group.group_id] = {
            ("weak", "B"): copy_shape_masks(named, arm_keys, "weak", "B"),
            ("weak", "DF_Q0"): copy_shape_masks(named, arm_keys, "weak", "DF_Q0"),
            ("normal", "B"): copy_shape_masks(named, arm_keys, "normal", "B"),
        }
    eligible_ids = [g.group_id for g in groups if images[g.group_id][3]]
    constructible = [g for g in eligible_ids if seamx_info[g]["constructible"]]
    log(f"audited {len(groups)}; W1b' eligible {len(eligible_ids)}; seam x remote constructible {len(constructible)}")

    # ------------------------------------------------------------- pass 1: anchors per cell
    anchors = {n: {} for n in names}
    anchors_bp = {n: {} for n in names}
    for group in groups:
        named, arm_keys, _i, _e = images[group.group_id]
        ref_keys = clean_reference_keys(arm_keys)
        maps, _ = encoder.encode_named({k: named[k] for k in ref_keys}, purpose=f"A12 clean anchors {group.group_id}")
        clean_tokens = {v: np.stack([maps[v][k] for k in ref_keys]) for v in variants}
        fits = {v: fit_pcw_state(clean_tokens[v]) for v in variants}
        for cell in cells:
            state = make_state(cell, fits, clean_tokens[cell.variant].shape[-1])
            zones = group_anchors_two_zones(clean_tokens[cell.variant], state, readout, device=device)
            anchors[cell.name][group.group_id] = zones["w1a"]
            anchors_bp[cell.name][group.group_id] = zones["w1bp"]
        log(f"pass1 {group.group_id} ({time.perf_counter() - t_start:.0f}s)")
    cal = {n: fit_method_scale_floor(anchors[n], method=n, expected_groups=expected_groups) for n in names}
    cal_bp = {n: fit_method_scale_floor(anchors_bp[n], method=n + "|w1bp", expected_groups=expected_groups) for n in names}

    # ------------------------------------------------------------- pass 2: scoring
    w1a = {n: [] for n in names}
    w1bp = {n: [] for n in names}
    geometry = {n: {} for n in names}
    rates = {n: {} for n in names}
    tracking = {}
    seamx = {c.name: {} for c in cells if c.contract is not None}  # item 3 on the contract cells
    for group in groups:
        gid = group.group_id
        named, arm_keys, info, eligible = images[gid]
        maps, dedupe = encoder.encode_named(named, purpose=f"A12 interventions {gid}")
        ref_keys = clean_reference_keys(arm_keys)
        clean_raw = {v: np.stack([maps[v][k] for k in ref_keys]) for v in variants}
        fits = {v: fit_pcw_state(clean_raw[v]) for v in variants}
        sx = seamx_info[gid]
        sx_ok = bool(eligible and sx is not None and sx["constructible"])
        for cell in cells:
            v = cell.variant
            state = make_state(cell, fits, clean_raw[v].shape[-1])
            tmap = transform_map(maps[v], state)
            clean_t = np.stack([tmap[k] for k in ref_keys])
            store: dict = {}

            def hook(target, arm, q_pcw, refs_pcw, result, store=store, gid=gid):
                if (target, arm) not in TRACK_ARMS:
                    return
                mask_arm = arm if arm in ("B", "DF_Q0") else "B"
                shape = masks[gid][(target, mask_arm)]
                store[(target, arm)] = track_arm(q_pcw, refs_pcw, result["patch_grid"], shape, device=device)

            records, _ = score_w1a_group(
                token_map=tmap, arm_keys=arm_keys, state=state, calibration=cal[cell.name],
                group_id=gid, clean=group.clean, w1a_q1_clipping=info["w1a_q1_clipping"],
                readout=readout, device=device, pretransformed=True, arm_hook=hook,
            )
            w1a[cell.name].extend(records)
            rates[cell.name][gid] = {}
            for (target, arm), t in store.items():
                tracking[(cell.name, gid, target, arm)] = t
                rates[cell.name][gid][f"{target}/{arm}"] = attraction_rates(t)
            geometry[cell.name][gid] = geometry_stats(clean_raw[v], state)
            if eligible:
                record = score_w1bp_group(
                    token_map=tmap, cell_keys=info["w1bp_cell_keys"], masked_keys=info["w1bp_masked_keys"],
                    clean_tokens=clean_t, state=state, calibration=cal_bp[cell.name], group_id=gid,
                    audit=audits[gid], clean=group.clean, readout=readout, device=device, pretransformed=True,
                )
                w1bp[cell.name].append(record)
                if cell.name in seamx and sx_ok:
                    seamx[cell.name][gid] = score_seamx_cell(
                        tmap=tmap, clean_t=clean_t, record=record, windows_keys=sx["window_names"],
                        calibration_bp=cal_bp[cell.name], group_id=gid, readout=readout, device=device,
                    )
        log(f"pass2 {gid} ({time.perf_counter() - t_start:.0f}s)")

    # ------------------------------------------------------------- analysis
    a_cal, a_cal_bp = cal[A_CELL], cal_bp[A_CELL]
    cell_out, rows_w1a, rows_bp = {}, {}, {}
    for j, cell in enumerate(cells):
        n = cell.name
        rows_w1a[n] = w1a_estimand_rows(w1a[n])
        rows_bp[n] = w1bp_estimand_rows(w1bp[n], subset="primary")
        entry = {
            "spec": {"variant": cell.variant, "mode": cell.mode, "mean_src": cell.mean_src, "cov_src": cell.cov_src, "contract": cell.contract},
            "calibration": {"epsilon_m": cal[n]["epsilon_m"], "low_iqr_groups": cal[n]["low_iqr_group_count"],
                            "epsilon_m_w1bp": cal_bp[n]["epsilon_m"], "low_iqr_groups_w1bp": cal_bp[n]["low_iqr_group_count"]},
            "w1a": summarize_rows(rows_w1a[n], W1A_ESTIMANDS, cal[n], a_cal, seed=BOOTSTRAP_SEED + 20000 + 100 * j, replicates=replicates),
            "w1bp_primary": summarize_rows(rows_bp[n], W1BP_ESTIMANDS, cal_bp[n], a_cal_bp, seed=BOOTSTRAP_SEED + 20050 + 100 * j, replicates=replicates),
            "w1bp_seam_sensitivity": summarize_rows(
                w1bp_estimand_rows(w1bp[n], subset="seam_sensitivity"), W1BP_ESTIMANDS, cal_bp[n], a_cal_bp,
                seed=BOOTSTRAP_SEED + 20070 + 100 * j, replicates=replicates),
        }
        # geometry means over groups
        flat = {gid: dict(_flatten(g)) for gid, g in geometry[n].items()}
        keys = sorted(next(iter(flat.values())))
        entry["geometry"] = {k: {"mean": float(np.mean([f[k] for f in flat.values()])), "sd": float(np.std([f[k] for f in flat.values()], ddof=1))} for k in keys}
        # tracking rates
        track_summary = {}
        for arm_key in sorted({k for r in rates[n].values() for k in r}):
            per = {}
            for field in sorted(next(iter(next(iter(rates[n].values())).values()))):
                vals = [rates[n][g][arm_key][field] for g in rates[n] if arm_key in rates[n][g]]
                per[field] = _mean_ci(vals, BOOTSTRAP_SEED + 21000 + j, replicates)
            track_summary[arm_key] = per
        entry["tracking"] = track_summary
        if cell.name in seamx and seamx[cell.name]:
            seam_ok = {g: bool(next(r for r in w1bp[n] if r["group_id"] == g)["quality_pass"]) for g in seamx[cell.name]}
            entry["seam_x_remote"] = summarize_seamx(seamx[cell.name], seam_ok, replicates, BOOTSTRAP_SEED + 22000 + j)
            entry["seam_x_remote_per_group"] = seamx[cell.name]
        cell_out[n] = entry

    decomp = {}
    for label, rows, calib in (("w1a", rows_w1a, a_cal), ("w1bp_primary", rows_bp, a_cal_bp)):
        est = ("normal_dq", "normal_dr", "weak_dq", "weak_dr", "weak_df_minus_r1") if label == "w1a" else W1BP_ESTIMANDS
        decomp[label] = {
            "contrasts": decomposition(rows, calib, est, replicates=replicates, seed=BOOTSTRAP_SEED + 23000),
            "geometry_share_of_pipeline_total": {
                f"{v}/{e}": geometry_share(rows, e, v, replicates=replicates, seed=BOOTSTRAP_SEED + 24000)
                for v in ("b", "d")
                for e in (("weak_dr", "normal_dq") if label == "w1a" else ("c_ctx",))
            },
        }

    checks = {}
    if main_json is not None:
        for variant in variants:
            for contract in ("pipeline", "attribution"):
                try:
                    main = main_json["analysis"][contract][variant]
                except KeyError:
                    continue
                cell = cell_for_contract(variant, contract)
                if cell.name not in cell_out:
                    continue
                diffs = []
                for est in W1A_ESTIMANDS:
                    diffs.append(abs(main["summary_w1a"][est]["raw"]["estimate"] - cell_out[cell.name]["w1a"][est]["raw"]["estimate"]))
                for est in W1BP_ESTIMANDS:
                    diffs.append(abs(main["summary_w1bp"]["primary"][est]["raw"]["estimate"] - cell_out[cell.name]["w1bp_primary"][est]["raw"]["estimate"]))
                checks[f"{variant}|{contract}"] = {"cell": cell.name, "max_abs_diff_raw_estimates": float(max(diffs))}

    if tracking_path is not None:
        arrays = {}
        for (cell_name, gid, target, arm), t in tracking.items():
            for field, value in t.items():
                arrays[f"{cell_name}||{gid}||{target}||{arm}||{field}"] = np.asarray(value)
        tracking_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tracking_path, **arrays)

    seamx_counts = {
        "w1bp_eligible": len(eligible_ids),
        "constructible": len(constructible),
        "unconstructible": {g: seamx_info[g]["reasons"] for g in eligible_ids if not seamx_info[g]["constructible"]},
        "boundary_jump_ok_groups": sum(1 for g in constructible if seamx_info[g]["boundary_jump_ok"]),
    }
    return {
        "status": "A12_DESCRIPTIVE_RESULT",
        "batch_size": int(batch_size),
        "cells": [c.name for c in cells],
        "contract_cells": {f"{v}|{c}": cell_for_contract(v, c).name for v in variants for c in ("pipeline", "attribution") if not (v == "e_proj" and c == "attribution")},
        "n_groups": len(groups),
        "seam_x_remote_construction": seamx_counts,
        "seam_x_remote_audit": {g: {k: v for k, v in (seamx_info[g] or {}).items() if k != "images"} for g in eligible_ids},
        "cell_results": cell_out,
        "decomposition": decomp,
        "regression_vs_main_e1": checks,
        "wall_seconds": time.perf_counter() - t_start,
    }


def _main() -> None:  # pragma: no cover - kuo, slot, frozen materials
    import pandas as pd

    from e1_slots import slot_guard
    from prepare_materials import sha256_file
    from run_s6_w1 import _load_clean

    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracking", type=Path, required=True)
    parser.add_argument("--main-json", type=Path, default=None)
    parser.add_argument("--authorized-by", required=True)
    parser.add_argument("--wait-hours", type=float, default=0.0)
    args = parser.parse_args()
    with slot_guard(agent="S6_E1", purpose="E1 S6-A12 geometry/tracking/seam-remote",
                    wait_seconds=3600 * args.wait_hours, log=lambda m: print(m, flush=True)):
        import lab

        if os.environ.get("S4LAB_DEVICE") != "cuda":
            raise RuntimeError("requires S4LAB_DEVICE=cuda")
        encoder = lab.enc()
        manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
        w1 = manifest.loc[manifest.material_class.isin(("UCR", "MULTI"))]
        if len(w1) != 40:
            raise RuntimeError(f"expected 40 W1 groups, got {len(w1)}")
        groups = [GroupInput(str(r.group_id), str(r.material_class), int(float(r.copy_group_index)), _load_clean(args.data_dir, r)) for _, r in w1.iterrows()]
        ledger = Path(os.environ.get("S4LAB_LEDGER", str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl")))
        main_json = json.loads(args.main_json.read_text()) if args.main_json and args.main_json.exists() else None
        report = execute_a12(
            groups, visual=encoder.visual, readout=lab.readout, draw=lab.draw, device="cuda",
            ledger=ledger, tracking_path=args.tracking, main_json=main_json,
            log=lambda m: print(m, flush=True),
        )
        report["contract"] = {
            "authorized_by": args.authorized_by,
            "materials_sha256": sha256_file(args.materials),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "bootstrap_replicates": 10_000,
            "plan": "S6-A12 items 1-3 (descriptive)",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    _main()
