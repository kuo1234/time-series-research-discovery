#!/usr/bin/env python3
"""S6-A12 item 4: corrected KB_TARGET with per-group, per-control scores, a second random-ViT
seed (20261214) and control sets reported by distance to the scored columns and side.

Same procedure, materials, batch size (8), scoring and K = 8 random column sets (seed 20261216)
as ``run_e1_kb_rerun.py`` / S6-A8 (KB_TARGET = only the scored-column patch queries are cut from
the key columns; CLS and every other query row stay open; all 12 layers), per backbone.
Descriptive only.  Backbones: clip, dino, random_vit13 (20261213), random_vit14 (20261214).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from e1_env import get_draw  # noqa: F401  (fixes sys.path)

from e1_a12 import control_set_features
from e1_analysis import (
    KB_ESTIMANDS,
    apply_ratio_gate,
    mean_rows,
    specific_reduction,
    summarize_rows,
    w1a_estimand_rows,
)
from e1_backbones import ClipBackbone, DinoV1Backbone, RandomViTBackbone
from e1_keyblock import run_key_block_study
from e1_variants import CANONICAL_BATCH_SIZE, lock_batch_size, release_batch_size_lock
from run_e1 import GroupInput
from run_e1_kb_rerun import build_images
from s6_analysis import BOOTSTRAP_SEED

VERSIONS = ("query_only", "symmetric")
SEED_13, SEED_14 = 20261213, 20261214
STRATA = {
    "all": lambda f: True,
    "side=left": lambda f: f["side"] == "left",
    "side=right": lambda f: f["side"] == "right",
    "side=mixed": lambda f: f["side"] == "mixed",
    "distance=near(1-2)": lambda f: f["distance_bin"] == "near(1-2)",
    "distance=mid(3-4)": lambda f: f["distance_bin"] == "mid(3-4)",
    "distance=far(5-6)": lambda f: f["distance_bin"] == "far(5-6)",
}


def _rank(x):
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def stratified_report(
    none_rows, spike_rows, control_rows: Sequence[Mapping], features: Mapping[str, Sequence[dict]],
    none_summary, *, estimands: Sequence[str] = KB_ESTIMANDS, replicates: int, seed: int,
) -> dict:
    """Per stratum of control sets (side, distance bin): per-group mean over the sets in the
    stratum, then the same reductions / raw differences as the K=8 report restricted to the
    groups that have at least one set there."""
    out = {}
    for j, (name, member) in enumerate(STRATA.items()):
        ctrl, n_sets = {}, 0
        for g in none_rows:
            ks = [k for k, f in enumerate(features.get(g, [])) if member(f)]
            if not ks or g not in spike_rows or any(g not in control_rows[k] for k in ks):
                continue
            n_sets += len(ks)
            ctrl[g] = {e: float(np.mean([control_rows[k][g][e] for k in ks])) for e in estimands}
        groups = sorted(ctrl)
        entry = {"n_groups": len(groups), "n_sets": n_sets}
        if len(groups) >= 3:
            sub = lambda rows: {g: rows[g] for g in groups}  # noqa: E731
            sr = specific_reduction(sub(none_rows), sub(spike_rows), [ctrl], estimands=estimands, replicates=replicates, seed=seed + 10 * j)
            apply_ratio_gate(sr, none_summary)
            entry["specific_reduction"] = sr
        out[name] = entry
    # within-group association of blocked Delta_Q with the set's min distance (descriptive)
    assoc = {}
    for e in ("normal_dq", "weak_dq"):
        xs, ys = [], []
        for g in none_rows:
            if g not in features:
                continue
            vals = [control_rows[k][g][e] for k in range(len(features[g])) if g in control_rows[k]]
            if len(vals) != len(features[g]):
                continue
            d = np.asarray([f["min_distance"] for f in features[g]], dtype=float)
            v = np.asarray(vals)
            xs.extend(d - d.mean())
            ys.extend(v - v.mean())
        if len(xs) > 3 and np.ptp(xs) > 0 and np.ptp(ys) > 0:
            assoc[e] = {
                "n_pairs": len(xs),
                "spearman_blocked_dq_vs_min_distance_within_group": float(np.corrcoef(_rank(np.asarray(xs)), _rank(np.asarray(ys)))[0, 1]),
            }
    out["_within_group_distance_association"] = assoc
    return out


def per_group_dump(study: Mapping, groups: Sequence[GroupInput]) -> dict:
    """Every group's raw arm scores: unblocked, spike-blocked and each of the 8 controls, for
    both versions and both targets, plus the footprint and control column sets."""
    rec = study["_records"]
    def by_group(records):
        out: dict = {}
        for r in records:
            out.setdefault(r["group_id"], {})[r["target"]] = {k: float(v) for k, v in r["raw_scores"].items()}
        return out

    none = by_group(rec["none"])
    dump = {}
    versions = {}
    for version in VERSIONS:
        bucket = rec["store"][("KB_TARGET", version)]
        versions[version] = {"spike": by_group(bucket["spike"]), "controls": [by_group(c) for c in bucket["controls"]]}
    for group in groups:
        gid = group.group_id
        fp = study["footprints"].get(gid)
        if fp is None:
            continue
        sets = {t: fp[t]["control_sets"] for t in fp}
        dump[gid] = {
            "spike_columns": {t: fp[t]["spike_columns"] for t in fp},
            "control_sets": sets,
            "control_features": {t: [control_set_features(c) for c in sets[t]] for t in sets},
            "none": none.get(gid),
            "versions": {
                v: {
                    "spike": versions[v]["spike"].get(gid),
                    "controls": [c.get(gid) for c in versions[v]["controls"]],
                }
                for v in VERSIONS
            },
        }
    return dump


def analyse_backbone(study: Mapping, groups: Sequence[GroupInput], *, replicates: int, seed: int) -> dict:
    rec = study["_records"]
    calibration = rec["calibration"]
    none_rows = w1a_estimand_rows(rec["none"])
    none_summary = summarize_rows(none_rows, KB_ESTIMANDS, calibration, calibration, replicates=replicates)
    # control-set features per group (control sets are identical for both targets only when the
    # two footprints coincide; features are therefore computed per target and the target-matched
    # rows are used below)
    out = {}
    for version in VERSIONS:
        bucket = rec["store"][("KB_TARGET", version)]
        spike_rows = w1a_estimand_rows(bucket["spike"])
        control_rows = [w1a_estimand_rows(c) for c in bucket["controls"]]
        out[version] = {}
        # features per group: use the weak-target footprint's sets for the strata of the weak
        # estimands and the normal-target ones for the normal estimands
        for target in ("normal", "weak"):
            feats = {
                g: [control_set_features(c) for c in study["footprints"][g][target]["control_sets"]]
                for g in study["footprints"]
            }
            est = tuple(e for e in KB_ESTIMANDS if e.startswith(target))
            out[version][target] = stratified_report(
                none_rows, spike_rows, control_rows, feats, none_summary, estimands=est,
                replicates=replicates, seed=seed + (0 if target == "normal" else 500),
            )
    return {"unblocked_summary": none_summary, "stratified": out}


def run(groups, *, visual, readout, draw, device, backbone_names, ledger=None, replicates=10_000,
        expected_groups=40, log=lambda m: None, batch_size=CANONICAL_BATCH_SIZE):
    if int(batch_size) != CANONICAL_BATCH_SIZE:
        raise ValueError("S6-A12 uses batch_size=8")
    images = build_images(groups, draw)
    factories = {
        "clip": lambda: ClipBackbone(visual, device),
        "dino": lambda: DinoV1Backbone(device),
        "random_vit13": lambda: RandomViTBackbone(SEED_13, device),
        "random_vit14": lambda: RandomViTBackbone(SEED_14, device),
    }
    lock_batch_size(batch_size)
    results = {}
    try:
        for name in backbone_names:
            backbone = factories[name]()
            study = run_key_block_study(
                groups, images, backbone, readout=readout, device=device, batch_size=batch_size,
                conditions=("KB_TARGET",), ledger=ledger, replicates=replicates,
                expected_groups=expected_groups, log=log,
            )
            entry = {k: v for k, v in study.items() if k != "_records"}
            entry["a12_per_group"] = per_group_dump(study, groups)
            entry["a12_analysis"] = analyse_backbone(study, groups, replicates=replicates, seed=BOOTSTRAP_SEED + 30000)
            results[backbone.name] = entry
            if hasattr(backbone, "model") and name != "clip":
                import gc

                import torch

                backbone.model.cpu()
                del backbone
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        release_batch_size_lock()
    return results


def _main() -> None:  # pragma: no cover
    import pandas as pd

    from e1_slots import slot_guard
    from prepare_materials import sha256_file
    from run_s6_w1 import _load_clean

    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbones", default="clip,dino,random_vit13,random_vit14")
    parser.add_argument("--authorized-by", required=True)
    parser.add_argument("--wait-hours", type=float, default=0.0)
    args = parser.parse_args()
    with slot_guard(agent="S6_E1", purpose=f"E1 S6-A12 key-block {args.backbones}",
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
        results = run(groups, visual=encoder.visual, readout=lab.readout, draw=lab.draw, device="cuda",
                      backbone_names=args.backbones.split(","), ledger=ledger, log=lambda m: print(m, flush=True))
        report = {
            "status": "A12_KEYBLOCK_DESCRIPTIVE_RESULT",
            "batch_size": CANONICAL_BATCH_SIZE,
            "backbones": results,
            "contract": {
                "authorized_by": args.authorized_by,
                "materials_sha256": sha256_file(args.materials),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "plan": "S6-A12 item 4 (descriptive)",
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    _main()
