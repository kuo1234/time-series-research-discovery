#!/usr/bin/env python3
"""Key-block re-run with the corrected KB_TARGET (cross-review finding 1).

KB_TARGET now blocks ONLY the scored-column (6-8) patch queries from the key columns;
the CLS query row and all other patch queries are open (S6-A8 item 3, "indirect paths
retained").  The first run's KB_TARGET additionally blocked CLS -> keys; it is kept in
the main result JSON (key ``KB_TARGET`` there = "with CLS blocking") and is available
here as ``KB_TARGET_CLSBLOCK`` for an optional paired re-run.

Re-runs only: CLIP, random ViT (seed 20261213), DINOv1; spike keys + K=8 random control
column sets (seed 20261216); ``query_only`` and ``symmetric`` versions.  W1b' and the
last-layer variants are not recomputed.  Same materials, same batch size 8, same PCW /
anchors / eps_M as ``run_e1.py`` (the unblocked scores are recomputed and must equal the
main run's, see ``compare_with_main``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from e1_env import get_draw  # noqa: F401  (fixes sys.path for S6_W0 / S6_E1)

from e1_backbones import ClipBackbone, DinoV1Backbone, RandomViTBackbone, RANDOM_VIT_SEED
from e1_keyblock import run_key_block_study
from e1_probes import audit_group
from e1_scoring import prepare_group_images
from e1_variants import CANONICAL_BATCH_SIZE, lock_batch_size, release_batch_size_lock
from run_e1 import GroupInput

DEFAULT_RERUN_CONDITIONS = ("KB_TARGET",)


def build_images(groups, draw):
    images = {}
    for group in groups:
        audit = audit_group(group.clean, draw)
        eligible = bool(audit["period_applicable"] and audit["pixel_check_pass"])
        named, arm_keys, info = prepare_group_images(
            group.clean, group.group_index, draw, audit if eligible else None
        )
        images[group.group_id] = (named, arm_keys, info, eligible)
    return images


def rerun(groups, *, visual, readout, draw, device, conditions=DEFAULT_RERUN_CONDITIONS,
          kb_backbones=None, ledger=None, replicates=10_000, expected_groups=40,
          log=lambda m: None, batch_size=CANONICAL_BATCH_SIZE):
    if int(batch_size) != CANONICAL_BATCH_SIZE:
        raise ValueError("E1 re-run uses batch_size=8 (S6-A8 item 6)")
    images = build_images(groups, draw)
    if kb_backbones is None:
        kb_backbones = [ClipBackbone(visual, device)]
    lock_batch_size(batch_size)
    studies = {}
    try:
        for entry in kb_backbones:
            backbone = entry() if callable(entry) else entry
            studies[backbone.name] = run_key_block_study(
                groups, images, backbone, readout=readout, device=device,
                batch_size=batch_size, conditions=conditions, ledger=ledger,
                replicates=replicates, expected_groups=expected_groups, log=log,
            )
            if callable(entry):
                import gc

                import torch

                if hasattr(backbone, "model"):
                    backbone.model.cpu()
                del backbone
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        release_batch_size_lock()
    return {
        "status": "E1_KEYBLOCK_RERUN_DESCRIPTIVE_RESULT",
        "batch_size": int(batch_size),
        "conditions": list(conditions),
        "backbones": {n: {k: v for k, v in s.items() if k != "_records"} for n, s in studies.items()},
        "_studies": studies,
    }


def compare_with_main(rerun_report: dict, main_json: dict) -> dict:
    """Unblocked (no-mask) group-level estimates of the re-run vs the main run."""
    out = {}
    for name, study in rerun_report["backbones"].items():
        main = main_json["key_block"]["backbones"][name]["unblocked_summary"]
        new = study["unblocked_summary"]
        worst = 0.0
        for estimand, scales in new.items():
            if not isinstance(scales, dict) or "raw" not in scales:
                continue
            worst = max(worst, abs(scales["raw"]["estimate"] - main[estimand]["raw"]["estimate"]))
        out[name] = {"max_abs_difference_raw_estimate": worst, "identical": bool(worst == 0.0)}
    return out


def _main() -> None:  # pragma: no cover - needs kuo, slot, frozen materials
    import pandas as pd

    from prepare_materials import sha256_file
    from run_s6_w1 import _load_clean
    from e1_slots import slot_guard as kuo_gpu_slot_guard

    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--main-json", type=Path, default=None)
    parser.add_argument("--conditions", default=",".join(DEFAULT_RERUN_CONDITIONS))
    parser.add_argument(
        "--backbones",
        default="clip,random_vit,dino",
        help="comma list; backbones are independent, so they may be run as separate processes "
        "(separate output files) and merged with merge_kb_rerun.py",
    )
    parser.add_argument("--authorized-by", required=True)
    args = parser.parse_args()
    with kuo_gpu_slot_guard(agent="S6_E1", purpose="E1 corrected KB_TARGET key-block re-run"):
        import lab

        if os.environ.get("S4LAB_DEVICE") != "cuda":
            raise RuntimeError("E1 scoring requires S4LAB_DEVICE=cuda")
        encoder = lab.enc()
        manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
        w1 = manifest.loc[manifest.material_class.isin(("UCR", "MULTI"))]
        if len(w1) != 40:
            raise RuntimeError(f"expected 40 W1 groups, got {len(w1)}")
        groups = [
            GroupInput(str(r.group_id), str(r.material_class), int(float(r.copy_group_index)),
                       _load_clean(args.data_dir, r))
            for _, r in w1.iterrows()
        ]
        ledger = Path(os.environ.get("S4LAB_LEDGER", str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl")))
        report = rerun(
            groups, visual=encoder.visual, readout=lab.readout, draw=lab.draw, device="cuda",
            conditions=tuple(args.conditions.split(",")),
            kb_backbones=[
                {
                    "clip": ClipBackbone(encoder.visual, "cuda"),
                    "random_vit": (lambda: RandomViTBackbone(RANDOM_VIT_SEED, "cuda")),
                    "dino": (lambda: DinoV1Backbone("cuda")),
                }[name]
                for name in args.backbones.split(",")
            ],
            ledger=ledger, log=lambda m: print(m, flush=True),
        )
        report.pop("_studies")
        if args.main_json is not None and args.main_json.exists():
            report["compare_with_main"] = compare_with_main(report, json.loads(args.main_json.read_text()))
        report["contract"] = {
            "authorized_by": args.authorized_by,
            "materials_sha256": sha256_file(args.materials),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "reason": "cross-review finding 1: KB_TARGET must not block the CLS query row",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    _main()
