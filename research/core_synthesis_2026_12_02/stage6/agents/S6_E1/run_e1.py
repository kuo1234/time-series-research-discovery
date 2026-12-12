#!/usr/bin/env python3
"""Stage 6 E1 runner: W1a + W1b' under last-layer variants a-f (+ e_proj) and the
key-block diagnostic on three backbones (S6-A6, S6-A7, S6-A8).

*** NOT TO BE RUN FOR SCORING until the main model authorizes it. ***
The implementing session only runs ``execute`` on synthetic series in tests.

Design (choices not fixed by the plan are listed in S6_E1_REPORT.md section 6):
* pass 1 (clean-only): encode the 22 clean reference windows of every group once per
  variant (one shared 11-block pass); fit pipeline-contract PCW (own tokens) and
  attribution-contract PCW (standard-CLIP tokens); read the 11 common anchors out on
  [105,135) (W1a) and on [104,136) (W1b', S6-A8 item 6); freeze eps_M per (variant,
  contract, zone) over all groups before any intervention score is computed.
* pass 2: encode every distinct image of the group once with all variants; score W1a
  (both targets, all arms) and W1b' (period contract + pixel check groups); primary
  subset = render condition (13 groups), seam quality = covariate, seam-quality subset
  (7) = pre-registered sensitivity with a same-sign check feeding the W2-Q routing.
* key-block diagnostic (CLIP, random ViT 20261213, DINOv1): KB_TARGET primary, KB_S2_ALL
  sanity only; spike keys vs K = 8 random matched column sets (seed 20261216);
  query-only and symmetric (references masked too) versions.
* one batch size (8) for everything, enforced by a lock.
* analysis: descriptive only except the S6-A8 route (no thresholds on E1 itself).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from e1_env import get_draw  # fixes sys.path for S6_W0 / S6_E1

from e1_analysis import (  # noqa: E402
    W1A_ESTIMANDS,
    W1BP_ESTIMANDS,
    W1BP_SUBSETS,
    analyze_variant,
    paired_variant_contrasts,
    w1a_estimand_rows,
    w1bp_estimand_rows,
)
from e1_backbones import ClipBackbone, DinoV1Backbone, RandomViTBackbone, RANDOM_VIT_SEED  # noqa: E402
from e1_keyblock import DEFAULT_CONDITIONS, run_key_block_study  # noqa: E402
from e1_probes import audit_group  # noqa: E402
from e1_scoring import (  # noqa: E402
    clean_reference_keys,
    contract_state,
    group_anchors_two_zones,
    prepare_group_images,
    score_w1a_group,
    score_w1bp_group,
)
from e1_variants import (  # noqa: E402
    CANONICAL_BATCH_SIZE,
    KB_CONDITIONS,
    SENSITIVITY_VARIANTS,
    SPEC_VARIANTS,
    encode_variants,
    lock_batch_size,
    release_batch_size_lock,
)
from s6_analysis import fit_method_scale_floor  # noqa: E402
from s6_scoring import apply_pcw_state, compare_pcw_states, fit_pcw_state, state_sha256  # noqa: E402

DEFAULT_VARIANTS = SPEC_VARIANTS + SENSITIVITY_VARIANTS


@dataclass(frozen=True)
class GroupInput:
    group_id: str
    material_class: str
    group_index: int
    clean: np.ndarray


def _array_sha(values: np.ndarray, dtype: str = "<f8") -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def contracts_for(variant: str) -> tuple[str, ...]:
    # e_proj has 640-d tokens: the 896-d standard-CLIP PCW statistics do not apply.
    return ("pipeline",) if variant == "e_proj" else ("pipeline", "attribution")


class VariantEncoder:
    """Encodes distinct images once per call for several variants; writes the ledger."""

    def __init__(self, visual, *, device, batch_size, ledger: Path | None, variants):
        self.visual, self.device, self.batch_size = visual, device, int(batch_size)
        self.ledger, self.variants = ledger, tuple(variants)

    def _log(self, purpose: str, n: int, seconds: float, images: np.ndarray) -> None:
        if self.ledger is None:
            return
        record = {
            "agent": "S6_E1",
            "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "purpose": purpose,
            "n_forward": int(n),
            "gpu_seconds": round(float(seconds), 6),
            "device": self.device,
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "inputs_sha256": _array_sha(images, "|u1")[:16],
            "status": "ok",
        }
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def encode(self, images: np.ndarray, *, purpose: str, variants=None, blocked=None):
        import torch

        variants = tuple(variants or self.variants)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        tokens = encode_variants(
            self.visual,
            images,
            variants,
            device=self.device,
            batch_size=self.batch_size,
            blocked=blocked,
        )
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        self._log(purpose, len(images), time.perf_counter() - started, images)
        return {v: t.float().numpy().reshape(len(images), 225, -1) for v, t in tokens.items()}

    def encode_named(self, named_images: dict, *, purpose: str, variants=None):
        """Distinct-image dedupe (sha256 of pixels) as in ``encode_unique_images``."""
        keys = list(named_images)
        digests, unique = {}, {}
        for key in keys:
            image = np.asarray(named_images[key])
            digest = hashlib.sha256(np.ascontiguousarray(image).view(np.uint8)).hexdigest()
            digests[key] = digest
            unique.setdefault(digest, image)
        order = list(unique)
        tokens = self.encode(np.stack([unique[d] for d in order]), purpose=purpose, variants=variants)
        index = {d: i for i, d in enumerate(order)}
        maps = {
            v: {key: t[index[digests[key]]] for key in keys} for v, t in tokens.items()
        }
        return maps, {"requested": len(keys), "unique": len(order)}


def _strip(audit: dict) -> dict:
    """JSON-safe audit summary (drops material/images)."""
    keep = {k: v for k, v in audit.items() if k not in ("material", "images", "masked_images")}
    return keep


def execute(
    groups: Sequence[GroupInput],
    *,
    visual,
    readout: Callable,
    draw: Callable,
    device: str,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    batch_size: int = CANONICAL_BATCH_SIZE,
    kb_conditions: Sequence[str] = DEFAULT_CONDITIONS,
    kb_backbones: Sequence | None = None,
    ledger: Path | None = None,
    replicates: int = 10_000,
    expected_groups: int | None = 40,
    log: Callable[[str], None] = lambda message: None,
    return_internal: bool = False,
    allow_noncanonical_batch_size: bool = False,
) -> dict:
    """Run E1.  S6-A8 item 6: the whole comparison (all variants, contracts, key-block
    backbones and conditions) uses one batch size, enforced by a lock that every
    encode call checks; the formal run requires the canonical size 8."""
    if int(batch_size) != CANONICAL_BATCH_SIZE and not allow_noncanonical_batch_size:
        raise ValueError(
            f"E1 formal runs use batch_size={CANONICAL_BATCH_SIZE} (S6-A8 item 6)"
        )
    lock_batch_size(batch_size)
    try:
        return _execute(
            groups,
            visual=visual,
            readout=readout,
            draw=draw,
            device=device,
            variants=variants,
            batch_size=batch_size,
            kb_conditions=kb_conditions,
            kb_backbones=kb_backbones,
            ledger=ledger,
            replicates=replicates,
            expected_groups=expected_groups,
            log=log,
            return_internal=return_internal,
        )
    finally:
        release_batch_size_lock()


def _execute(
    groups,
    *,
    visual,
    readout,
    draw,
    device,
    variants,
    batch_size,
    kb_conditions,
    kb_backbones,
    ledger,
    replicates,
    expected_groups,
    log,
    return_internal,
) -> dict:
    variants = tuple(variants)
    if "a" not in variants:
        raise ValueError("variant a (standard CLIP) is required: it defines the attribution contract")
    encoder = VariantEncoder(visual, device=device, batch_size=batch_size, ledger=ledger, variants=variants)

    # ----------------------------------------------------------------- audit + images
    audits, images_by_group = {}, {}
    for group in groups:
        audit = audit_group(group.clean, draw)
        audits[group.group_id] = audit
        eligible = bool(audit["period_applicable"] and audit["pixel_check_pass"])
        named, arm_keys, info = prepare_group_images(
            group.clean, group.group_index, draw, audit if eligible else None
        )
        images_by_group[group.group_id] = (named, arm_keys, info, eligible)
    log(f"audited {len(groups)} groups; W1b' eligible: "
        f"{sum(1 for v in images_by_group.values() if v[3])}")

    # ----------------------------------------------------------------- pass 1: anchors / eps_M
    anchor_records = {(v, c): {} for v in variants for c in contracts_for(v)}
    anchor_records_bp = {(v, c): {} for v in variants for c in contracts_for(v)}
    saved_states = {}
    for group in groups:
        named, arm_keys, _info, _eligible = images_by_group[group.group_id]
        ref_keys = clean_reference_keys(arm_keys)
        maps, _ = encoder.encode_named(
            {key: named[key] for key in ref_keys},
            purpose=f"E1 clean anchors {group.group_id}",
        )
        clean_tokens = {v: np.stack([maps[v][k] for k in ref_keys]) for v in variants}
        for variant in variants:
            for contract in contracts_for(variant):
                state = contract_state(contract, clean_tokens[variant], clean_tokens["a"])
                zones = group_anchors_two_zones(
                    clean_tokens[variant], state, readout, device=device
                )
                anchor_records[(variant, contract)][group.group_id] = zones["w1a"]
                anchor_records_bp[(variant, contract)][group.group_id] = zones["w1bp"]
                saved_states[(variant, contract, group.group_id)] = (
                    state,
                    state_sha256(state),
                )
    calibrations = {
        key: fit_method_scale_floor(
            records, method=f"{key[0]}|{key[1]}", expected_groups=expected_groups
        )
        for key, records in anchor_records.items()
    }
    # S6-A8 item 6: W1b' anchors are read out on its own scoring range [104,136)
    calibrations_bp = {
        key: fit_method_scale_floor(
            records, method=f"{key[0]}|{key[1]}|w1bp", expected_groups=expected_groups
        )
        for key, records in anchor_records_bp.items()
    }
    # variant a: the two contracts coincide by construction
    for group in groups:
        if saved_states[("a", "pipeline", group.group_id)][1] != saved_states[
            ("a", "attribution", group.group_id)
        ][1]:
            raise AssertionError("variant a must have identical PCW states in both contracts")
    log("pass 1 (anchors) done")

    # ----------------------------------------------------------------- pass 2: scoring
    w1a = {key: [] for key in calibrations}
    w1bp = {key: [] for key in calibrations}
    identity_w1a = {key: {} for key in calibrations}
    group_diag = {}
    for group in groups:
        named, arm_keys, info, eligible = images_by_group[group.group_id]
        maps, dedupe = encoder.encode_named(named, purpose=f"E1 interventions {group.group_id}")
        ref_keys = clean_reference_keys(arm_keys)
        for variant in variants:
            token_map = maps[variant]
            clean_tokens = np.stack([token_map[k] for k in ref_keys])
            for contract in contracts_for(variant):
                state, expected_hash = saved_states[(variant, contract, group.group_id)]
                if contract == "pipeline":
                    refit = fit_pcw_state(clean_tokens)
                else:
                    refit = fit_pcw_state(np.stack([maps["a"][k] for k in ref_keys]))
                comparison = compare_pcw_states(state, refit)
                if not comparison["pass"]:
                    raise AssertionError(f"{variant}/{contract}/{group.group_id}: PCW state drift")
                calibration = calibrations[(variant, contract)]
                records, identity = score_w1a_group(
                    token_map=token_map,
                    arm_keys=arm_keys,
                    state=state,
                    calibration=calibration,
                    group_id=group.group_id,
                    clean=group.clean,
                    w1a_q1_clipping=info["w1a_q1_clipping"],
                    readout=readout,
                    device=device,
                    with_identity=True,
                )
                w1a[(variant, contract)].extend(records)
                identity_w1a[(variant, contract)][group.group_id] = identity
                if eligible:
                    w1bp[(variant, contract)].append(
                        score_w1bp_group(
                            token_map=token_map,
                            cell_keys=info["w1bp_cell_keys"],
                            masked_keys=info["w1bp_masked_keys"],
                            clean_tokens=clean_tokens,
                            state=state,
                            calibration=calibrations_bp[(variant, contract)],
                            group_id=group.group_id,
                            audit=audits[group.group_id],
                            clean=group.clean,
                            readout=readout,
                            device=device,
                            with_identity=True,
                        )
                    )
        group_diag[group.group_id] = {
            "image_dedupe": dedupe,
            "w1bp_eligible": bool(eligible),
            "audit": _strip(audits[group.group_id]),
        }

        log(f"scored {group.group_id}")

    # ----------------------------------------------------------------- analysis
    analysis: dict = {}
    for (variant, contract), records in w1a.items():
        std = calibrations[("a", contract)]
        analysis.setdefault(contract, {})[variant] = analyze_variant(
            w1a_records=records,
            w1bp_records=w1bp[(variant, contract)],
            calibration=calibrations[(variant, contract)],
            calibration_w1bp=calibrations_bp[(variant, contract)],
            std_calibration=std,
            std_calibration_w1bp=calibrations_bp[("a", contract)],
            preregistered_route=bool(variant == "a" and contract == "pipeline"),
            replicates=replicates,
        )
    paired = {}
    for contract in ("pipeline", "attribution"):
        present = [v for v in variants if (v, contract) in w1a]
        calibs = {v: calibrations[(v, contract)] for v in present}
        std = calibrations[("a", contract)]
        a_rows = {v: w1a_estimand_rows(w1a[(v, contract)]) for v in present}
        paired[contract] = {
            "w1a": paired_variant_contrasts(
                a_rows, calibs, std, W1A_ESTIMANDS, replicates=replicates
            ),
        }
        calibs_bp = {v: calibrations_bp[(v, contract)] for v in present}
        std_bp = calibrations_bp[("a", contract)]
        for subset in W1BP_SUBSETS:
            b_rows = {
                v: w1bp_estimand_rows(w1bp[(v, contract)], subset=subset)
                for v in present
                if w1bp[(v, contract)]
            }
            b_rows = {v: rows for v, rows in b_rows.items() if rows}
            paired[contract][f"w1bp_{subset}"] = (
                paired_variant_contrasts(
                    b_rows, calibs_bp, std_bp, W1BP_ESTIMANDS, replicates=replicates
                )
                if b_rows
                else None
            )
    # ----------------------------------------------------------------- key-block (S6-A6/A7)
    if kb_backbones is None:
        kb_backbones = [ClipBackbone(visual, device)]
    key_block = {}
    for entry in kb_backbones:
        # an entry may be a backbone or a zero-argument factory; factories are built one
        # at a time and released afterwards (three CLIP-sized models do not fit in the
        # 0.08 CUDA fraction together)
        backbone = entry() if callable(entry) else entry
        key_block[backbone.name] = run_key_block_study(
            groups,
            images_by_group,
            backbone,
            readout=readout,
            device=device,
            batch_size=batch_size,
            conditions=kb_conditions,
            ledger=ledger,
            replicates=replicates,
            expected_groups=expected_groups,
            log=log,
        )
        if callable(entry):
            import gc

            import torch

            if hasattr(backbone, "model"):
                backbone.model.cpu()
            del backbone
            gc.collect()
            torch.cuda.empty_cache()
    identity_summary = {
        f"{variant}|{contract}": {g: v for g, v in per_group.items()}
        for (variant, contract), per_group in identity_w1a.items()
    }
    result = {
        "status": "E1_DESCRIPTIVE_RESULT",
        "variants": list(variants),
        "batch_size": int(batch_size),
        "calibration_w1bp": {
            f"{v}|{c}": {
                "epsilon_m": cal["epsilon_m"],
                "low_iqr_group_count": cal["low_iqr_group_count"],
                "group_count": cal["group_count"],
                "anchor_zone": [104, 136],
            }
            for (v, c), cal in calibrations_bp.items()
        },
        "calibration": {
            f"{v}|{c}": {
                "epsilon_m": cal["epsilon_m"],
                "low_iqr_group_count": cal["low_iqr_group_count"],
                "group_count": cal["group_count"],
            }
            for (v, c), cal in calibrations.items()
        },
        "analysis": analysis,
        "paired_contrasts": paired,
        "key_block": {
            "conditions": {k: list(v) for k, v in KB_CONDITIONS.items() if k in kb_conditions},
            "backbones": {
                name: {k: v for k, v in study.items() if k != "_records"}
                for name, study in key_block.items()
            },
        },
        "group_diagnostics": group_diag,
        "nearest_reference_identity_w1a": identity_summary,
    }
    if return_internal:
        result["_internal"] = {
            "calibrations": calibrations,
            "states": saved_states,
            "w1a_records": w1a,
            "w1bp_records": w1bp,
            "key_block_studies": key_block,
            "calibrations_w1bp": calibrations_bp,
            "images": images_by_group,
            "audits": audits,
        }
    return result


# =========================================================================== CLI
def _main() -> None:  # pragma: no cover - requires kuo, GPU slot, frozen materials
    import pandas as pd

    from prepare_materials import sha256_file
    from run_s6_w1 import _load_clean
    from e1_slots import slot_guard as kuo_gpu_slot_guard

    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=CANONICAL_BATCH_SIZE)
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    parser.add_argument(
        "--authorized-by",
        required=True,
        help="free text naming who authorized this scoring run (refuses to start without it)",
    )
    args = parser.parse_args()
    with kuo_gpu_slot_guard(agent="S6_E1", purpose="E1 W1a/W1b' last-layer variants"):
        import lab

        if os.environ.get("S4LAB_DEVICE") != "cuda":
            raise RuntimeError("E1 scoring requires S4LAB_DEVICE=cuda")
        encoder = lab.enc()  # sets the 0.08 per-process CUDA memory fraction
        manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
        w1 = manifest.loc[manifest.material_class.isin(("UCR", "MULTI"))]
        if len(w1) != 40:
            raise RuntimeError(f"expected 40 W1 groups, got {len(w1)}")
        groups = [
            GroupInput(
                str(row.group_id),
                str(row.material_class),
                int(float(row.copy_group_index)),
                _load_clean(args.data_dir, row),
            )
            for _, row in w1.iterrows()
        ]
        ledger = Path(
            os.environ.get(
                "S4LAB_LEDGER", str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl")
            )
        )
        report = execute(
            groups,
            visual=encoder.visual,
            readout=lab.readout,
            draw=lab.draw,
            device="cuda",
            variants=tuple(args.variants.split(",")),
            batch_size=args.batch_size,
            kb_backbones=[
                ClipBackbone(encoder.visual, "cuda"),
                lambda: RandomViTBackbone(RANDOM_VIT_SEED, "cuda"),
                lambda: DinoV1Backbone("cuda"),
            ],
            ledger=ledger,
            log=lambda message: print(message, flush=True),
        )
        report["contract"] = {
            "authorized_by": args.authorized_by,
            "materials_sha256": sha256_file(args.materials),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "bootstrap_replicates": 10_000,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    _main()
