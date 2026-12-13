#!/usr/bin/env python3
"""Effect-blind W1 rendering audit required by S6-A4."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
STAGE4 = REPO / "research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN"
for source in (HERE, STAGE4):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from run_s6_w1 import W1_CLASSES, _load_clean, _prepare_group


def audit(args) -> dict:
    import lab

    materials = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    selected = materials.loc[materials.material_class.isin(W1_CLASSES)].copy()
    if len(selected) != 40 or selected.group_id.nunique() != 40:
        raise RuntimeError("A4 render audit requires the frozen 40-group W1 manifest")

    w1a = []
    w1b = []
    for _, row in selected.sort_values("group_id", kind="stable").iterrows():
        clean = _load_clean(args.data_dir, row)
        group_id = str(row.group_id)
        group_index = int(float(row.copy_group_index))
        _images, _keys, info = _prepare_group(clean, group_index, lab.draw)
        for target, clipping in info["w1a_q1_clipping"].items():
            w1a.append(
                {
                    "group_id": group_id,
                    "target": target,
                    "clipped_point_count": int(clipping["clipped_point_count"]),
                    "point_count": int(clipping["point_count"]),
                    "clipped_fraction": float(clipping["clipped_fraction"]),
                    "spike_truncated": bool(clipping["clipped_fraction"] > 0),
                }
            )
        if info["applicable"]:
            fractions = info["render_clipping_fractions"]["unmasked"]
            render_pass = all(float(value) <= 0.50 for value in fractions.values())
            w1b.append(
                {
                    "group_id": group_id,
                    "period": int(info["acf"]["period"]),
                    "acf_at_period": float(info["acf"]["acf_at_period"]),
                    "seam_quality_pass": bool(info["quality"]["pass"]),
                    "render_clipping_fractions": {
                        name: float(value) for name, value in fractions.items()
                    },
                    "rendering_quality_pass": bool(render_pass),
                    "primary_quality_pass": bool(
                        info["quality"]["pass"] and render_pass
                    ),
                    "masked_render_clipping_fractions": {
                        name: float(value)
                        for name, value in info["render_clipping_fractions"][
                            "masked"
                        ].items()
                    },
                }
            )

    clipped = [record for record in w1a if record["spike_truncated"]]
    return {
        "status": "PASS_S6_A4_RENDER_AUDIT",
        "purpose": "render-only eligibility and clipping diagnostics; no scores/effects",
        "material_manifest_sha256": hashlib.sha256(
            args.materials.read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "group_count": int(len(selected)),
        "w1a_q1_spike_truncation": {
            "group_target_count": len(w1a),
            "truncated_group_target_count": len(clipped),
            "truncated_group_target_fraction": (
                float(len(clipped) / len(w1a)) if w1a else None
            ),
            "mean_clipped_point_fraction": (
                float(
                    sum(record["clipped_fraction"] for record in w1a) / len(w1a)
                )
                if w1a
                else None
            ),
            "by_target": {
                target: {
                    "group_count": sum(record["target"] == target for record in w1a),
                    "truncated_group_count": sum(
                        record["target"] == target and record["spike_truncated"]
                        for record in w1a
                    ),
                    "truncated_fraction": (
                        sum(
                            record["target"] == target and record["spike_truncated"]
                            for record in w1a
                        )
                        / sum(record["target"] == target for record in w1a)
                        if any(record["target"] == target for record in w1a)
                        else None
                    ),
                }
                for target in ("normal", "weak")
            },
            "records": w1a,
        },
        "w1b": {
            "applicable_group_count": len(w1b),
            "seam_quality_pass_group_count": sum(
                record["seam_quality_pass"] for record in w1b
            ),
            "rendering_quality_pass_group_count": sum(
                record["rendering_quality_pass"] for record in w1b
            ),
            "primary_group_count": sum(
                record["primary_quality_pass"] for record in w1b
            ),
            "primary_rule": (
                "ACF applicable, seam quality pass, and each of the four "
                "unmasked 2x2 cells has off-canvas clipping <= 0.50"
            ),
            "render_clipping_threshold": 0.50,
            "records": w1b,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"w1a_q1_spike_truncation", "w1b"}
            }
            | {
                "w1a_q1_spike_truncation": {
                    key: value
                    for key, value in result["w1a_q1_spike_truncation"].items()
                    if key != "records"
                },
                "w1b": {
                    key: value
                    for key, value in result["w1b"].items()
                    if key != "records"
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
