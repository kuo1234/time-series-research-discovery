#!/usr/bin/env python3
"""CPU-only: how many of the 40 groups' W1b' cells admit the S6-A12 seam x remote cross
control (renderer + geometry only; no model)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from e1_env import get_draw
from e1_a12 import build_seamx_windows, seamx_audit
from e1_probes import audit_group
from run_s6_w1 import _load_clean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    draw = get_draw()
    rows = []
    for _, row in manifest.loc[manifest.material_class.isin(("UCR", "MULTI"))].iterrows():
        clean = _load_clean(args.data_dir, row)
        audit = audit_group(clean, draw)
        entry = {"group_id": str(row.group_id), "material_class": str(row.material_class), "w1bp_eligible": bool(audit["period_applicable"] and audit["pixel_check_pass"])}
        if entry["w1bp_eligible"]:
            windows = build_seamx_windows(audit["material"], clean)
            sx = seamx_audit(audit["material"], clean, windows, audit["images"], draw)
            entry.update({
                "constructible": sx["constructible"], "reasons": sx["reasons"],
                "boundary_jump_ok": sx["boundary_jump_ok"],
                "max_render_clip": max(sx["render_clipping_fractions"].values()),
                "pixel_check_columns_6_8": sx["pixel_check_columns_6_8"],
                "seam_quality_pass": audit["seam_quality_pass"],
                "period": audit["material"].period,
            })
        rows.append(entry)
    elig = [r for r in rows if r["w1bp_eligible"]]
    out = {
        "status": "PRECOUNT_NO_MODEL_NO_SCORES",
        "w1bp_eligible": len(elig),
        "constructible": sum(r["constructible"] for r in elig),
        "unconstructible": {r["group_id"]: r["reasons"] for r in elig if not r["constructible"]},
        "boundary_jump_ok": sum(r["boundary_jump_ok"] for r in elig if r["constructible"]),
        "groups": rows,
    }
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "groups"}, indent=2))


if __name__ == "__main__":
    main()
