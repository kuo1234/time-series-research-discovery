#!/usr/bin/env python3
"""Smoke-score parity receipt against the completed S6_GEO G0 run."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE6 = HERE.parents[1]
GEO_DIR = STAGE6 / "agents/S6_GEO"
for path in (GEO_DIR, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import geo_run

DEFAULT_BASELINE = Path(os.environ.get("GEO_OUT", Path.home() / "geo_pilot/out_full"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="HEADROOM smoke output")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--only", type=str, default="", help="optional comma-separated smoke subset; empty checks all 511")
    args = parser.parse_args()

    pool = geo_run.load_pool()
    names = [item for item in args.only.split(",") if item] if args.only else pool.series.astype(str).tolist()
    rows = []
    failures = []
    for name in names:
        h_score_path = args.out / "scores" / f"{name}.npz"
        g_score_path = args.baseline / "scores" / f"{name}.npz"
        h_metric_path = args.out / "metrics" / f"{name}.json"
        g_metric_path = args.baseline / "metrics" / f"{name}.json"
        if not all(path.is_file() for path in (h_score_path, g_score_path, h_metric_path, g_metric_path)):
            raise FileNotFoundError(f"{name}: missing smoke/baseline score or metric file")
        with np.load(h_score_path, allow_pickle=False) as h, np.load(g_score_path, allow_pickle=False) as g:
            point_equal = {
                stat: bool(np.array_equal(h[f"H0_{stat}"], g[f"G0_{stat}"]))
                for stat in ("x30", "k3")
            }
        hm = json.loads(h_metric_path.read_text())
        gm = json.loads(g_metric_path.read_text())
        h_vus = float(hm["metrics"]["H0_x30"]["VUS-PR"])
        g_vus = float(gm["metrics"]["G0_x30"]["VUS-PR"])
        record = {
            "series": name,
            "point_scores_equal": point_equal,
            "H0_x30_VUS_PR": h_vus,
            "G0_x30_VUS_PR": g_vus,
            "vus_exact_equal": bool(h_vus == g_vus),
        }
        rows.append(record)
        if not all(point_equal.values()) or not record["vus_exact_equal"]:
            failures.append(record)
    receipt = {
        "status": "PASS" if not failures else "FAIL",
        "baseline": str(args.baseline),
        "smoke_output": str(args.out),
        "sequences_checked": len(rows),
        "all_point_scores_equal": all(all(row["point_scores_equal"].values()) for row in rows),
        "all_x30_vus_exact_equal": all(row["vus_exact_equal"] for row in rows),
        "rows": rows,
        "failures": failures,
    }
    path = args.out / "headroom_preflight.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True), flush=True)
    if failures:
        raise RuntimeError("H0/G0 smoke parity failed; stop before full analysis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
