"""Group-paired pilot analysis for S4_GRAPH; run on kuo, never on local machine."""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = Path.home() / "core2612/S4_MAIN/lab_remote/code"
SEED = 202712070402
N_BOOT = 10_000


def paired_group_boot(df: pd.DataFrame, a: str, b: str, seed: int = SEED) -> dict:
    g = df.groupby("group", sort=True)[[a, b]].mean().dropna()
    delta = (g[a] - g[b]).to_numpy(dtype=float)
    if not len(delta):
        return {"groups": 0, "A": np.nan, "B": np.nan, "diff": np.nan,
                "lo": np.nan, "hi": np.nan, "n_pos": 0, "n_neg": 0}
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, size=(N_BOOT, len(delta)), replace=True).mean(axis=1)
    return {
        "groups": int(len(delta)), "A": float(g[a].mean()), "B": float(g[b].mean()),
        "diff": float(delta.mean()), "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)), "n_pos": int((delta > 0).sum()),
        "n_neg": int((delta < 0).sum()), "n_tied": int((delta == 0).sum()),
    }


def merge_baselines(code_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(code_dir / "e20_s*.csv")))
    if not files:
        raise FileNotFoundError(f"no E20 baseline CSVs in {code_dir}")
    b = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if b.series.duplicated().any():
        b = b.drop_duplicates("series", keep="last")
    return b


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: analyze_results.py pilot_rows.csv output_dir")
    input_csv, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = pd.read_csv(input_csv)
    base = merge_baselines(MAIN)
    required = ["RAW_x30|VUS_PR", "RAW_k3|VUS_PR", "PCW_k3|VUS_PR"]
    missing_cols = [c for c in required if c not in base]
    if missing_cols:
        raise ValueError(f"missing required baseline columns: {missing_cols}")
    df = graph.merge(base[["series", "group", *required]], on="series", suffixes=("", "_base"), how="left")
    df["baseline_group_mismatch"] = df["group"] != df["group_base"]
    df["baseline_missing"] = df[required].isna().any(axis=1)
    df.to_csv(out_dir / "pilot_joined.csv", index=False)
    valid = df[(df.status == "ok") & (~df.baseline_missing) & (~df.baseline_group_mismatch)].copy()

    contrasts = []
    specs = [
        ("PRIMARY_MULTI_RAW_PPR_MINUS_RAW_X30", valid[valid.stratum == "MULTI"],
         "RAW_PPR|VUS_PR", "RAW_x30|VUS_PR"),
        ("UCR_RAW_PPR_MINUS_PCW_K3", valid[valid.stratum == "UCR"],
         "RAW_PPR|VUS_PR", "PCW_k3|VUS_PR"),
        ("ALL_RAW_PPR_MINUS_RAW_K3", valid,
         "RAW_PPR|VUS_PR", "RAW_k3|VUS_PR"),
    ]
    for label, sub, a, b in specs:
        s = paired_group_boot(sub, a, b)
        contrasts.append({"contrast": label, **s})

    diagnostics = []
    multi = valid[valid.stratum == "MULTI"]
    for a in ("RAW_COMP|VUS_PR", "RAW_BOTTLENECK|VUS_PR",
              "PCW_PPR|VUS_PR", "PCW_COMP|VUS_PR", "PCW_BOTTLENECK|VUS_PR"):
        if a in multi and multi[a].notna().any():
            diagnostics.append({"contrast": f"MULTI_{a}_MINUS_RAW_X30",
                               **paired_group_boot(multi, a, "RAW_x30|VUS_PR")})
    cdf = pd.DataFrame(contrasts)
    cdf.to_csv(out_dir / "pilot_contrasts.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out_dir / "pilot_graph_diagnostics.csv", index=False)

    primary = cdf.iloc[0].to_dict()
    go = bool(primary["diff"] >= 0.015 and primary["lo"] > 0 and
              primary["n_pos"] > primary["n_neg"])
    coverage = {
        "sampled": int(len(df)), "valid_joined": int(len(valid)),
        "statuses": {str(k): int(v) for k, v in df.status.value_counts(dropna=False).items()},
        "missing_baseline": int(df.baseline_missing.sum()),
        "group_mismatch": int(df.baseline_group_mismatch.sum()),
        "strata_valid": {str(k): int(v) for k, v in valid.groupby("stratum").group.nunique().items()},
    }
    out = {
        "status": "PILOT_SIGNAL_GO" if go else "PILOT_NO_SIGNAL_STOP",
        "primary_go_rule": "MULTI mean delta >= +0.015, 95% group-paired bootstrap CI lower > 0, n_positive_groups > n_negative_groups",
        "primary": primary, "coverage": coverage, "contrasts": contrasts,
        "diagnostics": diagnostics, "seed_bootstrap": SEED, "n_bootstrap": N_BOOT,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(input_csv.read_bytes()).hexdigest(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "pilot_decision.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
