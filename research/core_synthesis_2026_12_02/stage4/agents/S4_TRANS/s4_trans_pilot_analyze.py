"""Fail-closed descriptive analysis and resource gate for the 40-series pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _group_contrast(df: pd.DataFrame, subset: str, a: str, b: str) -> dict:
    d = df[df["status"] == "ok"].copy()
    if subset != "ALL":
        d = d[d["stratum"] == subset]
    ca, cb = f"{a}|VUS_PR", f"{b}|VUS_PR"
    if ca not in d or cb not in d:
        return {"subset": subset, "n_series": 0, "n_groups": 0, "mean_delta": None}
    d["delta"] = pd.to_numeric(d[ca], errors="coerce") - pd.to_numeric(d[cb], errors="coerce")
    d = d[np.isfinite(d["delta"].to_numpy(float))]
    group = d.groupby("group", sort=True)["delta"].mean()
    return {
        "subset": subset,
        "n_series": int(len(d)),
        "n_groups": int(len(group)),
        "mean_delta": float(group.mean()) if len(group) else None,
        "positive_groups": int((group > 0).sum()),
        "negative_groups": int((group < 0).sum()),
        "group_deltas": {str(k): float(v) for k, v in group.items()},
    }


def _group_arm_means(df: pd.DataFrame, method: str, subset: str = "ALL") -> dict:
    d = df[df["status"] == "ok"].copy()
    if subset != "ALL":
        d = d[d["stratum"] == subset]
    col = f"{method}|VUS_PR"
    if col not in d:
        return {"subset": subset, "n_series": 0, "n_groups": 0, "mean_vus_pr": None}
    d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d[np.isfinite(d[col].to_numpy(float))]
    group = d.groupby("group", sort=True)[col].mean()
    return {
        "subset": subset,
        "n_series": int(len(d)),
        "n_groups": int(len(group)),
        "mean_vus_pr": float(group.mean()) if len(group) else None,
        "group_vus_pr": {str(k): float(v) for k, v in group.items()},
    }


def _parity(df: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    good = df[df["status"] == "ok"][["series", "RAW_X30|VUS_PR", "RAW_X30|AUC_PR"]]
    bcols = ["series", "RAW_x30|VUS_PR", "RAW_x30|AUC_PR"]
    d = good.merge(baseline[bcols], on="series", how="left", validate="one_to_one")
    out = {"n_compared": int(len(d))}
    for metric, a, b in (
        ("VUS_PR", "RAW_X30|VUS_PR", "RAW_x30|VUS_PR"),
        ("AUC_PR", "RAW_X30|AUC_PR", "RAW_x30|AUC_PR"),
    ):
        if a not in d or b not in d or d[a].isna().any() or d[b].isna().any():
            out[metric] = {"status": "missing"}
            continue
        delta = d[a].to_numpy(float) - d[b].to_numpy(float)
        out[metric] = {
            "max_abs_difference": float(np.max(np.abs(delta))) if len(delta) else None,
            "mean_abs_difference": float(np.mean(np.abs(delta))) if len(delta) else None,
            "n_exact_atol_1e-12": int(np.isclose(delta, 0.0, atol=1e-12, rtol=0).sum()),
        }
    return out


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=here / "pilot40_list.csv")
    parser.add_argument("--baseline", type=Path, default=here / "e20_baseline.csv")
    parser.add_argument("--sampling-record", type=Path, default=here / "pilot40_sampling.json")
    parser.add_argument("--preregistration", type=Path, default=here / "preregistration.md")
    args = parser.parse_args()

    outdir = args.input_dir.resolve()
    metrics_path = outdir / "series_metrics.csv"
    summary_path = outdir / "run_summary.json"
    sample_path = args.sample.resolve()
    baseline_path = args.baseline.resolve()
    record_path = args.sampling_record.resolve()
    prereg_path = args.preregistration.resolve()
    df = pd.read_csv(metrics_path)
    sample = pd.read_csv(sample_path)
    baseline = pd.read_csv(baseline_path)
    summary = json.loads(summary_path.read_text())

    expected = set(sample["name"].astype(str))
    observed = set(df["series"].astype(str))
    manifest_ok = (
        len(sample) == 40
        and sample["name"].astype(str).is_unique
        and sample["group"].astype(str).nunique() == 40
        and sample.groupby("stratum").size().to_dict()
        == {"MULTI": 25, "NONUCR": 5, "UCR": 10}
        and observed == expected
        and len(df) == 40
    )
    meta_ok = False
    if observed == expected and len(df) == 40:
        want = sample.set_index("name")[["group", "stratum"]].astype(str).sort_index()
        got = df.set_index("series")[["group", "stratum"]].astype(str).sort_index()
        want.index.name = got.index.name = None
        meta_ok = want.equals(got)

    statuses = {str(k): int(v) for k, v in df["status"].value_counts().items()}
    score_complete = manifest_ok and meta_ok and df["status"].eq("ok").all()
    primary = _group_contrast(df, "MULTI", "TS_RAW_K20", "RAW_X30")
    secondary_ucr = _group_contrast(df, "UCR", "TS_RAW_K20", "PCW_K3")
    secondary_all = _group_contrast(df, "ALL", "TS_RAW_K20", "RAW_K3")
    fusion = {
        s: _group_arm_means(df, "RANKAVG_TS_RAW_K20_RAW_X30", s)
        for s in ("ALL", "MULTI", "UCR", "NONUCR")
    }
    parity = _parity(df, baseline)
    main_point = primary["mean_delta"]
    no_forward = summary.get("n_forward") == 0
    resource_ok = summary.get("resource_config", {}).get("max_configured_cpu_threads", 99) <= 3
    evaluable = bool(score_complete and no_forward and resource_ok)
    if not evaluable or main_point is None or not np.isfinite(main_point):
        decision = "STOP_UNSCORABLE_40_PILOT"
    elif main_point <= 0:
        decision = "STOP_NONPOSITIVE_MULTI_PILOT"
    else:
        decision = "RUN_FULL_DEV_A"
    gate = decision == "RUN_FULL_DEV_A"
    result = {
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_ok": bool(manifest_ok),
        "metadata_ok": bool(meta_ok),
        "score_complete": bool(score_complete),
        "status_counts": statuses,
        "n_rows": int(len(df)),
        "n_groups": int(sample["group"].astype(str).nunique()),
        "n_forward": summary.get("n_forward"),
        "resource_config": summary.get("resource_config"),
        "resource_cap_ok": bool(resource_ok),
        "primary_MULTI_TS_RAW_K20_minus_RAW_X30": primary,
        "secondary_UCR_TS_RAW_K20_minus_PCW_K3": secondary_ucr,
        "secondary_ALL_TS_RAW_K20_minus_RAW_K3": secondary_all,
        "fusion_RANKAVG_TS_RAW_K20_RAW_X30": fusion,
        "E20_RAW_X30_parity": parity,
        "run_full_DEV_A": gate,
        "decision": decision,
        "bootstrap_ci_computed": False,
        "sha256": {
            "metrics": _sha256(metrics_path),
            "run_summary": _sha256(summary_path),
            "pilot40_list": _sha256(sample_path),
            "sampling_record": _sha256(record_path),
            "e20_baseline": _sha256(baseline_path),
            "preregistration": _sha256(prereg_path),
            "analyzer": _sha256(Path(__file__)),
        },
    }
    outpath = outdir / "pilot40_analysis.json"
    tmp = outpath.with_name(outpath.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(tmp, outpath)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
