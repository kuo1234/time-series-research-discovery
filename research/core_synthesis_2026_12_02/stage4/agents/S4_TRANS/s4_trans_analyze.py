"""Group-level paired bootstrap and preregistered DEV-A gate for S4_TRANS."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("S4TRANS_OUT", Path(__file__).resolve().parent / "out"))
N_BOOT = 10_000
SEED = 202712070401


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _contrast(df: pd.DataFrame, a: str, b: str, subset: str):
    d = df[df["status"] == "ok"].copy()
    if subset != "ALL":
        d = d[d["stratum"] == subset]
    d["delta"] = d[f"{a}|VUS_PR"] - d[f"{b}|VUS_PR"]
    # One paired unit per source group; multiple series in a group receive equal within-group weight.
    g = d.groupby("group", sort=True)["delta"].mean()
    if len(g) == 0:
        return {"subset": subset, "n_series": int(len(d)), "n_groups": 0,
                "mean_delta": None, "ci95": [None, None], "positive_groups": 0}
    vals = g.to_numpy(dtype=float)
    rng = np.random.default_rng(SEED + (sum(map(ord, subset)) if subset != "ALL" else 0))
    draw = rng.integers(0, len(vals), size=(N_BOOT, len(vals)))
    boot = vals[draw].mean(axis=1)
    return {
        "subset": subset, "n_series": int(len(d)), "n_groups": int(len(g)),
        "mean_delta": float(vals.mean()),
        "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
        "positive_groups": int(np.sum(vals > 0)),
        "negative_groups": int(np.sum(vals < 0)),
    }


def _e20_parity(df: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    baseline_path = Path(__file__).with_name("e20_baseline.csv")
    if not baseline_path.is_file():
        raise RuntimeError(f"fail-closed: missing E20 baseline file: {baseline_path}")
    base = pd.read_csv(baseline_path)
    expected = set(manifest["name"].astype(str))
    if len(base) != len(expected) or set(base["series"].astype(str)) != expected:
        raise RuntimeError("fail-closed: E20 baseline does not exactly cover DEV-A manifest")
    if not base["series"].astype(str).is_unique:
        raise RuntimeError("fail-closed: duplicate series in E20 baseline")
    for col in ("group", "stratum"):
        bmeta = base.set_index("series")[col].astype(str).sort_index()
        mmeta = manifest.set_index("name")[col].astype(str).sort_index()
        bmeta.index.name = mmeta.index.name = None
        if not bmeta.equals(mmeta):
            raise RuntimeError(f"fail-closed: E20 baseline {col} differs from manifest")
    d = df[df["status"] == "ok"][["series", "RAW_X30|VUS_PR", "RAW_X30|AUC_PR"]].merge(
        base[["series", "RAW_x30|VUS_PR", "RAW_x30|AUC_PR"]],
        on="series", how="left", validate="one_to_one",
    )
    result = {"baseline_path": str(baseline_path), "baseline_sha256": _sha256(baseline_path),
              "n_compared": int(len(d))}
    for metric, ours, ref in (
        ("VUS_PR", "RAW_X30|VUS_PR", "RAW_x30|VUS_PR"),
        ("AUC_PR", "RAW_X30|AUC_PR", "RAW_x30|AUC_PR"),
    ):
        delta = d[ours].to_numpy(float) - d[ref].to_numpy(float)
        result[metric] = {
            "max_abs_difference": float(np.max(np.abs(delta))) if len(delta) else None,
            "mean_abs_difference": float(np.mean(np.abs(delta))) if len(delta) else None,
            "n_exact_atol_1e-12": int(np.sum(np.isclose(delta, 0.0, atol=1e-12, rtol=0))),
            "worst_series": str(d.iloc[int(np.argmax(np.abs(delta)))]["series"]) if len(delta) else None,
        }
    return result


def main():
    f = OUT / "series_metrics.csv"
    df = pd.read_csv(f)
    manifest = pd.read_csv(Path(__file__).with_name("e20_list.csv"))
    expected = set(manifest["name"].astype(str))
    observed = set(df["series"].astype(str))
    if observed != expected or len(df) != len(expected):
        raise RuntimeError(
            f"fail-closed: expected {len(expected)} unique DEV-A rows, got "
            f"{len(observed)} unique / {len(df)} rows"
        )
    if not df["status"].isin(["ok", "no_positive"]).all():
        bad = df.loc[~df["status"].isin(["ok", "no_positive"]), ["series", "status"]]
        raise RuntimeError(f"fail-closed: unresolved rows (cache miss or error): {bad.to_dict('records')[:20]}")
    want_meta = manifest.set_index("name")[["group", "stratum"]].astype(str).sort_index()
    got_meta = df.set_index("series")[["group", "stratum"]].astype(str).sort_index()
    want_meta.index.name = None
    got_meta.index.name = None
    if not want_meta.equals(got_meta):
        raise RuntimeError("fail-closed: group/stratum metadata differs from DEV-A manifest")
    e20_parity = _e20_parity(df, manifest)
    contrasts = [
        ("PRIMARY_MULTI_TS_RAW_K20_minus_RAW_X30", "TS_RAW_K20", "RAW_X30", "MULTI"),
        ("STRATUM_UCR_TS_RAW_K20_minus_RAW_X30", "TS_RAW_K20", "RAW_X30", "UCR"),
        ("STRATUM_NONUCR_TS_RAW_K20_minus_RAW_X30", "TS_RAW_K20", "RAW_X30", "NONUCR"),
        ("OVERALL_TS_RAW_K20_minus_RAW_X30", "TS_RAW_K20", "RAW_X30", "ALL"),
        ("SECONDARY_UCR_TS_RAW_K20_minus_PCW_K3", "TS_RAW_K20", "PCW_K3", "UCR"),
        ("SECONDARY_ALL_TS_RAW_K20_minus_RAW_K3", "TS_RAW_K20", "RAW_K3", "ALL"),
        ("STRATUM_UCR_TS_RAW_K20_minus_RAW_K3", "TS_RAW_K20", "RAW_K3", "UCR"),
        ("STRATUM_MULTI_TS_RAW_K20_minus_RAW_K3", "TS_RAW_K20", "RAW_K3", "MULTI"),
        ("STRATUM_NONUCR_TS_RAW_K20_minus_RAW_K3", "TS_RAW_K20", "RAW_K3", "NONUCR"),
        ("SECONDARY_NONUCR_TS_RAW_K20_minus_RAW_X30", "TS_RAW_K20", "RAW_X30", "NONUCR"),
        ("DIAGNOSTIC_MULTI_TS_RAW_K20_minus_RAW_K3", "TS_RAW_K20", "RAW_K3", "MULTI"),
        ("DIAGNOSTIC_UCR_TS_RAW_K20_minus_RAW_X30", "TS_RAW_K20", "RAW_X30", "UCR"),
    ]
    out = {}
    for name, a, b, subset in contrasts:
        out[name] = _contrast(df, a, b, subset)
    primary = out["PRIMARY_MULTI_TS_RAW_K20_minus_RAW_X30"]
    delta_min = .015
    worth = (primary["mean_delta"] is not None and primary["mean_delta"] >= delta_min and
             primary["ci95"][0] > 0)
    statuses = df["status"].value_counts().to_dict()
    out["decision"] = {
        "pre_registered_delta_min": delta_min,
        "gate": "MULTI TS_RAW_K20 - RAW_X30 point estimate >= +0.015 and 95% group-bootstrap CI lower > 0",
        "worth_DEV_B": bool(worth),
        "verdict": "WORTH_DEV_B" if worth else "DO_NOT_ADVANCE",
        "n_bootstrap": N_BOOT, "seed": SEED,
        "status_counts": {str(k): int(v) for k, v in statuses.items()},
        "n_manifest_rows": int(len(expected)),
        "stratum_counts_series": {
            str(k): int(v) for k, v in df[df.status == "ok"].groupby("stratum").size().items()
        },
        "stratum_counts_groups": {
            str(k): int(v) for k, v in df[df.status == "ok"].groupby("stratum")["group"].nunique().items()
        },
        "note": "Group bootstrap is performed separately within each reported stratum; ALL resamples source groups as clusters. Secondary results do not replace the primary gate.",
    }
    out["provenance"] = {
        "metrics_sha256": _sha256(f),
        "manifest_sha256": _sha256(Path(__file__).with_name("e20_list.csv")),
        "e20_baseline_sha256": e20_parity["baseline_sha256"],
        "analyzer_sha256": _sha256(Path(__file__)),
        "n_bootstrap": N_BOOT,
        "seed": SEED,
    }
    out["e20_raw_x30_parity"] = e20_parity
    json_tmp = OUT / f"bootstrap_results.json.{os.getpid()}.tmp"
    json_tmp.write_text(json.dumps(out, indent=2) + "\n")
    os.replace(json_tmp, OUT / "bootstrap_results.json")
    rows = []
    for key, val in out.items():
        if key in {"decision", "provenance", "e20_raw_x30_parity"}:
            continue
        rows.append({"contrast": key, **val, "ci95": json.dumps(val["ci95"])})
    csv_tmp = OUT / f"bootstrap_results.csv.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, OUT / "bootstrap_results.csv")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
