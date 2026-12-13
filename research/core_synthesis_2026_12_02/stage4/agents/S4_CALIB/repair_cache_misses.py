#!/usr/bin/env python3
"""Rerun only cache misses from a completed full pass, then merge by series."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if (HERE / "dependencies").is_dir():
    sys.path.insert(0, str(HERE / "dependencies"))
sys.path.insert(0, str(HERE))
import calibrate_scores as scorer  # noqa: E402

ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
METHODS = ("Q_prefix", "Conformal_window_p", "Robust_z", "POT")
REPAIRABLE = ("cache_miss", "cache_missing_L12", "cache_read_error")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sort_series_rows(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    order = {name: i for i, name in enumerate(names)}
    arm_order = {name: i for i, name in enumerate(ARMS)}
    method_order = {name: i for i, name in enumerate(METHODS)}
    out = df.copy()
    out["_series_order"] = out.series.map(order)
    out["_arm_order"] = out.arm.map(arm_order)
    out["_method_order"] = out.calibrator.map(method_order)
    out = out.sort_values(
        ["_series_order", "_arm_order", "_method_order", "alpha"],
        kind="stable",
    )
    return out.drop(columns=["_series_order", "_arm_order", "_method_order"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=HERE / "e20_list.csv")
    ap.add_argument("--results", type=Path, default=HERE.parent / "results")
    args = ap.parse_args()
    started = time.time()

    manifest = pd.read_csv(args.manifest)
    manifest["name"] = manifest["name"].astype(str)
    manifest["crop"] = manifest["crop"].astype(str).str.lower().eq("true")
    names = manifest["name"].tolist()
    manifest_by_name = manifest.set_index("name")
    results = args.results
    audit_path = results / "full_eligibility_audit.csv"
    series_path = results / "full_per_series.csv"
    run_path = results / "full_run.json"
    for path in (audit_path, series_path, run_path):
        if not path.is_file():
            raise FileNotFoundError(f"Completed full-pass artifact is required: {path}")

    first_pass_dir = results / "first_pass"
    first_pass_dir.mkdir(parents=True, exist_ok=True)
    first_pass_run_path = first_pass_dir / "full_run.json"
    if not first_pass_run_path.exists():
        for src in (audit_path, series_path, run_path):
            shutil.copy2(src, first_pass_dir / src.name)
        summary_dir = results / "summary"
        if summary_dir.is_dir():
            shutil.copytree(
                summary_dir, first_pass_dir / "summary", dirs_exist_ok=True
            )

    initial_run = json.loads(first_pass_run_path.read_text())
    audit = pd.read_csv(audit_path)
    status = audit["cache_status"].fillna("").astype(str)
    repairable = status.str.startswith(REPAIRABLE)
    targets = audit.loc[repairable, "series"].astype(str).tolist()

    new_rows: list[dict] = []
    new_audits: list[dict] = []
    for i, name in enumerate(targets, 1):
        if name not in manifest_by_name.index:
            raise ValueError(f"Cache-miss series is not in the DEV-A manifest: {name}")
        manifest_row = manifest_by_name.loc[name].copy()
        manifest_row["name"] = name
        scored_rows, row_audit, result_status = scorer.series_rows(
            manifest_row, pilot=False
        )
        new_rows.extend(scored_rows)
        new_audits.append(row_audit)
        print(json.dumps({
            "repair_i": i, "repair_n": len(targets), "series": name,
            "status": result_status, "rows": len(scored_rows),
        }), flush=True)

    old_series = pd.read_csv(series_path) if series_path.stat().st_size else pd.DataFrame()
    if len(old_series):
        old_series = old_series[~old_series.series.astype(str).isin(targets)]
    repaired_series = pd.DataFrame(new_rows)
    merged_series = (
        pd.concat([old_series, repaired_series], ignore_index=True, sort=False)
        if len(old_series) or len(repaired_series) else pd.DataFrame()
    )
    if len(merged_series):
        merged_series = sort_series_rows(merged_series, names)

    old_audit = audit[~audit.series.astype(str).isin(targets)]
    merged_audit = pd.concat(
        [old_audit, pd.DataFrame(new_audits)], ignore_index=True, sort=False
    )
    merged_audit["_series_order"] = merged_audit.series.astype(str).map(
        {name: i for i, name in enumerate(names)}
    )
    merged_audit = (
        merged_audit.sort_values("_series_order", kind="stable")
        .drop(columns="_series_order")
        .reset_index(drop=True)
    )
    merged_series.to_csv(series_path, index=False)
    merged_audit.to_csv(audit_path, index=False)

    repairable_after = merged_audit.cache_status.fillna("").astype(str).str.startswith(REPAIRABLE)
    scored_after = merged_audit.status.eq("scored")
    scored_names = set(merged_audit.loc[scored_after, "series"].astype(str))
    input_hash = hashlib.sha256(
        (
            sha256_file(args.manifest)
            + sha256_file(first_pass_dir / "full_eligibility_audit.csv")
            + "".join(sorted(
                str(row["data_sha256"])
                for row in new_audits if row.get("data_sha256")
            ))
            + "".join(sorted(
                sha256_file(Path(row["cache_path"]))
                for row in new_audits
                if row.get("cache_status") == "cache_hit"
            ))
        ).encode()
    ).hexdigest()
    code_paths = [
        Path(__file__).resolve(),
        Path(scorer.__file__).resolve(),
        scorer.HERE / "lab.py",
        scorer.HERE / "e20_equal_count.py",
        scorer.HERE / "e8_pw_design.py",
        scorer.HERE / "e1_scale_align.py",
        scorer.HERE / "e3_whiten_mech.py",
        scorer.HERE / "e4_axis_debias.py",
    ]
    for module_name in ("i96_core", "i94_pipeline"):
        code_paths.extend(scorer.lab.SP.glob(f"assets/remote/**/{module_name}.py"))
    code_hashes = {
        p.name: sha256_file(p)
        for p in code_paths
        if p.exists()
    }
    code_hash = hashlib.sha256(
        "".join(f"{k}:{v}\n" for k, v in sorted(code_hashes.items())).encode()
    ).hexdigest()
    outputs = [series_path, audit_path]
    repair_run = {
        "agent": "S4_CALIB", "purpose": "rerun initial full-pass cache misses only",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "command": sys.argv, "n_repair_targets": len(targets),
        "repair_targets": targets,
        "n_rescored": int(sum(a["status"] == "scored" for a in new_audits)),
        "n_rows_added": len(repaired_series), "n_scored_final": len(scored_names),
        "n_unresolved_cache_entries": int(repairable_after.sum()),
        "device": "cpu", "gpu_seconds": 0.0, "encode_forwards": 0,
        "code_sha256": code_hash, "code_file_sha256": code_hashes,
        "inputs_sha256": input_hash,
        "outputs_sha256": {p.name: sha256_file(p) for p in outputs},
        "elapsed_seconds": round(time.time() - started, 3),
    }
    repair_run_path = results / "full_cache_repair_run.json"
    repair_run_path.write_text(json.dumps(repair_run, indent=2) + "\n")

    final_run = dict(initial_run)
    final_run.update({
        "mode": "full_initial_plus_cache_repair",
        "first_pass_run": "first_pass/full_run.json",
        "first_pass_started_utc": initial_run.get("started_utc"),
        "first_pass_n_scored": initial_run.get("n_scored"),
        "first_pass_n_cache_misses": initial_run.get("n_cache_misses"),
        "first_pass_elapsed_seconds": initial_run.get("elapsed_seconds"),
        "n_considered": len(manifest),
        "n_scored": len(scored_names),
        "n_metric_rows": len(merged_series),
        "n_cache_misses": int(
            merged_audit.cache_status.fillna("").astype(str).eq("cache_miss").sum()
        ),
        "n_unresolved_cache_entries": int(repairable_after.sum()),
        "repair_run": "full_cache_repair_run.json",
        "repair_started_utc": repair_run["started_utc"],
        "repair_elapsed_seconds": repair_run["elapsed_seconds"],
        "elapsed_seconds": round(
            float(initial_run.get("elapsed_seconds", 0.0))
            + float(repair_run["elapsed_seconds"]), 3
        ),
        "n_repair_targets": len(targets),
        "repair_code_sha256": code_hash,
        "repair_inputs_sha256": input_hash,
        "first_pass_outputs_sha256": initial_run.get("outputs_sha256", {}),
        "outputs_sha256": {p.name: sha256_file(p) for p in outputs},
    })
    run_path.write_text(json.dumps(final_run, indent=2) + "\n")

    entry = {
        "agent": "S4_CALIB", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": f"rerun {len(targets)} cache-miss series after authorized cache fill; no encode",
        "n_forward": 0, "gpu_seconds": 0.0, "device": "cpu",
        "code_sha256": code_hash, "inputs_sha256": input_hash, "status": "ok",
    }
    ledger = Path(os.environ.get(
        "S4LAB_LEDGER", Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
    ))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    with (results / "agent_ledger.jsonl").open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    print(json.dumps(repair_run, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
