#!/usr/bin/env python3
"""Apply the frozen, label-independent S4_MUSC pilot gate."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_musc import candidates

HERE = Path(__file__).resolve().parent
TAG = "pilot20261208c"
PARITY_LIMIT = 1e-3
PILOT_TIME_LIMIT_SEC = 6900


def main():
    pilot_list = pd.read_csv(HERE / "musc_pilot_list.csv")
    result_path = HERE / f"musc_ts_{TAG}.csv"
    errors = []
    try:
        results = pd.read_csv(result_path)
    except pd.errors.EmptyDataError:
        results = pd.DataFrame(columns=["series", "elapsed_sec", "T"])
        errors.append("pilot result CSV is empty")

    if len(pilot_list) != 20:
        errors.append(f"pilot list is not the frozen 20 rows: {len(pilot_list)}")
    if len(pilot_list) > 20 or pilot_list.group.nunique() > 40:
        errors.append(f"pilot size exceeds frozen cap: {len(pilot_list)} rows/{pilot_list.group.nunique()} groups")
    if results.series.duplicated().any():
        errors.append("pilot result contains duplicate series")
    expected = set(pilot_list.name.astype(str))
    observed = set(results.series.astype(str))
    if expected != observed:
        errors.append(f"pilot rows do not match list: expected={len(expected)} observed={len(observed)}")

    score_arms = candidates() + [
        "RAW_OEWK_k3", "RAW_OEWK_x30", "PCW_OEWK_k3", "PCW_OEWK_x30",
    ]
    score_columns = [f"{arm}|{metric}" for arm in score_arms for metric in ("VUS_PR", "AUC_PR")]
    missing_columns = [column for column in score_columns if column not in results]
    if missing_columns:
        errors.append(f"missing metric columns: {missing_columns}")
    else:
        nonfinite = [
            column for column in score_columns
            if not np.isfinite(results[column].to_numpy(dtype=float)).all()
        ]
        if nonfinite:
            errors.append(f"non-finite metric columns: {nonfinite}")

    score_dir = HERE / "scores"
    missing_score_files = []
    wrong_score_shapes = []
    result_by_series = results.set_index("series")
    score_keys_expected = set(score_arms)
    for name in expected:
        if name not in result_by_series.index:
            continue
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        tagged_path = score_dir / TAG / f"{safe}.npz"
        path = tagged_path if tagged_path.is_file() else score_dir / f"{safe}.npz"
        if not path.is_file():
            missing_score_files.append(name)
            continue
        with np.load(path) as archive:
            keys = set(archive.files)
            if keys != score_keys_expected:
                wrong_score_shapes.append({"series": name, "keys": sorted(keys)})
            expected_length = int(result_by_series.loc[name, "T"])
            for key in keys:
                value = archive[key]
                if value.shape != (expected_length,) or not np.isfinite(value).all():
                    wrong_score_shapes.append({
                        "series": name, "key": key,
                        "shape": value.shape, "expected": [expected_length],
                        "finite": bool(np.isfinite(value).all()),
                    })
    if missing_score_files:
        errors.append(f"missing saved point-score arrays: {missing_score_files[:5]}")
    if wrong_score_shapes:
        errors.append(f"saved score shape/key mismatch: {wrong_score_shapes[:3]}")

    e20_root = Path(os.environ.get(
        "S4_MUSC_E20_DIR",
        str(Path.home() / "core2612/S4_MAIN/lab_remote/code"),
    ))
    e20_paths = sorted(e20_root.glob("e20_s*.csv"))
    parity = []
    if not e20_paths:
        errors.append(f"no E20 result files under {e20_root}")
    elif not results.empty:
        e20 = pd.concat([pd.read_csv(path) for path in e20_paths], ignore_index=True)
        e20 = e20.drop_duplicates("series", keep="first")
        joined = results.merge(e20, on="series", suffixes=("_ours", "_e20"), validate="one_to_one")
        if len(joined) != len(results):
            errors.append(f"E20 anchor parity joined {len(joined)}/{len(results)} pilot result rows")
        for arm, old in (
            ("RAW_OEWK_k3", "RAW_k3"),
            ("RAW_OEWK_x30", "RAW_x30"),
            ("PCW_OEWK_k3", "PCW_k3"),
            ("PCW_OEWK_x30", "PCW_x30"),
        ):
            for metric in ("VUS_PR", "AUC_PR"):
                left, right = f"{arm}|{metric}", f"{old}|{metric}"
                if left not in joined or right not in joined:
                    errors.append(f"anchor parity columns missing for {arm}/{metric}")
                    continue
                delta = np.abs(joined[left].to_numpy(dtype=float) - joined[right].to_numpy(dtype=float))
                maximum = float(delta.max()) if len(delta) else float("inf")
                parity.append({
                    "arm": arm, "metric": metric, "n": int(len(delta)),
                    "max_abs_delta": maximum, "limit": PARITY_LIMIT,
                })
                if len(delta) != len(results) or maximum > PARITY_LIMIT:
                    errors.append(f"anchor parity failed for {arm}/{metric}: n={len(delta)} max={maximum}")

    total_sec = float(results.elapsed_sec.sum()) if "elapsed_sec" in results and not results.empty else float("inf")
    if not np.isfinite(total_sec) or total_sec > PILOT_TIME_LIMIT_SEC:
        errors.append(f"pilot runtime exceeds {PILOT_TIME_LIMIT_SEC}s: {total_sec}")

    metadata_path = HERE / f"musc_metadata_{TAG}.json"
    if not metadata_path.is_file():
        errors.append("missing run metadata")
        metadata = {}
    else:
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata.get("n_forward") != 0
            or metadata.get("device") != "cpu"
            or metadata.get("torch_threads") != 3
            or metadata.get("metric_workers") != 1
            or metadata.get("distance_batch_size") != 4
        ):
            errors.append("pilot metadata violates CPU/cache-only requirement")

    ledger_path = Path(os.environ.get(
        "S4LAB_LEDGER",
        str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
    ))
    ledger_entries = []
    if ledger_path.exists():
        for line in ledger_path.read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("agent") == "S4_MUSC" and f"TS {TAG}:" in entry.get("purpose", ""):
                ledger_entries.append(entry)
    if len(ledger_entries) != len(expected):
        errors.append(f"ledger coverage mismatch: {len(ledger_entries)} entries for {len(expected)} pilot rows")
    if any(
        entry.get("n_forward") != 0
        or entry.get("device") != "cpu"
        or len(str(entry.get("inputs_sha256", ""))) != 64
        or len(str(entry.get("outputs_sha256", ""))) != 64
        for entry in ledger_entries
    ):
        errors.append("ledger indicates a forward or lacks output hashes")

    report = {
        "tag": TAG,
        "pass": not errors,
        "pilot_series": len(results),
        "pilot_groups": int(pilot_list.group.nunique()),
        "elapsed_seconds": total_sec if np.isfinite(total_sec) else None,
        "elapsed_limit_seconds": PILOT_TIME_LIMIT_SEC,
        "parity": parity,
        "ledger_entries": len(ledger_entries),
        "errors": errors,
    }
    (HERE / f"musc_pilot_gate_{TAG}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
