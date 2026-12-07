#!/usr/bin/env python3
"""Summarize mechanism-only toy gate/admission behavior from remote score NPZs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def key(series_id: str) -> str:
    return hashlib.sha256(series_id.encode()).hexdigest()[:24]


def med(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    run_rows = json.loads((root / "series_run_manifest.json").read_text())
    source_rows = pd.read_csv(root / "toy_sources.csv")
    source_by_key = {
        hashlib.sha256(str(row.series).encode()).hexdigest()[:24]: str(row.series)
        for row in source_rows.itertuples(index=False)
    }
    output = []
    event_rows = []
    for meta in run_rows:
        cohort = str(meta["cohort"])
        if not cohort.startswith("toy_"):
            continue
        series_id = str(meta["id"])
        with np.load(root / "scores" / f"{key(series_id)}.npz", allow_pickle=False) as z:
            starts = np.asarray(z["starts"], dtype=np.int64)
            label = np.asarray(z["label"], dtype=np.uint8)
            arrays = {name: z[name] for name in z.files}
        scenario = cohort.removeprefix("toy_")
        if scenario == "repeat5":
            event_intervals = [(s, s + 60) for s in (3300, 4500, 5700, 6900, 8100)]
            step = None
        else:
            event_intervals = []
            step = 5000
        for arm in ("ON_M23", "ON_FULL", "ON_FULL_raw"):
            blocked = np.asarray(arrays[f"blocked_{arm}"], dtype=bool)
            admitted = np.asarray(arrays[f"m3_admitted_{arm}"], dtype=bool)
            rarity = np.asarray(arrays[f"window_r_{arm}"], dtype=float)
            scored = np.isfinite(rarity)
            base = {
                "id": series_id,
                "source": source_by_key.get(series_id.split("::")[2], "unknown"),
                "group": meta["group"], "scenario": scenario, "method": arm,
                "n_scored": int(scored.sum()),
                "n_blocked": int(blocked.sum()),
                "n_admitted_by_m3": int(admitted.sum()),
                "n_expired_isolated": int(meta["online_diagnostics"][arm]["isolated_expired"]),
            }
            if scenario == "repeat5":
                admission_count = 0
                for event_idx, (a, b) in enumerate(event_intervals, start=1):
                    affected = (starts < b) & (starts + 240 > a)
                    hits = int(np.sum(admitted & affected))
                    admission_count += hits
                    event_rows.append({
                        **base, "event": event_idx, "event_start": a,
                        "event_end": b, "overlapping_views": int(affected.sum()),
                        "blocked_overlapping_views": int(np.sum(blocked & affected)),
                        "m3_admitted_overlapping_views": hits,
                    })
                output.append({
                    **base, "anomaly_overlapping_views_m3_admitted": admission_count,
                    "m3_admitted_views_outside_injections": int(admitted.sum()) - admission_count,
                    "pre_change_r_median": np.nan,
                    "early_post_change_r_median": np.nan,
                    "late_post_change_r_median": np.nan,
                    "first_m3_admission_after_change": np.nan,
                })
            else:
                post = starts >= int(step)
                pre = (starts + 240) <= int(step)
                early = post & (starts < step + 8 * 60)
                late = starts >= step + 8 * 60
                admitted_post = np.flatnonzero(admitted & post)
                first_admit = (
                    int(starts[admitted_post[0]] - step) if len(admitted_post) else np.nan
                )
                output.append({
                    **base, "anomaly_overlapping_views_m3_admitted": 0,
                    "m3_admitted_views_outside_injections": np.nan,
                    "pre_change_r_median": med(rarity[pre]),
                    "early_post_change_r_median": med(rarity[early]),
                    "late_post_change_r_median": med(rarity[late]),
                    "first_m3_admission_after_change": first_admit,
                })
    pd.DataFrame(output).to_csv(root / "toy_mechanism_summary.csv", index=False)
    pd.DataFrame(event_rows).to_csv(root / "toy_repeat_event_summary.csv", index=False)
    print(json.dumps({
        "toy_series": len({row["id"] for row in output}),
        "arm_summaries": len(output),
        "repeat_event_rows": len(event_rows),
        "summary": str(root / "toy_mechanism_summary.csv"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
