#!/usr/bin/env python3
"""Audit whether DEV-A labels mark events inside the configured train prefix."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    run_rows = json.loads((root / "series_run_manifest.json").read_text())
    rows = []
    for meta in run_rows:
        cohort = str(meta["cohort"])
        if cohort not in {"multi_event", "single_event_ucr"}:
            continue
        sid = str(meta["id"])
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        with np.load(root / "scores" / f"{key}.npz", allow_pickle=False) as z:
            y = np.asarray(z["label"], dtype=np.uint8)
            starts = np.asarray(z["starts"], dtype=np.int64)
        end = int(meta["train_end"])
        train_ids = np.flatnonzero(starts + 240 <= end)
        contaminated = [
            int(i) for i in train_ids
            if np.any(y[starts[i]:starts[i] + 240])
        ]
        prefix_y = y[:end]
        transitions = np.diff(np.r_[0, prefix_y, 0].astype(np.int8))
        rows.append({
            "id": sid,
            "cohort": cohort,
            "family": meta["family"],
            "group": meta["group"],
            "train_end": end,
            "n_train_windows": len(train_ids),
            "n_train_anomaly_points": int(prefix_y.sum()),
            "n_train_anomaly_events": int(np.sum(transitions == 1)),
            "n_train_windows_overlapping_anomaly": len(contaminated),
            "train_window_anomaly_fraction": (
                len(contaminated) / len(train_ids) if len(train_ids) else np.nan
            ),
            "train_prefix_normal": not bool(prefix_y.any()),
        })
    detail = pd.DataFrame(rows)
    detail.to_csv(root / "train_prefix_audit.csv", index=False)
    summary = {
        "real_series": int(len(detail)),
        "train_prefix_normal_series": int(detail.train_prefix_normal.sum()),
        "train_prefix_contaminated_series": int((~detail.train_prefix_normal).sum()),
        "contaminated_by_cohort": {
            str(cohort): int((~sub.train_prefix_normal).sum())
            for cohort, sub in detail.groupby("cohort")
        },
        "total_positive_train_points": int(detail.n_train_anomaly_points.sum()),
        "total_contaminated_train_windows": int(
            detail.n_train_windows_overlapping_anomaly.sum()
        ),
        "output": str(root / "train_prefix_audit.csv"),
    }
    (root / "train_prefix_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
