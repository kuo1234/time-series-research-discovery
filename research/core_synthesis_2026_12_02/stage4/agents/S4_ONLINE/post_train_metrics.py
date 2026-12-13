#!/usr/bin/env python3
"""Post-hoc test-only metrics using the frozen score arrays (no GPU/encoding)."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path.home() / "core2612/S4_ONLINE"
sys.path.insert(0, str(ROOT))
import online_runner as runner  # noqa: E402


def main() -> None:
    started = time.perf_counter()
    run_rows = json.loads((ROOT / "series_run_manifest.json").read_text())
    rows = []
    for meta in run_rows:
        cohort = str(meta["cohort"])
        if cohort not in {"multi_event", "single_event_ucr"}:
            continue
        series_id = str(meta["id"])
        key = runner.record_key(series_id)
        with np.load(ROOT / "scores" / f"{key}.npz", allow_pickle=False) as z:
            label = np.asarray(z["label"], dtype=np.uint8)
            train_end = int(meta["train_end"])
            if np.any(label[:train_end]):
                # Keep the fixed-sample row, but flag that it is not a
                # normal-prefix deployment case.
                prefix_normal = False
            else:
                prefix_normal = True
            y = label[train_end:]
            for method in runner.METHODS:
                score = np.asarray(z[f"score_{method}"], dtype=np.float32)[train_end:]
                if not np.isfinite(score).all():
                    raise FloatingPointError(f"nonfinite score: {series_id}/{method}")
                positive = np.flatnonzero(y)
                rows.append({
                    "id": series_id,
                    "cohort": cohort,
                    "family": meta["family"],
                    "group": meta["group"],
                    "drift": bool(meta["drift"]),
                    "T_test": len(y),
                    "train_end": train_end,
                    "train_prefix_normal": prefix_normal,
                    "method": method,
                    "AUC_PR": (
                        float(average_precision_score(y, score))
                        if len(positive) else float("nan")
                    ),
                    "top1_hit_pm100": (
                        float(
                            positive.min() - 100 <= int(np.argmax(score))
                            <= positive.max() + 100
                        )
                        if len(positive) else float("nan")
                    ),
                })
    frame = pd.DataFrame(rows)
    output = ROOT / "post_train_per_series_metrics.csv"
    frame.to_csv(output, index=False)
    meta = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": "points with index >= train_end; existing frozen full-series score arrays",
        "metrics": ["AUC_PR", "top1_hit_pm100"],
        "note": (
            "post-hoc sensitivity; online scores may cover points with a 240-point "
            "query window crossing train_end; range-VUS is intentionally not recomputed "
            "because it is costly and this is supplementary; no new encoding or GPU execution"
        ),
        "n_real_series": int(frame.id.nunique()),
        "n_metric_rows": len(frame),
        "normal_prefix_series": int(
            frame.drop_duplicates("id").train_prefix_normal.sum()
        ),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    (ROOT / "post_train_metrics.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
