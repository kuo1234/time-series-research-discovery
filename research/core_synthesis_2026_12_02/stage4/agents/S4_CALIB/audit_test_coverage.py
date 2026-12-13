#!/usr/bin/env python3
"""Audit test points/events without any non-overlapping train-prefix score window."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if (HERE / "dependencies").is_dir():
    sys.path.insert(0, str(HERE / "dependencies"))
sys.path.insert(0, str(HERE))

W = 240
STRIDE = 60
SEED = 202712070401


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def event_intervals(y: np.ndarray) -> list[tuple[int, int]]:
    z = np.asarray(y, dtype=bool)
    edges = np.diff(np.r_[False, z, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def point_coverage(
    starts: np.ndarray,
    total: int,
    train_end: int,
    ref_starts: np.ndarray,
    y: np.ndarray,
) -> dict:
    """Replicate the evaluator's window eligibility and window-to-point support."""
    starts = np.asarray(starts, dtype=np.int64)
    ref_starts = np.asarray(ref_starts, dtype=np.int64)
    test_query = starts + W > train_end
    if len(ref_starts):
        n_ref = (np.abs(starts[:, None] - ref_starts[None, :]) >= W).sum(axis=1)
    else:
        n_ref = np.zeros(len(starts), dtype=np.int64)
    scored_query = test_query & (n_ref > 0)

    scored_points = np.zeros(total, dtype=bool)
    for start in starts[scored_query]:
        lo, hi = max(int(start), train_end), min(int(start) + W, total)
        if hi > lo:
            scored_points[lo:hi] = True
    test_mask = np.arange(total) >= train_end
    normal_test = test_mask & (np.asarray(y) == 0)
    events = [(max(a, train_end), b) for a, b in event_intervals(y) if b > train_end]
    covered_events = sum(bool(np.any(scored_points[a:b])) for a, b in events)
    n_test = int(test_mask.sum())
    n_normal = int(normal_test.sum())
    n_scored = int((scored_points & test_mask).sum())
    n_scored_normal = int((scored_points & normal_test).sum())
    return {
        "n_test_query_windows": int(test_query.sum()),
        "n_test_query_windows_with_reference": int(scored_query.sum()),
        "n_test_points": n_test,
        "n_test_points_with_score_support": n_scored,
        "n_test_points_without_score_support": n_test - n_scored,
        "test_point_score_coverage": n_scored / n_test if n_test else np.nan,
        "n_normal_test_points": n_normal,
        "n_normal_test_points_with_score_support": n_scored_normal,
        "normal_test_score_coverage": (
            n_scored_normal / n_normal if n_normal else np.nan
        ),
        "n_test_events": len(events),
        "n_test_events_with_score_support": covered_events,
        "test_event_score_coverage": (
            covered_events / len(events) if events else np.nan
        ),
        "first_unscored_test_point": (
            int(np.flatnonzero(test_mask & ~scored_points)[0])
            if np.any(test_mask & ~scored_points) else np.nan
        ),
    }


def summarize(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    group = (
        series.groupby(["group", "stratum"], as_index=False)
        .agg(
            test_point_score_coverage=("test_point_score_coverage", "mean"),
            normal_test_score_coverage=("normal_test_score_coverage", "mean"),
            n_test_events=("n_test_events", "sum"),
            n_test_events_with_score_support=("n_test_events_with_score_support", "sum"),
            n_series=("series", "size"),
        )
    )
    group["test_event_score_coverage"] = np.divide(
        group["n_test_events_with_score_support"], group["n_test_events"],
        out=np.full(len(group), np.nan, dtype=float), where=group["n_test_events"] > 0,
    )
    rows = []
    for stratum in ("UCR", "MULTI", "NONUCR", "ALL"):
        part = group if stratum == "ALL" else group[group.stratum == stratum]
        if stratum == "ALL":
            by_stratum = []
            for s in ("UCR", "MULTI", "NONUCR"):
                p = group[group.stratum == s]
                if len(p):
                    by_stratum.append(p)
            point_cov = [
                float(p.test_point_score_coverage.mean())
                for p in by_stratum if p.test_point_score_coverage.notna().any()
            ]
            normal_cov = [
                float(p.normal_test_score_coverage.mean())
                for p in by_stratum if p.normal_test_score_coverage.notna().any()
            ]
            event_cov = [
                float(p.test_event_score_coverage.mean())
                for p in by_stratum if p.test_event_score_coverage.notna().any()
            ]
            rows.append({
                "stratum": stratum, "n_groups": int(group.group.nunique()),
                "n_series": int(group.n_series.sum()),
                "macro_group_test_point_score_coverage": (
                    float(np.mean(point_cov)) if point_cov else np.nan
                ),
                "macro_group_normal_test_score_coverage": (
                    float(np.mean(normal_cov)) if normal_cov else np.nan
                ),
                "macro_group_test_event_score_coverage": (
                    float(np.mean(event_cov)) if event_cov else np.nan
                ),
                "n_test_events": int(group.n_test_events.sum()),
                "n_test_events_with_score_support": int(
                    group.n_test_events_with_score_support.sum()
                ),
            })
            continue
        rows.append({
            "stratum": stratum, "n_groups": len(part),
            "n_series": int(part.n_series.sum()),
            "macro_group_test_point_score_coverage": (
                float(part.test_point_score_coverage.mean()) if len(part) else np.nan
            ),
            "macro_group_normal_test_score_coverage": (
                float(part.normal_test_score_coverage.mean()) if len(part) else np.nan
            ),
            "macro_group_test_event_score_coverage": (
                float(part.test_event_score_coverage.mean()) if len(part) else np.nan
            ),
            "n_test_events": int(part.n_test_events.sum()),
            "n_test_events_with_score_support": int(
                part.n_test_events_with_score_support.sum()
            ),
        })
    return group, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    started = time.time()

    import lab  # noqa: E402
    from e20_equal_count import R  # noqa: E402

    manifest = pd.read_csv(args.manifest)
    manifest["crop"] = manifest["crop"].astype(str).str.lower().eq("true")
    audit = pd.read_csv(args.audit)
    scored = audit[audit.status == "scored"].copy()
    manifest_by_name = manifest.set_index("name")
    rows = []
    for _, a in scored.iterrows():
        name = str(a["series"])
        row = manifest_by_name.loc[name]
        x, y, _ = lab.load_tsbad(name)
        if bool(row["crop"]):
            x, y = x[:40000], y[:40000]
        total = len(y)
        train_end = min(max(int(a["train_end"]), 0), total)
        starts = lab.starts_of(len(x), W, STRIDE).astype(np.int64)
        train_idx = np.flatnonzero((starts + W) <= train_end)
        ref_idx = train_idx if len(train_idx) <= R else train_idx[
            np.unique(np.linspace(0, len(train_idx) - 1, R).round().astype(int))
        ]
        ref_starts = starts[ref_idx]
        metrics = point_coverage(starts, total, train_end, ref_starts, y)
        rows.append({
            "series": name, "group": str(a["group"]), "stratum": str(a["stratum"]),
            "train_end": train_end, "n_train_reference_windows": len(ref_starts),
            **metrics,
        })

    args.outdir.mkdir(parents=True, exist_ok=True)
    series = pd.DataFrame(rows)
    groups, summary = summarize(series)
    series_path = args.outdir / "full_score_coverage_by_series.csv"
    group_path = args.outdir / "full_score_coverage_by_group.csv"
    summary_path = args.outdir / "full_score_coverage_summary.csv"
    series.to_csv(series_path, index=False)
    groups.to_csv(group_path, index=False)
    summary.to_csv(summary_path, index=False)

    input_hash = hashlib.sha256(
        (sha256_file(args.manifest) + sha256_file(args.audit)).encode()
    ).hexdigest()
    code_hashes = {
        "audit_test_coverage.py": sha256_file(Path(__file__).resolve()),
        "lab.py": sha256_file(Path(lab.__file__).resolve()),
    }
    e20_path = Path(sys.modules["e20_equal_count"].__file__).resolve()
    code_hashes["e20_equal_count.py"] = sha256_file(e20_path)
    outputs = [series_path, group_path, summary_path]
    run = {
        "agent": "S4_CALIB", "purpose": "audit unavailable test points/events; no score fitting",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "command": sys.argv, "n_input_series_scored": len(scored),
        "n_output_series": len(series), "device": "cpu", "gpu_seconds": 0.0,
        "encode_forwards": 0, "inputs_sha256": input_hash, "code_file_sha256": code_hashes,
        "outputs_sha256": {p.name: sha256_file(p) for p in outputs},
        "elapsed_seconds": round(time.time() - started, 3),
        "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
    }
    run_path = args.outdir / "score_coverage_run.json"
    run_path.write_text(json.dumps(run, indent=2) + "\n")
    entry = {
        "agent": "S4_CALIB", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "audit test score-window support; no encode/threshold fitting",
        "n_forward": 0, "gpu_seconds": 0.0, "device": "cpu",
        "code_sha256": hashlib.sha256(
            "".join(f"{k}:{v}\n" for k, v in sorted(code_hashes.items())).encode()
        ).hexdigest(),
        "inputs_sha256": input_hash, "status": "ok",
    }
    ledger = Path(os.environ.get(
        "S4LAB_LEDGER", Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
    ))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    with (args.outdir / "agent_ledger.jsonl").open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    print(json.dumps(run, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
