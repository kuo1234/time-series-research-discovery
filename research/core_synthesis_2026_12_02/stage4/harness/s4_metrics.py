#!/usr/bin/env python3
"""TSB-AD official metrics, test-only metrics, and legal train-calibrated point."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

DEFAULT_HOME = Path.home()
W, STEP, TOL, EP_GAP = 240, 60, 8, 8


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_versions() -> dict[str, str]:
    out = {}
    for name in ("numpy", "pandas", "scikit-learn", "TSB-AD"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not-installed"
    return out


def load_record(data_dir: Path, sid: str) -> dict:
    path = data_dir / (hashlib.sha256(sid.encode()).hexdigest()[:24] + ".npz")
    if not path.exists():
        path = data_dir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "series.npz"
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_scores(score_dir: Path, sid: str, subdir: str) -> tuple[dict, dict]:
    if subdir == "baselines":
        path = score_dir / f"{hashlib.sha256(sid.encode()).hexdigest()[:24]}.npz"
    else:
        path = score_dir / subdir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "vit4ts.npz"
    if not path.exists():
        return {}, {}
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta_json").item())) if "meta_json" in arrays else {}
    return arrays, meta


def events_from_label(y: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, np.asarray(y, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def merge_episodes(indices: np.ndarray, gap: int = EP_GAP) -> list[tuple[int, int]]:
    ix = np.flatnonzero(indices)
    if not len(ix):
        return []
    out, a, b = [], int(ix[0]), int(ix[0])
    for p in ix[1:]:
        p = int(p)
        if p - b - 1 <= gap:
            b = p
        else:
            out.append((a, b + 1))
            a = b = p
    out.append((a, b + 1))
    return out


def count_false_episodes(
    detected: np.ndarray,
    test_intervals: list[tuple[int, int]],
    cut: int,
    length: int,
) -> int:
    false_eps = 0
    for a0, b0 in merge_episodes(detected, EP_GAP):
        ga, gb = a0 + cut, b0 + cut
        overlaps_tolerance = any(
            ga < min(length, b + TOL) and gb > max(cut, a - TOL)
            for a, b in test_intervals
        )
        if not overlaps_tolerance:
            false_eps += 1
    return false_eps


def _metric_row(rows, sid, dataset, family, method, metric, value, scope, T, train_end):
    rows.append({"id": sid, "dataset": dataset, "family": family, "T": T,
                 "train_end": train_end, "method": method, "metric": metric,
                 "value": value, "scope": scope})


def evaluate_one(row, label: np.ndarray, raw_x: np.ndarray,
                 scores: dict[str, np.ndarray]) -> list[dict]:
    from TSB_AD.evaluation.metrics import get_metrics
    from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank

    sid, dataset, family = row.id, row.dataset, row.family
    T, cut = len(label), min(int(row.train_end), len(label))
    window = int(find_length_rank(np.asarray(raw_x).reshape(-1, 1), rank=1))
    rows: list[dict] = []
    intervals = events_from_label(label)
    test_intervals = [(a, b) for a, b in intervals if b > cut]
    n_train_windows = max(0, (cut - W) // STEP + 1)
    for method, signal in scores.items():
        signal = np.asarray(signal, dtype=np.float64).reshape(-1)
        if len(signal) != T or not np.isfinite(signal).all():
            continue
        pred = signal > (np.mean(signal) + 3.0 * np.std(signal))
        if not np.any(label):
            # TSB-AD's VUS implementation assumes at least one anomaly range
            # and indexes that range unconditionally.  For a zero-event series
            # AUC-PR remains the official basic_metricor value, while VUS-PR
            # is undefined rather than a harness/runtime failure.
            grader = basic_metricor()
            try:
                auc_pr = float(grader.metric_PR(label.astype(np.int64), signal))
            except Exception:
                auc_pr = np.nan
            official = {
                "VUS-PR": np.nan,
                "VUS-ROC": np.nan,
                "AUC-PR": auc_pr,
                "AUC-ROC": np.nan,
                "Standard-F1": np.nan,
                "PA-F1": np.nan,
                "Event-based-F1": np.nan,
                "R-based-F1": np.nan,
                "Affiliation-F": np.nan,
            }
            _metric_row(
                rows, sid, dataset, family, method, "official_vus_pr_status",
                "undefined_no_positive_events", "whole_series", T, cut,
            )
        else:
            try:
                official = get_metrics(
                    signal, label.astype(np.int64),
                    slidingWindow=window, pred=pred,
                )
            except Exception as exc:
                official = {k: np.nan for k in ("VUS-PR", "VUS-ROC", "AUC-PR", "AUC-ROC",
                                                 "Standard-F1", "PA-F1", "Event-based-F1",
                                                 "R-based-F1", "Affiliation-F")}
                _metric_row(rows, sid, dataset, family, method, "official_error", repr(exc),
                            "whole_series", T, cut)
        for metric, val in official.items():
            _metric_row(rows, sid, dataset, family, method, metric,
                        float(val) if np.isfinite(val) else np.nan, "whole_series", T, cut)
        test_y, test_s = label[cut:], signal[cut:]
        if len(test_y) and np.any(test_y) and np.isfinite(test_s).all():
            try:
                aucpr = float(basic_metricor().metric_PR(test_y.astype(np.int64), test_s))
            except Exception:
                aucpr = float(average_precision_score(test_y.astype(np.int64), test_s))
            try:
                test_win = int(find_length_rank(np.asarray(raw_x)[cut:].reshape(-1, 1), rank=1))
                vuspr = float(generate_curve(test_y.astype(np.int64), test_s, test_win, "opt", 250)[7])
            except Exception:
                vuspr = np.nan
        else:
            aucpr, vuspr = np.nan, np.nan
        _metric_row(rows, sid, dataset, family, method, "AUC-PR", aucpr, "test_only", T, cut)
        _metric_row(rows, sid, dataset, family, method, "VUS-PR", vuspr, "test_only", T, cut)

        if (dataset == "UCR-Archive-2021" or family == "UCR") and len(intervals) == 1:
            a, b = intervals[0]
            hit = float(max(0, a - 100) <= int(np.argmax(signal)) <= min(T - 1, b + 100))
            _metric_row(rows, sid, dataset, family, method, "top1_event_hit_pm100", hit, "whole_series", T, cut)

        # Legal operating point: train-only 99.5th percentile; require >=2 full train windows.
        if n_train_windows < 2 or cut < 2:
            for metric in ("op_tau_train995", "op_event_recall_tol8", "op_point_far",
                           "op_false_episodes", "op_false_episodes_per_1000"):
                _metric_row(rows, sid, dataset, family, method, metric, np.nan, "test_operating_point", T, cut)
            continue
        tau = float(np.quantile(signal[:cut], 0.995))
        detected = signal[cut:] > tau
        global_detected = np.zeros(T, dtype=bool)
        global_detected[cut:] = detected
        recall = (sum(any(global_detected[max(cut, a - TOL):min(T, b + TOL)].any()
                          for _ in [0]) for a, b in test_intervals) / len(test_intervals)
                  if test_intervals else np.nan)
        test_normal = ~label[cut:].astype(bool)
        far = (float(np.sum(detected & test_normal) / np.sum(test_normal))
               if np.any(test_normal) else np.nan)
        false_eps = count_false_episodes(detected, test_intervals, cut, T)
        ep_rate = float(false_eps * 1000 / max(1, T - cut))
        for metric, val in (("op_tau_train995", tau), ("op_event_recall_tol8", recall),
                            ("op_point_far", far), ("op_false_episodes", float(false_eps)),
                            ("op_false_episodes_per_1000", ep_rate),
                            ("op_train_windows", float(n_train_windows))):
            _metric_row(rows, sid, dataset, family, method, metric, val, "test_operating_point", T, cut)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/data/dev_series_v1.csv")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/data/series")
    ap.add_argument("--vit-dir", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/out/vit4ts")
    ap.add_argument("--baseline-dir", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/out/baselines")
    ap.add_argument("--out-dir", type=Path,
                    default=DEFAULT_HOME / "core2612/S4_BENCH/out/results/bench_v1")
    ap.add_argument("--dataset", choices=["TSB-AD-U", "UCR-Archive-2021"], default=None)
    ap.add_argument("--unique-only", action="store_true",
                    help="drop UCR-Archive rows already represented in TSB-AD-U (keep TSB keys)")
    ap.add_argument("--ids", nargs="*", default=None,
                    help="evaluate only the listed manifest IDs (useful for parity subsets)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    manifest = pd.read_csv(args.manifest)
    if args.dataset:
        manifest = manifest[manifest.dataset == args.dataset]
    if args.unique_only:
        matches = manifest["ucr_archive_match"].fillna("").astype(str)
        manifest = manifest[(manifest.dataset == "TSB-AD-U") |
                            ((manifest.dataset == "UCR-Archive-2021") & matches.eq(""))]
    if args.ids:
        manifest = manifest[manifest.id.isin(args.ids)]
    if args.limit:
        manifest = manifest.head(args.limit)
    rows, done, skipped = [], 0, []
    for row in manifest.itertuples(index=False):
        record = load_record(args.data_dir, row.id)
        label = np.asarray(record["label"], dtype=np.uint8)
        raw_x = np.asarray(record["x"], dtype=np.float64)
        vit, _ = load_scores(args.vit_dir, row.id, "")
        base, _ = load_scores(args.baseline_dir, row.id, "baselines")
        scores = {}
        scores.update({k.removeprefix("score_"): v for k, v in vit.items() if k.startswith("score_")})
        scores.update({k.removeprefix("score_"): v for k, v in base.items() if k.startswith("score_")})
        if not scores:
            skipped.append(row.id)
            continue
        rows.extend(evaluate_one(row, label, raw_x, scores))
        done += 1
        if done % 10 == 0:
            print(f"evaluated={done}/{len(manifest)} rows={len(rows)}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_series = pd.DataFrame(rows)
    per_series.to_csv(args.out_dir / "per_series_metrics.csv.gz", index=False, compression="gzip")
    for group_col, filename in (("dataset", "summary_by_dataset.csv"), ("family", "summary_by_family.csv")):
        group_cols = ["dataset", "family"] if group_col == "family" else ["dataset"]
        summary = (per_series.groupby(group_cols + ["method", "scope", "metric"], dropna=False)
                   .value.agg(["count", "mean", "median", "std"]).reset_index())
        summary.to_csv(args.out_dir / filename, index=False)
    outputs = ("per_series_metrics.csv.gz", "summary_by_dataset.csv", "summary_by_family.csv")
    (args.out_dir / "evaluation_run.json").write_text(json.dumps({
        "n_manifest": len(manifest), "n_evaluated": done, "n_skipped": len(skipped),
        "skipped_ids": skipped, "metrics_rows": len(per_series), "window": W, "stride": STEP,
        "official_get_metrics": "TSB_AD.evaluation.metrics.get_metrics; pred=mean+3*std",
        "legal_tau": "per-series train-prefix score 99.5th percentile; >=2 complete 240/60 train windows",
        "false_episode_gap": EP_GAP, "event_tolerance": TOL,
        "code_sha256": file_sha256(Path(__file__).resolve()),
        "manifest_sha256": file_sha256(args.manifest),
        "package_versions": package_versions(),
        "output_sha256": {name: file_sha256(args.out_dir / name) for name in outputs},
    }, indent=2))
    print(json.dumps({"n_evaluated": done, "n_skipped": len(skipped), "metrics_rows": len(per_series)}))


if __name__ == "__main__":
    main()
