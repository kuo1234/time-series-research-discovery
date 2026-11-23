"""Recompute saved G2 metrics and verify immutable score files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def false_alarm_rate(labels, alarms):
    edges = np.diff(np.r_[False, alarms, False].astype(int))
    count = sum(
        not labels[start:stop].any()
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    )
    return 1000 * count / (~labels).sum()


def verify(path, verify_vus=False):
    seal = json.loads((path / "score_seal.json").read_text())
    assert set(seal) == {"cal", "test"}, path
    for split, expected in seal.items():
        assert hashlib.sha256((path / f"{split}_scores.npz").read_bytes()).hexdigest() == expected, (path, split)
    with (path / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    labels = np.load(path / "test_labels.npy", allow_pickle=False).astype(bool)
    with np.load(path / "test_scores.npz") as test, np.load(path / "cal_scores.npz") as cal:
        assert set(test.files) == set(cal.files) == {row["arm"] for row in rows}, path
        assert len(rows) == len(test.files), path
        if verify_vus:
            from TSB_AD.evaluation.metrics import generate_curve
            from TSB_AD.utils.slidingWindows import find_length_rank

            with np.load(path / "scaled.npz") as scaled:
                window = int(find_length_rank(scaled["test"].reshape(-1, 1), rank=1))
        for row in rows:
            arm = row["arm"]
            score = test[arm]
            calibration = cal[arm]
            assert score.shape == labels.shape and np.isfinite(score).all(), (path, arm)
            assert calibration.ndim == 1 and np.isfinite(calibration).all(), (path, arm)
            threshold = float(np.quantile(calibration, .99))
            alarms = score > threshold
            expected = {
                "ap": average_precision_score(labels, score),
                "auc": roc_auc_score(labels, score),
                "threshold": threshold,
                "f1": f1_score(labels, alarms, zero_division=0),
                "fpr": alarms[~labels].mean(),
                "alarms_per_1000_normal": false_alarm_rate(labels, alarms),
            }
            if verify_vus:
                expected["vus_window"] = window
                expected["vus_pr"] = generate_curve(labels.astype(int), score, window, "opt", 250)[7]
            for key, value in expected.items():
                assert abs(float(row[key]) - value) < 1e-10, (path, arm, key)
    return {"run": path.name, "rows": len(rows), "verified": True, "verified_vus": verify_vus}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--vus", action="store_true")
    args = parser.parse_args()
    print(json.dumps([verify(run, args.vus) for run in args.runs], indent=2))
