"""Post-hoc synthetic comparison restricted to the generated motif intervals."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def measure(run):
    fixture = json.loads((run / "contract.json").read_text())["fixture"]
    segment = fixture["segments"]["test"]
    starts = segment["motif_starts_local"]
    statuses = segment["pair_status"]
    assert len(starts) == len(statuses)
    labels = np.asarray(statuses) == "ANOMALOUS_FLIP"
    point_labels = np.load(run / "test_labels.npy")
    with np.load(run / "test_scores.npz") as scores:
        for start, label in zip(starts, labels):
            assert len(point_labels[start:start + 16]) == 16
            assert np.all(point_labels[start:start + 16] == label)
        for arm in scores.files:
            point_scores = scores[arm]
            motif_means = [point_scores[start:start + 16].mean() for start in starts]
            yield {
                "seed": fixture["seed"],
                "arm": arm,
                "n_motifs": len(labels),
                "n_anomalous": int(labels.sum()),
                "motif_ap": average_precision_score(labels, motif_means),
                "motif_auc": roc_auc_score(labels, motif_means),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [row for seed in range(7101, 7106) for row in measure(args.runs / f"pilot_{seed}")]
    with args.output.open("x") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
