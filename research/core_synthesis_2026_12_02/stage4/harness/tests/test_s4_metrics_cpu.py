"""CPU-only tests for official metrics score-file path resolution."""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s4_metrics as metrics  # noqa: E402


def test_baseline_directory_is_not_nested_twice() -> None:
    sid = "TSBADU::fixture"
    with tempfile.TemporaryDirectory() as tmp:
        baseline_dir = Path(tmp)
        path = baseline_dir / f"{hashlib.sha256(sid.encode()).hexdigest()[:24]}.npz"
        np.savez_compressed(
            path,
            score_MatrixProfile=np.arange(8, dtype=np.float32),
            meta_json=np.asarray('{"source":"fixture"}'),
        )
        scores, meta = metrics.load_scores(baseline_dir, sid, "baselines")
        np.testing.assert_array_equal(scores["score_MatrixProfile"], np.arange(8))
        assert meta == {"source": "fixture"}


def test_false_episodes_use_test_relative_intervals_and_event_tolerance() -> None:
    detected = np.zeros(40, dtype=bool)
    detected[2] = True  # global index 12: within tolerance of event [20, 22)
    detected[30] = True  # global index 40: one false episode
    assert metrics.count_false_episodes(
        detected, [(20, 22)], cut=10, length=50
    ) == 1


if __name__ == "__main__":
    test_baseline_directory_is_not_nested_twice()
    test_false_episodes_use_test_relative_intervals_and_event_tolerance()
    print("metrics baseline path CPU regression: PASS")
