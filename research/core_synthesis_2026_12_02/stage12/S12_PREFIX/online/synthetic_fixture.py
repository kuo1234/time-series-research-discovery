"""Deterministic, label-known period-shift fixture for online F1 smoke tests."""

import numpy as np


def generate(spec):
    length = int(spec["length"])
    start, end = map(int, spec["event"])
    if not 0 <= start < end <= length:
        raise ValueError("synthetic event must be a nonempty interval inside the series")
    before = float(spec.get("period_before", 24))
    during = float(spec.get("period_event", 48))
    if before <= 0 or during <= 0:
        raise ValueError("synthetic periods must be positive")

    periods = np.full(length, before, dtype=np.float64)
    periods[start:end] = during
    increments = 2 * np.pi / periods
    phase = np.cumsum(np.r_[0.0, increments[:-1]])
    x = np.sin(phase) + 0.25 * np.sin(2 * phase + 0.4)
    x += np.random.default_rng(int(spec["seed"])).normal(
        0.0, float(spec.get("noise_sd", 0.04)), length
    )
    labels = np.zeros(length, dtype=np.uint8)
    labels[start:end] = 1
    return x.astype(np.float32), labels
