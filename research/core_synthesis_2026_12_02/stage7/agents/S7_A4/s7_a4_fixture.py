#!/usr/bin/env python3
"""Deterministic synthetic series used to exercise the *actual* evaluation entry (S7-A6).

numpy only, no randomness (closed-form signals), so the frozen expected metrics
depend on the library stack and not on a random generator.  Writes NPZ files with
the same name/layout ``s4_metrics.load_record`` reads.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

LENGTH = 1600
ROW = {"dataset": "TSB-AD-U", "family": "s7a4-fixture", "train_end": 400}
FIXTURE_IDS = ("fixture::good", "fixture::inverted", "fixture::zero_event")


def make_fixture() -> dict[str, dict]:
    t = np.arange(LENGTH, dtype=np.float64)
    x = np.sin(2 * np.pi * t / 50.0) + 0.3 * np.sin(2 * np.pi * t / 17.0)
    label = np.zeros(LENGTH, dtype=np.uint8)
    label[900:960] = 1
    label[1300:1330] = 1
    x[900:960] += 1.5 * np.sin(2 * np.pi * t[900:960] / 9.0)
    x[1300:1330] -= 1.2
    base = 0.2 * np.abs(np.sin(2 * np.pi * t / 31.0)) + 0.1
    good = (base + 0.6 * label).astype(np.float32)
    zero = np.zeros(LENGTH, dtype=np.uint8)
    return {
        "fixture::good": {"x": x, "label": label, "score": good},
        "fixture::inverted": {"x": x, "label": label, "score": (1.0 - good).astype(np.float32)},
        "fixture::zero_event": {"x": x, "label": zero, "score": good},
    }


def npz_path(directory: Path, sid: str) -> Path:
    return Path(directory) / (hashlib.sha256(sid.encode()).hexdigest()[:24] + ".npz")


def write_fixture(directory: Path) -> dict[str, dict]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = make_fixture()
    for sid, item in data.items():
        np.savez(npz_path(directory, sid), label=item["label"], x=item["x"])
    return data
