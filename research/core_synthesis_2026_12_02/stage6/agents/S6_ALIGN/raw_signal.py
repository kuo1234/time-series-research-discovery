"""Label-blind raw-signal input for alignment estimation."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_raw_signal_column(
    data_dir: str | Path,
    sequence: str,
    *,
    expected_length: int | None = None,
    crop: bool = False,
) -> np.ndarray:
    """Read Data only and apply P5's registered first-40k crop when requested."""
    import pandas as pd

    root = Path(data_dir).resolve()
    name = str(sequence)
    if not name or Path(name).name != name:
        raise ValueError("sequence must be a basename, not a path")
    filename = name if name.endswith(".csv") else f"{name}.csv"
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f"raw signal CSV missing or escapes data directory: {path}")
    # lab.py's load_tsbad uses Data.values; usecols prevents Label from being read.
    frame = pd.read_csv(path, usecols=["Data"])
    signal = frame["Data"].to_numpy(dtype=np.float32)
    if signal.ndim != 1 or not len(signal) or not np.isfinite(signal).all():
        raise ValueError(f"{name}: raw Data column must be finite and nonempty")
    if expected_length is not None:
        expected = int(expected_length)
        if expected <= 0:
            raise ValueError(f"{name}: expected signal length must be positive")
        if crop:
            if expected != 40_000:
                raise ValueError(
                    f"{name}: P5 crop contract requires exactly 40,000 points"
                )
            if len(signal) < expected:
                raise ValueError(
                    f"{name}: raw Data has {len(signal)} points; "
                    f"cannot take the registered first-{expected} crop"
                )
            signal = signal[:expected]
        elif len(signal) != expected:
            raise ValueError(
                f"{name}: raw Data length {len(signal)} differs from "
                f"uncropped manifest length {expected}"
            )
    return signal


__all__ = ["load_raw_signal_column"]
