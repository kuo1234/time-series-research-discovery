"""Thin call interface to the official SIGMOD'26 HYDRA repository.

This module intentionally does not vendor HYDRA.  Set ``repo_root`` to a
read-only clone of https://github.com/thedatumorg/HYDRA.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def require_official_hydra_repo(repo_root: str | Path | None) -> Path:
    """Require a configured clone before any scoring that promises HYDRA."""
    if repo_root is None:
        raise RuntimeError(
            "HYDRA is required for this S6 run; set --hydra-repo or HYDRA_REPO"
        )
    root = Path(repo_root).expanduser().resolve()
    required_files = (
        root / "HYDRA" / "HYDRA_loader.py",
        root / "HYDRA" / "models" / "HYDRA_approx.py",
        root / "HYDRA" / "models" / "HYDRA_exact.py",
    )
    missing = [str(path.relative_to(root)) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "official HYDRA package is incomplete under configured repository "
            f"{root}; missing: {', '.join(missing)}"
        )
    return root


def run_official_hydra(
    series: np.ndarray,
    *,
    repo_root: str | Path,
    window_size: int = 30,
) -> np.ndarray:
    """Call official HYDRA using upstream constructor defaults."""
    root = require_official_hydra_repo(repo_root)
    values = np.asarray(series, dtype=np.float32)
    if values.ndim != 1 or len(values) <= window_size or not np.isfinite(values).all():
        raise ValueError("HYDRA input must be finite univariate data longer than its window")
    sys.path.insert(0, str(root))
    try:
        from HYDRA import HYDRA_loader
    except Exception as exc:
        raise RuntimeError(f"could not import official HYDRA code: {exc}") from exc
    # Only win_size is required by the upstream API. Leave stride, K,
    # include_all_windows, ANN settings, mode, and random_state at official
    # defaults; S6-A3 specifies the official default HYDRA sensitivity arm.
    detector = HYDRA_loader.HYDRA(win_size=int(window_size))
    detector.compress_and_score_multi(values)
    point_scores, _window_scores = detector.ensemble_maxpool_windows()
    result = np.asarray(point_scores, dtype=np.float32).reshape(-1)
    if result.shape != values.shape or not np.isfinite(result).all():
        raise RuntimeError(
            f"official HYDRA returned {result.shape}; expected finite {values.shape}"
        )
    return result


__all__ = ["require_official_hydra_repo", "run_official_hydra"]
