#!/usr/bin/env python3
"""Three deterministic synthetic smoke sequences for official HYDRA only."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def run_smoke(
    repo: Path,
    *,
    data_dir: Path | None = None,
    series_ids: list[str] | None = None,
) -> dict:
    import sys

    repo = repo.resolve()
    source_root = repo / "HYDRA" if (repo / "HYDRA" / "HYDRA_loader.py").is_file() else repo
    if not (source_root / "HYDRA_loader.py").is_file():
        raise FileNotFoundError(f"HYDRA_loader.py is not under {repo}")
    package_root = source_root.parent
    sys.path.insert(0, str(package_root))
    from HYDRA import HYDRA_loader as loader

    if data_dir is not None:
        if series_ids is None or len(series_ids) != 3:
            raise ValueError("provide exactly three series IDs with --data-dir")
        signals = []
        for sid in series_ids:
            key = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24]
            with np.load(data_dir / f"{key}.npz", allow_pickle=False) as archive:
                # Deliberately materialize only x; point labels are never read.
                signals.append(np.asarray(archive["x"], dtype=np.float64))
        names = list(series_ids)
    else:
        t = np.arange(600, dtype=np.float64)
        signals = [
            np.sin(2 * np.pi * t / 37)
            + 0.03 * np.random.default_rng(100 + i).normal(size=len(t))
            for i in range(3)
        ]
        names = [f"synthetic-{i}" for i in range(1, 4)]
    rows = []
    for index, (name, values) in enumerate(zip(names, signals), start=1):
        start = time.perf_counter()
        # Official README calls this winsize; the checked-in Python signature
        # is win_size, so use its positional first argument for the same value.
        model = loader.HYDRA(30, mode="approx")
        model.compress_and_score_multi(values)
        score, _ = model.ensemble_maxpool_windows()
        point = np.asarray(score, dtype=np.float64).reshape(-1)
        elapsed = time.perf_counter() - start
        if not len(point) or not np.isfinite(point).all():
            raise RuntimeError(f"HYDRA series {index} returned empty/non-finite scores")
        if len(point) != len(values):
            raise RuntimeError(
                f"HYDRA series {index}: output length {len(point)} != input {len(values)}"
            )
        # Intentionally record shape/timing only; no detector scores are reported.
        rows.append({
            "sequence": index,
            "id": name,
            "input_length": int(len(values)),
            "score_length": int(len(point)),
            "all_finite": True,
            "elapsed_seconds": float(elapsed),
        })
    return {"status": "ok", "parameters": {"winsize": 30, "mode": "approx"}, "sequences": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--ids", nargs=3, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_smoke(
        args.repo.expanduser().resolve(strict=True),
        data_dir=args.data_dir.expanduser().resolve(strict=True)
        if args.data_dir is not None else None,
        series_ids=args.ids,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

