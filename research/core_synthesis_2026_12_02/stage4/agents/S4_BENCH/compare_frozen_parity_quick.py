#!/usr/bin/env python3
"""Compare a small set of optimized point scores against harness_repro_v1."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


DEFAULT_IDS = (
    "TSBADU::359_UCR_id_57_Medical_tr_1913_1st_3474",
    "TSBADU::378_UCR_id_76_Medical_tr_9594_1st_11111",
    "TSBADU::615_YAHOO_id_65_WebService_tr_500_1st_348",
)


def score_file(root: Path, sid: str) -> Path:
    return root / hashlib.sha256(sid.encode()).hexdigest()[:24] / "vit4ts.npz"


def compare(reference_dir: Path, candidate_dir: Path, ids: tuple[str, ...],
            tolerance: float) -> list[dict]:
    rows: list[dict] = []
    failures: list[str] = []
    for sid in ids:
        ref_path = score_file(reference_dir, sid)
        candidate_path = score_file(candidate_dir, sid)
        if not ref_path.is_file() or not candidate_path.is_file():
            raise FileNotFoundError(f"{sid}: missing score file: {ref_path} / {candidate_path}")
        with np.load(ref_path, allow_pickle=False) as ref_z, \
                np.load(candidate_path, allow_pickle=False) as candidate_z:
            ref_keys = {key for key in ref_z.files if key.startswith("score_")}
            candidate_keys = {key for key in candidate_z.files if key.startswith("score_")}
            if ref_keys != candidate_keys:
                raise AssertionError(
                    f"{sid}: score key mismatch; "
                    f"missing={sorted(ref_keys-candidate_keys)}, "
                    f"extra={sorted(candidate_keys-ref_keys)}"
                )
            for key in sorted(ref_keys):
                ref = np.asarray(ref_z[key], dtype=np.float64)
                candidate = np.asarray(candidate_z[key], dtype=np.float64)
                if ref.shape != candidate.shape:
                    raise AssertionError(
                        f"{sid} {key}: shape mismatch {ref.shape} != {candidate.shape}"
                    )
                if not np.isfinite(ref).all() or not np.isfinite(candidate).all():
                    max_abs = float("nan")
                    passed = False
                else:
                    max_abs = float(np.max(np.abs(ref - candidate), initial=0.0))
                    passed = max_abs <= tolerance
                row = {
                    "id": sid,
                    "score_key": key,
                    "n_points": int(ref.size),
                    "max_abs_diff": max_abs,
                    "tolerance": tolerance,
                    "passed": passed,
                }
                rows.append(row)
                if not passed:
                    failures.append(f"{sid} {key}: max_abs_diff={max_abs}")
    if failures:
        raise AssertionError("point-score parity failed: " + "; ".join(failures))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", nargs="*", default=DEFAULT_IDS)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    rows = compare(args.reference_dir, args.candidate_dir, tuple(args.ids), args.tolerance)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"PASS: {len(args.ids)} series, {len(rows)} score arrays; "
        f"maximum point-score difference "
        f"{max(row['max_abs_diff'] for row in rows):.8g}"
    )


if __name__ == "__main__":
    main()
