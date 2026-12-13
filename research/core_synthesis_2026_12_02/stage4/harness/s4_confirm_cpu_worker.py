#!/usr/bin/env python3
"""Independent CPU workers for label-free Stage 4 confirmation baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# CPU baseline workers must not create CUDA contexts, including through a
# detector package that probes for or automatically selects an available GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s4_baselines as baselines  # noqa: E402
import s4_confirm_run as confirm  # noqa: E402


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def _score_path(out_dir: Path, series_id: str) -> Path:
    return out_dir / f"{hashlib.sha256(series_id.encode()).hexdigest()[:24]}.npz"


def _validated_existing(path: Path, item) -> dict | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta_json"].item()))
            if meta.get("id") != item.series_id:
                raise ValueError(f"existing baseline ID mismatch in {path}")
            if meta.get("raw_sha256") != item.raw_sha256:
                raise ValueError(f"existing baseline input hash mismatch in {path}")
            keys = {key for key in archive.files if key.startswith("score_")}
            if not keys:
                raise ValueError(f"existing baseline contains no scores: {path}")
            failed = meta.get("failed", {})
            expected_methods = set(confirm.PREREG_CPU_METHODS)
            expected_methods.update(confirm.PREREG_AUXILIARY_METHODS)
            if item.train_end is None or item.train_end <= 0:
                expected_methods.discard("train_AB_join")
            missing = {
                method for method in expected_methods
                if f"score_{method}" not in keys and method not in failed
            }
            if missing:
                raise ValueError(
                    f"existing baseline lacks unaccounted methods {sorted(missing)}"
                )
            for key in keys:
                score = np.asarray(archive[key])
                if score.shape != (item.length,) or not np.isfinite(score).all():
                    raise ValueError(
                        f"existing baseline has invalid score array {key}: "
                        f"shape={score.shape}"
                    )
    except Exception as exc:
        raise RuntimeError(
            f"refusing to overwrite an existing invalid baseline artifact {path}: {exc}"
        ) from exc
    return {
        "id": item.series_id,
        "status": "skipped_existing",
        "path": str(path),
        "output_sha256": baselines.file_sha256(path),
        "method_count": len(keys),
        "failed": meta.get("failed", {}),
    }


def load_selected_series(args) -> list:
    incart_root = args.incart_dir.expanduser().resolve(strict=True)
    mcm_root = args.mcm_root.expanduser().resolve(strict=True)
    rows = [
        confirm.load_incart_file(path, incart_root)
        for path in sorted(incart_root.glob("*.npz"))
    ]
    mcm_rows, _excluded = confirm.load_mcm_manifest(
        args.mcm_manifest.expanduser().resolve(strict=True), mcm_root,
    )
    rows.extend(mcm_rows)
    by_id = {item.series_id: item for item in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate confirmation IDs in CPU worker inputs")
    requested = [
        line.strip() for line in args.ids_file.read_text().splitlines()
        if line.strip()
    ]
    if not requested:
        raise ValueError("CPU worker ID file is empty")
    if len(requested) != len(set(requested)):
        raise ValueError("CPU worker ID file contains duplicates")
    unknown = sorted(set(requested) - set(by_id))
    if unknown:
        raise ValueError(f"unknown confirmation IDs in CPU worker: {unknown}")
    return [by_id[series_id] for series_id in requested]


def run_one(item, out_dir: Path) -> dict:
    target = _score_path(out_dir, item.series_id)
    existing = _validated_existing(target, item)
    if existing is not None:
        return existing

    row = SimpleNamespace(
        id=item.series_id,
        dataset=item.dataset,
        family=item.family,
        T=item.length,
        train_end=item.train_end or 0,
        group_id=item.group_id,
    )
    omitted = {
        "KShapeAD": "not in the PREREG confirmation baseline profile",
        "Sub_KNN": "not in the PREREG confirmation baseline profile",
        "lvl": "not in the PREREG confirmation baseline profile",
    }
    has_train_prefix = item.train_end is not None and item.train_end > 0
    if not has_train_prefix:
        omitted["train_AB_join"] = (
            "no protocol-defined train prefix in the numeric MCM input"
        )
    started = time.perf_counter()
    result = baselines.run_one_array(
        row,
        item.x,
        item.raw_sha256,
        out_dir,
        confirm.PREREG_CPU_METHODS,
        include_auxiliary=True,
        input_npz_sha256=item.input_npz_sha256,
        input_file_sha256=item.input_file_sha256,
        include_train_ab_join=has_train_prefix,
        auxiliary_methods=confirm.PREREG_AUXILIARY_METHODS,
        omitted_methods=omitted,
    )
    result["cpu_seconds"] = time.perf_counter() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--incart-dir", type=Path, default=confirm.DEFAULT_INCART)
    parser.add_argument("--mcm-root", type=Path, default=confirm.DEFAULT_MCM_ROOT)
    parser.add_argument("--mcm-manifest", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 3:
        parser.error("--threads must be in [1,3]")
    if args.mcm_manifest is None:
        args.mcm_manifest = (
            args.mcm_root.expanduser()
            / "audit/confirm_series_label_free_v1_verified.csv"
        )
    args.ids_file = args.ids_file.expanduser().resolve(strict=True)
    args.out_dir = args.out_dir.expanduser().resolve()
    args.manifest_out = args.manifest_out.expanduser().resolve()

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMBA_NUM_THREADS"):
        value = int(os.environ.get(name, args.threads))
        if value > 3 or value < 1:
            parser.error(f"{name} must be in [1,3], found {value}")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=args.threads)
    except ImportError:
        pass

    items = load_selected_series(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    baselines.args_code_sha256 = baselines.file_sha256(Path(__file__).resolve())
    baselines.args_package_versions = baselines.package_versions()
    run = {
        "schema": "stage4-confirm-cpu-worker-v1",
        "status": "running",
        "created_utc": confirm.vit.datetime.now(confirm.vit.timezone.utc).isoformat(),
        "worker_code_sha256": baselines.args_code_sha256,
        "baseline_code_sha256": baselines.file_sha256(
            Path(baselines.__file__).resolve()
        ),
        "thread_caps": {
            name: os.environ.get(name, str(args.threads))
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
        "CUDA_VISIBLE_DEVICES": "",
        "methods": confirm.PREREG_CPU_METHODS + confirm.PREREG_AUXILIARY_METHODS,
        "series": [],
        "metrics_computed": False,
        "labels_read": False,
        "sealed_paths_read": False,
    }
    _atomic_json(args.manifest_out, run)
    for item in items:
        try:
            result = run_one(item, args.out_dir)
            result["input_sha256"] = item.raw_sha256
        except Exception as exc:
            result = {
                "id": item.series_id,
                "status": "failed",
                "error": repr(exc),
                "input_sha256": item.raw_sha256,
            }
        run["series"].append(result)
        _atomic_json(args.manifest_out, run)
        print(json.dumps({
            "completed": len(run["series"]),
            "total": len(items),
            **result,
        }, sort_keys=True, default=str), flush=True)
    run["status"] = (
        "complete"
        if all(item.get("status") in {"ok", "skipped_existing"}
               for item in run["series"])
        else "failed"
    )
    run["completed_utc"] = confirm.vit.datetime.now(confirm.vit.timezone.utc).isoformat()
    _atomic_json(args.manifest_out, run)
    print(json.dumps({
        "status": run["status"],
        "series": len(run["series"]),
        "failed": sum(item.get("status") == "failed" for item in run["series"]),
        "manifest": str(args.manifest_out),
    }, sort_keys=True), flush=True)
    if run["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
