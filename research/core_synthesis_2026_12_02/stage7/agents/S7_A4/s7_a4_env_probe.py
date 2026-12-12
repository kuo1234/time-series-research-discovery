#!/usr/bin/env python3
"""Subprocess probe for the dependency/environment receipt (S7-A6 item 1).

Run as ``python -E -P s7_a4_env_probe.py --metrics-dir D --fixture-dir F``.  A fresh
interpreter executes the fingerprinted ``s4_metrics.py`` from its hashed bytes, runs
the real ``evaluate_one`` once per fixture series (so its lazy imports happen), and
prints every loaded non-standard-library module with the SHA-256 of its ``__file__``,
the package versions, and the source files that define the official VUS / window
functions.  Prints one JSON object on stdout; computes no study metric.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as metadata
import inspect
import json
import platform
import sys
import sysconfig
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import s7_a4_data as data  # noqa: E402
import s7_a4_fixture as fixture  # noqa: E402

PACKAGES = (
    ("numpy", ("numpy",)), ("scipy", ("scipy",)), ("scikit-learn", ("scikit-learn", "sklearn")),
    ("torch", ("torch",)), ("pandas", ("pandas",)),
    ("TSB-AD", ("TSB-AD", "TSB_AD", "tsb-ad", "tsb_ad")),
)
OFFICIAL_SYMBOLS = (
    ("TSB_AD.evaluation.metrics", "get_metrics"),
    ("TSB_AD.evaluation.basic_metrics", "basic_metricor"),
    ("TSB_AD.evaluation.basic_metrics", "generate_curve"),
    ("TSB_AD.utils.slidingWindows", "find_length_rank"),
)


def _sha(path: str) -> str:
    return data.sha256_file(Path(path))


def _is_stdlib(name: str, file: str, stdlib_dirs: tuple[str, ...]) -> bool:
    if name.split(".")[0] in sys.stdlib_module_names:
        return True
    resolved = str(Path(file).resolve())
    return any(
        resolved.startswith(d + "/") and "site-packages" not in resolved
        and "dist-packages" not in resolved for d in stdlib_dirs
    )


def collect(metrics_dir: Path, fixture_dir: Path) -> dict:
    loaded = data.load_s4_metrics_module(metrics_dir)
    items = fixture.write_fixture(fixture_dir)
    row = type("Row", (), {})()
    for key, value in fixture.ROW.items():
        setattr(row, key, value)
    outputs = {}
    for sid, item in items.items():
        row.id = sid
        out = loaded.module.evaluate_one(
            row, np.asarray(item["label"], dtype=np.uint8),
            np.asarray(item["x"], dtype=np.float64),
            {"S7_A4": np.asarray(item["score"], dtype=np.float64)},
        )
        outputs[sid] = len(out)
    stdlib_dirs = tuple(
        str(Path(p).resolve()) for p in {
            sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib")}
    )
    modules = {"s4_metrics (executed from hashed bytes)": {
        "file": str(loaded.path), "sha256": loaded.sha256}}
    for name, module in sorted(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file or not Path(file).is_file():
            continue
        if _is_stdlib(name, file, stdlib_dirs):
            continue
        if Path(file).resolve().parent == HERE:  # S7_A4's own files are bound by its tree SHA
            continue
        if name == "__main__":
            continue
        modules[name] = {"file": str(Path(file).resolve()), "sha256": _sha(file)}
    packages = {}
    for label, candidates in PACKAGES:
        version = "not-installed"
        for candidate in candidates:
            try:
                version = metadata.version(candidate)
                break
            except metadata.PackageNotFoundError:
                continue
        packages[label] = version
    symbols = {}
    for module_name, attr in OFFICIAL_SYMBOLS:
        key = f"{module_name}:{attr}"
        try:
            obj = getattr(importlib.import_module(module_name), attr)
            source = inspect.getsourcefile(inspect.unwrap(obj)) or inspect.getfile(obj)
            symbols[key] = {"file": str(Path(source).resolve()), "sha256": _sha(source)}
        except Exception as exc:  # recorded, judged by the caller
            symbols[key] = {"error": repr(exc)}
    return {
        "python": {
            "version": platform.python_version(), "implementation": platform.python_implementation(),
            "sys_version": sys.version, "machine": platform.machine(), "system": platform.system(),
        },
        "packages": packages,
        "official_symbols": symbols,
        "modules": modules,
        "evaluate_one_rows": outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(collect(args.metrics_dir, args.fixture_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
