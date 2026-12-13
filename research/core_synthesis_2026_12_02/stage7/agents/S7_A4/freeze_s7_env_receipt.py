#!/usr/bin/env python3
"""Write the dependency/environment receipt (10th unlock binding, S7-A6 item 1).

Run on kuo, in the same interpreter that will run the formal Phase 1, after the
metrics module is fixed.  Fails if TSB-AD/NumPy/SciPy/scikit-learn are absent or the
official symbols cannot be resolved.  No study metric is computed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import s7_a4_data as data  # noqa: E402
import s7_a4_env as env  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-package", action="append", default=None)
    args = parser.parse_args(argv)
    loaded = data.load_s4_metrics_module(args.metrics_dir)
    receipt = env.build_env_receipt(
        loaded, required_packages=tuple(args.require_package or env.DEFAULT_REQUIRED_PACKAGES)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "receipt_sha256": data.sha256_file(args.output),
        "n_transitive_modules": receipt["n_transitive_modules"],
        "packages": receipt["packages"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
