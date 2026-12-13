#!/usr/bin/env python3
"""Freeze the actual x/label bytes the Stage 7 evaluator will read (R11-5D).

Runs **after** the B0 parity JSON exists and lives outside ``S7_P1``.  For every
cohort ID (589 eligible) and every historical Eva-350 ID (the Phase 1 legacy table
reads those labels too) it records the NPZ SHA-256 and the canonical x (float64)
and label (uint8) array SHA-256, lengths and dtypes, using the *same*
``s4_metrics`` module the evaluator executes (``--metrics-dir``).  The manifest's
raw-series CSV SHA is stored in its own field.  The receipt's SHA is a required
unlock binding; Phase 1 re-verifies every entry before any candidate computation.

Computes no metric and reads no candidate score.  CPU only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import run_s7_a4_eval as runner  # noqa: E402
import s7_a4_data as data  # noqa: E402
import s7_a4_eval as ev  # noqa: E402
from s7_a4_eval import s7  # noqa: E402


def receipt_ids(records, manifest: Path, groups: Path) -> list[str]:
    eva350, _ = runner.full_eva350(manifest, groups)
    return sorted({str(r["id"]) for r in records} | set(eva350))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "groups", "lineage", "data-dir", "metrics-dir",
                 "parity-json", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    parity = json.loads(args.parity_json.read_text())
    records, excluded_ids = s7.build_cohort_metadata(
        args.manifest, args.groups, args.lineage
    )
    if len(records) != ev.EXPECTED_ELIGIBLE or len(excluded_ids) != 11:
        raise ValueError("S7-A4 requires 589 eligible and 11 excluded IDs")
    if parity.get("status") != "passed" or int(parity.get("n_compared_ids", -1)) != len(records):
        raise PermissionError("the data receipt is frozen only after a passed full parity")
    loaded = data.load_s4_metrics_module(args.metrics_dir)
    manifest = pd.read_csv(args.manifest, dtype={"id": str}).set_index("id")
    ids = receipt_ids(records, args.manifest, args.groups)
    receipt = data.build_receipt(
        ids, args.data_dir, loaded,
        manifest_sha256=data.sha256_file(args.manifest),
        parity_json_sha256=data.sha256_file(args.parity_json),
        cohort_ids_sha256=ev.cohort_ids_sha256(records),
        source_sha_by_id={
            sid: (str(manifest.loc[sid, "sha256"]) if sid in manifest.index else None)
            for sid in ids
        },
        created_unix=time.time(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_ids": receipt["n_ids"], "receipt_sha256": data.sha256_file(args.output),
        "s4_metrics_module_sha256": loaded.sha256,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
