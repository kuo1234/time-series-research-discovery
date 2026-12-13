#!/usr/bin/env python3
"""Canonical bundle-only dispatcher; legacy gpu_pilot.py is not an entry point."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from gate import (
    GateError,
    file_sha,
    read_json,
    repository_root,
    require,
    verify_bundle,
)


def expected_forwards(artifacts: Path, phase: str, arm: str) -> int:
    combined = read_json(artifacts / "pilot_forward_counts.json")
    m_counts = read_json(artifacts / "m_forward_counts.json")
    d_counts = read_json(artifacts / "d_manifest.json")["counts"]
    if phase == "smoke":
        require(arm == "SMOKE", "smoke phase requires arm=SMOKE")
        return int(combined["smoke"]["planned_exact_forwards"])
    if phase == "M":
        require(arm in m_counts, f"unknown M arm {arm!r}")
        if arm == "INTERP":
            return int(m_counts["INTERP"]["scheduled_forwards"])
        return int(m_counts[arm]["exact_unique_forwards_by_image_bytes_plus_intervention"])
    if phase == "D_main":
        fields = {
            "D_KB": "outer_lobo_unique_D_KB_forwards",
            "D_INTERP": "outer_lobo_unique_D_INTERP_forwards",
        }
        require(arm in fields, f"unknown D main arm {arm!r}")
        return int(d_counts[fields[arm]])
    if phase == "D_sham":
        require(arm in {"D_SHAM_KB", "D_SHAM_INTERP"}, f"unknown sham arm {arm!r}")
        return int(combined["D_sham"]["exact_unique_forwards_per_arm"])
    raise GateError(f"unknown phase {phase!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--phase", choices=("smoke", "M", "D_main", "D_sham"), required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--n-forward", type=int, required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--verification-sha256", required=True)
    args = parser.parse_args()
    require(file_sha(args.bundle) == args.bundle_sha256, "dispatcher bundle SHA mismatch")
    require(
        re.fullmatch(r"[0-9a-f]{64}", args.verification_sha256) is not None,
        "dispatcher requires the runner's post-reservation verification SHA",
    )
    bundle = read_json(args.bundle)
    root = repository_root(args.bundle)
    policy_relative = next(
        relative for relative in bundle["files"]
        if relative.endswith("/ledger/canonical_policy.json")
    )
    fake_history = [{
        "event": "history_import", "batch_id": "bundle-verify-history",
        "n_forward": 182,
    }]
    checked = verify_bundle(
        args.bundle,
        {"match": True, "canonical_summary": {
            "history_import_forwards": 182,
            "confirmation_forwards": 0,
            "unfinished_jobs": [],
        }, "policy": read_json(root / policy_relative)},
        fake_history,
    )
    expected = expected_forwards(args.artifacts, args.phase, args.arm)
    require(args.n_forward == expected,
            f"dispatcher forward count differs from manifest {expected}")
    repo = root
    worker_relative = next(
        relative for relative in bundle["files"] if relative.endswith("/worker.py")
    )
    worker_path = (repo / worker_relative).resolve()
    require(worker_path.is_relative_to(repo) and worker_path.is_file(),
            "bundle worker path is missing or outside repository")
    require(file_sha(worker_path) == bundle["files"][worker_relative],
            "bundle worker SHA mismatch")
    from worker import execute
    args.bundle_sha256 = checked["bundle_sha256"]
    result = execute(args)
    require(result.get("n_forward") == expected, "worker returned wrong forward count")
    result_manifest = Path(result.get("result_manifest", "")).resolve()
    result_sha = result.get("result_sha256")
    require(
        result_manifest.is_relative_to(args.result_root.resolve())
        and result_manifest.is_file()
        and isinstance(result_sha, str)
        and file_sha(result_manifest) == result_sha,
        "worker result manifest is missing, outside result root, or has a bad SHA",
    )
    require(
        result.get("repair_result_manifest") == str(result_manifest)
        and result.get("repair_result_sha256") == result_sha,
        "worker did not provide the S2B repair-result manifest handoff",
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GateError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        raise SystemExit(2)
