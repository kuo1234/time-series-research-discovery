#!/usr/bin/env python3
"""Apply the frozen S5-P5 development decision table from D-A and D-B only."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path, expected_status: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required frozen development artifact is missing: {path}")
    value = json.loads(path.read_text())
    if (
        value.get("status") != expected_status
        or value.get("lineage_manifest_sha256", LINEAGE_SHA256) != LINEAGE_SHA256
    ):
        raise RuntimeError(f"Invalid frozen report receipt: {path}")
    return value


def make_decision() -> dict:
    output = P5_RESULTS / "p5_dev_decision.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite the frozen decision: {output}")
    da_path = P5_RESULTS / "d_a_evaluation.json"
    db_path = P5_RESULTS / "d_b_evaluation.json"
    da = _load(da_path, "PASS_DA_DEVELOPMENT_EVALUATION")
    db = _load(db_path, "PASS_DB_DEVELOPMENT_EVALUATION")
    if (
        da.get("metadata_pool_audit", {})
        .get("lineage_exclusion", {})
        .get("manifest_sha256")
        != LINEAGE_SHA256
        or db.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or da.get("s1_expert_input_fix") is not True
        or db.get("s1_expert_input_fix") is not True
    ):
        raise RuntimeError("D-A/D-B lineage audit does not match the frozen manifest")
    if db.get("EDB_accessed") is not False:
        raise RuntimeError("D-B development decision must not access EDB")

    g1 = da.get("G1", {})
    g2 = db.get("G2_pass", {})
    da_rr = da.get("RR_selection_DA", {})
    db_rr = db.get("RR_selection_INCART", {})
    rr_pass = bool(
        g1.get("EGR-RR", {}).get("passed")
        and g2.get("EGR-RR")
        and da_rr.get("all_pass")
        and db_rr.get("passed")
    )
    old_pass = bool(
        g1.get("EGR-old", {}).get("passed")
        and g2.get("EGR-old")
    )
    if rr_pass:
        selected = "EGR-RR"
        status = "SELECT_EGR_RR"
        reason = "EGR-RR passed G1, G2, and all three frozen RR selection conditions."
    elif old_pass:
        selected = "EGR-old"
        status = "SELECT_EGR_OLD"
        reason = "EGR-RR did not pass the full rule; EGR-old passed G1 and G2."
    else:
        selected = None
        status = "STOP"
        reason = "Neither registered candidate passed its frozen development conditions."

    # E1-E/E1-F require the lineage-filtered DEV manifest for any future
    # final-model fit.  This round deliberately stops before such training.
    receipts = {
        "d_a_evaluation": {"path": str(da_path), "sha256": _sha256(da_path)},
        "d_b_evaluation": {"path": str(db_path), "sha256": _sha256(db_path)},
    }
    report = {
        "status": "PASS_P5_DEVELOPMENT_DECISION",
        "amendment": "E1-H",
        "decision": status,
        "selected_candidate": selected,
        "reason": reason,
        "frozen_rule": {
            "EGR-RR": "D-A G1 and D-B G2 and D-A RR-vs-shuffle >= .01 and D-A RR-vs-old >= .01 and D-B INCART RR-vs-old >= 0",
            "EGR-old": "D-A G1 and D-B G2",
            "tie_break": "EGR-RR priority if both pass",
        },
        "gates": {
            "EGR-RR_G1": bool(g1.get("EGR-RR", {}).get("passed")),
            "EGR-RR_G2": bool(g2.get("EGR-RR")),
            "EGR-RR_DA_RR_selection": bool(da_rr.get("all_pass")),
            "EGR-RR_DB_INCART_RR_selection": bool(db_rr.get("passed")),
            "EGR-old_G1": bool(g1.get("EGR-old", {}).get("passed")),
            "EGR-old_G2": bool(g2.get("EGR-old")),
        },
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "artifact_receipts": receipts,
        "probe_policy": {
            "decision_inputs": "D-A G1, D-B G2, and the frozen RR selection conditions only",
            "P-REF": "reported separately; not a decision prerequisite",
            "P-REAL": "reported separately; not a decision prerequisite",
            "MP4b": "not run per E1-H",
        },
        "scope_boundary": {
            "final_model_training_performed": False,
            "EDB_preparation_performed": False,
            "EDB_scoring_authorized": False,
            "EDB_accessed": False,
        },
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("decide",))
    parser.parse_args()
    print(json.dumps(make_decision(), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
