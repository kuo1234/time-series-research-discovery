#!/usr/bin/env python3
"""Read-only canonical Stage-2 phase usage, caps, and pilot-end confirm headroom."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from canonical_ledger import CanonicalLedgerClient


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mirror",
        type=Path,
        default=Path(__file__).with_name("canonical_stage2.jsonl"),
    )
    parser.add_argument("--host", default="kuo")
    args = parser.parse_args()
    client = CanonicalLedgerClient(args.mirror, host=args.host)
    reconciliation = client.reconcile()
    if not reconciliation.get("match"):
        print(json.dumps(reconciliation, indent=2, sort_keys=True), file=sys.stderr)
        return 2
    summary = reconciliation["canonical_summary"]
    policy = reconciliation["policy"]
    caps = policy["forward_caps"]
    report = {
        "canonical_mirror_match": True,
        "total": {
            "used_or_reserved": summary["total_forwards"],
            "cap": caps["all_stage2"],
            "remaining": caps["all_stage2"] - summary["total_forwards"],
        },
        "exploration": {
            "used_or_reserved": summary["exploration_forwards"],
            "cap": caps["exploration"],
            "remaining": caps["exploration"] - summary["exploration_forwards"],
        },
        "phase_usage": summary["phase_caps"],
        "confirm": {
            "used_or_reserved": summary["confirmation_forwards"],
            "current_cap": summary["confirmation_allocated_cap"],
            "current_remaining": (
                summary["confirmation_allocated_cap"]
                - summary["confirmation_forwards"]
            ),
            "base_protected_cap": summary["confirmation_base_cap"],
            "extra_allocation": summary["confirmation_extra_allocation"],
            "maximum_cap_if_pilot_closed_now": summary[
                "pilot_end_confirmation_max_if_no_allocation"
            ],
        },
        "gpu_device_hours_used_or_reserved": summary[
            "gpu_device_hours_used_or_reserved"
        ],
        "gpu_device_hours_cap": policy["gpu_device_hours_cap"],
        "unfinished_jobs": summary["unfinished_jobs"],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
