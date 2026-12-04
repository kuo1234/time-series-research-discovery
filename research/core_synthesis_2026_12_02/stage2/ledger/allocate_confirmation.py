#!/usr/bin/env python3
"""Explicit one-time root-approved increase to the cumulative confirm cap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from canonical_ledger import CanonicalLedgerClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=int, required=True, help="new total confirm phase cap")
    parser.add_argument("--approved-by", required=True)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument(
        "--pilot-closed",
        action="store_true",
        help="root certifies all pilot phases are closed and no pilot retries remain",
    )
    parser.add_argument("--host", default="kuo")
    parser.add_argument(
        "--mirror",
        type=Path,
        default=Path(__file__).with_name("canonical_stage2.jsonl"),
    )
    args = parser.parse_args()
    client = CanonicalLedgerClient(args.mirror, host=args.host)
    response = client.allocate_confirmation(
        cap=args.cap,
        approved_by=args.approved_by,
        prereg_sha256=args.prereg_sha256,
        pilot_closed=args.pilot_closed,
    )
    print(json.dumps(response, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
