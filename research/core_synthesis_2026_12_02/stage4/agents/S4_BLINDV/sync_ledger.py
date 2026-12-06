#!/usr/bin/env python3
"""Append this agent's remote pending ledger rows to the local Stage 4 ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pending", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for line in args.pending.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("agent") != "S4_BLINDV":
            raise ValueError("pending file contains a non-S4_BLINDV ledger row")
        rows.append(row)
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    print(f"appended {len(rows)} S4_BLINDV ledger rows to {args.ledger}")


if __name__ == "__main__":
    main()
