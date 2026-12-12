#!/usr/bin/env python3
"""Append this agent's remote pending ledger rows to the local Stage 4 ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def canonical(row: dict) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)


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

    existing = set()
    if args.ledger.exists():
        with args.ledger.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("agent") == "S4_BLINDV":
                    existing.add(canonical(row))
    to_append = []
    for row in rows:
        key = canonical(row)
        if key not in existing:
            to_append.append(row)
            existing.add(key)
    with args.ledger.open("a") as f:
        for row in to_append:
            f.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    print(
        f"appended {len(to_append)} S4_BLINDV ledger rows "
        f"({len(rows) - len(to_append)} already present) to {args.ledger}"
    )


if __name__ == "__main__":
    main()
