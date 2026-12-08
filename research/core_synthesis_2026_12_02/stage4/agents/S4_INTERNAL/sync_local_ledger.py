#!/usr/bin/env python3
"""Append this agent's remote ledger rows to the Stage 4 local ledger."""
import json
import sys
from pathlib import Path

LOCAL_LEDGER = Path(
    "/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/ledger/stage4_ledger.jsonl"
)


def key(row):
    return row.get("agent"), row.get("purpose"), row.get("inputs_sha256")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: sync_local_ledger.py <remote-ledger-entries.jsonl>")
    source = Path(sys.argv[1])
    records = [
        json.loads(line)
        for line in source.read_text().splitlines()
        if line.strip() and json.loads(line).get("agent") == "S4_INTERNAL"
    ]
    existing = set()
    if LOCAL_LEDGER.exists():
        for line in LOCAL_LEDGER.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("agent") == "S4_INTERNAL":
                    existing.add(key(row))
    new = [row for row in records if key(row) not in existing]
    LOCAL_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LOCAL_LEDGER.open("a") as f:
        for row in new:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"source_rows": len(records), "appended_rows": len(new), "local_ledger": str(LOCAL_LEDGER)}))


if __name__ == "__main__":
    main()
