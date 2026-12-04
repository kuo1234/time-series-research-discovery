#!/usr/bin/env python3
"""Read-only snapshot and local/remote mirror check for the Stage-2 ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from canonical_ledger import CanonicalLedgerClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--host", default="kuo")
    args = parser.parse_args()
    client = CanonicalLedgerClient(args.mirror, host=args.host)
    print(json.dumps(client.reconcile(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
