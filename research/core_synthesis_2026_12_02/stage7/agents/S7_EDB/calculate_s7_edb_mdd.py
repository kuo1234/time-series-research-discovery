#!/usr/bin/env python3
"""Calculate the preregistered S7-EDB MDD from a later DEV results artifact."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from s7_edb_unseal_orchestrator import calculate_mdd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev-group-differences",
        type=Path,
        required=True,
        help="JSON with group_differences (final - B0, OOF) finite values",
    )
    parser.add_argument(
        "--effective-edb-groups",
        type=int,
        required=True,
        help="the final analysis group's effective n",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        source = json.loads(args.dev_group_differences.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        parser.error(f"invalid DEV group-difference artifact: {exc}")
    if not isinstance(source, dict) or source.get("schema_version") != (
        "S7_EDB_DEV_GROUP_DIFFERENCES_V1"
    ):
        parser.error("unsupported DEV group-difference schema")
    result = calculate_mdd(
        dev_group_differences=source.get("group_differences", []),
        effective_edb_groups=args.effective_edb_groups,
    )
    result["dev_artifact_sha256"] = __import__("hashlib").sha256(
        args.dev_group_differences.read_bytes()
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"schema_version": result["schema_version"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
