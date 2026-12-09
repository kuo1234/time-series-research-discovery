"""Fail-closed EDB preparation authorization gate."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


AUTHORIZATION_FILENAME = "owner_authorization_v1.json"
REQUIRED_FIELDS = {
    "schema_version",
    "authorization_status",
    "source",
    "authorization_version",
    "research_purpose",
    "release_scope",
    "owner_name",
    "owner_confirmed_at_utc",
    "owner_attestation",
    "citation",
    "no_redistribution",
    "p5_development_gate",
}


class EDBPreparationBlocked(RuntimeError):
    pass


def require_owner_authorization(
    metadata_dir: Path,
    *,
    require_p5_gate: bool = True,
) -> dict[str, Any]:
    """Require Owner rights; optionally require the P5 development gate.

    E1-E metadata/format audits are permitted before P5 gate passage.
    P5 encode/grid/RR-feature preparation and label release must use the
    default ``require_p5_gate=True``.
    """
    path = metadata_dir / AUTHORIZATION_FILENAME
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EDBPreparationBlocked(
            "EDB_PREPARATION_BLOCKED: owner authorization is absent or invalid"
        ) from exc
    if not isinstance(value, dict) or set(value) != REQUIRED_FIELDS:
        raise EDBPreparationBlocked(
            "EDB_PREPARATION_BLOCKED: owner authorization schema mismatch"
        )
    nonempty = (
        "source",
        "authorization_version",
        "research_purpose",
        "owner_name",
        "owner_confirmed_at_utc",
        "owner_attestation",
        "citation",
    )
    if (
        value["schema_version"] != "EDB_OWNER_AUTHORIZATION_V1"
        or value["authorization_status"] != "CONFIRMED"
        or value["release_scope"]
        != "AGGREGATE_METRICS_AND_GROUP_LEVEL_DIFFERENCES"
        or value["no_redistribution"] is not True
        or (
            require_p5_gate
            and value["p5_development_gate"] != "PASS"
        )
        or any(
            not isinstance(value[field], str) or not value[field].strip()
            for field in nonempty
        )
    ):
        raise EDBPreparationBlocked(
            "EDB_PREPARATION_BLOCKED: owner confirmation or required P5 gate is pending"
        )
    return value
