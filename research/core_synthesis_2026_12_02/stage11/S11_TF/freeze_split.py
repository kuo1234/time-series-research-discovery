#!/usr/bin/env python3
"""Freeze the S11_TF source-group development/validation split."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
MANIFEST = REPO / "research/core_synthesis_2026_12_02/stage4/data_manifests"
S7_P2 = REPO / "research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase2_formal/s7_p2_oof_evaluation.json"
SPLIT_DOMAIN = "S11_TF_DEV_SPLIT_V1|"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    source_rows = rows(MANIFEST / "groups_v1.csv")
    group_by_file = {Path(row["series_id"]).name: row["group_id"] for row in source_rows}
    result_ids = set(
        json.loads(S7_P2.read_text(encoding="utf-8"))["candidate_budget_p1"]["B0"]["per_series"]
    )
    dev_rows = rows(MANIFEST / "dev_series_v1.csv")
    group_by_id = {}
    for row in dev_rows:
        if row["id"] in result_ids:
            group = group_by_file.get(Path(row["source_file"]).name)
            if not group:
                raise ValueError(f"{row['id']}: source-group mapping missing")
            group_by_id[row["id"]] = group
    if set(group_by_id) != result_ids:
        raise ValueError("DEV result IDs and source-group manifest differ")
    groups = sorted(set(group_by_id.values()))
    if len(groups) != 286:
        raise ValueError(f"expected 286 source groups, got {len(groups)}")
    ordered = sorted(
        groups,
        key=lambda group: (
            hashlib.sha256((SPLIT_DOMAIN + group).encode("utf-8")).hexdigest(),
            group,
        ),
    )
    development_groups = ordered[: len(ordered) // 2]
    validation_groups = ordered[len(ordered) // 2 :]
    development_ids = sorted(
        sid for sid, group in group_by_id.items() if group in set(development_groups)
    )
    validation_ids = sorted(
        sid for sid, group in group_by_id.items() if group in set(validation_groups)
    )
    if set(development_ids) & set(validation_ids) or len(development_ids) + len(validation_ids) != 586:
        raise ValueError("split is not a complete, disjoint 586-ID partition")
    split = {
        "schema": "s11-tf-dev-group-split-v1",
        "split_domain": SPLIT_DOMAIN,
        "algorithm": "sort unique group_id by (sha256(domain + group_id), group_id); first floor(G/2) development",
        "groups_total": len(groups),
        "development_group_count": len(development_groups),
        "validation_group_count": len(validation_groups),
        "development_group_ids": development_groups,
        "validation_group_ids": validation_groups,
        "development_series_ids": development_ids,
        "validation_series_ids": validation_ids,
        "development_group_ids_sha256": hashlib.sha256("\n".join(development_groups).encode()).hexdigest(),
        "validation_group_ids_sha256": hashlib.sha256("\n".join(validation_groups).encode()).hexdigest(),
        "development_series_ids_sha256": hashlib.sha256("\n".join(development_ids).encode()).hexdigest(),
        "validation_series_ids_sha256": hashlib.sha256("\n".join(validation_ids).encode()).hexdigest(),
    }
    path = HERE / "split_manifest.json"
    path.write_text(json.dumps(split, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "groups": len(groups),
        "development_groups": len(development_groups),
        "validation_groups": len(validation_groups),
        "development_series": len(development_ids),
        "validation_series": len(validation_ids),
        "path": str(path),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
