#!/usr/bin/env python3
"""Reconstruct the 52 all-expert-miss single-event IDs from committed S7 results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
STAGE7 = REPO / "research/core_synthesis_2026_12_02/stage7"
MANIFEST = REPO / "research/core_synthesis_2026_12_02/stage4/data_manifests"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    dev_rows = read_csv(MANIFEST / "dev_series_v1.csv")
    group_rows = read_csv(MANIFEST / "groups_v1.csv")
    group_by_file = {
        Path(row["series_id"]).name: row for row in group_rows
    }

    evaluation_paths = {
        "P2": STAGE7 / "agents/S7_RUN/phase2_formal/s7_p2_oof_evaluation.json",
        "P3": STAGE7 / "agents/S7_RUN/phase3_formal/s7_p3_oof_evaluation.json",
        "P4": STAGE7 / "agents/S7_RUN/phase4_formal/s7_p4_oof_evaluation.json",
    }
    p2 = read_json(evaluation_paths["P2"])["candidate_budget_p1"]
    p3 = read_json(evaluation_paths["P3"])["candidate_budget_p1_percent"]
    p4 = read_json(evaluation_paths["P4"])["candidate_budget_p1"]
    candidate_results = {
        "B0": p2["B0"],
        "P1": p2["P1"],
        "P2": p2["P2"],
        "APP": p2["APP"],
        "gate-only": p2["gate-only"],
        "P3-RANK": p3["P3-RANK"],
        "P3-PATH": p3["P3-PATH"],
        "P4-SERIES": p4["P4-SERIES"],
        "P4-ROUTE": p4["P4-ROUTE"],
    }
    methods = list(candidate_results)
    ids = set(candidate_results["B0"]["per_series"])
    if len(ids) != 586 or any(set(row["per_series"]) != ids for row in candidate_results.values()):
        raise ValueError("submitted candidate-budget results do not share the 586-ID DEV set")
    if any(row["candidate_proportion"] != 0.01 for row in candidate_results.values()):
        raise ValueError("candidate budget differs from the specified 1% policy")

    records = {}
    for row in dev_rows:
        sid = row["id"]
        if sid not in ids:
            continue
        source = group_by_file.get(Path(row["source_file"]).name)
        if source is None:
            raise ValueError(f"{sid}: source group/raw SHA missing from groups_v1.csv")
        records[sid] = {
            "id": sid,
            "dataset": row["dataset"],
            "family": row["family"],
            "event_count": int(row["event_count"]),
            "group_id": source["group_id"],
            "raw_sha256": source["raw_sha256"],
        }
    if set(records) != ids:
        raise ValueError(f"manifest/result mismatch: {len(ids - set(records))} missing")

    ucr = {
        sid for sid, row in records.items()
        if row["dataset"] == "UCR-Archive-2021"
    }
    tsb_single = {
        sid for sid, row in records.items()
        if row["dataset"] == "TSB-AD-U" and row["event_count"] == 1
    }
    ucr_sha = {records[sid]["raw_sha256"] for sid in ucr}
    duplicate_tsb = {
        sid for sid in tsb_single if records[sid]["raw_sha256"] in ucr_sha
    }
    deduped = ucr | (tsb_single - duplicate_tsb)
    if (len(ucr), len(tsb_single), len(duplicate_tsb), len(deduped)) != (243, 161, 69, 335):
        raise ValueError(
            "single-event reconstruction counts differ: "
            f"UCR={len(ucr)}, TSB-single={len(tsb_single)}, "
            f"duplicate-TSB={len(duplicate_tsb)}, deduped={len(deduped)}"
        )

    all_miss = {
        sid for sid in deduped
        if all(
            float(candidate_results[method]["per_series"][sid]["event_recall_p1"]) == 0.0
            for method in methods
        )
    }
    if len(all_miss) != 52:
        raise ValueError(f"expected 52 all-method misses, reconstructed {len(all_miss)}")

    output = {
        "schema": "s11-tf-reconstructed-52-v1",
        "source_files": {
            "candidate_budget_results": {
                key: str(path.relative_to(REPO)) for key, path in evaluation_paths.items()
            },
            "dev_manifest": str((MANIFEST / "dev_series_v1.csv").relative_to(REPO)),
            "source_groups": str((MANIFEST / "groups_v1.csv").relative_to(REPO)),
        },
        "candidate_policy": {
            "window": 240,
            "stride": 60,
            "budget": "max(1, ceil(0.01 * number_of_complete_windows))",
            "nms_distance": 120,
            "event_hit": "a selected 240-point window overlaps the event",
            "methods": methods,
            "per_series_recall_source": "submitted S7 candidate_budget_p1 per-series results",
        },
        "cohort_counts": {
            "all_s7_dev_ids": len(ids),
            "ucr_single_event": len(ucr),
            "tsb_single_event_before_dedup": len(tsb_single),
            "duplicate_tsb_signals_removed": len(duplicate_tsb),
            "deduplicated_single_event_sequences": len(deduped),
            "all_nine_methods_miss": len(all_miss),
        },
        "duplicate_tsb_ids_removed": sorted(duplicate_tsb),
        "all_miss_52": [
            {
                **records[sid],
                "event_recall_p1_by_method": {
                    method: candidate_results[method]["per_series"][sid]["event_recall_p1"]
                    for method in methods
                },
            }
            for sid in sorted(all_miss)
        ],
    }
    (HERE / "reconstructed_52.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (HERE / "reconstructed_52.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("id", "dataset", "family", "event_count", "group_id", "raw_sha256"),
        )
        writer.writeheader()
        for sid in sorted(all_miss):
            writer.writerow(records[sid])
    print(json.dumps(output["cohort_counts"], sort_keys=True))
    print(f"wrote {HERE / 'reconstructed_52.json'} and reconstructed_52.csv")


if __name__ == "__main__":
    main()
