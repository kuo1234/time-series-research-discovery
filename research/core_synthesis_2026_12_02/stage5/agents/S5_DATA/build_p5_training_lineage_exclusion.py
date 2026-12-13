#!/usr/bin/env python3
"""Rebuild the opaque-name E1-A training-lineage exclusion manifest.

Raw E21 names are streamed to the remote custodian only for HMAC generation.
Neither the names nor the HMAC secret are printed or written to this repository.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
E21 = ROOT / "stage4/agents/S4_MAIN/e21_list.csv"
GROUPS = ROOT / "stage4/data_manifests/groups_v1.csv"
DEV_A_FOLDS = ROOT / "stage5/agents/S5_DATA/dev_a_kfold_groups_v1.csv"
OUTPUT = ROOT / "stage5/p5_training_lineage_exclusion_v1.csv"
SSH_TARGET = "kuo"
SSH_JUMP = "lab"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def normalized_stem(value: str) -> str:
    name = value.replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"\.[^.]*$", "", name).casefold()


def main() -> None:
    e21 = read_csv(E21)
    groups = read_csv(GROUPS)
    dev_a_folds = read_csv(DEV_A_FOLDS)
    manifest_by_stem = {normalized_stem(row["series_id"]): row for row in groups}
    joined = []
    for row in e21:
        manifest = manifest_by_stem.get(normalized_stem(row["name"]))
        if manifest is None:
            raise SystemExit("normalized E21/manifest join did not cover all E21 rows")
        joined.append((row, manifest))
    if len(joined) != 523:
        raise SystemExit("unexpected E21 row count")

    triggers: dict[str, set[str]] = defaultdict(set)
    for row in groups:
        text = " ".join(
            row.get(field, "")
            for field in (
                "series_id",
                "family",
                "group_family",
                "source_file",
                "archive_member_paths",
                "grouping_evidence",
                "corresponds_to",
            )
        ).casefold()
        if row["family"].casefold() == "ltdb" or row["group_family"].casefold() == "ltdb":
            triggers["LTDB"].add(row["group_id"])
        if "qtdbsel" in text:
            triggers["QTDB-derived"].add(row["group_id"])
        if "ltstdbs" in text:
            triggers["LTSTDB-derived"].add(row["group_id"])
    if set(triggers) != {"LTDB", "QTDB-derived", "LTSTDB-derived"}:
        raise SystemExit("lineage trigger families differ from frozen E1-A set")

    target_groups = set().union(*triggers.values())
    selected = [(row, manifest) for row, manifest in joined if row["group"] in target_groups]
    if len(selected) != 12 or len({row["group"] for row, _ in selected}) != 10:
        raise SystemExit("unexpected E1-A exclusion roster size")

    names = [row["name"] for row, _ in selected]
    remote_code = r'''import sys,json,hmac,hashlib,pathlib
key=pathlib.Path.home().joinpath("core2612/S5_DATA/edb_custody/private/training_name_hmac.key").read_bytes()
names=json.load(sys.stdin)
print(json.dumps([hmac.new(key,b"p5-training-series\0"+n.encode(),hashlib.sha256).hexdigest() for n in names]))'''
    remote_command = "python3 -c " + shlex.quote(remote_code)
    process = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-J", SSH_JUMP, SSH_TARGET, remote_command],
        input=json.dumps(names),
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    # The lab SSH login banner is not part of the HMAC response.
    tokens = json.loads(process.stdout.strip().splitlines()[-1])
    if len(tokens) != len(selected) or len(set(tokens)) != len(tokens):
        raise SystemExit("remote HMAC output failed validation")

    output_rows = []
    for (row, _), token in zip(selected, tokens):
        families = sorted(family for family, members in triggers.items() if row["group"] in members)
        output_rows.append(
            {
                "name": "hmac-sha256:" + token,
                "group": row["group"],
                "split": row["split"],
                "stratum": row["stratum"],
                "family": "+".join(families),
                "reason": "E1-A: exclude entire source group; source lineage includes "
                + ", ".join(families)
                + "-derived DEV series.",
            }
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["name", "group", "split", "stratum", "family", "reason"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(output_rows)

    removed_groups = {row["group"] for row, _ in selected}
    fold_by_group = {row["group_id"]: int(row["fold_id"]) for row in dev_a_folds}

    def fold_id(split: str, group_id: str) -> int:
        if split == "DEV-A":
            return fold_by_group[group_id]
        return int(hashlib.sha256(f"{group_id}|S5P4|20261208".encode()).hexdigest()[:8], 16) % 5 + 1

    fold_counts = {}
    for split in ("DEV-A", "DEV-B"):
        before = {
            fold: len(
                {
                    row["group"]
                    for row in e21
                    if row["split"] == split and fold_id(split, row["group"]) == fold
                }
            )
            for fold in range(1, 6)
        }
        after = {
            fold: len(
                {
                    row["group"]
                    for row in e21
                    if row["split"] == split
                    and row["group"] not in removed_groups
                    and fold_id(split, row["group"]) == fold
                }
            )
            for fold in range(1, 6)
        }
        fold_counts[split] = {
            "before": {str(key): value for key, value in before.items()},
            "after": {str(key): value for key, value in after.items()},
        }

    report = {
        "join": "basename-strip-final-extension-casefold",
        "e21_rows_joined": len(joined),
        "excluded_rows": len(output_rows),
        "excluded_groups": len(removed_groups),
        "remaining_rows": len(e21) - len(output_rows),
        "remaining_groups": len({row["group"] for row in e21} - removed_groups),
        "fold_group_counts": fold_counts,
        "source_groups_by_family": {
            family: {
                "manifest_groups": len(members),
                "e21_groups": len(members & {row["group"] for row, _ in joined}),
            }
            for family, members in sorted(triggers.items())
        },
        "raw_names_exported": False,
        "hmac_secret_exported": False,
        "output": str(OUTPUT.relative_to(ROOT)),
    }
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
