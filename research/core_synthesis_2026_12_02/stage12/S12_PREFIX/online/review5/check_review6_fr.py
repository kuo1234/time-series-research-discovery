#!/usr/bin/env python3
"""Bind the new-code (review-6) future-replacement run to v3 (stdlib only).

For both FR targets (E1 ids), every arm's status and, for scored arms, the
prefix/test score SHA-256 of the unmodified input must equal v3 results.csv.
Usage: check_review6_fr.py data/review6_future_replacement.json [--check]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from approval import validate_future_replacement


def build(fr_path):
    fr = json.loads(Path(fr_path).read_text())
    historical = json.loads((HERE / "data/review6_approval.json").read_text())
    validate_future_replacement(fr, weights_sha=historical["weights_sha256"],
                                sources=historical["source_sha256"])
    with (HERE / "data" / "results.csv").open(newline="") as stream:
        v3 = {(r["id"], r["arm"]): r for r in csv.DictReader(stream) if r["source"] == "E1"}
    lines = ["# review-6 FR vs v3 (rebuilt by check_review6_fr.py)", "",
             f"- FR version: {fr.get('version')}; pass: {fr.get('pass')}; labels_read: {fr.get('labels_read')}",
             "", "target | as_of | arms | scored | K=1500 cross relabel (unavailable→not_run_by_design) | "
             "other status mismatches | score SHA mismatches",
             "---|---|---|---|---|---|---"]
    bad = 0
    for item in fr["targets"]:
        status_bad = sha_bad = scored = relabel = 0
        for arm, st in item["arm_status"].items():
            row = v3[(item["id"], arm)]
            if (arm.endswith("_K1500") and row["status"] == "unavailable"
                    and st["status"] == "not_run_by_design"):
                relabel += 1  # intended Review 6 relabel, not a score difference
            else:
                status_bad += row["status"] != st["status"]
            if st["status"] == "scored":
                scored += 1
                sha_bad += (row["prefix_score_sha256"], row["test_score_sha256"]) != (
                    st["prefix_score_sha256"], st["test_score_sha256"])
        bad += status_bad + sha_bad
        lines.append(f"{item['id']} | {item['as_of']} | {len(item['arm_status'])} | {scored} | "
                     f"{relabel} | {status_bad} | {sha_bad}")
    lines += ["", "**" + ("BOUND: new-code base scores equal v3" if bad == 0 else
                          f"NOT BOUND: {bad} mismatches") + "**"]
    return "\n".join(lines) + "\n", bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fr")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text, bad = build(args.fr)
    if args.check:
        ok = text == (HERE / "review6_fr_vs_v3.md").read_text()
        sys.stdout.write("FR_MATCH\n" if ok else "FR_DIFFER\n")
        raise SystemExit(0 if ok and not bad else 1)
    sys.stdout.write(text)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
