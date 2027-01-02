"""Optional read-only check of a full compare_eval_review6.py JSON. No evaluation."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE.parent / "S12_FUSE/V"
RELEASE_SHA = "91b5a5a961f1721e086ff3b9461d2cf14ad25c23a436317ff21e3d07abd84fce"
PRIOR_SHA = "bb9b37af474c0add90c76f9bbabd06d3bb64ac6a5d304a4abe41bf6183970fcd"


def require(ok, why):
    if not ok:
        raise SystemExit(why)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(data):
    previous = V / "eval_review6.json"
    release = HERE / "pr123_v_fix240.csv"
    require(
        digest(previous) == PRIOR_SHA and digest(release) == RELEASE_SHA,
        "Snapshot or cohort SHA mismatch",
    )
    prior = json.loads(previous.read_text())
    with release.open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    keys = {r["key"] for r in rows}
    require(len(keys) == len(rows) == 450, "Unexpected roster size")
    for field in ("systems", "old", "new"):
        require(data.get(field) == prior[field], f"{field} differs from snapshot")
    require(digest(V / "eval_part_v.py") == data["new"], "Evaluator SHA mismatch")
    scores = data["scores"]
    require(
        set(scores) == keys,
        f"Incomplete or incorrect roster ({len(scores)} of 450 keys supplied)",
    )
    require(
        all(re.fullmatch("[a-f0-9]{64}", s) for s in scores.values()),
        "Invalid score digest",
    )
    require(
        prior["scores"].items() <= scores.items(),
        "One of the original 412 score hashes changed",
    )
    counts = [
        len(range(int(r["train_end"]), int(r["T"]) // 60 * 60 - 239, 60)) for r in rows
    ]
    require(
        sum(counts) == data["candidates"] == 390812
        and sum((n + 99) // 100 for n in counts) == data["budget"] == 4131,
        "Candidate or budget mismatch",
    )
    require(
        data["changes"] == [], "Selection differences reported; review every change"
    )
    combined = hashlib.sha256("\n".join(sorted(scores.values())).encode()).hexdigest()
    print(
        "Complete comparison, 450 x 7, zero reported changes. Compare with dry-run scores_sha256",
        combined,
    )
    print(
        "This checks the report and its bindings only. No score or label file opened."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    check(json.loads(parser.parse_args().comparison.read_text()))
