"""Summarize the frozen run's sealed-score parity, budget and runtime."""
import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("scoring", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load = lambda name: json.loads((args.run / name).read_text())
    plan, cache = load("plan.json"), load("cache_manifest.json")
    entries = cache["entries"]
    ledger = [json.loads(line) for line in (args.run / "attempts.jsonl").read_text().splitlines()]
    for status in ("submitted", "encoded"):
        rows = [row for row in ledger if row["type"] == status]
        assert [row["index"] for row in rows] == list(range(len(entries)))
        assert sum(row["images"] for row in rows) == plan["expected_images"]
    parity = pd.DataFrame(dict(base=e["base"], condition=e["cond"], arm=arm, **row)
                          for e in entries for arm, row in e["parity"].items())
    assert len(parity) == 576 and parity.passed.all()
    parity.to_csv(args.out / "sealed_parity_by_condition.csv", index=False)
    aggregate = parity.groupby("arm").agg(
        conditions=("passed", "size"), event_conditions=("ap_abs", "count"),
        max_point_abs=("max_abs", "max"), mean_point_abs=("mean_abs", "mean"), min_spearman=("rho", "min"),
        max_ap_abs=("ap_abs", "max"), max_vus_abs=("vus_abs", "max"),
    )
    aggregate.to_csv(args.out / "sealed_parity_summary.csv")
    match = pd.read_csv(args.scoring / "matching_diagnostics.csv")
    totals = dict(
        actual_images=cache["encoded_images"], budget_images=plan["expected_images"], conditions=len(entries),
        global_images=21 * len(entries), tile_images=84 * len(entries),
        interrupted_or_retried_conditions=0, cache_bytes=sum(e["cache_bytes"] for e in entries),
        render_encode_seconds=sum(e["render_encode_seconds"] for e in entries),
        replay_seconds=sum(e["replay_seconds"] for e in entries),
        scoring_diagnostics_seconds=float(match.seconds.sum()),
        joint_grid_max_abs=float(match.joint_grid_max_abs.max()),
        joint_stitch_max_abs=float(match.joint_stitch_max_abs.max()),
    )
    (args.out / "budget_and_runtime.json").write_text(json.dumps(totals, indent=2) + "\n")


if __name__ == "__main__":
    main()
