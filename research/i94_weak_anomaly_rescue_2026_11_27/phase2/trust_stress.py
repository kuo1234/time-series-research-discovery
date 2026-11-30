"""Probe RCTR range trust on long plateaux and benign changes, without encoding."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for subdir in ("phase1/eval_fixture", "phase2_wip/reference_coordinates"):
    sys.path.insert(0, str(ROOT / subdir))
import i94_fixture as fx
from i94_rctr import select_trusted


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for base in fx.bases("DEV"):
        for cond in ("N0", "BEN_AMP", "BEN_LVL", "SHIFT240_a3", "SHIFT360_a3"):
            is_event = cond.startswith("SHIFT")
            case = fx.build(base, "S", strong=cond, pos="SAME") if is_event else fx.build(base, cond)
            starts = np.asarray(fx.STARTS)
            if is_event:
                event, = case["labels"]["events"]
                overlap = (starts < event["end"]) & (starts + fx.WIN > event["start"])
                plateau = (starts >= event["start"] + 2) & (starts + fx.WIN <= event["end"] - 2)
            else:
                overlap = plateau = np.zeros(len(starts), dtype=bool)
            for rho in (1.5, 2, 3):
                trust = select_trusted(case["x"], rho)["trust"]
                rows.append({"base": base.name, "gen": base.gen, "cond": cond, "rho": rho,
                             "n_views": len(trust), "n_rejected": int((~trust).sum()),
                             "n_anomaly_views": int(overlap.sum()), "n_anomaly_trusted": int(trust[overlap].sum()),
                             "n_plateau_views": int(plateau.sum()), "n_plateau_trusted": int(trust[plateau].sum())})
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
