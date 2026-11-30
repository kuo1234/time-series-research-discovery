"""Evaluate a score at the exact positions of its normal paired packet."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from evaluate import load_unit
from frequency_fixture import cases
from probe import read
import i94_eval as ev


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    manifest = read(args.store / "manifest.json")
    units = {u["unit"]: u for u in manifest["cases"]}
    paired, diagnostic, rows = {}, [], []
    for r in cases():
        unit, cond = r["base"], r["cond"]
        if cond in ("N0", "N1"):
            continue
        if unit not in paired:
            paired[unit] = load_unit(args.store, units[unit])[0]
        scores = paired[unit]
        comparison = r["details"]["comparison"]
        lo, hi = comparison["start"], comparison["end"]
        d = r["details"]
        diagnostic.append(dict(unit=unit, cond=cond, width=hi - lo, **d["match"]["event_over_normal"],
                               **{f"component_{k}": v for k, v in d["component_match"]["event_over_normal"].items()}))
        for k in scores:
            arm, current = k.split("|", 1)
            if current != cond:
                continue
            si = (rankdata(scores[k]) / len(scores[k]))[lo:hi]
            sn = (rankdata(scores[f"{arm}|{comparison['cond']}"]) / len(scores[k]))[lo:hi]
            rows.append(dict(unit=unit, cond=cond, arm=arm, width=hi - lo, event_mean_rank=si.mean(),
                             normal_mean_rank=sn.mean(), event_minus_normal=(si - sn).mean(),
                             fraction_win=np.mean(si > sn)))
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(diagnostic).to_csv(args.out / "frequency_match_diagnostics.csv", index=False)
    full = pd.DataFrame(rows)
    full.to_csv(args.out / "paired_packets.csv", index=False)
    stats = []
    for (arm, cond), table in full.groupby(["arm", "cond"]):
        d = table.set_index("unit")
        stats.append(dict(arm=arm, cond=cond,
                          **ev.paired_bootstrap(d.event_mean_rank.to_dict(), d.normal_mean_rank.to_dict())))
    pd.DataFrame(stats).rename(columns={"frac_gt0": "frac_boot_gt0"}).to_csv(args.out / "paired_packet_summary.csv", index=False)


if __name__ == "__main__":
    main()
