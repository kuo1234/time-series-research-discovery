"""tea_budget.py -- label-aware matched-FP-budget scalar oracle (diagnostic only, NOT deployable).

For every series with events and every method: the lowest scalar tau with #(bg8 points > tau) <= B, where bg8 = points
outside every event +-8 and B = budget fraction x |bg8|.  Reports weak hit (max over weak +-8 > tau), strong coverage,
weak local contrast is not used.  Same rule as #101 erratum e1_oracle.budget_tau (ties may use fewer FP; recorded).

usage: python tea_budget.py <eval_dir> <p1_meta_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = (0.005, 0.01, 0.02, 0.04)


def budget_tau(bg, B):
    v = np.sort(bg)[::-1]
    if B <= 0:
        return float(v[0])
    if B >= len(v):
        return float(-np.inf)
    return float(v[B])     # strictly greater than v[B]: at most B points (fewer with ties)


def main():
    ed, md = Path(sys.argv[1]), Path(sys.argv[2])
    Z = np.load(ed / "scores.npz")
    rows = []
    metas = {}
    for key in Z.files:
        mth, base, cond = key.split("|", 2)
        if cond.split("|")[0] not in ("W", "S", "WS"):
            continue
        if base not in metas:
            metas[base] = json.loads((md / f"{base}.json").read_text())
        lab = metas[base][cond]["labels"]
        s = Z[key]
        ev = np.zeros(len(s), bool)
        for e in lab["events"]:
            ev[max(0, e["start"] - 8):e["end"] + 8] = True
        bg = s[~ev]
        for f in BUDGETS:
            B = int(np.floor(f * len(bg)))
            tau = budget_tau(bg, B)
            r = dict(method=mth, base=base, cond=cond, kind=cond.split("|")[0], budget=f, fp_used=int((bg > tau).sum()),
                     B=B)
            for cls in ("weak", "strong"):
                sp = [(e["start"], e["end"]) for e in lab["events"] if e["cls"] == cls]
                if sp:
                    a, b = sp[0]
                    r[f"hit_{cls}"] = float(s[max(0, a - 8):b + 8].max() > tau)
                    r[f"cover_{cls}"] = float((s[a:b] > tau).mean())
            rows.append(r)
    pd.DataFrame(rows).to_csv(ed / "budget_oracle.csv.gz", index=False)


if __name__ == "__main__":
    main()
