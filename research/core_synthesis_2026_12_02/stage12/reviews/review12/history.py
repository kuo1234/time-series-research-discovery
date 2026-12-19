"""Backtests on previously exposed curves. No new subjects or GPU work.

LUDB 1.0.1 derived data, Kalyakulina et al., PhysioNet, ODC-By 1.0,
https://doi.org/10.13026/eegm-h675 . Group counts only.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from replay import REPS, coefficients, digest, features, read, require
from variants import proposals

sys.path.extend(
    str(Path(__file__).resolve().parents[1] / r) for r in ("review11", "review10")
)
import period_audit
import portable


def backtest(pack, prior, folder, ludb, out):
    rows, _, _, m = read(pack)
    require(digest(prior.read_bytes()) == portable.SHA, "PERIOD11")
    with np.load(prior, allow_pickle=False) as data:
        x = data["curves"]
        old = json.loads(data["meta"].tobytes())
    roster = portable.corrected(portable.design.roster())
    require(
        old["reps"] == REPS and not set(old["inputs"]) & set(m["inputs"]), "identities"
    )
    for k in ("grid", "noise"):
        require(not {r[k] for r in roster} & {r[k] for r in rows}, k)
    task = np.array([r["task"] for r in roster])
    t = np.array([r["p"] for r in roster], float)
    a = np.array([r["alpha"] for r in roster])
    h = (task == "B") & (a == 0)
    t[h] /= 2
    masks = {
        "D": task == "D",
        "near": (task == "D") & (t <= 48),
        "true_half": h,
        "weak_B": (task == "B") & (a == 0.15),
        "negative": task == "negative",
    }
    results = []

    def evaluate(name, n6, t, groups, x6=None):
        f = features(n6)
        f["coef"] = coefficients(n6, f["b"])
        for k, p in proposals(n6 if x6 is None else x6, n6, f).items():
            if x6 is None and k in ("gate_only", "dual", "slope2"):
                continue
            for g, mask in groups.items():
                results.append(
                    [
                        name,
                        k,
                        g,
                        mask.sum(),
                        np.sum(mask & (p > 0)),
                        ""
                        if g == "negative"
                        else np.sum(mask & (p > 0) & (abs(p - t) * 10 <= t)),
                    ]
                )

    evaluate("P11.N6", x[:, 13], t, masks, x[:, 5])
    evaluate("P11.N12", x[:, 15], t, masks)
    for name, v, w, t, _ in period_audit.synthetic(folder):
        evaluate(
            name + ".N12",
            v,
            t,
            {
                "stable": np.isfinite(t),
                "negative": np.isin(w, ["negative", *portable.design.NEG]),
            },
        )
    v, g, t, _ = period_audit.real(ludb)
    evaluate("LUDB.N12", v, t, {"stable": g == "stable"})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "history.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["data", "rule", "group", "n", "answered", "hit10"])
        writer.writerows(results)


if __name__ == "__main__":
    backtest(*map(Path, sys.argv[1:]))
