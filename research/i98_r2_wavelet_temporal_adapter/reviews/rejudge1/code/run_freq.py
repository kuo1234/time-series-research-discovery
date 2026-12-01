"""Independent frequency-event check (numeric branches only, 0 encode).
Base: N0 of the 30 DEV bases (main vendor_i94 fixture). Add a persistent oscillation A*sin(phase(t)), A = 0.15*R_b.
Event segment [652, 748) (96 pts):
  FUP    period 24 -> 8 inside the segment (phase-continuous, same amplitude)
  FDOWN  period 8 -> 24 inside the segment (background period 8)
  PHASE  background period 16, phase flipped by pi at the segment start and back at the end (no freq/amp change)
  AMP    background period 16, amplitude x2 inside the segment (amplitude shortcut control)
  N_*    the matching background without event (for level reference only)
usage: python run_freq.py <vendor_dir> <out_csv>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import indep as ip  # noqa: E402

S0, S1 = 652, 748


def osc(T, periods, amps, flips=()):
    ph = np.cumsum(2 * np.pi / periods)
    for a, b in flips:
        ph[a:b] += np.pi
    return amps * np.sin(ph)


def cases(fx):
    out = []
    for b in fx.bases("DEV"):
        x0 = np.asarray(fx.conditions(b)["N0"]["x"], float)
        T = len(x0)
        A = 0.15 * b.rb
        one = np.ones(T)
        seg = np.zeros(T, bool)
        seg[S0:S1] = True
        P = {"FUP": np.where(seg, 8.0, 24.0), "FDOWN": np.where(seg, 24.0, 8.0), "PHASE": 16.0 * one, "AMP": 16.0 * one}
        Am = {"FUP": A * one, "FDOWN": A * one, "PHASE": A * one, "AMP": np.where(seg, 2 * A, A)}
        for c in P:
            x = x0 + osc(T, P[c], Am[c], flips=[(S0, S1)] if c == "PHASE" else ())
            out.append((b.gen + "_" + str(b.seed), b.gen, c, x, seg))
    return out


def main():
    vendor, out = sys.argv[1:3]
    sys.path.insert(0, vendor)
    import i94_eval as ev
    import i94_fixture as fx
    rows = []
    for base, gen, c, x, y in cases(fx):
        b = ip.branch_scores(x)
        for arm, s in b.items():
            rows.append(dict(base=base, gen=gen, cond=c, arm=arm, ap=ev.ap_tieaware(y, s), vus=ev.vus_pr(y.astype(int), s, 16),
                             evt_rank=float((s[y].max() > s[~y]).mean())))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(len(rows))


if __name__ == "__main__":
    main()
