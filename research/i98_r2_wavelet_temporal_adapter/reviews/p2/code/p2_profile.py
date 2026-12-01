"""Descriptive (not pre-registered): robust-z score profile vs distance from the weak-event centre on WS series (E1, H1), strong event
+-32 excluded; seeds averaged.  usage: python p2_profile.py <scores_dir> <out_csv>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sd, out = Path(sys.argv[1]), Path(sys.argv[2])
L = json.loads((sd / "labels.json").read_text())
B = np.load(sd / "baselines.npz")
BINS = [(0, 4), (4, 16), (16, 40), (40, 80), (80, 160), (160, 300)]
ARMS = ["P1NONE", "A2", "A3", "A4", "A5", "A6"]
D = {a: [np.load(sd / f"{a}_s{s}.npz") for s in range(3)] for a in ARMS}


def rz(s):
    m = np.median(s)
    return (s - m) / (1.4826 * np.median(np.abs(s - m)) + 1e-12)


rows = []
for k, lab in L.items():
    st = k.split("|")[0]
    if st not in ("E1", "H1") or "|WS|" not in k:
        continue
    w = [e for e in lab["events"] if e["cls"] == "weak"][0]
    c = (w["start"] + w["end"]) // 2
    ok = np.ones(1440, bool)
    for e in lab["events"]:
        if e["cls"] == "strong":
            ok[max(0, e["start"] - 32):e["end"] + 32] = False
    d = np.abs(np.arange(1440) - c)
    srcs = {"BASE_LMP": B[k + "::BASE_LMP"], "BASE_P": B[k + "::BASE_P"]}
    for a in ARMS:
        for ro in ("LMP", "P"):
            srcs[f"{a}[{ro}]"] = np.mean([z[k + "::" + ro] for z in D[a]], 0)
    for name, s in srcs.items():
        z = rz(s)
        for lo, hi in BINS:
            m = (d >= lo) & (d < hi) & ok
            if m.any():
                rows.append(dict(set=st, key=k, arm=name, bin=f"{lo}-{hi}", med_z=float(np.median(z[m]))))
df = pd.DataFrame(rows)
t = df.groupby(["set", "arm", "bin"]).med_z.mean().unstack("bin")[[f"{lo}-{hi}" for lo, hi in BINS]].round(2)
t.to_csv(out)
print(t.to_string())
