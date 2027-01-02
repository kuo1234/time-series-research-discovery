#!/usr/bin/env python3
"""Opus CUT: label-free provenance check for g2 (G7f61bb) inputs: pairwise share of bit-identical
raw points and Pearson correlation over the common length and over [2046, 2406) (B0's top-1
competitor region). Provenance only; no readout uses raw values.
Run on lab: python g2_base_overlap.py --series <dir> --aliases <csv> --out out/g2_base_overlap.csv"""
import argparse, csv, hashlib, itertools
import numpy as np


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()[:24]


ap = argparse.ArgumentParser()
ap.add_argument("--series", required=True)
ap.add_argument("--aliases", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
R = [r for r in csv.DictReader(open(a.aliases)) if r["group"].startswith("G7f61bb")]
rep = {}
for r in sorted(R, key=lambda r: int(r["train_end"])):  # one representative ID per input SHA
    rep.setdefault(r["input_sha256"], r["id"])
X = {}
for sha_, sid in rep.items():
    with np.load(f"{a.series}/{key(sid)}.npz", allow_pickle=False) as f:
        assert str(f["id"].item()) == sid
        X[sid] = f["x"].reshape(-1).astype(np.float64)  # raw values only; labels not read
out = []
for i, j in itertools.combinations(sorted(X), 2):
    n = min(len(X[i]), len(X[j]))
    eq = X[i][:n] == X[j][:n]
    out.append({"id_i": i, "id_j": j, "n": n, "equal_frac": round(float(eq.mean()), 6),
                "equal_frac_2046_2406": round(float(eq[2046:2406].mean()), 6),
                "corr": round(float(np.corrcoef(X[i][:n], X[j][:n])[0, 1]), 6),
                "corr_2046_2406": round(float(np.corrcoef(X[i][2046:2406], X[j][2046:2406])[0, 1]), 6)})
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
    w.writeheader(); w.writerows(out)
print(len(X), "inputs", len(out), "pairs")
