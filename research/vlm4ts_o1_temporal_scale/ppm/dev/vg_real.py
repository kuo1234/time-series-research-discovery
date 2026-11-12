"""Post-hoc (designed after seeing ash_real results; exploratory only) vision-gated residual fusion on saved scores.
VG: s = rz(V) + rz(R) * clip((rz(V)-1)/2, 0, 1);  VGmax: max(rz(V), rz(R)*g). Reads RUN/ash_20261105/scores (no encodes).
Usage: python vg_real.py <RUN> <OUT>"""
import sys, json, numpy as np, pandas as pd
import ash_real as A
def vg(V, r, lo=1.0, hi=3.0, mode="add"):
    a = A.rz(V); b = A.rz(r); g = np.clip((a - lo) / (hi - lo), 0, 1)
    return a + b * g if mode == "add" else np.maximum(a, b * g)
BASES = ["A0_M0", "A0_APk3_ovl", "A0_PHk3_ovl", "B7_APk3_ovl", "B7_PHk3_ovl"]
def one(args):
    G, ds, f = args
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    from sklearn.metrics import average_precision_score as AP
    data = A.ec_sets.data_dir(A.RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = A.gp.labels(data, f, an)
    x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
    z = dict(np.load(A.SC / f"{G}__{f}.npz")); r = np.abs(A.resid_z(x))
    sig = {}
    for b in BASES:
        sig[b] = z[b]; sig[b + "|VG"] = vg(z[b], r); sig[b + "|VGmax"] = vg(z[b], r, mode="max")
    row = {"group": G, "series": f}
    if not lab.any(): return row
    for k, s in sig.items():
        s = np.nan_to_num(np.asarray(s, float))
        row[f"AP|{k}"] = float(AP(lab, s)); row[f"VUS|{k}"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7])
    return row
if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(G, ds, f) for G in A.ec_sets.GROUPS for ds, f in A.ec_sets.members(A.RUN, G)]
    with Pool(18) as p: rows = p.map(one, jobs, chunksize=1)
    Pd = pd.DataFrame(rows); Pd.round(5).to_csv(A.OUT / "vg_per_series.csv", index=False)
    C = [(b + s, "A0_M0") for b in BASES for s in ("|VG", "|VGmax")] + [(b + "|VG", b) for b in BASES] + [("A0_PHk3_ovl", "A0_M0"), ("A0_PHk3_ovl", "A0_APk3_ovl")]
    summ = {}
    for G in A.ec_sets.GROUPS:
        q = Pd[(Pd.group == G) & Pd["VUS|A0_M0"].notna()]
        summ[G] = {"n": int(len(q)), "VUS": {c[4:]: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("VUS|")},
                   "AP": {c[3:]: round(float(q[c].mean()), 4) for c in q.columns if c.startswith("AP|")},
                   "contrasts_VUS": {f"{a} - {b}": A.boot(q[f"VUS|{a}"] - q[f"VUS|{b}"]) for a, b in C}}
    (A.OUT / "vg_summary.json").write_text(json.dumps(summ, indent=1)); print("VG done")
