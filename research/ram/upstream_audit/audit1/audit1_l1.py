#!/usr/bin/env python3
"""AUDIT-1 L1 (sealed with protocol d1). Reads ONLY the hashed L0 outputs plus already-read labels.
usage: audit1_l1.py <RUN> <L0_OUT> <expected_l0_manifest_sha256> <OUT>"""
import sys, json, hashlib, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import audit1_core as C
RUN = pathlib.Path(sys.argv[1]).resolve(); L0 = pathlib.Path(sys.argv[2]).resolve(); EXP = sys.argv[3]; OUT = pathlib.Path(sys.argv[4]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
if sha(L0 / "l0_manifest.json") != EXP: print("L1_STOP manifest sha mismatch"); sys.exit(20)
man = json.loads((L0 / "l0_manifest.json").read_text())
for k, h in man.items():
    p = L0 / ("l0_summary.json" if k == "l0_summary.json" else f"series/{k.replace('/', '__')}.npz")
    if sha(p) != h: print("L1_STOP file sha mismatch", k); sys.exit(21)
summ = json.loads((L0 / "l0_summary.json").read_text())
if not summ["gate"]["pass"]: print("L1_STOP gate failed in L0"); sys.exit(22)
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets, g1_pilot_metrics as gp
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.evaluation.metrics import generate_curve
from sklearn.metrics import average_precision_score
import TSB_AD
arms = ["s_off", "s_fg", "s_pl", "s_fg_t1", "s_fg_t2"]; rows = []
for k in sorted(k for k in man if k != "l0_summary.json"):
    G, f = k.split("/"); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an); x = pd.read_csv(data / f"{f}.csv")["value"].to_numpy(float)
    z = np.load(L0 / "series" / f"{G}__{f}.npz"); r = {"key": k, "group": G, "label_points": int(lab.sum()), "events": len(iv)}
    if lab.any():
        win = int(find_length_rank(x.reshape(-1, 1), rank=1))
        try:
            for a in arms:
                s = np.asarray(z[a], float); assert len(s) == T
                r[f"VUS|{a}"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7]); r[f"AP|{a}"] = float(average_precision_score(lab, s))
        except Exception as e:
            r = {"key": k, "group": G, "label_points": int(lab.sum()), "events": len(iv), "vus_error": repr(e)}
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(OUT / "audit1_per_series.csv", index=False)
res = {"tsb_ad_version": getattr(TSB_AD, "__version__", "unknown"), "l0_manifest_sha256": EXP, "delta": C.DELTA, "groups": {}}
for G in ("A3", "NABDEV", "NABU"):
    q = D[(D.group == G) & D.get("VUS|s_off", pd.Series(index=D.index)).notna()].sort_values("key")
    n = len(q)
    if n < 2: res["groups"][G] = {"n": n, "label": "NOT_ASSESSED_N_LT_2"}; continue
    idx = C.boot_index(n)
    d_fg = (q["VUS|s_fg"] - q["VUS|s_off"]).to_numpy(); d_sp = (q["VUS|s_fg"] - q["VUS|s_pl"]).to_numpy(); d_pl = (q["VUS|s_pl"] - q["VUS|s_off"]).to_numpy()
    g = {"n": n, "n_unlabelled_or_failed": int(((D.group == G)).sum() - n),
         "VUS_mean": {a: float(q[f"VUS|{a}"].mean()) for a in arms},
         "d_fg": float(d_fg.mean()), "ci_fg": C.boot_ci(d_fg, idx), "d_spec": float(d_sp.mean()), "ci_spec": C.boot_ci(d_sp, idx),
         "d_pl": float(d_pl.mean()), "ci_pl": C.boot_ci(d_pl, idx),
         "fg_better_worse_tie": [int((d_fg > 1e-12).sum()), int((d_fg < -1e-12).sum()), int((np.abs(d_fg) <= 1e-12).sum())],
         "AP_d_fg": float((q["AP|s_fg"] - q["AP|s_off"]).mean()),
         "sens_d_fg_t1": float((q["VUS|s_fg_t1"] - q["VUS|s_off"]).mean()), "sens_d_fg_t2": float((q["VUS|s_fg_t2"] - q["VUS|s_off"]).mean())}
    g["ci_fg_width"] = g["ci_fg"][1] - g["ci_fg"][0]
    if G == "A3":   # B4: L0 + L1 exclusions share one cap of 10 (denominator >= 90); gate already passed in L0
        g["label"] = "INSUFFICIENT_DATA" if n < 90 else C.decide(g["d_fg"], g["ci_fg"], g["d_spec"], g["ci_spec"], True)
    else:
        g["label"] = "DESCRIPTIVE_ONLY"
    res["groups"][G] = g
(OUT / "audit1_result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res["groups"], indent=1))
print("PRIMARY_LABEL", res["groups"].get("A3", {}).get("label"))
