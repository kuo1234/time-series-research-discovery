"""把 results/cond_*.json 彙整成 results/summary.csv 與印出主表（訓練分布內 / 留出參數 AUC）。"""
import csv, glob, json, sys
rows = []
KEYS = ["dt|LR", "dprof|LR", "copies_x30|LR", "colrr|LR", "prereg|LR", "prereg|GBM", "qonly|LR", "pool|LR", "sdiff|LR", "norm|LR",
        "prereg_plus|LR", "prereg_plus|GBM", "V1_learned_residual_axis_GBM", "V2_nuisance_subspace_energy", "V6_residual_alignment_LR",
        "subres|LR", "subres6|LR", "gram|LR", "res2|LR", "res2|GBM"]
for f in sorted(glob.glob("results/cond_*.json")):
    d = json.load(open(f))
    for md in ("raw", "frozen", "persample"):
        t = d.get(f"auc_{md}")
        if not t:
            continue
        r = {"cond": d["name"], "mode": md, "gen": d["gen"], "f_type": d["f_type"], "alpha_mode": d["alpha_mode"],
             "alpha_adj": round(d["alpha_adj"], 3), "norm": d["norm"], "mc_shift": d["mc_shift"], "tries": d.get("tries", 0),
             "q_pixels_identical": d.get("query_pixels_identical_across_pair")}
        for k in KEYS:
            if k in t:
                r[k + "|id"] = round(t[k][0][0], 3); r[k + "|ho"] = round(t[k][1][0], 3)
        m = d.get(f"match_{md}", {})
        for k in ("d1", "d3", "k3", "x30", "ncopy", "mindt", "p_spread(ref-ref)"):
            if k in m:
                r["KS_" + k] = round(m[k]["ks"], 3)
        rows.append(r)
cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("cond", "mode"), k))
with open("results/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
print(len(rows), "rows ->", "results/summary.csv")
for r in rows:
    print(f"{r['cond']:38s} {r['mode']:9s} prereg LR {r.get('prereg|LR|id','-')}/{r.get('prereg|LR|ho','-')}  GBM {r.get('prereg|GBM|id','-')}/{r.get('prereg|GBM|ho','-')}  "
          f"plusGBM {r.get('prereg_plus|GBM|id','-')}/{r.get('prereg_plus|GBM|ho','-')}  gram {r.get('gram|LR|id','-')}/{r.get('gram|LR|ho','-')}")
