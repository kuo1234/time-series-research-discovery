"""Post-hoc (unregistered) sensitivity description for MM-D D1 and RXF F1/F2.
Reads only committed per-series CSVs; no labels, no scores, no encodes.
Usage: python mm_sensitivity.py <mmd_per_series_main.csv> <rxf_per_series_main.csv> <out.json>"""
import sys, json, numpy as np, pandas as pd
SEED = 20261102; B = 10000
def fam(s):
    if s.startswith("art_"): return "Art"
    if s.startswith("exchange-"): return "AdEx"
    if s.startswith("Twitter_volume_"): return "Tweets"
    if s.startswith(("occupancy_", "speed_", "TravelTime_")): return "Traffic"
    return "AWS"
def boot(d, rng):
    idx = rng.integers(0, len(d), (B, len(d))); bm = d[idx].mean(1)
    return [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
def cluster_boot(df, rng):
    fams = df.family.unique(); g = {f: df[df.family == f].d.values for f in fams}; out = []
    for _ in range(B):
        pick = rng.choice(fams, len(fams)); out.append(np.concatenate([g[f] for f in pick]).mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
def contrast(csv, a, b):
    t = pd.read_csv(csv); t = t[t.group.isin(["NABDEV", "NABU"])]
    w = t.pivot(index="series", columns="arm", values="VUS")
    df = pd.DataFrame({"d": w[a] - w[b]}).reset_index(); df["family"] = df.series.map(fam)
    df = df.sort_values("d", ascending=False).reset_index(drop=True)
    rng = np.random.default_rng(SEED); d = df.d.values; tot = d.sum()
    res = {"contrast": f"{a} - {b}", "n": int(len(d)), "mean": float(d.mean()), "ci_series": boot(d, rng),
           "top1": {"series": df.series[0], "d": float(d[0]), "share_of_sum": float(d[0] / tot)},
           "drop_top1": {"mean": float(d[1:].mean()), "ci": boot(d[1:], rng)},
           "drop_top3": {"mean": float(d[3:].mean()), "ci": boot(d[3:], rng)}}
    na = df[df.family != "Art"].d.values
    res["drop_Art"] = {"n": int(len(na)), "mean": float(na.mean()), "ci": boot(na, rng)}
    res["family"] = {f: {"n": int(len(g)), "mean": float(g.d.mean()), "better": int((g.d > 0).sum()), "worse": int((g.d < 0).sum())}
                     for f, g in df.groupby("family")}
    res["leave_one_family_out"] = {f: float(df[df.family != f].d.mean()) for f in res["family"]}
    res["family_macro_mean"] = float(np.mean([v["mean"] for v in res["family"].values()]))
    res["ci_family_cluster"] = cluster_boot(df, rng)
    return res
mmd, rxf, out = sys.argv[1:4]
R = {"note": "POST-HOC, UNREGISTERED sensitivity description; does not replace any sealed verdict",
     "seed": SEED, "B": B, "bootstrap": "percentile, series resampling; family-cluster = resample 5 NAB families",
     "MMD_D1": contrast(mmd, "AP_k3_ovl", "RX_k3"),
     "RXF_F1": contrast(rxf, "AP_k3_ovl", "RXF_k3"),
     "RXF_F2": contrast(rxf, "RXF_k3", "AP_k3_self"),
     "RXF_k1_excl": contrast(rxf, "AP_k1_ovl", "RXF_k1")}
json.dump(R, open(out, "w"), indent=1)
for k in ["MMD_D1", "RXF_F1", "RXF_F2", "RXF_k1_excl"]:
    r = R[k]; print(k, r["contrast"], "mean %.4f" % r["mean"], np.round(r["ci_series"], 4), "top1", r["top1"]["series"], "%.5f share %.3f" % (r["top1"]["d"], r["top1"]["share_of_sum"]),
          "| drop1 %.5f" % r["drop_top1"]["mean"], np.round(r["drop_top1"]["ci"], 4), "| drop3 %.5f" % r["drop_top3"]["mean"], np.round(r["drop_top3"]["ci"], 4),
          "| noArt %.5f" % r["drop_Art"]["mean"], np.round(r["drop_Art"]["ci"], 4), "| famclusterCI", np.round(r["ci_family_cluster"], 4), "| macro %.4f" % r["family_macro_mean"])
    print("   fam", {f: (v["n"], round(v["mean"], 4), v["better"], v["worse"]) for f, v in r["family"].items()}, "LOFO", {f: round(v, 4) for f, v in r["leave_one_family_out"].items()})
