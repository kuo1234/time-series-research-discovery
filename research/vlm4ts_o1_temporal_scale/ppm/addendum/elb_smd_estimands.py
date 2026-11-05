"""PPM addendum 1, item A: ELB_SMD estimand sensitivity (Reviewer PR #62 comment 6660730641). Reads only the committed
results/ppm_A_per_series.csv. The sealed analysis reports channel-equal point estimates with machine-cluster (cluster-equal)
CIs. This script adds (i) a channel-weighted cluster bootstrap CI, which matches the channel-equal estimand, and (ii) the
machine-equal point estimate with its cluster-equal CI. Seed 20261105, 10,000 resamples. Usage: python elb_smd_estimands.py"""
import pathlib, numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent
df = pd.read_csv(H.parent / "results" / "ppm_A_per_series.csv"); d = df[df.group == "ELB_SMD"]
arms = [c[4:] for c in df.columns if c.startswith("VUS|")]
pairs = [(a, "A0_M0") for a in arms if a != "A0_M0"] + [("A0_PPM", "A0_APk3_ovl"), ("A0_PPM", "A0_RANDk3_ovl"),
         ("A0_PPM", "A0_PHWINk3_ovl"), ("A0_PPM|HMAX", "A0_M0|HMAX"), ("A0_PPM|HMAX", "A0_APk3_ovl|HMAX"), ("B7_PPM", "A0_PPM")]
def cboot(x, cl, weighted, nb=10000, seed=20261105):
    g = pd.DataFrame({"d": x, "c": cl}).groupby("c")["d"].agg(["sum", "count"]); s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (nb, len(s)))
    b = s[idx].sum(1) / n[idx].sum(1) if weighted else (s / n)[idx].mean(1)
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
rows = []
for a, b in pairs:
    x = (d[f"VUS|{a}"] - d[f"VUS|{b}"]).to_numpy(); cl = d.cluster.to_numpy()
    rows.append({"contrast": f"{a} - {b}", "n_channels": len(x), "n_machines": len(set(cl)),
                 "channel_equal_mean": round(float(x.mean()), 4), "channel_weighted_cluster_ci95": cboot(x, cl, True),
                 "machine_equal_mean": round(float(pd.Series(x).groupby(cl).mean().mean()), 4), "machine_equal_cluster_ci95": cboot(x, cl, False)})
pd.DataFrame(rows).to_csv(H / "elb_smd_estimands.csv", index=False); print(pd.DataFrame(rows).to_string())
