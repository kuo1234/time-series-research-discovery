"""Draw results/fig_r6b_halo_frontier.png from the replay CSVs.  usage: python r6b_figure.py <results_dir>"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

R = Path(sys.argv[1])
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
hd = pd.read_csv(R / "phaseA_halo_series.csv.gz")
S = pd.read_csv(R / "phaseC_summary.csv")
FR = pd.read_csv(R / "oracle_frontier.csv.gz")
frs = FR.groupby(["arm", "kind", "alpha", "base"])[["far", "rw"]].mean().groupby(["arm", "kind", "alpha"]).mean()

fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.42))
lab = {"OWN:OEWK": "OWN min-max", "D1_SAFE:OEWK": "Robust quantile (D1)", "TRIM:OEWK": "Trimmed min-max", "RS_SOFT:OEWK": "Soft robust scale",
       "FIX0:OEWK": "Fixed W-only map*", "num:knn_ens": "Numeric kNN ensemble", "num:knn1_m4": "Numeric kNN, 4 pt", "num:diff1": "First difference"}
hw = hd[(hd.tag == "DV") & (hd.kind == "WS")].groupby(["arm", "base"])[["fa_strong_halo", "fa_far"]].mean().groupby("arm").mean().loc[list(lab)]
y = list(range(len(lab)))[::-1]
ax = axs[0]
ax.barh(y, hw.fa_strong_halo * 100, color="#c44e52", label="within ±240 of strong event")
ax.barh(y, hw.fa_far * 100, left=hw.fa_strong_halo * 100, color="#8c8c8c", label="farther background")
ax.axvline(1, color="k", lw=0.7, ls="--")
ax.text(1.1, len(lab) - 0.45, "nominal 1%", fontsize=6, va="bottom")
ax.set_yticks(y)
ax.set_yticklabels(list(lab.values()))
ax.set_xlabel("False-alarm rate outside ±8 (%)")
ax.set_title("Excess alarms are strong-event halo", loc="left")
ax.legend(frameon=False, loc="lower right")
cols = {"T0": "#4c72b0", "TMAD": "#55a868", "TMS": "#8172b2", "VLM_MS": "#937860", "VLM_SLIDE": "#da8bc3", "PH_c1": "#c44e52", "ORACLE": "k"}
names = {"T0": "pooled normal τ", "TMAD": "median+k·MAD", "TMS": "mean+k·SD", "VLM_MS": "upstream mean+z·SD", "VLM_SLIDE": "upstream sliding (local)",
         "PH_c1": "τ(ratio_q), post hoc", "ORACLE": "per-series oracle"}
g = S[(S.arm == "BASE_LMP") & (S.alpha == 0.01)]
for ax, kind, ttl in [(axs[1], "WS", "Weak + strong (WS)"), (axs[2], "W", "Weak only (W)")]:
    f = frs.loc[("BASE_LMP", kind)]
    ax.plot(f.far * 100, f.rw, color="0.6", lw=1.2, marker="o", ms=2, zorder=1)
    for m, c in cols.items():
        r = g[(g.method == m) & (g.kind == kind)].iloc[0]
        ax.scatter(r.far * 100, r.rw, s=22, color=c if m != "PH_c1" else "white", edgecolor=c, lw=1, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("Realised FAR (%)")
    ax.set_title(ttl, loc="left")
    ax.margins(0.06)
axs[1].set_ylabel("Weak-event recall (±8)")
h = [mpl.lines.Line2D([], [], ls="", marker="o", color=c if m != "PH_c1" else "white", markeredgecolor=c, ms=4, label=names[m]) for m, c in cols.items()]
h.append(mpl.lines.Line2D([], [], color="0.6", lw=1.2, label="oracle frontier"))
fig.legend(handles=h, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.66, 0.0))
for a, l in zip(axs, "abc"):
    a.text(-0.12, 1.06, l, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(R / "fig_r6b_halo_frontier.png", dpi=300, bbox_inches="tight")
print(R / "fig_r6b_halo_frontier.png")
