"""Optional graph from the audited tables. Run from this directory."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

navy, teal, orange, gray = "#122f49", "#00776e", "#b64a16", "#526881"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "text.color": navy,
        "xtick.color": gray,
        "ytick.color": navy,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
    }
)
data = pd.read_csv("tables/per_alpha.csv")
delta = pd.read_csv("tables/contrasts.csv")
g = delta[delta.dataset.isin(data.dataset) & (delta.right == "B0")].sort_values("delta")
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.65), width_ratios=[1, 1.15])
fig.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.14, wspace=0.3)
for ax in [a, b]:
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=6)
for i, row in enumerate(g.itertuples()):
    d = row.delta * 100
    c = orange if d < 0 else teal
    a.barh(i, d, height=0.58, color=c)
    a.text(
        d - 0.6 if d < 0 else d + 0.6,
        i,
        f"{d:+.1f}" if d else "0",
        ha="right" if d < 0 else "left",
        va="center",
        color=c,
        fontsize=9,
    )
a.set(yticks=range(len(g)), yticklabels=g.dataset, xlim=(-36, 9), ylim=(10.6, -0.6))
a.axvline(0, color=gray, lw=0.85)
a.grid(axis="x", color="#e3ebf1")
a.set_xlabel("F1-max 差值（百分點）", color=gray)
a.set_title("V3 相對 B0 的差距以 A2 最大", loc="left", pad=26, fontsize=14)
g = data[(data.arm == "V3") & (data.dataset == "A2")].sort_values(
    "alpha", ascending=False
)
x = np.arange(3)
for i, (field, label, c) in enumerate(
    [("precision", "精確率", orange), ("recall", "召回率", teal), ("F1", "F1", navy)]
):
    bars = b.bar(x + (i - 1) * 0.28, g[field] * 100, width=0.245, color=c, label=label)
    b.bar_label(bars, fmt="%.1f", color=c, fontsize=9, padding=3)
b.set(
    xticks=x,
    xticklabels=["0.1", "0.01", "0.001"],
    ylim=(0, 110),
    yticks=np.arange(0, 101, 20),
)
b.yaxis.set_major_formatter("{x:.0f}%")
b.grid(axis="y", color="#e3ebf1")
b.set_title("A2 的 V3 在嚴格門檻下漏報增多", loc="left", pad=26, fontsize=14)
b.set_xlabel("α（由寬到嚴）", color=gray)
b.legend(
    ncol=3,
    frameon=False,
    loc="lower left",
    bbox_to_anchor=(0, 0.983),
    borderaxespad=0,
    handlelength=1,
)
fig.savefig("v3.png", dpi=145)
