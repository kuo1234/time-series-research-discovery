"""Rebuild the review figure from audited summary counts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

navy, gray, teal, orange = "#152e46", "#587186", "#087d75", "#b65022"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "text.color": navy,
        "xtick.color": gray,
        "ytick.color": navy,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
    }
)
fig, (left, right) = plt.subplots(
    1, 2, figsize=(11.4, 4.75), gridspec_kw={"width_ratios": [1.05, 1]}
)
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.16, top=0.79, wspace=0.29)
data = pd.read_csv("tables/f1_max.csv").sort_values("H_minus_L")
for ax in [left, right]:
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
left.grid(axis="x", color="#e3ebf1")
for i, row in enumerate(data.itertuples()):
    d = row.H_minus_L * 100
    c = teal if d >= 0 else orange
    left.barh(i, d, height=0.56, color=c)
    left.text(
        d + (0.55 if d >= 0 else -0.55),
        i,
        f"{d:+.1f}" if d else "0",
        va="center",
        ha="left" if d >= 0 else "right",
        color=c,
        fontsize=9,
    )
left.axvline(0, color=gray, lw=1)
left.set(xlim=(-13, 22), ylim=(-0.5, 10.6), yticks=range(11), yticklabels=data.dataset)
left.set_xlabel("F1-max 差值（百分點）", color=gray)
left.set_title("H 相對 L 的改善集中在 Yahoo", loc="left", fontsize=14, pad=26)
cross = pd.read_csv("tables/cross.csv").query("subset=='ALL' and alpha==0.1")
short = cross.groupby("arm")[["peak", "hit"]].sum()
fp = pd.read_csv("tables/fixed.csv").query("alpha==0.1").set_index("arm")
for arm, offset in zip(
    ["L", "S", "G", "H"], [(0, 13), (0, 13), (0, 13), (0, 13)], strict=True
):
    x, y = fp.loc[arm, "FP"], short.loc[arm, "peak"]
    col = {"L": navy, "G": gray, "H": teal, "S": orange}[arm]
    right.scatter(x, y, s=135, c=col, zorder=2)
    right.annotate(
        f"{arm}  ({x:,.0f}, {y})",
        (x, y),
        xytext=offset,
        textcoords="offset points",
        ha="center",
        weight="bold",
        color=col,
    )
right.set(
    xlim=(830, 3550),
    ylim=(60, 133),
    xticks=np.arange(1000, 3501, 500),
    yticks=np.arange(60, 131, 10),
)
right.grid(color="#e3ebf1")
right.set_title("減少誤報伴隨短事件峰值損失", loc="left", fontsize=14, pad=26)
right.set_ylabel("峰值落入短事件的件數", color=gray)
right.set_xlabel("誤報數（α = 0.1）", color=gray)
fig.text(0.53, 0.83, "誤報計全體序列，峰值計 2,177 件短事件", fontsize=10, color=gray)
fig.savefig("summary.png", dpi=140)
