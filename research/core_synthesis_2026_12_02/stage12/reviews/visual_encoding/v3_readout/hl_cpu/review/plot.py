"""Render the two trade-offs from the audited tables."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

navy, gray, teal, orange, blue = "#132F47", "#556D80", "#017768", "#B74222", "#245FA4"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": gray,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    }
)
fig, (a, b) = plt.subplots(
    1, 2, figsize=(12.2, 5.1), gridspec_kw={"width_ratios": [1, 1.32]}
)
fig.subplots_adjust(left=0.1, right=0.965, top=0.79, bottom=0.19, wspace=0.29)
for ax in (a, b):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="x", c="#E0E9EF", lw=0.7)

q = (
    pd.read_csv("tables/events.csv")
    .query("alpha==0.1 and scope!='long'")
    .groupby("arm")[["hit", "peak"]]
    .sum()
)
names = ["H", "P", "HL", "either_empty"]
labels = ["H", "P", "HL", "回退方案"]
sel = q.loc[names]
y = np.arange(len(names))[::-1]
a.barh(y, sel.hit, color="#DCE6EE", height=0.53)
a.barh(y, sel.peak, color=[navy, blue, orange, teal], height=0.53)
for i, idx in zip(y, names, strict=True):
    row = q.loc[idx]
    a.text(row.peak + 25, i, str(row.peak), va="center", weight="bold")
    a.text(row.hit + 20, i, f"{row.hit:,}", va="center", color=gray)
a.set(
    yticks=y,
    yticklabels=labels,
    xlim=(0, 1510),
    ylim=(-0.6, 3.6),
    xticks=[0, 400, 800, 1200],
    xlabel="短事件件數（共 2,177 件）",
)
a.set_title("標中更多，仍可能漏掉更多", loc="left", fontsize=15, pad=33)
a.text(
    0, 1.03, "深色為標點落入事件，含淺色為區間有交集", transform=a.transAxes, color=gray
)
for filename, color, label in [
    ("policies", "#ACB9CD", "僅篩選"),
    ("fallback_policies", "#75BDB5", "清空時回退"),
]:
    frame = pd.read_csv("tables/" + filename + ".csv")
    b.scatter(
        frame.hit_short,
        frame.F1_max * 100,
        color=color,
        s=9,
        alpha=0.56,
        linewidths=0,
        label=label,
    )
b.axhline(61.2, color=gray, lw=1, ls="--")
b.text(607, 61.42, "論文 61.2%", fontsize=9, color=gray)
m = pd.read_csv("tables/max.csv").mean(numeric_only=True)
for name, label, color, xy in [
    ("P", "H / P", navy, (-15, 15)),
    ("HL", "HL", orange, (5, -26)),
    ("either_empty", "回退方案", teal, (0, 10)),
]:
    x, v = q.loc[name, "hit"], 100 * m[name]
    b.scatter(x, v, color=color, s=68, edgecolor="white", lw=1.2, zorder=4)
    b.annotate(
        f"{label}  {v:.2f}%",
        (x, v),
        xytext=xy,
        textcoords="offset points",
        ha="center",
        color=color,
        weight="bold",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.88},
    )
b.set(
    ylim=(52.5, 64.4),
    xlim=(585, 1310),
    xticks=[600, 750, 900, 1050, 1200],
    ylabel="11 組平均 F1-max（%）",
    xlabel="固定 α=0.1 時的短事件覆蓋件數",
)
b.set_title("高分區仍未保住 H 的全部覆蓋", loc="left", fontsize=15, pad=33)
b.legend(
    loc="lower left",
    bbox_to_anchor=(-0.02, 0.99),
    frameon=False,
    ncol=2,
    handletextpad=0.25,
    borderpad=0.05,
    markerscale=2,
)
fig.text(
    0.1,
    0.035,
    "右圖每點為同一批資料上的一種篩選設定。重疊點可能給出相同預測，探索分數尚待獨立驗證。",
    color=gray,
    fontsize=9,
)
fig.savefig("tradeoff.png", dpi=160)
