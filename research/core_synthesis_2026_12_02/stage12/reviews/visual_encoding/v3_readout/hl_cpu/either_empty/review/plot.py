"""Aggregate diagnostic plots for the review, run from this directory."""

import matplotlib.pyplot as plt
import pandas as pd

navy, grey, blue, red, green = "#143044", "#526980", "#2265A3", "#B84C28", "#007961"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": grey,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.unicode_minus": False,
    }
)
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
fig.subplots_adjust(left=0.1, right=0.98, top=0.76, bottom=0.18, wspace=0.38)
for ax in (left, right):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e9ef", lw=0.7)
    ax.invert_yaxis()
q = pd.read_csv("tables/best.csv").sort_values(
    "either_empty-minus-ORIG", ascending=False
)
x = q["either_empty-minus-ORIG"] * 100
left.barh(q.source, x, color=[green if v > 0 else red for v in x], height=0.57)
left.axvline(0, color=navy, lw=1)
left.set_xlim(-50, 18)
for i, v in enumerate(x):
    left.text(
        v + (1 if v >= 0 else -1),
        i,
        f"{v:+.2f}" if v else "0",
        ha="left" if v >= 0 else "right",
        va="center",
    )
left.set_title(
    "主比較    各來源的 F1-max 差距", loc="left", fontsize=13, pad=15, color=navy
)
left.set_xlabel("either_empty 減原版 ViT4TS（百分點）", labelpad=10)
v = pd.read_csv("tables/variants.csv").set_index(["arm", "variant"])
names = [
    ("ORIG", "paper", "原版"),
    ("B0", "paper", "B0"),
    ("H", "paper", "H"),
    ("B0", "size_ORIG", "B0 排序 × 原版點數"),
    ("ORIG", "size_B0", "原版排序 × B0 點數"),
    ("H", "size_ORIG", "H 排序 × 原版點數"),
]
for i, (k, mode, title) in enumerate(names):
    value = 100 * v.at[(k, mode), "F1max"]
    right.barh(title, value, color=blue if i < 3 else green, height=0.57)
    right.text(value + 0.7, i, f"{value:.2f}", va="center")
right.axhline(2.5, color="#9FB5C4", ls="--", lw=0.8)
right.set_xlim(0, 52)
right.set_title(
    "事後互換    只改每條超標點數", loc="left", fontsize=13, pad=15, color=navy
)
right.set_xlabel("六來源等權 F1-max（%）", labelpad=10)
fig.text(
    0.025,
    0.935,
    "同一個 240 點視窗，改變分數如何切成警報就會改變排序",
    fontsize=16,
    weight="bold",
)
fig.text(
    0.025,
    0.87,
    "外部 42 條序列   /   左圖保留事前主比較，右圖另外測試分數分布與門檻的影響",
    fontsize=10,
    color=grey,
)
fig.savefig("diagnosis.png", dpi=155)
