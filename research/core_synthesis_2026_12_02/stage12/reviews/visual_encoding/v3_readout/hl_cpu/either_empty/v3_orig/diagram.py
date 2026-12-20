"""Illustrate patch neighborhoods and the time coordinate on V3. No series data."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

navy, gray, teal, orange, blue = "#112e43", "#496174", "#087961", "#b44819", "#1B5999"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "text.color": navy,
        "font.size": 11,
    }
)
fig = plt.figure(figsize=(12.2, 5.8), facecolor="white")
fig.text(
    0.035,
    0.9,
    "同一層可以有三種尺度，V3 的同一欄卻有五種時間",
    fontsize=20,
    weight="bold",
)
fig.text(
    0.035,
    0.836,
    "240 × 240 像素的圖經 ViT 編碼後，留下 15 × 15 個 patch。每格代表一個 896 維特徵向量。",
    color=gray,
    fontsize=12,
)
fig.add_artist(
    plt.Line2D(
        [0.035, 0.96], [0.788, 0.788], color="#cddbe2", lw=1, transform=fig.transFigure
    )
)
fig.text(0.035, 0.712, "A    末層之後，記憶比對之前", fontsize=14, weight="bold")
fig.text(0.52, 0.712, "B    V3 的五條帶各自有時間軸", fontsize=14, weight="bold")


def board(x):
    ax = fig.add_axes([x, 0.202, 0.212, 0.446])
    ax.set(xlim=(-0.1, 15.1), ylim=(15.1, -0.1), aspect="equal")
    ax.axis("off")
    for i in range(16):
        ax.plot([0, 15], [i, i], color="#c5d3dc", lw=0.65)
        ax.plot([i, i], [0, 15], color="#c5d3dc", lw=0.65)
    return ax


a = board(0.035)
for k, (x, y, col, n, sub) in enumerate(
    [
        (3, 2, teal, "P   原格", "1 × 1     225 個"),
        (6, 6, blue, "M   四格平均", "2 × 2     196 個"),
        (9, 10, orange, "L   九格平均", "3 × 3     169 個"),
    ],
    1,
):
    a.add_patch(
        Rectangle(
            (x, y), k, k, facecolor=col + "25", edgecolor=col, linewidth=2, zorder=3
        )
    )
    a.plot([x + k, 15], [y + k / 2] * 2, color=col, lw=1, ls="--")
    a.text(16, y + k / 2 - 0.34, n, fontsize=12, color=col, weight="bold")
    a.text(16, y + k / 2 + 1, sub, fontsize=10, color=gray)
b = board(0.52)
for j, (label, time) in enumerate(
    [
        ("全景  240 點", "112–127"),
        ("局部  1", "28–31"),
        ("局部  2", "88–91"),
        ("局部  3", "148–151"),
        ("局部  4", "208–211"),
    ]
):
    c = blue if j == 0 else teal
    b.add_patch(Rectangle((7, j * 3), 1, 3, facecolor=c + "45", edgecolor=c, zorder=3))
    b.plot([8, 15], [1.5 + 3 * j] * 2, color=c, ls="--", lw=1)
    b.text(16, 3 * j + 1.1, label, fontsize=10, color=gray)
    b.text(
        16, 3 * j + 2.35, "約第 " + time + " 點", fontsize=11, weight="bold", color=c
    )
for i in range(0, 16, 3):
    b.plot([0, 15], [i, i], color=navy, lw=1.1)
fig.text(0.035, 0.107, "每次移一格，分別建立三份記憶，再合成異常圖。", color=navy)
fig.text(0.52, 0.107, "先將局部還原為四段各 60 點，再與全景等權平均。", color=navy)
fig.text(
    0.035,
    0.04,
    "示意採零起算，時間按橫向均分估計。ViT 自注意力可以使用整張圖的訊息，彩色格只標示空間位置。",
    color=gray,
    fontsize=9.5,
)
fig.savefig("patch.png", dpi=160)
