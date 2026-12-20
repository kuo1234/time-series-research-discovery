"""Plot committed per-source contrasts, all in percentage points."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    def joined(names):
        x, y = (pd.read_csv(args.tables / (k + ".csv")) for k in names)
        return pd.concat([x, y.rename(columns={"scope": "source"})], ignore_index=True)

    labels = [
        "Genesis",
        "GECCO",
        "CreditCard",
        "SensorScope",
        "four",
        "Occupancy",
        "Dodgers",
        "six",
    ]
    scores = (
        joined(["by_source", "overall"])
        .pivot(index="source", columns="arm", values="F1max")
        .loc[labels]
        * 100
    )
    increments = scores[["B", "C", "D", "D000"]].sub(scores.A, axis=0)
    parts = joined(["index_source", "index_scope"])
    parts = (
        parts[(parts.arm == "D") & (parts.metric == "F1max")]
        .pivot(index="source", columns="switch", values="contribution")
        .loc[labels, ["H", "R", "S"]]
        * 100
    )
    parts["net"] = scores.D - scores.D000
    np.testing.assert_allclose(parts.net, parts.iloc[:, :3].sum(axis=1), atol=1e-6)
    ink, gray = "#102f48", "#48637a"
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "text.color": ink,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(12, 6.35), facecolor="white")
    fig.text(
        0.04,
        0.91,
        "哪個方法贏過原版？索引偏移的影響來自哪裡？",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.847,
        "F1-max 差距，單位為百分點。藍色表示增加，橙色表示減少。平均列按來源等權計算。",
        color=gray,
        fontsize=11.5,
    )
    cmap = LinearSegmentedColormap.from_list(
        "effects", ["#e99d6a", "#f3f6f9", "#87c6ef"]
    )
    scale = max(5, np.abs(np.c_[increments, parts]).max())
    for side, (left, df, title, cols) in enumerate(
        [
            (
                0.17,
                increments,
                "各組減原版 A",
                ["B 換圖", "C 單格", "D 全景 M", "D 零起算"],
            ),
            (
                0.59,
                parts,
                "D 的三個索引開關",
                ["水平位移", "全景換列", "跨入局部", "D 減零起算"],
            ),
        ]
    ):
        ax = fig.add_axes([left, 0.17, 0.37, 0.515])
        ax.imshow(df.values, cmap=cmap, aspect="auto", vmin=-scale, vmax=scale)
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.arange(len(cols)), cols, fontsize=10.5)
        ax.xaxis.tick_top()
        yt = labels[:4] + ["四來源平均", *labels[5:7], "六來源平均"]
        ax.set_yticks(
            np.arange(len(labels)), yt if side == 0 else [""] * len(labels), fontsize=11
        )
        ax.tick_params(length=0, pad=8, labelcolor=ink)
        for i, r in enumerate(df.to_numpy()):
            for j, v in enumerate(r):
                ax.text(
                    j,
                    i,
                    "0.00" if abs(v) < 0.005 else f"{v:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=11.5,
                    color=ink,
                    weight="bold" if i in (4, 7) else "normal",
                )
        for y in [3.5, 4.5, 6.5]:
            ax.axhline(y, color="white", linewidth=3)
        fig.text(left, 0.778, title, fontsize=13, weight="bold")
    fig.text(
        0.04,
        0.093,
        "上四列為本輪新增來源，Occupancy 和 Dodgers 是先前試跑。右表前三欄為六種開啟順序的平均貢獻。",
        fontsize=10.5,
        color=gray,
    )
    fig.text(
        0.04,
        0.046,
        "D 以全景 M 決定區間，局部 P 只標點。此圖只呈現區間分數，精確定位另按事件核對。",
        fontsize=10.5,
        color=gray,
    )
    fig.savefig(args.out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
