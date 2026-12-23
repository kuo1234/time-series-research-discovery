"""Plot the sealed contrasts and separate CPU timing check."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
ink = "#19344a"
teal = "#13776c"
blue = "#246199"
rust = "#bb4f29"


def main(out):
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(12, 7.1))
    fig.text(0.055, 0.94, "What changed with V3?", fontsize=21, weight="bold")
    fig.text(
        0.055,
        0.897,
        "Independent synthetic run   /   288 clean–injected pairs   /   four equally weighted backgrounds",
        fontsize=12,
    )
    ax = fig.add_axes([0.128, 0.435, 0.335, 0.315])
    y = np.arange(5)
    t = pd.read_csv(ROOT / "tables/by_source.csv").pivot(
        index="source", columns="arm", values="F1max"
    )
    t.loc["macro"] = t.mean()
    t = t.loc[["sin", "square", "chirp", "ar", "macro"]]
    fig.text(
        0.055, 0.811, "01    F1-max vs original ViT4TS", fontsize=13, weight="bold"
    )
    ax.axvline(0, c=ink, lw=0.85)
    ax.axhline(3.5, c="#9fb5c0", lw=0.6)
    for arm, dy, color in [("B", -0.16, blue), ("D", 0.16, rust)]:
        val = (t[arm] - t.A).to_numpy() * 100
        ax.barh(y + dy, val, 0.27, color=color, label=arm)
        for i, x in enumerate(val):
            ax.text(
                x + (0.35 if x > 0 else -0.35),
                i + dy,
                f"{x:+.1f}",
                ha="left" if x > 0 else "right",
                va="center",
                fontsize=9,
                color=color,
                weight="bold",
            )
    ax.set(
        yticks=y,
        yticklabels=["Sine", "Square", "Chirp", "AR", "Mean"],
        xlim=(-20, 18),
        ylim=(4.5, -0.5),
        xticks=[-15, -10, -5, 0, 5, 10, 15],
    )
    ax.set_xlabel("Difference in percentage points")
    ax.legend(
        loc="upper left",
        frameon=False,
        ncols=2,
        bbox_to_anchor=(0.0, 1.018),
        borderaxespad=0,
        handlelength=1,
        columnspacing=1,
    )
    ax = fig.add_axes([0.647, 0.435, 0.30, 0.315])
    fig.text(
        0.533,
        0.811,
        "02    Peak hits inside fixed D alarms",
        fontsize=13,
        weight="bold",
    )
    t = pd.read_csv(ROOT / "tables/markers_scope.csv")
    t = (
        t[t.arm == "D"]
        .pivot(index="marker", columns="length", values="peak")
        .loc[["D", "local_P", "overview_P", "C"], ["one", "two60", "long"]]
    )
    rates = t.to_numpy() / np.array([48, 192, 48])
    cmap = LinearSegmentedColormap.from_list("teals", ["#f2f7f8", teal])
    ax.imshow(rates, vmin=0, vmax=0.8, cmap=cmap, aspect="auto")
    for i, j in np.ndindex(*rates.shape):
        ax.text(
            j,
            i,
            str(t.iloc[i, j]),
            ha="center",
            va="center",
            color="white" if rates[i, j] > 0.47 else ink,
            weight="bold",
            fontsize=13,
        )
    ax.set(
        yticks=range(4),
        yticklabels=["Overview M", "Local P", "Overview P", "P average"],
        xticks=range(3),
        xticklabels=["1 pt\nn = 48", "2–60 pts\nn = 192", "120 pts\nn = 48"],
    )
    fig.text(0.647, 0.762, "One peak per alarm  ·  α = 0.1", fontsize=10)
    fig.text(
        0.055,
        0.293,
        "03    How far does each score lead its zero-based version?",
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.055,
        0.248,
        "Score check /   dot = median   /   line = observed range   /   positive values indicate earlier scores",
    )
    ax = fig.add_axes([0.25, 0.105, 0.67, 0.11])
    for i, file in enumerate(["synthetic", "real"]):
        t = pd.read_csv(ROOT / file / "lag.csv")
        for k, c, dy in [("D", rust, 0.15), ("B", blue, -0.15)]:
            u = t[t.arm == k].lead
            ax.plot([u.min(), u.max()], [i + dy] * 2, lw=2, c=c)
            ax.scatter([u.median()], [i + dy], s=52, c=c)
            ax.text(
                u.max() + 0.3,
                i + dy,
                f"{k}  {u.median():.0f}",
                ha="left",
                va="center",
                color=c,
                weight="bold",
            )
    ax.set(
        xlim=(-1, 20),
        ylim=(-0.5, 1.5),
        xticks=range(0, 19, 2),
        yticks=[0, 1],
        yticklabels=["Synthetic (576)", "Real series (42)"],
        xlabel="Lead in time steps",
    )
    ax.grid(axis="x", color="#d7e2e8", lw=0.75)
    ax.set_axisbelow(True)
    for a in fig.axes:
        a.tick_params(length=0, pad=6)
        a.spines[:].set_visible(False)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
