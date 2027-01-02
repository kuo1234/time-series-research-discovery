"""Draw two V4 cases from the exposed random40 score files."""

import json

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

from replay import args, choose, sha, values

matplotlib.use("Agg")


def run(root, z, out):
    q = z / "random40"
    sample = json.loads((q / "sample.json").read_text())
    events = json.loads((q / "events.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    fig.subplots_adjust(hspace=0.64, top=0.83, bottom=0.115, left=0.094, right=0.97)
    fig.text(
        0.094,
        0.938,
        "V4    /    Two ways a 240-point window can mislead",
        weight="bold",
        size=16,
        color="#102e43",
    )
    fig.text(
        0.094,
        0.89,
        "Orange marks the annotated events. Bars show selected windows. The score curve is unchanged.",
        size=10,
        color="#405971",
    )
    for ax, (sid, lo, hi, title) in zip(
        axes,
        [
            (
                "558",
                1010,
                1400,
                "#558    The window covers the singleton at 1306, but the local peak is 117 points away.",
            ),
            (
                "530",
                38150,
                39150,
                "#530    The peak is inside the event. Only the wider spacing selects its midpoint here.",
            ),
        ],
    ):
        row = next(r for r in sample if r["id"].startswith("TSBADU::" + sid + "_"))
        name = row["id"]
        y = np.load(q / "points" / (sha(name.encode())[:24] + "_V4.npy")).astype(float)
        ix, f = values(y, row["cut"])
        for a, b in events[name]["events"]:
            if b - a == 1:
                ax.axvline(a, color="#da6b18", lw=2)
            else:
                ax.axvspan(a, b, fc="#f9bc76", alpha=0.45)
        ax.plot(np.arange(lo, hi), y[lo:hi], lw=1.7, color="#074862")
        ax.set_xlim(lo, hi)
        bottom, top = ax.get_ylim()
        span = top - bottom
        for gap, offset, color in [(120, -0.12, "#2766a2"), (480, -0.32, "#16866d")]:
            p = choose(ix, f["mean"], gap)
            visible = [s for s in p if s + 240 > lo and s < hi]
            for s in visible:
                ax.plot(
                    [s, s + 240],
                    [bottom + offset * span] * 2,
                    color=color,
                    lw=6,
                    solid_capstyle="butt",
                )
            text = (
                f"gap {gap}" if visible else f"gap {gap}    no selected window in view"
            )
            ax.text(
                lo + 0.012 * (hi - lo),
                bottom + offset * span,
                text,
                ha="left",
                va="center",
                color=color,
                weight="bold",
                size=9,
                bbox={"fc": "white", "ec": "none", "pad": 1},
            )
        ax.set_ylim(bottom - 0.45 * span, top)
        ax.set_title(
            title, loc="left", weight="bold", fontsize=11, pad=10, color="#102e43"
        )
        ax.set_ylabel("V4 score", size=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[-1].set_xlabel("Sample index", labelpad=6)
    fig.savefig(out / "cases.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    run(*args())
