"""Post-hoc input visibility test. No ViT inference or anomaly scoring."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.signal import detrend

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cohort


def renderer(width, height):
    fig = Figure(figsize=(width / 100, height / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    (line,) = ax.plot([], [], linewidth=1, marker="*", markersize=0.1, color="black")
    ax.set(ylim=(0, 1), xticks=[], yticks=[])
    ax.set_axis_off()

    def image(x):
        line.set_data(np.arange(len(x), dtype=float), x)
        ax.set_xlim(0, len(x) - 1)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, 0].astype(float) / 255

    return image


def measure(draw, x, j):
    original = draw(x)
    y = x.copy()
    y[j] = (x[j - 1] + x[j + 1]) / 2
    delta = np.abs(draw(y) - original)
    h, w = delta.shape
    patches = delta.reshape(h // 16, 16, w // 16, 16).sum((1, 3))
    return patches.max()


def run(data):
    # W240, G and L use one actual s60 grid placement per event. The
    # alternative widths are controlled drawings with the same phase.
    settings = [
        ("full", 240, 240, 240, 60),
        ("G", 240, 240, 48, 60),
        ("L", 60, 240, 48, 0),
        ("crop60", 60, 240, 240, 0),
        ("W120", 120, 240, 240, 30),
        ("W480", 480, 240, 240, 180),
        ("image480", 240, 480, 480, 60),
    ]
    cameras = {(w, h): renderer(w, h) for _, _, w, h, _ in settings}
    rng = np.random.default_rng(123240)
    records = []
    for m, x, y in cohort.real(data, True):
        z = detrend(x)
        z = (z - z.min()) / np.ptp(z)
        gold = np.flatnonzero(np.diff(np.r_[0, y, 0])).reshape(-1, 2)
        singles = gold[gold[:, 1] - gold[:, 0] == 1, 0]
        for i in singles:
            phase = i % 60
            # Same offset in the same series, both neighboring flags normal.
            cand = np.arange(phase + 240, len(x) - 300, 60)
            cand = cand[~(y[cand - 1] | y[cand] | y[cand + 1])]
            control = rng.choice(cand)
            for arm, n, w, h, offset in settings:
                j = phase + offset
                patches = []
                for pos in (i, control):
                    segment = z[pos - j : pos - j + n]
                    assert len(segment) == n and 0 < pos < len(z) - 1
                    # At a strip edge interpolate from the full series.
                    if j == 0 or j == n - 1:
                        img = cameras[w, h](segment)
                        alt = segment.copy()
                        alt[j] = (z[pos - 1] + z[pos + 1]) / 2
                        d = np.abs(img - cameras[w, h](alt))
                        mass = d.reshape(h // 16, 16, w // 16, 16).sum((1, 3)).max()
                    else:
                        mass = measure(cameras[w, h], segment, j)
                    patches.append(mass)
                a, b = patches
                records.append(
                    [m["source"], arm, a, b, a == 0, (a > b) + 0.5 * (a == b)]
                )
    t = pd.DataFrame(
        records, columns=["source", "view", "event", "control", "invisible", "paired"]
    )
    assert len(t) == 487 * len(settings)
    return t.groupby(["source", "view"], as_index=False).agg(
        n=("event", "size"),
        median=("event", "median"),
        control_median=("control", "median"),
        zero=("invisible", "sum"),
        fraction_larger=("paired", "mean"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = run(args.data)
    result.to_csv(args.out, index=False, float_format="%.9g")
    print(result.round(3).to_string(index=False))
