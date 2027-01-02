"""Directed gains: read a row as a possible addition to a column."""

import csv
import sys
from pathlib import Path


def matrix(folder):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 570" width="1000" height="570">',
        "<title>Additional correct estimates by layer on 800 stable series</title>",
        '<rect width="1000" height="570" fill="#fff"/>',
        '<g font-family="DejaVu Sans, sans-serif" text-anchor="middle">',
    ]

    def label(x, y, value, size=12, color="#152b42", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{value}</text>'
        )

    label(
        500,
        27,
        "Extra hits in the row layer when the column layer misses",
        19,
        weight=700,
    )
    label(
        500,
        49,
        "Same 800 cases  /  ±10% tolerance  /  overlap measured with labels  /  darker means more extra hits",
        14,
    )
    for x0, suffix, title in [
        (62, "QD", "Frozen QD"),
        (558, "new", "Exploratory readout"),
    ]:
        label(x0 + 196, 82, title, 18, weight=700)
        values = {}
        with (folder / f"pairs_{suffix}.csv").open() as f:
            for rec in csv.DictReader(f):
                a, b = rec["left"], rec["right"]
                values[a, b] = int(rec["only_left"])
                values[b, a] = int(rec["only_right"])
        names = [f"X{i}" for i in range(1, 13)] + ["N3", "N6", "N9", "N12"]

        def offset(i):
            return i * 25 + 6 * (i >= 12)

        for i, r in enumerate(names):
            y = 118 + offset(i)
            color = "#a64518" if r == "N6" else "#152b42"
            label(x0 - 23, y + 17, r, 13, color, 700)
            label(x0 + offset(i) + 12, 108, r, 10, color, 700)
            for j, c in enumerate(names):
                x = x0 + offset(j)
                v = values.get((r, c), 0)
                scale = min(1, (v / 180) ** 0.5)
                rgb = [
                    round(a * (1 - scale) + b * scale)
                    for a, b in zip((241, 246, 250), (0, 81, 105))
                ]
                fill = "rgb(" + ",".join(map(str, rgb)) + ")" if i != j else "#d9dfe5"
                svg.append(
                    f'<rect x="{x}" y="{y}" width="24" height="24" fill="{fill}"/>'
                )
                if i != j:
                    label(x + 12, y + 16, v, 11, "white" if scale > 0.61 else "#142e42")
    label(
        500,
        551,
        "QD  /  N6 adds 56 hits over N12. In the reverse direction N12 adds 3.",
        14,
    )
    svg.extend(["</g>", "</svg>", ""])
    (folder / "pairs.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    matrix(Path(sys.argv[1]))
