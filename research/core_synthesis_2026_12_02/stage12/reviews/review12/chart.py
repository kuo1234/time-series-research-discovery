"""Render the frozen paired comparisons from CSV, without a plotting stack."""

import csv
import sys
from pathlib import Path


def charts(folder):
    def records(name):
        with (folder / name).open() as fp:
            return list(csv.DictReader(fp))

    group = {
        r["D_group"]: r
        for r in records("subgroups.csv")
        if r["candidate"] == "N6.new" and r["ref"] == "N12.new"
    }
    matched = {
        (r["rule"], r["alpha"]): int(r["both_correct"]) for r in records("matched.csv")
    }
    dark = "#142F46"
    green = "#007971"
    brown = "#B44529"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="416" viewBox="0 0 1040 416" role="img" aria-labelledby="title">',
        '<title id="title">N6 與 N12 在穩定組的淨增益及長週期成對正確數</title>',
        '<rect width="1040" height="416" fill="#f5f8fb" rx="16"/>',
        '<g font-family="Noto Sans CJK TC,Microsoft JhengHei,sans-serif">',
    ]

    def text(x, y, s, size=17, color=dark, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{s}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="2"/>'
        )

    rect(502, 24, 1, 364, "#C8D7E4")
    text(30, 44, "穩定組｜N6 比 N12 多答對幾條？", 22, weight=700)
    text(30, 78, "每種波形 320 條，容差 10%", 16)
    for i, (key, label) in enumerate(
        [
            ("low", "低對比"),
            ("weak", "弱基頻"),
            ("base", "一般"),
            ("saw", "鋸齒"),
            ("pulse", "脈衝"),
        ]
    ):
        row = group[key]
        n = int(row["hit"]) - int(row["ref_hit"])
        y = 105 + i * 49
        text(31, y + 18, label)
        rect(121, y, 276, 22, "#E0EAF0")
        rect(121, y, 4 * n, 22, green)
        text(415, y + 18, f"+{n}", 19, green, 700)
    text(30, 380, "前兩項占總淨增益的 103 / 114。", 17, weight=700)
    text(532, 44, "長週期配對｜同時答對短、長兩題", 22, weight=700)
    text(532, 78, "每組 128 對，同噪音、同相位，改變基頻強度 a", 16)
    for i, alpha in enumerate(["0.05", "0.15", "0.3"]):
        y = 104 + i * 82
        text(533, y + 34, "a = " + f"{float(alpha):.2f}")
        for j, (name, col) in enumerate([("N6", green), ("N12", brown)]):
            n = matched[(name + ".new", alpha)]
            text(652, y + 16 + j * 29, name, 15, col, 700, "end")
            rect(664, y + j * 29, 282, 20, "#E0EAF0")
            rect(664, y + j * 29, round(n * 282 / 128, 1), 20, col)
            text(959, y + 16 + j * 29, str(n), 17, col, 700)
    text(532, 380, "a = 0.05 時，兩層都很少整對答對。", 17, weight=700)
    out.extend(["</g>", "</svg>"])
    (folder / "paired.svg").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    charts(Path(sys.argv[1]))
