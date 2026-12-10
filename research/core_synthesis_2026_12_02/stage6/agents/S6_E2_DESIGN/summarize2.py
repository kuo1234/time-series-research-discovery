"""彙整 hb2 的結果：results2/proxy_*.json（像素代理）與 results2_lab/clip_*.json（CLIP，從 lab 拉回）-> results2/summary2.csv 並印表。"""
import csv
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = []


def fmt(x):
    return "" if x is None else (f"{x[0]:.3f}" if isinstance(x, (list, tuple)) else f"{x:.3f}")


def rows_from(path, level):
    d = json.load(open(path))
    name = Path(path).stem
    cfg = d.get("cfg", {})
    for sp in ("raw", "frozen", "persample"):
        if sp not in d:
            continue
        r = d[sp]
        row = dict(level=level, cond=name, space=sp, design=cfg.get("design"), f=cfg.get("f"), null=cfg.get("null"),
                   align=cfg.get("align"), alpha_adj=round(cfg.get("alpha_adj", 0), 3), d0=cfg.get("d0"),
                   q_pix_identical=d.get("q_pixels_identical"))
        g1 = r.get("g1", {})
        for k in ("primary", "energy", "aligned"):
            if k in g1:
                row[f"oracle_{k}_id"], row[f"oracle_{k}_ho"] = round(g1[k]["id"][0], 3), round(g1[k]["ho"][0], 3)
                row[f"oracle_{k}_id_paired"], row[f"oracle_{k}_ho_paired"] = round(g1[k]["id_paired"], 3), round(g1[k]["ho_paired"], 3)
        g3 = r.get("g3", {})
        if "oracle_primary_shuffled_refs" in g3:
            s = g3["oracle_primary_shuffled_refs"]
            row["shuffled_id"], row["shuffled_ho"] = round(s["id"][0], 3), round(s["ho"][0], 3)
        for k, v in r.get("g2", {}).items():
            row[f"{k}_id"], row[f"{k}_ho"] = round(v["id"][0], 3), round(v["ho"][0], 3)
        for k, v in r.get("match", {}).items():
            row[f"KS_{k}"] = round(v["ks"], 3)
        ROWS.append(row)


if __name__ == "__main__":
    for p in sorted(glob.glob(str(HERE / "results2/proxy_*_*.json"))):
        if "summary" not in p:
            rows_from(p, "proxy")
    for p in sorted(glob.glob(str(HERE / "results2_lab/clip_*_eval*.json"))) + sorted(glob.glob(str(HERE / "results2_lab/clip_*_eval_fit*.json"))):
        rows_from(p, "clip")
    cols = []
    for r in ROWS:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(HERE / "results2/summary2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader(); w.writerows(ROWS)
    print(len(ROWS), "rows -> results2/summary2.csv")
