"""Rebuild the DEV comparison table and power calculation without NumPy."""
import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist, fmean, quantiles, stdev

HERE = Path(__file__).resolve().parent


def read(file):
    with (HERE/"dev"/file).open(newline="") as f:
        return list(csv.DictReader(f))


def render():
    data = read("series.csv")
    estimates = read("estimates.csv")
    lookup = {(r["subset"], r["pair"]): r for r in estimates}
    if len(data) != 559 or len(lookup) != len(estimates) or len(lookup) != 66:
        raise ValueError("DEV dimensions")
    groups = defaultdict(list)
    for r in data:
        for arm in ("R1UR", "Q1UR"):
            if any(int(r[arm+"_"+k]) > int(r["B0_"+k]) for k in ("U", "R")):
                raise ValueError("budget")
        if int(r["events"]):
            groups[r["unit"]].append(100*(int(r["R1_hit"])-int(r["B0_hit"]))/int(r["events"]))
    y = [fmean(groups[g]) for g in sorted(groups)]
    rng = random.Random(202712161000)
    q = quantiles([fmean(rng.choices(y, k=len(y))) for _ in range(10000)],
                  n=40, method="inclusive")
    for k, value in zip(("hit", "hit_lo", "hit_hi"), (fmean(y), q[0], q[-1])):
        if abs(float(lookup["all", "R1-B0"][k])-value) > 1e-10:
            raise ValueError(k)
    out = ["# 已曝光 DEV｜核對（差值 pp，成本為全池總差）", "",
           "|讀數|目標|重算|核對|", "|---|---:|---:|---|"]

    def compare(name, target, value):
        digits = len(target.split(".")[1]) if "." in target else 0
        actual = f"{value:.{digits}f}"
        if actual != target:
            raise ValueError((name, target, actual))
        out.append(f"|{name}|{target}|{actual}|相符|")

    for subset, pair, field, target in (
        ("all", "R1-B0", "hit", "1.858603 0.557476 3.291341"),
        ("review9", "R1-B0", "hit", "1.85860 0.59158 3.32602"),
        ("review9", "R1-B0", "mid", "1.80336 0.49862 3.29261"),
        ("review9", "R1-B0", "half", "1.89357 0.63437 3.35208"),
        ("review9", "R1UR-B0", "hit", "0.99639 -0.07506 2.19153"),
        ("review9", "Q1-B0", "hit", "2.17910 1.04739 3.41513"),
        ("review9", "Q1-B0", "mid", "-0.07361 -1.58117 1.33177"),
        ("review9", "Q1-B0", "half", "-1.12422 -2.87149 0.45559"),
        ("review9", "Q1UR-B0", "hit", "-0.15782 -0.38504 -0.01298"),
    ):
        for suffix, val in zip(("", "_lo", "_hi"), target.split()):
            compare(f"{subset} {pair} {field}{suffix}", val,
                    float(lookup[subset, pair][field+suffix]))

    def total(k):
        return sum(int(r[k]) for r in data)

    for arm, expected in (("B0", (1778, 947340, 2864, 219241, 219241)),
                          ("R1", (1810, 940200, 2804, 213870, 258642)),
                          ("Q1", (1859, 917040, 3821, 201523, 201523))):
        for k, val in zip(("hit", "U", "R", "fixed", "assigned"), expected):
            compare(arm+" "+k, str(val), total(arm+"_"+k))
    compare("換窗，固定 B0", "-5371", total("R1_fixed")-total("B0_fixed"))
    compare("R1 內換高亮", "44772", total("R1_assigned")-total("R1_fixed"))
    compare("原出窗支淨差", "39401", total("R1_assigned")-total("B0_assigned"))
    sd = stdev(y)
    z = NormalDist()
    scale = (z.inv_cdf(.975)+z.inv_cdf(.8))*sd
    out += ["", f"有事件單位 {len(y)}，SD {sd:.5f} pp，偵測 1.86 pp 需 {math.ceil((scale/1.86)**2)} 單位。",
            "MDE（pp）："+"、".join(f"n={n}: {scale/math.sqrt(n):.3f}" for n in (25, 50, 100, 150, 225, 300)),
            "", "## 配對差（Python 重抽；review9 列用 NumPy）", "",
            "|子集|配對|有事件 ID/單位|相交 [95%]|中點|半段|ΔU|ΔR|固定|出窗支|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in estimates:
        v = {k: f"{float(r[k]):+.3f}" for k in ("hit", "hit_lo", "hit_hi", "mid", "half")}
        out.append(f"|{r['subset']}|{r['pair']}|{r['ids']}/{r['units']}|"
                   f"{v['hit']} [{v['hit_lo']}, {v['hit_hi']}]|{v['mid']}|{v['half']}|"
                   f"{r['U']}|{r['R']}|{r['fixed']}|{r['assigned']}|")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    path = HERE/"TABLES.md"
    if p.parse_args().check:
        if render() != path.read_text():
            raise SystemExit("table mismatch")
        print("TABLES_MATCH")
    else:
        path.write_text(render())
