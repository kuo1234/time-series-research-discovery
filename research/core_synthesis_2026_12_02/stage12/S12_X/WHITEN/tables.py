"""Standard library only. --check reads published inputs and tables without writing."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ARMS = ("SS", "SC", "CS", "CC")


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def render():
    with (HERE/"../../reviews/pr123_review6_aliases.csv").open() as f:
        labels = {r["id"]: r["input_sha256"] for r in csv.DictReader(f)}
    gate = json.loads((HERE/"gate.json").read_text())
    data = json.loads((HERE/"summary.json").read_text())
    assert len(gate) == len(labels) == 109 and {r["id"] for r in gate} == set(labels)
    assert len(data) == 106 and {r["id"] for r in data} == {
        r["id"] for r in gate if set(r["tests"]) == set(ARMS)}
    assert {g["code"] for g in gate} == {digest("replay.py")}
    assert {r["code"] for r in data} == {digest("analyze.py")}
    lines = ["# WHITEN 核對表", "", "## v3 逐點重現", "",
             "|臂|ID|測試窗|最大絕對差|改 float64 平均最大差（共同集）|",
             "|---|---:|---:|---:|---:|"]
    cells, cal = defaultdict(dict), defaultdict(dict)
    for r in data:
        assert len(r["cells"]) == 48 and len(r["cal"]) == 12
        for x in r["cells"]:
            cells[x["bank"], x["mode"], x["arm"]][r["id"]] = x
        for x in r["cal"]:
            cal[x["gap"], x["arm"]][r["id"]] = x
    for arm in ARMS:
        tests = [g["tests"][arm] for g in gate if arm in g["tests"]]
        assert len(tests) == (109 if arm == "CC" else 106)
        assert all(n > 0 and e == 0 for n, e in tests)
        rounding = max(x["rounding"] for x in cells["v3","PCW",arm].values())
        lines.append(f"|{arm}|{len(tests)}|{sum(n for n,e in tests)}|0|{rounding:.3g}|")
    lines.extend(["", "## 排序與方向（106 ID）", "",
                  "|庫|表示|SS|SC|CS|CC|SC 等 SHA|SC < .5|SC 分差|SC 餘弦差|餘弦差正|SC 同分對|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for bank in ("v3","A","B","C"):
        for mode in ("L2","pos","PCW"):
            sub = [cells[bank,mode,arm] for arm in ARMS]
            assert all(len(d) == 106 for d in sub)
            auc = "|".join(f"{mean(x['auc'] for x in d.values()):.4f}" for d in sub)
            by_sha = defaultdict(list)
            for i, x in sub[1].items():
                by_sha[labels[i]].append(x["auc"])
            sc = list(sub[1].values())
            lines.append(f"|{bank}|{mode}|{auc}|{mean(map(mean,by_sha.values())):.4f}|"
                         f"{sum(x['auc']<.5 for x in sc)}|{mean(x['delta'] for x in sc):+.6f}|"
                         f"{mean(x['cos_delta'] for x in sc):+.6f}|"
                         f"{sum(x['cos_delta']>0 for x in sc)}|{sum(x['ties'] for x in sc)}|")
    lines.extend(["", "## 同一 ID 的四庫一致性（SC）", "",
                  "|表示|四庫 AUC 均 < .5|四庫餘弦差均正|兩者皆是|",
                  "|---|---:|---:|---:|"])
    for mode in ("L2","pos","PCW"):
        reverse, aligned = set(), set()
        for r in data:
            i = r["id"]
            x = [cells[b, mode, "SC"][i] for b in ("v3","A","B","C")]
            if all(t["auc"] < .5 for t in x):
                reverse.add(i)
            if all(t["cos_delta"] > 0 for t in x):
                aligned.add(i)
        lines.append(f"|{mode}|{len(reverse)}|{len(aligned)}|{len(reverse & aligned)}|")
    lines.extend(["", "## 校準診斷（106 ID；任一／全部按輸入 SHA）", "",
                  "|起點間隔下限|臂|窗數 min／中位／max|空|<100|及時|任一／全部|誤報／正常窗|每千|",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for gap in (0, 1, 240):
        for arm in ARMS:
            rows = cal[gap,arm]
            assert len(rows) == 106
            sizes = [x["n"] for x in rows.values()]
            hits = defaultdict(list)
            for i, x in rows.items():
                hits[labels[i]].append(x.get("hit",0))
            fp, normal = (sum(x.get(k,0) for x in rows.values()) for k in ("fp","normal"))
            rate = 1000*fp/normal
            lines.append(f"|{gap}|{arm}|{min(sizes)}/{median(sizes):g}/{max(sizes)}|"
                         f"{sizes.count(0)}|{sum(n<100 for n in sizes)}|{sum(map(sum,hits.values()))}|"
                         f"{sum(map(any,hits.values()))}/{sum(map(all,hits.values()))}|"
                         f"{fp}/{normal}|{rate:.2f}{' 高' if rate>50 else ''}|")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    path = HERE/"tables.md"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("tables.md differs")
        print("TABLES_MATCH")
    else:
        path.write_text(text)
