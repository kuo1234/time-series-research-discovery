"""Standard library only. --check reads published inputs and tables without writing."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ARMS = ("SS", "SC", "CS", "CC")
BANKS = ("v3", "A", "B", "C")
MODES = ("L2", "pos", "PCW")


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def review8(lines, cells, groups):
    source = "../../reviews/review8_scripts/subset_result.json"
    assert digest(source) == "356b2450e15c2a9879594e3646f69939265243a6e4535eed67ecdf9d9f56da01"
    auc = defaultdict(dict)
    for r in json.loads((HERE/source).read_text()):
        key = r["subset"], r["mode"], r["bank"]
        i = r["id"]
        assert i not in auc[key]
        auc[key][i] = r["auc"]
    assert len(auc) == 36
    lines.extend(["", "## 審查者反事實（SC，ID 等權 AUC；括號為低於 .5 的 ID 數）", "",
                  "|外部張數／取近|表示|v3|A|B|C|四庫皆 < .5|", "|---|---|---:|---:|---:|---:|---:|"])
    for sub, name in [("all","全部 16/5"), ("nosingle","去單條 10/3"), ("single","只留單條 6/2")]:
        for mode in MODES:
            cols, reverse = [], []
            for b in BANKS:
                values = auc[sub, mode, b]
                original = cells[b, mode, "SC"]
                assert values.keys() == original.keys()
                if sub == "all":
                    assert values == {i:x["auc"] for i,x in original.items()}
                reverse.append({i for i,v in values.items() if v < .5})
                cols.append(f"{mean(values.values()):.4f} ({len(reverse[-1])})")
            lines.append(f"|{name}|{mode}|{'|'.join(cols)}|{len(set.intersection(*reverse))}|")

    assert digest("donors8.csv") == "9d9a75438e128fd1af4363dcd589e5ed5500f145c6a2fbe08353d1fdae8c3d61"
    refs = defaultdict(list)
    with (HERE/"donors8.csv").open() as f:
        for r in csv.DictReader(f):
            refs[r["bank"],r["mode"],r["target"]].append(r)
    sizes = Counter(groups.values())
    single = {i for i,g in groups.items() if sizes[g]==1}
    assert len(single)==3
    lines.extend(["", "## SC 入選分解（全體／事件重疊／正常，目標 ID 等權）", "",
                  "|庫|donor|有名額的目標數|L2|扣均值|PCW|", "|---|---|---:|---|---|---|"])
    for b in BANKS:
        shares = defaultdict(Counter)
        targets = Counter()
        ids = cells[b,"L2","SC"]
        for i in ids:
            for mode in MODES:
                rows = refs[b,mode,i]
                donors = Counter(r["donor"] for r in rows)
                assert len(donors)==8 and set(donors.values())=={2} and single <= donors.keys()
                assert {groups[d] for d in donors} == set(sizes)-{groups[i]}
                if mode=="L2":
                    targets.update(donors.keys())
                for kind in ("all","event","normal"):
                    counts = Counter()
                    for r in rows:
                        n = int(r["event"])+int(r["normal"]) if kind=="all" else int(r[kind])
                        counts[r["donor"]] += n
                    total = sum(counts.values())
                    assert total > 0 and total % (225*5)==0
                    for d,n in counts.items():
                        shares[d,mode][kind] += n/total
                        if d in single:
                            shares["單條合計",mode][kind] += n/total
        assert len(targets)==9
        for d in ["單條合計", *sorted(targets)]:
            label = "#"+d.split("::")[1][:3] if d in targets else d
            cols = ["/".join(f"{shares[d,m][k]/len(ids):.3f}" for k in ("all","event","normal"))
                    for m in MODES]
            lines.append(f"|{b}|{label}|{targets.get(d,len(ids))}|{'|'.join(cols)}|")


def render():
    with (HERE/"../../reviews/pr123_review6_aliases.csv").open() as f:
        aliases = list(csv.DictReader(f))
        labels = {r["id"]: r["input_sha256"] for r in aliases}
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
    review8(lines, cells, {r["id"]:r["group"] for r in aliases})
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
