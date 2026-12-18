"""Rebuild TABLES.md with the standard library. --check never writes."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ("F1", "ppp")


def read(path):
    with (HERE / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def build():
    aliases = {r["id"]: r for r in read("../../../reviews/pr123_review6_aliases.csv")}
    results = {(r["id"], r["arm"]): r for r in read("../review5/data/results.csv")}
    counts = Counter(r["group"] for r in aliases.values())
    groups = sorted(counts, key=lambda g: (-counts[g], g))
    rows = read("diagnostics.csv")
    data = {(r["id"], r["arm"]): r for r in rows}
    assert len(rows) == 218 and set(data) == {(i,m) for i in aliases for m in ARMS}
    by_sha = defaultdict(list)
    for i, a in aliases.items():
        by_sha[a["input_sha256"]].append(i)
    assert len(by_sha) == 78
    for (i, m), r in data.items():
        ref = results[i, m+"_ALL"]
        assert r["sha"] == aliases[i]["input_sha256"] and r["group"] == aliases[i]["group"]
        assert int(r["scored"]) == (ref["status"] == "scored")
        assert int(r["windows"]) == int(ref["test_queries"])
        for key in ("empty", "edge"):
            assert float(r[key+"_rate"]) == int(r[key])/int(r["windows"])
        if int(r["scored"]):
            assert int(r["hit"]) == int(ref["online_in_event"])
            assert int(r["fp"]) == int(ref["online_alerts_normal"])
            assert abs(float(r["threshold"])-float(ref["prefix_threshold_raw"])) < 1e-12

    def pair(i):
        return [data[i,m] for m in ARMS]

    ids = sorted(aliases, key=lambda i: i.split("::")[1])
    short = {i:i.split("::")[1][:3] for i in ids}
    assert len(set(short.values())) == len(ids)
    lines = ["# v3｜E1 診斷", ""]

    def table(title, header):
        lines.extend(["", "## "+title, "", header, "|".join(["---"]*(header.count("|")+1))])

    def line(*values):
        lines.append(" | ".join(map(str, values)))

    def total(m, key, subset=ids):
        return sum(int(data[i,m][key]) for i in subset)

    def cases(m, key, i):
        if key == "only":
            return int(data[i,m]["hit"]) and pair(i)[0]["hit"] != pair(i)[1]["hit"]
        return int(data[i,m][key])

    table("事件定義敏感度", "口徑 | F1 ID | ppp ID | F1 SHA 任一/全部 | ppp SHA 任一/全部 | F1 組等權 | ppp 組等權")
    for key, label in [("overlap","重疊"), ("hit","事件內（主）"), ("onset","事件內新響"),
                       ("first","全流首響及時"), ("prior","及時前已有誤報"), ("only","獨中")]:
        def dedup(m, rule):
            return sum(rule(cases(m,key,i) for i in cuts) for cuts in by_sha.values())
        def grouped(m):
            return mean(mean(cases(m,key,i) for i in ids if aliases[i]["group"] == g)
                        for g in groups)
        line(label, *(sum(cases(m,key,i) for i in ids) for m in ARMS),
             *(f"{dedup(m,any)}/{dedup(m,all)}" for m in ARMS),
             *(f"{grouped(m):.2%}" for m in ARMS))
    table("誤報與畫框（逐窗加總）", "臂 | 事前誤報/窗 | 正常誤報/窗 | 測試窗 | 全越界 | 空框 | 空框率 | 空框誤報 | 空框重疊 | 貼框 | 貼框率 | 貼框誤報")
    for m in ARMS:
        n = total(m,"windows")
        line(m, f"{total(m,'pre')}/{total(m,'pre_n')}", f"{total(m,'fp')}/{total(m,'normal')}",
             n, total(m,"outside"), total(m,"empty"), f"{total(m,'empty')/n:.4%}",
             total(m,"empty_fp"), total(m,"empty_overlap"), total(m,"edge"),
             f"{total(m,'edge')/n:.4%}", total(m,"edge_fp"))
    table("組等權補充", "臂 | 全切點首響及時（組內按 SHA） | 事前誤報率 | 正常誤報率")
    for m in ARMS:
        cuts = [[i for i in ids if aliases[i]["group"] == g] for g in groups]
        first = mean(mean(all(cases(m, "first", i) for i in same)
                          for same in by_sha.values() if same[0] in group) for group in cuts)
        rates = [mean(total(m, k, group)/total(m, n, group)
                      for group in cuts if total(m, n, group))
                 for k, n in (("pre", "pre_n"), ("fp", "normal"))]
        line(m, *(f"{x:.2%}" for x in (first, *rates)))
    table("單臂及時（兩臂欄均按 F1 / ppp；— 為未報）",
          "ID | 同輸入 ID | 組 | 及時臂 | 首個重疊警報發布 | 逾時點數 | 事前誤報 | 正常誤報 | 新響 | 首響及時")
    for i in ids:
        f, p = pair(i)
        if f["hit"] == p["hit"]:
            continue
        winner = "F1" if int(f["hit"]) else "ppp"
        if winner == "ppp":
            assert f["late"] and f["late"] == f["next_release"]
        line(short[i], ",".join(short[j] for j in by_sha[f["sha"]] if j!=i) or "—",
             "g"+str(groups.index(f["group"])+1), winner,
             *("/".join(r[k] or "—" for r in (f,p)) for k in
               ("release","late","pre","fp","onset","first")))
    g2 = [i for i in ids if aliases[i]["group"] == groups[1]]
    audit = json.loads((HERE / "audit8.json").read_text())
    ranks = audit["ranks"]
    assert set(ranks) == {i for i in g2 if int(data[i,"F1"]["feasible"])}
    table(f"g2 {groups[1]} 可達件（原分數）", "ID | SHA 前八碼 | 臂 | 前綴 p99 | 測試 p99 | 測試最高 | 及時最高 | 及時最高−門檻 | 誤報/正常窗 | 全流名次/不低於及時最高分的正常窗數")
    for i in g2:
        for r in pair(i):
            if int(r["feasible"]):
                lo, hi, cost = ranks[i][r["arm"]]
                rank = str(lo) if lo == hi else f"{lo}–{hi}"
                line(short[i], r["sha"][:8], r["arm"],
                     *(f"{float(r[k]):.6f}" for k in ("threshold","test99","testmax","best")),
                     f"{float(r['best'])-float(r['threshold']):+.6f}", r["fp"]+"/"+r["normal"],
                     f"{rank}/{cost}")
    table("§3 重算（全池欄為誤報/及時/首報；逐條欄為及時）",
          "臂 | 全池789 | 全池370 | 逐條F1額度 | 1% floor | 1% ceil | 晚≤60 | 去015、123誤報/正常窗")
    keep = [i for i in ids if short[i] not in ("015", "123")]
    for m in (*ARMS, "SC16"):
        pooled = ["/".join(map(str, audit["pooled"][cap][m])) for cap in ("789", "370")]
        if m == "SC16":
            line(m, *pooled, *(["—"]*5))
            continue
        late = sum(int(data[i,m]["late"] or 61) <= 60 for i in ids)
        line(m, *pooled, *audit["local"][m], late, f"{total(m,'fp',keep)}/{total(m,'normal',keep)}")
    table("逐序列測試窗（數量及比率）", "ID | 臂 | 窗 | 同側全越界 | 空框 | 空框率 | 空框誤報 | 其餘誤報 | 貼框 | 貼框率")
    for i in ids:
        for r in pair(i):
            line(short[i], r["arm"], r["windows"], r["outside"], r["empty"],
                 f"{float(r['empty_rate']):.4%}", r["empty_fp"], int(r["fp"])-int(r["empty_fp"]),
                 r["edge"], f"{float(r['edge_rate']):.4%}")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = HERE / "TABLES.md"
    text = build()
    if args.check:
        if out.read_bytes() != text.encode():
            raise SystemExit("TABLES_DIFFER")
        print("TABLES_MATCH")
    else:
        out.write_text(text)
