"""Read-only --check; standard library only."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def grouped(rows, fn):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(fn(row))
    return mean(map(mean, groups.values()))


def build():
    data = read("series.csv")
    stats = read("estimates.csv")
    checks = json.loads((ROOT/"checks.json").read_text())
    assert len(checks) == 6 and max(r["max_abs"] for r in checks) <= .001
    assert len({(r["id"], r["system"]) for r in data}) == len(data) == 2795
    for r in data:
        starts = json.loads(r["starts"])
        assert len(starts) == int(r["K"]) == (int(r["candidates"])+99)//100
        assert all((s-int(r["cut"]))%60 == 0 and int(r["cut"])<=s<=int(r["T"])//60*60-240 for s in starts)
        assert all(abs(s-t)>=120 for i,s in enumerate(starts) for t in starts[:i])
        assert sum(int(r[k]) for k in ("short","medium","long")) == int(r["events"])
        assert sum(int(r[k+"_hits"]) for k in ("short","medium","long")) == int(r["hits"])
    lines = ["# R2｜已曝光資料上的探索（次要區間未調整）","",
             f"E1 × 兩尺度共六次核對，最大逐點差 {max(r['max_abs'] for r in checks):.3g}。"]
    for pool in ("E0","ALL","E1"):
        selected = [r for r in data if pool=="ALL" or pool=="E"+r["E"]]
        lookup = {(r["arm"],r["subset"],r["metric"]): r for r in stats if r["pool"] == pool}
        lines.extend(["",f"## {pool}","","|臂|子集|ID/SHA/組|B0 %|臂 %|差 pp [95%]|AP 差|VUS-PR 差|",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for (arm, sub, metric), row in lookup.items():
            if metric != "recall":
                continue
            def interval(m):
                item = lookup.get((arm,sub,m))
                if item is None:
                    return "—"
                d = 4 if m!="recall" else 2
                a,b,c = (float(item[k]) for k in ("delta","lo","hi"))
                return f"{a:+.{d}f} [{b:+.{d}f}, {c:+.{d}f}]"
            b, delta = float(row["base"]),float(row["delta"])
            lines.append(f"|{arm}|{sub}|{row['n']}/{row['sha']}/{row['groups']}|{b:.2f}|{b+delta:.2f}|"
                         f"{interval('recall')}|{interval('AUC-PR')}|{interval('VUS-PR')}|")
        lines.extend(["","|臂|編碼/千點|新增/千點|新增/pp|正常窗/K|超標點/正常點|組 %|段數/平均長|回退/非法窗|同分 ID|取晚 %|任意同分保守界 %|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for arm in dict.fromkeys(r["system"] for r in selected):
            rows = [r for r in selected if r["system"] == arm]
            active = [r for r in rows if int(r["events"])]
            def total(k):
                return sum(int(r[k]) for r in rows)
            def rate(k):
                return grouped(active, lambda r: 100*int(r[k])/int(r["events"]))
            cost, extra = [grouped(rows, lambda r: 1000*int(r[k])/int(r["T"])) for k in ("views","extra")]
            if arm == "B0":
                ref = rate("hits")
            delta = rate("hits")-ref
            if arm != "B0":
                assert abs(delta-float(lookup[arm,"group","recall"]["delta"])) < 1e-10
            per = f"{extra/delta:.2f}" if delta>0 else "—"
            p99 = grouped([r for r in rows if int(r["normal"])], lambda r: 100*int(r["false"])/int(r["normal"]))
            lines.append(f"|{arm}|{cost:.2f}|{extra:.2f}|{per}|{total('normal_windows')}/{total('K')}|"
                         f"{total('false')}/{total('normal')}|{p99:.3f}|{total('segments')}/{total('false')/total('segments'):.2f}|"
                         f"{total('fallback')}/{total('invalid')}|{sum(int(r['ties'])>0 for r in rows)}|"
                         f"{rate('late'):.2f}|{rate('lower'):.2f}–{rate('upper'):.2f}|")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = ROOT/"tables.md"
    if parser.parse_args().check:
        if path.read_text() != build():
            raise SystemExit("table mismatch")
        print("TABLES_MATCH")
    else:
        path.write_text(build())
