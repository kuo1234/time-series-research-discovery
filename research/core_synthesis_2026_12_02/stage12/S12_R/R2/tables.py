"""Read-only --check; standard library only."""
import argparse
import csv
import json
import hashlib
import gzip
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def read(name):
    if name.endswith("short.csv"):
        with gzip.open(ROOT/(name+".gz"),"rt") as f:
            return list(csv.DictReader(f))
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def grouped(rows, fn):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(fn(row))
    return mean(map(mean, groups.values()))


def combined():
    data = read("series.csv")
    second = read("g60_series.csv")
    ref = {r["id"]:r for r in data if r["system"]=="B0"}
    assert len(ref)==559 and len(second)==1677
    for r in second:
        if r["system"]=="B0":
            assert all(r[k]==v for k,v in ref[r["id"]].items() if k!="code_sha")
        else:
            data.append(r)
    return data


def build():
    data = combined()
    second = read("g60_short.csv")
    diagnostics = read("short.csv")+[r for r in second if r["system"]!="B0"]
    meta = (ROOT/"g60_evaluation.json").read_bytes()
    info = json.loads(meta)
    assert info["entrypoint_sha"]==hashlib.sha256((ROOT/"evaluate.py").read_bytes()).hexdigest()
    assert info["provenance_sha"]==hashlib.sha256((ROOT/"provenance.py").read_bytes()).hexdigest()
    digest = hashlib.sha256(meta).hexdigest()
    for r in second+read("g60_series.csv"):
        assert r["entrypoint_sha"]==info["entrypoint_sha"] and r["evaluation_sha"]==digest
    code = json.loads((ROOT/"code.json").read_text())
    code_sha = hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    assert info["code"]=={("engine.py" if k=="evaluate.py" else k):v for k,v in code.items()}
    assert info["code_sha"]==hashlib.sha256(json.dumps(info["code"],sort_keys=True).encode()).hexdigest()
    for name,digest in code.items():
        # The byte-identical G120 evaluator was renamed before the G60 run.
        p = ROOT/("engine.py" if name=="evaluate.py" else name)
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    assert len(diagnostics) == sum(int(r["short"]) for r in data)
    by_id = {}
    stats = read("estimates.csv")
    checks = json.loads((ROOT/"checks.json").read_text())
    assert len(checks) == 6 and max(r["max_abs"] for r in checks) <= .001
    assert len({(r["id"], r["system"]) for r in data}) == len(data) == 2795
    primary = json.loads((ROOT/"primary.json").read_text())
    main = {r["id"]:r for r in primary["rows"]}
    assert len(main) == 450
    for r in data:
        if r["E"]=="0" and r["system"] in ("B0","G120/mean"):
            item = main[r["id"]]
            assert item["events"]==int(r["events"]) and item["group"]==r["group"]
            assert item["base" if r["system"]=="B0" else "main"]==int(r["hits"])
            assert item["base_points_sha" if r["system"]=="B0" else "signal_sha"]==r["signal_sha"]
    row = next(r for r in stats if (r["pool"],r["arm"],r["subset"],r["metric"])==
               ("E0","G120/mean","group","recall"))
    for a,b in zip(("delta","lo","hi"),("mean","lower","upper")):
        assert abs(float(row[a])-primary["pp"][b])<1e-10
    for r in data:
        key = hashlib.sha256(r["id"].encode()).hexdigest()[:24]
        by_id[key,r["system"]] = r
        assert r["code_sha"] == (info["code_sha"] if r["system"].startswith("G60/") else code_sha)
        assert bool(r["fallback_reason"]) == bool(int(r["fallback"]))
        if r["system"] == "B0" or int(r["fallback"]):
            assert r["signal_sha"] == r["base_points_sha"]
        starts = json.loads(r["starts"])
        assert len(starts) == int(r["K"]) == (int(r["candidates"])+99)//100
        assert all((s-int(r["cut"]))%60 == 0 and int(r["cut"])<=s<=int(r["T"])//60*60-240 for s in starts)
        assert all(abs(s-t)>=120 for i,s in enumerate(starts) for t in starts[:i])
        assert sum(int(r[k]) for k in ("short","medium","long")) == int(r["events"])
        assert sum(int(r[k+"_hits"]) for k in ("short","medium","long")) == int(r["hits"])
    v = ROOT.parents[1]/"S12_FUSE/V/results"
    with (v/"events.csv").open() as f:
        expected = {(hashlib.sha256(r["id"].encode()).hexdigest()[:24],r["event_index"]):
                    (r["start"],r["end"],r["B0"]) for r in csv.DictReader(f) if int(r["end"])-int(r["start"])<=60}
    observed = {}
    for d in diagnostics:
        key,arm = d["key"],d["system"]
        r = by_id[key,arm]
        if r["E"]=="0" and arm=="B0":
            observed[key,d["event"]] = d["a"],d["b"],d["hit"]
        cut = int(r["cut"])
        a,b = int(d["a"])+cut,int(d["b"])+cut
        starts = json.loads(r["starts"])
        assert int(d["hit"])==any(s<b and s+240>a for s in starts)
        if d["first"]:
            first = int(d["first"])
            assert first<b and first+240>a and int(d["rank"])>0
            assert int(d["selected"])==(first in starts)
        assert bool(d["blocked_by"]) == (d["status"]=="nms")
    assert observed==expected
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
        lines.extend(["","短事件：每件取 NMS 前分數最高的合法相交窗。同分取早。排名中位數只含有合法相交窗的事件。",
                      "","|臂|事件|首窗名次中位|首窗入選|NMS 壓掉|名額已滿|全遮罩|不可覆蓋|其他窗補中|未中且 NMS 壓掉|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for arm in dict.fromkeys(r["system"] for r in selected):
            diags = [d for d in diagnostics if d["system"]==arm and
                     (pool=="ALL" or pool=="E"+by_id[d["key"],arm]["E"])]
            counts = Counter(d["status"] for d in diags)
            ranks = [int(d["rank"]) for d in diags if d["rank"]]
            assert sum(int(d["hit"]) for d in diags) == sum(int(r["short_hits"]) for r in selected if r["system"]==arm)
            for d in diags:
                if d["status"]=="nms":
                    assert int(d["blocked_by"]) in json.loads(by_id[d["key"],arm]["starts"])
                    assert abs(int(d["blocked_by"])-int(d["first"]))<120
            lines.append(f"|{arm}|{len(diags)}|{median(ranks)}|{counts['selected']}|{counts['nms']}|"
                         f"{counts['budget']}|{counts['masked']}|{counts['uncovered']}|"
                         f"{sum(int(d['hit'])-int(d['selected']) for d in diags)}|"
                         f"{sum(d['hit']=='0' and d['status']=='nms' for d in diags)}|")
        if pool=="E0":
            lines.extend(["","短事件個案（事件座標相對測試段；窗起點為絕對座標）。",
                          "","|ID|臂|事件 [a,b)|點排名|首相交窗起點|名次/K|抑制窗|入選/命中|",
                          "|---|---|---|---:|---:|---:|---:|---:|"])
            examples = set()
            for d in sorted(diagnostics,key=lambda r:(r["key"],int(r["event"]),r["system"])):
                r = by_id[d["key"],d["system"]]
                if r["E"]!="0" or d["status"]!="nms" or d["system"] in examples:
                    continue
                examples.add(d["system"])
                lines.append(f"|{r['id']}|{d['system']}|[{d['a']},{d['b']})|{d['point_rank']}|{d['first']}|"
                             f"{d['rank']}/{d['K']}|{d['blocked_by']}|{d['selected']}/{d['hit']}|")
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
