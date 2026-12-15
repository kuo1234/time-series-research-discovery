"""Render the numerical appendix of REPLAY_REPORT.md."""
import json
from evaluate import arms,methods,keys


def ci(v):
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def table(header):
    print("\n|"+header+"|")
    print("|"+"---|"*(header.count("|")+1))


for model,r in json.load(open("REPLAY.json"))["models"].items():
    rows = r["rows"].values()
    events = sum(x["n"] for x in rows)
    normal = sum(x["normal"] for x in rows)
    n = sum(x["k"] for x in rows)
    miss = events-r["arms"]["H0"]["counts"]["recall"]
    print(f"\n## {model}\n\n【事實】{events} 件事件，H0 漏 {miss} 件；{normal} 個正常區段，"
          f"{n} 個告警窗，聯集 {r['union']:,} 點。")
    table("提名.位置.打分|進池→合法→新增|流失|新增/流失 pp|事件覆蓋 %|Δ 覆蓋 pp [95% CI]|正常區段 %|純正常窗 %|52：H0/池/合法/增/失")
    for m in arms:
        stats = r["arms"][m]
        c,p = stats["counts"],stats["percent"]
        delta = "—" if m=="H0" else ci(r["paired_pp"][m+" - H0"]["recall"])
        trace = "/".join(map(str,r["trace52"][m]))
        print(f"|{m}|{c['pool']}→{c['legal']}→{c['gain']}|{c['loss']}|"
              f"{p['gain'][0]:.3f}/{p['loss'][0]:.3f}|{p['recall'][0]:.3f}|{delta}|"
              f"{p['normal_segments'][0]:.3f}|{p['false_windows'][0]:.3f}|{trace}|")
    table("配對差 pp [95% CI]|進池|合法|覆蓋|正常區段|純正常窗")
    for name,v in r["paired_pp"].items():
        if name.endswith("H0"):
            continue
        print("|"+name+"|"+"|".join(ci(v[f]) for f in
              ("pool","legal","recall","normal_segments","false_windows"))+"|")
