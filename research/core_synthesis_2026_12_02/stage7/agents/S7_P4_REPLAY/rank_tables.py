"""Print the numerical sections of RANK_2X2_REPORT.md."""
import json
from rank_eval import FIELDS, PAIRS, INTERACTION, arms


def ci(v):
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def table(header):
    print("\n|"+header+"|")
    print("|"+"---|"*(header.count("|")+1))


def line(*values):
    print("|"+"|".join(map(str,values))+"|")


result = json.load(open("RANK_2X2.json"))
for policy,title in [("tail","補末窗（#111）"),("grid","只取規則格點（Stage 7）")]:
    r = result[policy]
    print(f"\n## {title}\n\n【事實】H0；跨格為同 K 的政策比較。")
    table("格|窗數|聯集點數|命中件|召回 %|純正常窗 %|正常段告警 %|raw16 ≠ rank16 決策數 / 2344")
    for c,cell in r["cells"].items():
        h = cell["arms"]["H0"]
        line(c,cell["windows"],f"{cell['union']:,}",h["counts"]["recall"],
             *(f"{h['percent'][f][0]:.3f}" for f in FIELDS[:3]),cell["raw_rank_different"])
    table("H0 對照|召回 Δ pp [95% CI]|純正常窗 Δ pp [95% CI]|正常段 Δ pp [95% CI]|新增/流失|聯集不等條數")
    for name in PAIRS+[INTERACTION]:
        d = r["H0_changes"].get(name)
        line(name,*(ci(r["across_pp"]["H0"][name][f]) for f in FIELDS[:3]),
             f"{d['gain']}/{d['loss']}" if d else "—",d["different_union"] if d else "—")
    z = r["control91_B_A"]
    print(f"\n選 B0 的 91 條內，B 相對 A 有 {z['different_windows']} 條 H0 起點集合不同，"
          f"{z['different_hits']} 條事件集合不同，新增 {z['gain']}、流失 {z['loss']} 件。")
    print("\n### 同格單換相對 H0\n\n【事實】各欄 Δ 為組等權百分點；正的告警差表示告警更多。")
    for c,cell in r["cells"].items():
        table(f"{c}：池.位置.打分|新增/流失件|新增/流失 pp|召回 Δ [95% CI]|純正常窗 Δ [95% CI]|正常段 Δ [95% CI]")
        for a in arms[1:]:
            if not cell["raw_rank_different"] and a.endswith("rank16"):
                continue
            x = cell["arms"][a]["counts"]
            d = cell["paired_pp"][a+" - H0"]
            line(a,f"{x['gain']}/{x['loss']}",f"{d['gain'][0]:.3f}/{d['loss'][0]:.3f}",
                 *(ci(d[f]) for f in FIELDS[:3]))
    print("\n### 固定打分及另一因素的配對召回差（pp）")
    table("對照|A|B|C|D")
    for name in r["cells"]["A"]["paired_pp"]:
        if name.endswith("H0"):
            continue
        line(name,*(ci(cell["paired_pp"][name]["recall"])
                    if cell["raw_rank_different"] or "rank16" not in name else "同 raw16"
                    for cell in r["cells"].values()))
