"""Build coverage/REPORT_TABLES.md from coverage.json (stdlib only)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
r = json.loads((root/"coverage.json").read_text())
KINDS = "SPIKE LEVEL NOISE PER×2 PER×0.5 SHAPE SCALE DRIFT".split()
ARMS = ["V0-PER", "V0-PREF", "V0-OFF"]
lines = []


def pct(s, ci=False):
    if not s.get("n"):
        return "—"
    text = f'{100*s["mean"]:.2f}'
    return text+f' [{100*s["ci"][0]:+.1f}, {100*s["ci"][1]:+.1f}]' if ci else text


def table(title, head, rows):
    lines.extend(["", title, "", " | ".join(head), " | ".join(["---"]+["---:"]*(len(head)-1))])
    lines.extend(" | ".join(map(str, row)) for row in rows)


cov = r["coverage"]["P0<60"]
table("### 同步距：各類事件有分數的比例／事件點覆蓋率／校準成功率（%）",
      ["類型"]+ARMS,
      ([k]+[f'{100*(1-v["no_score"]/v["copies"]):.2f}／{pct(v["scored"])}／{pct(v["cal_ok"])}'
            for v in (r["coverage"]["all"]["matched"][a][k] for a in ARMS)] for k in KINDS))
table("### 幾何覆蓋與校準（P₀<60；每格：事件完全無視窗／事件內無分數／校準失敗，皆為副本數）",
      ["設定・臂"]+KINDS,
      ([f"{c}・{a}"]+[f'{v["uncovered"]}／{v["no_score"]}／{v["cal_fail"]}' for v in (cov[c][a][k] for k in KINDS)]
       for c in ("L60", "SP") for a in ARMS))
table("### 每千點編碼次數（線上每 S 點一窗；組等權）", ["子集・設定"]+ARMS,
      ([f"{s}・{c}"]+[f'{r["coverage"][s][c][a]["SPIKE"]["enc_per_k"]["mean"]:.2f}' for a in ARMS]
       for s in ("all", "P0<60", "P0>=60") for c in ("L60", "matched")))
table("### 同步距：每千點實際窗數（完整副本／監測段；組等權）", ["類型"]+ARMS,
      ([k]+[f'{v["actual_per_k"]["mean"]:.2f}／{v["monitor_per_k"]["mean"]:.2f}'
            for v in (r["coverage"]["all"]["matched"][a][k] for a in ARMS)] for k in KINDS))

for comp, title in [("same_stride", "同步距（相同穩態編碼成本）"),
                    ("original_60", "原始固定編碼成本（S=60）"),
                    ("per_short_vs_w240_at_60", "P₀<60：V0-PER@S=P₀ 對 W240@S=60（編碼成本不同）")]:
    for sub, part in r["paired"][comp].items():
        if comp == "per_short_vs_w240_at_60" and sub != "P0<60":
            continue
        if comp == "original_60" and sub == "P0>=60":
            continue
        table(f"### {title}｜{sub}｜固定告警數：Top 1／每千點 1 個（%）",
              ["類型", "可評／副本"]+ARMS+["PER−PREF 每千點 1 個（百分點，95% CI）"],
              ([k, f'{part[k]["eligible"]}／{part[k]["copies"]}']
               + ["／".join(pct(part[k][a][m]) for m in ("top1","topk")) for a in ARMS]
               + [pct(part[k]["V0-PER − V0-PREF"]["topk"], True)] for k in KINDS))
        table(f"### {title}｜{sub}｜共同覆蓋偵測率（%）：前綴 99.9% 門檻／固定正常誤報 0.1%／1%",
              ["類型", "可評／副本"]+[f"{a} 前綴／0.1%／1%" for a in ARMS]+["PER 實際誤報（前綴門檻）", "PREF 實際誤報"],
              ([k, f'{part[k]["eligible"]}／{part[k]["copies"]}']
               + ["／".join(pct(part[k][a][m]) for m in ("det_pre", "det_f0.1%", "det_f1%")) for a in ARMS]
               + [pct(part[k]["V0-PER"]["fpr_pre"]), pct(part[k]["V0-PREF"]["fpr_pre"])] for k in KINDS))
        table(f"#### 成對差（百分點，組級 bootstrap 95% CI）｜{sub}",
              ["類型", "PER−PREF 固定 0.1%", "PER−PREF 固定 1%", "PER−PREF AUC", "PER−OFF 固定 0.1%", "PREF−OFF 固定 0.1%"],
              ([k]+[pct(part[k][p][m], True) for p, m in [("V0-PER − V0-PREF", "det_f0.1%"),
                    ("V0-PER − V0-PREF", "det_f1%"), ("V0-PER − V0-PREF", "auc"),
                    ("V0-PER − V0-OFF", "det_f0.1%"), ("V0-PREF − V0-OFF", "det_f0.1%")]] for k in KINDS))

own = r["coverage"]["P0>=60"]["L60"]
table("### 審查描述性對照的重現（P₀≥60，各臂自身覆蓋、前綴門檻；原 P4.csv）",
      ["類型", "V0-PER 偵測", "V0-PREF 偵測", "V0-PER 誤報", "V0-PREF 誤報", "序列／組"],
      ([k, pct(own["V0-PER"][k]["detected"]), pct(own["V0-PREF"][k]["detected"]),
        pct(own["V0-PER"][k]["fpr"]), pct(own["V0-PREF"][k]["fpr"]),
        f'{own["V0-PER"][k]["detected"]["n"]}／{own["V0-PER"][k]["detected"]["groups"]}'] for k in KINDS))
rp = r["repro"]
lines += ["", f'重現檢查（kuo S=60 對 lab 原始，P₀<60、h=m 類型）：{rp["series"]} 條、{rp["copies"]} 份臂副本；'
          f'有限值位置一致 {100*rp["same_nan"]:.1f}%，最大絕對差 {rp["max_abs"]:.3g}（分數中位尺度 {rp["median_scale"]:.3g}），'
          f'前綴門檻偵測一致 {100*rp["detected_agree"]:.1f}%（{rp["detected_n"]} 份）。']
(root/"REPORT_TABLES.md").write_text("\n".join(lines).lstrip()+"\n")
