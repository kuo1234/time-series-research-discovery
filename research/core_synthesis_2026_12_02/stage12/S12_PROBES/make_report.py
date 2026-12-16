import json
from pathlib import Path

# Keep the preregistered display order without importing lab-only scoring code.
KINDS = "SPIKE LEVEL NOISE PER×2 PER×0.5 SHAPE SCALE DRIFT".split()
SETTINGS = [(k, d) for k in (3, 5, 10) for d in (5, 10, 20)]


def fmt(s):
    if not s["n"]:
        return "—"
    return f'{s["mean"]:.4f} [{s["ci"][0]:.4f}, {s["ci"][1]:.4f}]'


def table(title, headings, records):
    lines.extend(["",title,""," | ".join(headings)," | ".join(["---"]+["---:"]*(len(headings)-1))])
    lines.extend(" | ".join(map(str,r)) for r in records)


root = Path(__file__).resolve().parent
lines = ["# S12-PROBES｜PR #121 線上設定檢查","",
         "【事實】僅已曝光 DEV；559 條／226 組。以下為組等權估計，括號為組級 bootstrap 95% CI。原始計數另列。分層、分母與設定見 JSON、逐序列 CSV 和 [方法](METHOD.md)。"]
data = json.loads((root/"P23.json").read_text())
table("## P2　超出前綴殘差範圍",["層／放寬","測試點","事件點","正常點","至少一點超界的事件"],
      ([layer+" / "+band+"%"]+[fmt(v[k]) for k in ["outside","event","normal","hit"]]
       for layer,part in data["P2"].items() for band,v in part.items()))
changes = data["P3"]["all"]
table("## P3　切換敏感度（460 條可靠）",["輪數／死區","至少一次","每萬點","正常次數","事件次數","回彈率"],
      ([key,fmt(v["switched"]),fmt(v["frequency"]),v["totals"]["normal"],v["totals"]["event"],fmt(v["rebound"])]
       for k,d in SETTINGS for key in [f"{k}-{d}"] for v in [changes[key]]))
lines += ["","【推論】正常點也可能超出前綴範圍；切換回彈是抖動代理量，不能直接判定週期變化真假。"]
if (root/"P1.json").exists() and (root/"P4.json").exists():
    p1 = json.loads((root/"P1.json").read_text())
    table("## P1　逐點拼接",["臂／配對差","VUS-PR","AUC-PR","1% 召回"],
          ([key]+[fmt(v[m]) for m in ["VUS-PR","AUC-PR","recall"]] for key,v in p1["all"].items()))
    table("### EDGE − OFF 分層",["層","VUS-PR","AUC-PR","1% 召回"],
          ([key]+[fmt(v["EDGE − OFF"][m]) for m in ["VUS-PR","AUC-PR","recall"]] for key,v in p1.items()))
    p4 = json.loads((root/"P4.json").read_text())
    for metric,title in [("detected","偵測率"),("only","僅該專家偵測"),("fpr","正常點誤報率"),("auc","事件最大分數 AUC")]:
        table("## P4　"+title,["專家"]+KINDS,([key]+[f'{v[k][metric]["mean"]:.4f}' if v[k][metric]["n"] else "—"
            for k in KINDS] for key,v in p4.items()))
    lines += ["","【推論】P1 衡量拼接代價，不能代表端到端線上效能。P4 事件長度和覆蓋率不一，應連同正常誤報及有效分母解讀；獨有命中不能直接當作融合增益。"]
else:
    lines += ["","【事實】P4 CPU 與 GPU 後續作業尚未全部完成；P1、P4 無最終估計。"]
(root/"REPORT.md").write_text("\n".join(lines)+"\n")
