"""Render the A7.1 tables from local_alignment.json, offline."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "local_alignment.json").read_text())
scopes = data["scopes"]
names = {"overall": "全體", "UCR": "UCR", "TSB-MULTI": "TSB-MULTI",
         "TSB-SINGLE": "TSB-SINGLE", "without_OPPORTUNITY": "去 OPPORTUNITY",
         "shiftable": "可平移"}
half, rand, control = "ROUTE - SHIFT-half", "ROUTE - SHIFT-rand", "SHIFT-half - M"
lines = ["# P4-A7.1 局部對應與逐欄權重變異（事後診斷）", "",
         "依 `53b902f` 的 P4-A7 第 1 點。僅使用已曝光 DEV 的固定外折預測；"
         "不重訓、不碰 EDB、不改 P4 或 EDB 判定。新方法須在未用過的資料上確認。", ""]


def verdict(c):
    passed = [s for s, key in (("half", half), ("rand", rand))
              if c[key]["ci95_low"] > 0]
    if len(passed) == 2:
        return "兩種平移均支持局部對應"
    if not passed:
        return "兩種平移均未達標，依 A7 增益主要歸於權重分布或位置，不能主張局部對應"
    return f"只有 {passed[0]} 支持局部對應，兩種平移未一致通過"


def interval(x):
    return "{delta:+.5f} [{ci95_low:+.5f}, {ci95_high:+.5f}]".format(**x)


for metric in ("VUS-PR", "AUC-PR"):
    lines += [f"**全體 {metric}**：{verdict(scopes['overall']['metrics'][metric]['contrasts'])}。", ""]

lines += ["兩項指標在 TSB-MULTI、TSB-SINGLE 和去掉 OPPORTUNITY 後均通過兩種平移檢查。"
          "UCR 的四個區間都跨零，不能主張局部對應。全體 SHIFT-half 也低於 M，"
          "因此 ROUTE 與平移的差距包含錯配造成的損失，不能當作相對序列平均權重的增益。", "",
          "## 配對結果", "",
          "先組內平均，再組等權。各比較用同一批序列作差，依來源組配對 bootstrap 10,000 次，"
          "各次比較重設 seed 202712142355。表列差值與 95% 百分位區間；"
          "共 36 個探索性區間，未作多重校正。依 A7，僅 ROUTE − SHIFT 的下界嚴格大於零才支持"
          "權重對準當下證據；逐一判讀，不挑選較佳平移。SHIFT-half − M 不作此判定。", ""]
for metric in ("VUS-PR", "AUC-PR"):
    lines += [f"### {metric}", "",
              "| 範圍 | 序列／組 | ROUTE − SHIFT-half | ROUTE − SHIFT-rand | SHIFT-half − M | 達標平移 |",
              "|---|---:|---:|---:|---:|---|"]
    for key, name in names.items():
        row = scopes[key]
        c = row["metrics"][metric]["contrasts"]
        passed = "、".join(s for s, p in (("half", half), ("rand", rand))
                          if c[p]["ci95_low"] > 0) or "無"
        lines.append(f"| {name} | {row['n_series']}／{row['n_groups']} | {interval(c[half])} | "
                     f"{interval(c[rand])} | {interval(c[control])} | {passed} |")
    lines.append("")

lines += ["## 序列內逐欄權重變異", "",
          "每折、序列、種子、專家先分別計算母體變異。令 N = 15n，S、Q 是權重總和與平方和，"
          "H 是 n 個窗平均的平方和。窗間 = H/n − (S/N)²，窗內 = Q/N − H/n，兩者和為總變異。"
          "使用 float64，先在同序列平均三種子的變異，再組內平均、組等權，未按序列長度加權。"
          "下表列窗間／窗內（原權重平方單位），JSON 另列總變異與子集。", "",
          "| 專家 | 全體 | UCR | TSB-MULTI | TSB-SINGLE |", "|---|---:|---:|---:|---:|"]
for e in ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3", "APP"):
    cells = ["{between:.6g} / {within:.6g}".format(**scopes[k]["variance"][e])
             for k in list(names)[:4]]
    lines.append(f"| {e} | " + " | ".join(cells) + " |")

short = scopes["overall"]["n_series"] - scopes["shiftable"]["n_series"]
lines += ["", "## 重播與保守約定", "",
          "- kuo `~/core2612/S7_P4_RUN_20261213/` 的 `code_a4`、五折與種子 "
          + "、".join(map(str, data["seeds"])) + "。先用 `synthetic_par` 空跑，另測 n=7、8、17。"
          "正式重播先核對折、專家與 scaler，再逐種子與集成核對全部點分數；最大絕對誤差："
          + "、".join(f"{k}={v:g}" for k, v in data["replay"].items()) + "。",
          "- 從 ROUTE 原 forward 取出同一批權重與專家輸出。M 用全序列所有窗與欄平均權重。"
          "只對權重沿窗軸正向循環平移（第 i 窗讀 i−d，索引取模），各窗 15×7 整塊移動。"
          "沿用原 sigmoid、拼接、尾端與種子平均。",
          f"- n < 8 共 {short} 條，兩臂均沿用原權重且不消耗亂數。其餘 half 取 ⌊n/2⌋，"
          "rand 依全池 ID 字串升序以獨立 `default_rng(202712142355).integers(4,n-3)` 抽一次，"
          "三種子共用。去 OPPORTUNITY 依 A4 只移除該 family 的序列，保留共組其他序列。",
          "- ROUTE、M 使用原 `P4-ROUTE.npz`、`ROUTE-mean-gate.npz` 及其官方評估"
          " `s7_p4_oof_evaluation.json`。兩個 SHIFT 以同一官方 S4 harness、"
          "`s7_parallel_metrics.py`（上限 8 workers）評估。", "",
          "## 重現與輸出", "",
          "在 kuo 的 `~/core2612/S7_P4_DIAG_20261215/` 使用 `~/vlm4ts_phase_r/venv/bin/python3 -Bu`，"
          "先後執行 `local_alignment.py`、`evaluate_alignment.py`（各先帶 `--synthetic`，再正式跑）。"
          "兩個 SHIFT 點分數在該目錄的同名 NPZ。`local_alignment.json` 含四臂均值、差值、區間與變異；"
          "`local_alignment_series.csv` 含各序列窗數、兩個位移量、指標與變異；"
          "`weight_moments.csv` 保留每折、序列、種子、專家的充分統計量。以 `render_alignment.py` 重建本報告。"]
(HERE / "LOCAL_ALIGNMENT_REPORT.md").write_text("\n".join(lines) + "\n")
