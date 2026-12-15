"""Render A8.1 locally from the summary (Python standard library only)."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "decomposition.json").read_text())
v = data["verification"]
scopes = data["scopes"]
names = {"all": "原池", "no_OPPORTUNITY": "去 OPPORTUNITY",
         "exclude_related_groups": "剔除三族相關組"}
strata = ("overall", "UCR", "TSB-MULTI", "TSB-SINGLE")
arms = ("T1", "T12", "T13", "FULL")


def ci(stat):
    return "{delta:+.5f} [{ci95_low:+.5f}, {ci95_high:+.5f}]".format(**stat)


def subsets():
    for k, label in names.items():
        for s in strata:
            yield label + ("" if s == "overall" else f" · {s}"), scopes[f"{k}/{s}"]


def direction(stat):
    if stat["ci95_low"] > 0:
        return "提高"
    if stat["ci95_high"] < 0:
        return "降低"
    return "差異未能與零區分"


lines = ["# P4-A8 A.1｜權重與分數的拆解（事後診斷）", "",
         "依 `37dcc48`，使用已曝光 DEV、原五折固定 OOF checkpoint。僅診斷機制，"
         "不重訓、不影響既有判定，未使用 EDB。", "",
         "## 如何讀這四個版本", "",
         "每折、種子、序列各自計算。t 表示一個窗中的一欄，橫線為該序列所有窗、所有欄的平均；"
         "w 和 x 分別為七路 softmax 權重與未混合 logit。", "",
         "- T1（M）＝ w̄ᵀxₜ，以固定序列平均權重組合當下分數。",
         "- T12 ＝ T1 ＋ (wₜ − w̄)ᵀx̄。第二項衡量權重變動與各專家平均 logit 差異的作用。",
         "- T13 ＝ T1 ＋ (wₜ − w̄)ᵀ(xₜ − x̄)。第三項衡量權重與分數偏離各自均值的交互作用。",
         "- FULL（ROUTE）＝ wₜᵀxₜ，含全部三項。", "",
         "## 主要觀察", ""]
for key, label in (("all/overall", "全體"), ("all/UCR", "UCR"),
                   ("no_OPPORTUNITY/overall", "去 OPPORTUNITY"),
                   ("exclude_related_groups/overall", "剔除三族相關組")):
    c = scopes[key]["metrics"]["VUS-PR"]["contrasts"]
    lines.append(f"- **{label}**：FULL − T1 {ci(c['FULL-T1'])}。"
                 f"在 T13 上加入第二項，VUS-PR {direction(c['FULL-T13'])}（{ci(c['FULL-T13'])}）；"
                 f"在 T12 上加入第三項，VUS-PR {direction(c['FULL-T12'])}（{ci(c['FULL-T12'])}）。")
lines += ["", "上述方向依各自 95% 區間是否跨零描述。這些是不同條件下的配對差；"
          "只有 logit 恆等式可相加。經 sigmoid、拼接、種子平均與非線性評分後，"
          "不能把各項 VUS-PR 改善相加，也不能單憑交互作用推論閘門選對專家。", "",
          "## 核對與統計", "",
          f"- 先在合成資料空跑，再以種子 {', '.join(map(str, v['seeds']))} 重播 {v['n_replays']} 個序列×種子。"
          "從原 forward 擷取同一組 w、x，先轉 float64，獨立計算直接內積與三項和，"
          f"全池逐欄最大絕對誤差 **{v['logit_error']:.4g}**（要求 < 1e-9）。"
          "這是原始輸入的雙精度代數核對，不是拿已捨入的 float32 輸出與雙精度值相減。",
          "- 全部核對通過後才評分。T1、FULL 保留原 M、ROUTE 的 float32 歸約；"
          "T12、T13 在 float64 相加後轉回 float32。四者均沿用原 16 點展開、sigmoid、"
          "重疊窗拼接、尾端外插與三種子點機率平均。"
          f"原臂逐種子與集成點分數最大誤差 {max(v['point_errors'].values()):g}；"
          f"重算兩臂官方指標最大誤差 {max(data['metric_errors'].values()):g}。",
          "- 四版均以 `s7_parallel_metrics.py` 呼叫相同官方 S4 harness（最多 8 workers）。"
          "原組內平均後組等權，配對組級 bootstrap 10,000 次，seed 202712151145，"
          "百分位 95% 區間。A8 未指定對比次序，完整列六個配對，兩指標共 144 個探索性區間，未作多重校正。",
          "- 去 OPPORTUNITY 依 A4 只移除該族 27 條。另一切片依複審 §2 剔除含 SMD、Exathlon、"
          "OPPORTUNITY 任一成員的原組（90 條加 8 條同組序列）。只改評分子集；原訓練仍可能見過相關來源。"
          "各切片內重新按組平均，跨層組可能重複出現，不能將層別組數直接相加。", ""]
for metric in ("VUS-PR", "AUC-PR"):
    lines += [f"## {metric}", "", "| 範圍 | 序列／組 | T1 | T12 | T13 | FULL |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, entry in subsets():
        means = entry["metrics"][metric]["means"]
        values = " | ".join(f"{means[a]:.5f}" for a in arms)
        lines.append(f"| {label} | {entry['n_series']}／{entry['n_groups']} | {values} |")
    for pairs in (("T12-T1", "T13-T1", "FULL-T1"), ("FULL-T13", "FULL-T12", "T13-T12")):
        lines += ["", "| 範圍 | " + " | ".join(pairs) + " |", "|---|---:|---:|---:|"]
        for label, entry in subsets():
            c = entry["metrics"][metric]["contrasts"]
            lines.append(f"| {label} | " + " | ".join(ci(c[p]) for p in pairs) + " |")
    lines.append("")
extra = HERE / "equal_control.json"
if extra.exists():
    eq = json.loads(extra.read_text())
    lines += ["## P4-A9 第 2、3 點｜等權推論與精度核查", "",
              "依 `e0ff0d7`，仍為原 DEV 的事後機制診斷。EQ 對同一 ROUTE checkpoint 的七路"
              "欄級 logit（含 APP）固定各 1/7，沿用原 float32 混合、sigmoid、拼接、尾端與種子平均。"
              "只有 ROUTE − EQ 在固定七路輸出下直接比較學得權重與等權推論。OE 是六路逐點秩平均，"
              "故 EQ − OE 同時涉及專家集合、表示與讀出，不能單獨歸因給 APP。", "",
              "### 等權推論", "",
              "使用同一官方 harness；OE 讀 `S7_RUN/phase4_msad_formal/per_series.csv` "
              f"（SHA-256 `{eq['oe_sha256']}`），核對 ID、組、折、分層與 family。"
              "沿用上文的組等權配對方法，10,000 次、seed 202712151230；另 30 個未校正區間。", ""]
    for metric in ("VUS-PR", "AUC-PR"):
        c = eq["scopes"]["overall"]["metrics"][metric]["contrasts"]
        lines += [f"**{metric}**：相對 EQ，全體改用已學得權重後，{metric} {direction(c['FULL-EQ'])}"
                  f"（{ci(c['FULL-EQ'])}）。", "",
                  "| 範圍 | 序列／組 | ROUTE | EQ | OE | M | ROUTE − EQ | EQ − OE | EQ − M |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for key in (*strata, "no_OPPORTUNITY"):
            e = eq["scopes"][key]
            m = e["metrics"][metric]
            values = " | ".join(f"{m['means'][k]:.5f}" for k in ("FULL", "EQ", "OE", "T1"))
            deltas = " | ".join(ci(m["contrasts"][k]) for k in ("FULL-EQ", "EQ-OE", "EQ-T1"))
            label = names.get(key, "全體" if key == "overall" else key)
            lines.append(f"| {label} | {e['n_series']}／{e['n_groups']} | {values} | {deltas} |")
        lines.append("")
    lines += ["### A.1 精度與端到端差距", "",
              f"第二次重播在 float64 下三項和對直接內積的最大絕對誤差為 {eq['logit_error']:.5g}。"
              f"原精度第一項對 M、完整對 ROUTE 的集成點分數最大誤差分別為 {v['point_errors']['T1']:g}、"
              f"{v['point_errors']['FULL']:g}；與既有官方指標的最大誤差為 {max(data['metric_errors'].values()):g}。",
              "", "下表從同一份原生權重與專家 logit 出發，另用 float64 計算各項（完整用三項和）、"
              "sigmoid、重疊平均、尾端與種子平均，和上文實際評估的四版比較。"
              "T12、T13 的原路徑已用雙精度相加，僅在 sigmoid 前轉 float32。"
              "點 MAE 依全池點數加權；其餘 max 均為絕對值。兩項指標各列逐序列最大絕對差／"
              "組等權有號差（雙精度減原路徑）。不以精度核查版本取代正式對照。", "",
              "| 版本 | logit max | 單種子點 max | 集成點 max | 集成點 MAE | VUS-PR | AUC-PR |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        p = eq["precision"][arm]
        values = [f"{p[k]:.4g}" for k in ("logit_max", "seed_point_max", "point_max", "point_mae")]
        values += [f"{p[m]['max_abs']:.4g} / {p[m]['group_delta']:+.4g}" for m in ("VUS-PR", "AUC-PR")]
        lines.append(f"| {arm} | " + " | ".join(values) + " |")
    lines += ["", "### A.1 指定分層對比", "",
              "沿用 A8 seed 202712151145。下列兩欄分別衡量保留第二項時加入交互項、"
              "保留交互項時加入第二項的條件差。四版絕對分數見上文。", "",
              "| 指標 | 層 | FULL − T12 | FULL − T13 |", "|---|---|---:|---:|"]
    for metric in ("VUS-PR", "AUC-PR"):
        for key in ("UCR", "TSB-MULTI"):
            c = scopes["all/"+key]["metrics"][metric]["contrasts"]
            lines.append(f"| {metric} | {key} | {ci(c['FULL-T12'])} | {ci(c['FULL-T13'])} |")
    lines += ["", "A9 重現：A8 完成後，以相同環境執行 `equal_control.py`、`equal_control.py --score`"
              "（先各加 `--synthetic` 空跑）；從 `decomp/equal/` 取 `equal_control.json` 與包含 A8、A9 "
              "的 `decomposition_series.csv`，再執行 `render_decomposition.py`。", ""]

lines += ["## 重現", "",
          "在 kuo `~/core2612/S7_P4_DIAG_20261215/decomp/` 放入 `local_alignment.py`、"
          "`decomposition.py`、`evaluate_decomposition.py`，以 `~/vlm4ts_phase_r/venv/bin/python3 -Bu` "
          "依序執行後兩個腳本（先各帶 `--synthetic`，再正式執行）。四份 NPZ 與核對記錄留在該目錄。"
          "取回 `decomposition.json` 與 `decomposition_series.csv`（逐序列四版雙指標、折、組與各種子"
          "重建誤差），執行 `render_decomposition.py` 產生本報告。"]
(HERE / "DECOMPOSITION_REPORT.md").write_text("\n".join(lines) + "\n")
