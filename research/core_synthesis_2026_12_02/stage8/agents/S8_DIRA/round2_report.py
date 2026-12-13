"""Merge lab2 validation into the round 2 JSON and render the tables."""
from collections import Counter
import json
from pathlib import Path
import sys

path = Path("DIRA_ROUND2_REPORT.json")
dev = json.loads(path.read_text())
if len(sys.argv) > 1:
    dev["validation"] = json.loads(Path(sys.argv[1]).read_text())
    path.write_text(json.dumps(dev, separators=(",", ":"), allow_nan=False))
val = dev["validation"]
key = dev["best"]
main = dev["arms"][key]
test = val["arms"][key]
novel = val["unseen"][key]
lines = []
write = lines.append


def table(header, values):
    write("|"+header+"|")
    write("|"+"---|"*(1+header.count("|")))
    for row in values:
        write("|"+"|".join(map(str,row))+"|")
    write("")


def delta(d):
    if d["pp"] is None:
        return "—"
    a,b = d["ci"]
    return f"{d['pp']:+.3f} [{a:+.3f}, {b:+.3f}]"


def pct(v):
    return "—" if v is None else f"{v:.2f}"


def dashboard(arms):
    table("方法|序列/組|配對|改單|Δ pp [95% CI]|新增/流失/淨增|組/合計流失 %|聯集點|違規|比同配對秩和 pp [95% CI]",
          ([k, f"{d['series']}/{d['groups']}", d["pairs"] or "—", d["changed"], delta(d),
            f"{d['gained']}/{d['lost']}/{d['net']:+}", pct(d["group_loss"])+"/"+pct(d["pooled_loss"]),
            f"{d['points']:,}", d["violations"], delta(d["vs_sum"]) if "vs_sum" in d and not k.endswith("sum") else "—"]
           for k,d in arms.items()))


def sensitivity(arms):
    table("方法|去 Stock|最大組|去最大組|兩者皆去",
          ([k, delta(d["noStock"]), d["largest_group"], delta(d["noTop"]), delta(d["noBoth"])]
           for k,d in arms.items() if k != "H0"))
    table("方法|短事件|長事件|中心命中",
          ([k, *[delta(d[t]) for t in ("short","long","center")]] for k,d in arms.items() if k != "H0"))


def ranking(arms):
    table("方法|可改善序列|上限新增|上限 Δ pp [95% CI]|最佳可救名次中位|第 1 / 前 3|實取最優",
          ([k,d["improvable"],d["oracle"],delta(d["oracle_delta"]),d["rank"]["median"],
            f"{d['rank']['first']}/{d['rank']['top3']}",d["taken"]] for k,d in arms.items() if "rank" in d))


def families(src):
    table("資料家族|序列/組|改單|末位多尺度 Δ pp [95% CI]|末位秩和|新增/流失|組流失 %",
          ([family, f"{d['series']}/{d['groups']}",d["changed"],delta(d),delta(a["old.last.sum"]),
            f"{d['gained']}/{d['lost']}",pct(d["group_loss"])] for family,a in src["families"].items()
           for d in [a[key]]))


write(f"""# 方向 A 第二輪｜固定聯集長度的單窗交換

**P5 探索通過門檻。** 原池只換末位、4/16/60 點多尺度正差（`{key}`）相對 H0 {delta(main)} pp，組平均流失 {pct(main['group_loss'])}%，比秩和 {delta(main['vs_sum'])} pp。聯集固定 268,560 點。新增 126、流失 113，合計流失 5.20%，與門檻採用的組平均不同。四個過門檻臂：{', '.join(dev['passed'])}。多尺度與新池版同分，採原池；單尺度也達標，並未證明多尺度有額外優勢。

**S7 序列差集一次驗證。** {test['series']} 條／{test['groups']} 組，{delta(test)} pp，組流失 {pct(test['group_loss'])}%，相對秩和 {delta(test['vs_sum'])} pp。再排除 P5 出現過的 35 個組，剩 {novel['series']} 條／{novel['groups']} 組，{delta(novel)} pp。只驗證原池末位多尺度，另列 H0、秩和及 NMS240 對照。

**判讀。** S7 差集新增 17、流失 5，四項門檻以點估計比較秩和時仍通過；對 H0 的區間下界為正，但相對秩和的區間跨零，尚不能確證比秩和好。若限制閱讀量，保留末位多尺度作簡單基線；若只限制窗數，NMS240 在差集 +6.39 pp，但閱讀量較大。結果不支持擴大候選搜尋或追加 VLM。

**穩健性。** P5 去 Stock {delta(main['noStock'])} pp；去最大組 {main['largest_group']}（626_YAHOO）{delta(main['noTop'])} pp，已低於 +1 pp；兩者皆去 {delta(main['noBoth'])} pp。短事件 {delta(main['short'])}、長事件 {delta(main['long'])} pp，不能歸因於特別救回短尖峰。這是固定閱讀量的事件召回，不代表 VUS-PR 改善。

## 計法

- `old/new` 原池／補找池；`last/any` 只移末位／可移任一 T1。原 PCW x30 窗均值降序，起點早優先；240 點窗、步距 60、補齊末窗，NMS ≥120，1% 與 5% 各向上取整且至少 1。NMS240 單列實際聯集。逐一嘗試全部 T2，只留新舊聯集點數相等者，空差集不換。同分先取靠前 T2，再移靠後 T1。
- `sum` 比新增 N 與消失 D 的序列內平均秩加總差；`s16` 用 16 點，`multi` 用 4、16、60 點。各段內取完整子窗最高秩均值，不跨缺口。對每側的整個切段形狀逐點平移，保留相對缺口、排除任何與 N 或 D 相交的背景。經驗百分位＝背景最高均值 ≤ 實測的比例；無背景或無完整子窗則該尺度無效。取雙側皆有效的尺度（多尺度至少二個），N 中位百分位減 D 中位百分位；最大正差才換。`strict` 再限 N 至少兩尺度 ≥.95 且所有有效 D <.80。原秩以兩倍平均秩整數運算，百分位差取至小數 14 位避免浮點破同分。
- 每序列對連續正標籤事件去重，任意交集即中。先序列後組內平均、組間等權，組配對 bootstrap 10,000 次（seed 104，多項式計數、百分位 95% CI）。流失先組內加總丟失數除原命中，再平均有原命中的組；合計另列。未換者保留，零事件者仍計成本與動作，召回無定義不進平均。最大組＝該臂組內平均召回差最大者，同分取組 ID 最小者。中心取 [a,b) 的左中點；沿 G0′ 的 P5 事件長度三分位切點 {dev['length_cutpoints']}，短 ≤1、長 >1，只平均有對應事件的序列。各表 Δ 均為 pp。分層和多臂比較為描述性，未校正多重比較。

## P5｜選窗結果

原池末位 2,164 對（487 條有配對），任意位置 7,129 對（含 3 對空差集）。`old.any.sum` 逐條重現 A3 cap.vit。NMS240 的「違規」為相對 H0 聯集改變的序列數，不受等長約束。
""")
dashboard(dev["arms"])
write("""### 池外補找 2 × 2

留言未指定補找排序公式與取整。沿原網格，限整窗不交原池聯集；4/16/60 各尺度最高局部秩均值在全網格的排名百分位取中位，減 240 點原分數均值的排名百分位，降序、同分起點早優先。替換末段 round(0.2 × T2 數) 窗，起點相隔 ≥120；不足留原窗。325 條替換 766 窗，850 件新進池、702 件被擠出。以下最後兩欄是這兩批事件最終被 k 命中的件數。末位多尺度換池後僅 3 條清單不同，新增入池事件無一選中。任意位置多尺度有 11 件進入 k，仍未達門檻。
""")
table("池 × 選法|Δ pp [95% CI]|新增/流失|新進池且選中|舊池獨有且選中",
      ([k,delta(d),f"{d['gained']}/{d['lost']}",d["entered_selected"],d["displaced_selected"]]
       for k,d in dev["arms"].items() if k.endswith(("last.sum","last.multi"))))
write("### 標籤知情的保留式上限與排名\n\n最高新增且零流失的配對如有並列，取排名最前者；先排再看接受規則。末位多尺度在 42 條中有 34 條排第一，僅 19 條實取最優，正差拒絕也限制收益。`strict` 與 `multi` 排序相同。\n")
ranking(dev["arms"])
write("### P5 敏感度與整個家族分層\n\n規則無擬合，逐家族單獨評估，完整各臂見 JSON `families`。小家族或全零結果的窄區間不代表對新家族有保證。\n")
sensitivity(dev["arms"])
families(dev)
write(f"""## 既有 P4 探索包｜零呼叫

原 64 包／48 組，固定同一批末位 368 對。P4 取 T2 與末位的分差，正差才換，同分按 PCW 排名。`agree` 要求數值多尺度與 P4 各自接受同一對。P4 比數值 {delta(dev['packets']['old.last.P4']['vs_numeric'])} pp；排除 141_MSL 的組後僅 +0.007 pp。同意才換只有 3 包改單、事件無增減，不支持增加 VLM 呼叫。
""")
dashboard(dev["packets"])
ranking(dev["packets"])
sensitivity(dev["packets"])
write(f"""## S7 驗證明細

S7 589 與 P5 511 依完整序列 ID 相交 167，差集 422（246 UCR2021、176 TSBADU）。僅從 kuo 的 `~/core2612/S7/out/S7_A3_G1_PILOT025_20261210/scores/*/meta.json` 取 ID 與長度，唯讀複製差集 B0.npy。全長選窗，分組用 S7 groups_v1.csv。全數清單落盤後才依 S4 `s4_data.py` 讀 TSB CSV（dropna，Label == 1）與 UCR [start,end) 標註；零事件 {len(val['zero_event'])} 條。這是既有 DEV 內的序列差集，非獨立外部測試。
""")
dashboard(val["arms"])
ranking(val["arms"])
sensitivity(val["arms"])
write("### 排除 P5 重疊來源組\n")
dashboard(val["unseen"])
write("### S7 差集逐家族\n")
families(val)
write("## 成本與重播\n")
for label, src in [("P5",dev),("S7",val)]:
    cpu = src["cpu_seconds"]
    write(f"- {label} lab2 CPU：選單 {cpu[0]:.2f} 秒、評估與 bootstrap {cpu[1]:.2f} 秒。")
    for name in src["rows"][0]["pairs"]:
        skips = Counter(p.get("skip","valid") for r in src["rows"] for p in r["pairs"][name])
        write(f"- {label} {name} 配對：{dict(skips)}，背景不足 {skips['no_background']}。")
write("""
GPU／VLM／訓練均零。先在本目錄 `python3 round2_select.py p4` 擷取非重複 P4 分數。lab2 `~/geo_pilot/s8_dira_1212/round2/` 使用 `~/envs/geo/bin/python`，父目錄為 A3/A4 的 `select_dira.py` 與原無標籤 `plans.json`；放入 `p4.json` 與程式。依序 nohup nice -n 15 執行 `round2_select.py`、`round2_eval.py`（OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1、CUDA_VISIBLE_DEVICES 空）。門檻通過後，提供 `s7.json`（分數目錄名 → [id, series_length]）與 `B0/<目錄名>/B0.npy`，執行 `round2_validation.py`。取回 JSON，`python3 round2_report.py validation.json` 合併並產表。

JSON `rows`、`validation.rows` 逐條含 `plans` 起點、`pairs` 交換與證據、`outcomes` 改單及新增／流失事件索引（均 0 起算）、`pool_change` 池進出；`all/short/long/center` 陣列依序是事件數、原命中、新增、流失。`arms` 與 `packets` 提供分母、敏感度、上限名次分布和配對區間；`validation.unseen` 為來源組互斥子集。僅 P5 比較新池，驗證 JSON 的 new 為原池同值佔位。
""")
Path("DIRA_ROUND2_REPORT.md").write_text("\n".join(lines))
