"""Render evaluated JSON using only the standard library."""
import json
from pathlib import Path

doc = json.loads(Path("DIRA_A3_A4_REPORT.json").read_text())
rows = doc["per_sequence"]
out = []
write = out.append


def num(v):
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def interval(v):
    return f"[{v[0]:+.2f}, {v[1]:+.2f}]"


def table(header, records):
    write("|"+header+"|")
    write("|"+"---|"*(header.count("|")+1))
    for fields in records:
        write("|"+"|".join(map(str, fields))+"|")
    write("")


write("""# 方向 A｜A3 等覆蓋交換、A4 池外補找（2026-12-12）

**先在 Stage 7 最佳分數上驗證不重疊 NMS。** 已曝光 DEV 511 條／381 組、31,274 件事件。H0 召回 48.25%；NMS240 與貪婪覆蓋均為 51.81%，較 H0 +3.55 pp，但多讀 46,560 點、丟失 211/2,172 件。兩者有 13 條清單不同。若必須保留舊命中，優先比較 `safe.vit`（+1.34 pp、零流失、302,520 點）與較省閱讀量的 `A1.id`。零流失僅對任意重疊定義成立。

**等覆蓋不支持混合證據。** A2 純 ViT 較 ID +0.17 pp，配對區間跨零，流失 143 vs 91；混合與純數值則低於 ID。A2 純 ViT 仍落後 NMS240 0.84 pp，但兩者閱讀量不同。限制聯集不超過 H0 時三種證據均未改善。不建議據此升級到 VLM 交換分類。

**不建議訓練複雜搜尋器。** 數值補找 C 比原池 A 多觸及 4,001 件、失去 2,557 件；組等權池召回差 +0.86 pp，CI 跨零。保留舊命中的單窗／多窗上限反而低 0.69／0.70 pp，均未到 +2 pp。C 優於均勻鋪設的保留式上限，卻未超越 A。排除 Stock 後 C 多觸及 647、失去 523，兩個上限都低約 0.71 pp。不能把池擴張等同固定 k 的可實現增益。

## 讀表與估計

- 每序列 240 點半開窗、步距 60、末窗補齊，起點 NMS ≥120（NMS240 除外）。k、M 取原 1%、5% 實選數，合計 1,313／5,423 窗。H0 x30、P5 資料與裁切沿用 G0′。先保存全體 `plans.json`，再開啟標籤及 G0′ 報告。沒有新推論。
- 連續正標籤是一件；相交即命中，按事件去重。逐序列召回 → 組內平均 → 組間等權。各切片重新分組；有組橫跨分層，不能相加。以組為單位配對重抽 10,000 次（PCG64 12122026，多項式次數），百分位 95% CI，未校正多重比較。件數、流失率及聯集點數為合計，與組等權方向可能相反。
- 預設比較 H0；`.vsD` 改比 D 自身前 k。改單＝相對基準集合不同的序列數。隨機臂報 20 seed 平均，先平均各 seed 再做組 bootstrap；範圍是 seed 間最小至最大。`pool` 列評估 M 窗，其他列均固定 k。
- A＝原池，U＝均勻，R＝隨機，C＝保留 H0 加數值，D＝全數值。池表「可救」是與池相交的 H0 漏失，池外新增／舊池失去以 A 全池為對照；D 也可能失去 H0。「舊失」指丟失 H0 的件數。
- A3 `mix/num/vit`＝四項平均／三數值平均／純 ViT。A1 限移掉後原聯集不變，A2 不限；只在最大正聯集增量同分對中比較 ID、均勻抽對、證據。`safe` 只限交換後 Q 空（較 A1 寬），`free` 放寬，`cap` 要求聯集不增加。後三者直接最大化證據差，非正不換。A4 一律套 `free.mix`。
- `one`＝基準前 k 最多換一窗並保留其命中；`multi`＝固定 k 優先保留 H0 命中再最大化總命中；`max`＝不限制流失。全為標籤知情上限，同分解的流失與點數不一定最小。D.one 保留 D.base；D.multi 不可行時最大化保留數，非零流失解不是保留式上限。D.multi_own 保留 D.base。D.one_H0_priority 從 D 前 k 交換並要求保留 H0，無解時回退 H0（混合診斷，非純 D）。
""")
for label, summary in doc["summary"].items():
    a = summary["arms"]
    write(f"## {label}｜{summary['series']} 條、{summary['groups']} 組、{summary['events']:,} 件\n")
    bad = list(summary["D_infeasible"].values())
    write("D 無法保留 H0：任選 k ／從 D 前 k 至多換一窗分別為 "+
          "、".join(f"{v} 條（{100*v/summary['series']:.1f}%）" for v in bad)+"。\n")
    write("### A4 池覆蓋\n")
    table("池|召回 %|Δ pp [95% CI]|可救|舊失|淨增|池外新增|舊池失去|聯集點數",
          ([key, f"{v['recall_pct']:.2f}", f"{v['delta_pp']:+.2f} {interval(v['delta_pp_ci95'])}",
            *[num(v[f]) for f in "gained lost net outside_A missing_A points".split()]]
           for key, v in a.items() if key.startswith("pool.")))
    for section, keys in [
        ("標準基線與 A3", ["H0", "NMS240", "greedy"]+
         [k for k in a if k.startswith(("A1.", "A2.", "safe.", "free.", "cap."))]),
        ("A4 實際選窗", ["D.base", "free.mix", "U.free.mix", "R.free.mix", "C.free.mix",
                       "D.free.mix", "D.free.mix.vsD"]),
        ("A4 標籤知情上限", [k for k in a if any(s in k for s in (".one", ".multi", ".max"))])
    ]:
        write("### "+section+"\n")
        table("方法|召回 %|Δ pp [95% CI]|新增|流失|流失 %|淨增|聯集點數|改單",
              ([key, f"{v['recall_pct']:.2f}", f"{v['delta_pp']:+.2f} {interval(v['delta_pp_ci95'])}",
                *[num(v[f]) for f in "gained lost loss_pct net points changed".split()]]
               for key in keys for v in [a[key]]))
    write("### 20 seed 範圍（均值見上表）\n")
    table("方法|Δ pp|新增|流失|淨增|聯集點數",
          ([k, *[" ～ ".join(map(num, v["seed_range"][f])) for f in "delta_pp gained lost net points".split()]]
           for k, v in a.items() if "seed_range" in v))
    write("### 主要配對差\n")
    table("比較|差 pp|95% CI", ([k, f"{v['pp']:+.2f}", interval(v["ci95"])]
          for k, v in summary["paired"].items() if k in (
              "pool.C minus pool.A", "C.free.mix minus free.mix", "C.one minus A.one",
              "C.multi minus A.multi", "C.multi minus U.multi", "A2.vit minus NMS240")
          or (k.startswith(("A1.", "A2.")) and k.endswith((".id", ".rand")))))

write("""## 實作與核對

1. 原分數窗均值降序、早起點優先。貪婪每步最大化新增點，同分採原 ID；NMS240 從全格點重選。交換 ID 偏好小新 ID、大舊 ID。證據差為新增點和減流失點和（λ=1），算至 9 位小數後同分沿用 ID。絕對差分首點 0；邊界 t 前後各 60 點、邊端複製補足，比母體變異與中位數絕對差。全序列平均秩除長度，屬離線分析。
2. U 將起點範圍分 M−k 等段，依序取最近可用中點格、同距取早。R 隨機排列後依序取。C、D 依平方一階差分、變異差、均值差、週期絕對殘差的窗均值輪流取，跳過 NMS 衝突直到可取，耗盡則下個來源回填。週期取中心化訊號自相關前 1/4 長度內最高局部峰 p，要求 p、2p 相對零延遲 ≥0.5、0.3，前 p 殘差填零，400 條啟用。D 前 k 及全池均不使用 ViT 排名，D.free.mix 選窗仍使用 ViT 證據。隨機 PCG64 [0–19, 序列名排序索引, 1/2/4 對應 A1/A2/R]。
3. 單窗枚舉含不換；多窗依起點排序做動態規劃，因事件連續且窗等長，新窗重複命中的事件必與上個已選窗相交。對組合數 ≤50,000 的 435 條，A/U/C/D/R seed 0 分別窮舉核對保留優先與無限制目標，皆一致。逐條核對 G0′ 原池、k、分組與 H0 命中；原池 H0／單窗／多窗／無限制合計 2,172／2,464／2,564／2,915。A1、A2 各版本逐條斷言交換數與聯集相同。首次選單執行時自相關陣列截短導致 2p 越界，改用完整自相關後從頭重跑，再進入標籤評估。
4. lab2 `~/geo_pilot/s8_dira_1212/`，G0′ 程式位於 `~/geo_pilot/s8_vlm_g0prime_work/`。Python 3.12.16、NumPy 1.26.4、pandas 2.3.3、SciPy 1.16.3。JSON `per_sequence` 含起點清單 `pools`、`choices`、`oracle`；`summary` 含召回與差值 CI、各 seed、配對差。時間為成功執行的 process CPU 秒，排除啟動、最後 JSON 寫出及額外驗算；GPU 0 秒。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
nohup nice -n 15 ~/envs/geo/bin/python -u select_dira.py >select.log 2>&1 </dev/null &&
nohup nice -n 15 ~/envs/geo/bin/python -u eval_dira.py >eval.log 2>&1 </dev/null &&
python3 report.py
```
""")
c = doc["cpu_seconds"]
write(f"CPU：選單 {c['selection']:.2f}、評估 {c['evaluation']:.2f}、彙整與 bootstrap {c['summary_bootstrap']:.2f}，合計 {sum(c.values()):.2f} 秒。\n")
Path("DIRA_A3_A4_REPORT.md").write_text("\n".join(out))
