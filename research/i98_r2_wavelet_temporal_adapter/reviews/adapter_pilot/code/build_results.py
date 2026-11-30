"""Builds ADAPTER_PILOT_RESULTS.md from CSV/JSON in this directory.  usage (from adapter_pilot/): python code/build_results.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
led = json.loads(Path("ledger.json").read_text())
dec = json.loads((R / "decision.json").read_text())
P = pd.read_csv(R / "paired.csv")
LV = pd.read_csv(R / "levels.csv")
SP = pd.read_csv(R / "seed_spread.csv")
sled = json.loads((R / "score_ledger.json").read_text())
man = json.loads(Path("split_manifest.json").read_text())

runs = {}
for f in sorted(Path("training/runs").glob("*_s?.json")):
    d = json.loads(f.read_text())
    runs[f.stem] = d


def ci(s, c, m="vus_pr_all", k=4):
    r = P[(P.set == s) & (P.contrast.str.startswith(c + " ")) & (P.metric == m)]
    r = r.iloc[0]
    return f"{r['diff']:+.{k}f} [{r['lo']:+.{k}f}, {r['hi']:+.{k}f}]"


def row(s, c, m="vus_pr_all"):
    return P[(P.set == s) & (P.contrast.str.startswith(c + " ")) & (P.metric == m)].iloc[0]


def disp(a):
    return a.replace("|LMP", " [LMP]").replace("|P", " [P]").replace("|-", "")


def lv(s, fam, arm, m):
    r = LV[(LV.set == s) & (LV.fam == fam) & (LV.armro == arm)]
    return float(r[m].iloc[0]) if len(r) and m in r else float("nan")


L = []
w = L.append
w("# #98 R2｜有限 adapter pilot 結果（P1）\n")
w("依據：[`PILOT_PROTOCOL.md`](PILOT_PROTOCOL.md)（commit `a8840bb`，**在任何 encode／訓練／評估之前**凍結）。本檔所有數字由 `code/build_results.py` 從本目錄的 CSV／JSON 讀出。PR #99 維持 Draft、不 merge。Reviewer 的 P1 要求是回答「**凍結 CLIP token 的局部時頻條件化殘差修正，是否有超過簡單融合的增量**」；以下正負證據並陳。\n")

# ------------------------------------------------------------------ summary
bf = row("E2-BURST", "C3")
w("## 0. 一句話結論\n")
w(f"1. **特徵層增量只在 BURST 事件族有跡象，而且證據薄**：BURST 上主臂 `AD-MOR`（Morlet guide adapter）的 VUS-PR 相對原 LMP {ci('E2-BURST','C1')}、相對同 guide 的 CLIP-only adapter（C3）{ci('E2-BURST','C3')}（下界在 0 的邊界：4,000 次 bootstrap 下界 +{row('E2-BURST','C3').lo:.4f}，40,000 次為 {row('E2-BURST','C3').lo_40k:+.4f}）、相對錯位 guide（C5）{ci('E2-BURST','C5')}。依預先登記的機械規則，BURST 「增量存在」且「wavelet 特異」成立；**但**事後對照顯示，固定的 STFT guide-only 與 LMP 的 rank 融合已與 `AD-MOR` 同量級（`AD-MOR − RK(LMP+GO_STFT)` {ci('E2-BURST','h1')}），所以不能宣稱 adapter 超過簡單融合；n=12 base、未做多重比較校正，視為探索性線索。")
w(f"2. **FREQ／PHASE 沒有 guide 的增量**：所有 CLIP adapter（含完全沒有 guide 的 `AD-NONE`）相對 LMP 都有 VUS 提升（FREQ `AD-MOR − LMP` {ci('E2-FREQ','C1')}；PHASE {ci('E2-PHASE','C1')}），但 guide 的貢獻（C3）FREQ {ci('E2-FREQ','C3')}、PHASE {ci('E2-PHASE','C3')}，CI 含 0。這些提升來自**合成事件監督下的 token 調整本身**，不是時頻 guide。")
w(f"3. **在已曝光 DEV（E1，6 base，與訓練生成器不相交）上 adapter 比原 LMP 差**：`AD-MOR − LMP` WS VUS {ci('E1-WS','C1')}、weak local AP {ci('E1-WS','C1','ap_weak_local')}；簡單數值融合（`RK(LMP+NUM_knn1_m4)` VUS {lv('E1','WS','RK(LMP+NUM)|-','vus_pr_all'):.3f}）遠勝所有 adapter（最佳 adapter {max(lv('E1','WS',a,'vus_pr_all') for a in ['AD-MOR|LMP','AD-STFT|LMP','AD-NONE|LMP','AD-RAWD|LMP']):.3f}）。")
w(f"4. **成本**：每個候選 {led['training'][0]['params']:,} 個可訓練參數（≈0.26M）、前向約 {led['training'][0]['flops_per_series_fwd']/1e9:.1f} GFLOP／序列（21 views）、GPU 前向 {led['latency']['adapter_forward_ms_per_series_21_views_gpu']:.2f} ms／序列；訓練每 run 約 {np.mean([r['gpu_busy_seconds'] for r in led['training']]):.0f} s GPU；需要合成事件標籤與 {led['encode']['images']:,} 張新 encode。全輪 GPU 約 {led['gpu_device_hours_conservative']:.2f} device-hours（保守計法）。\n")

# ------------------------------------------------------------------ deviations
w("## 1. 偏離、限制與已知問題（先看這裡）\n")
w("- **沒有獨立的 R2 held-out seed 評估集**：4,000 encode 上限已被 190 條訓練／驗證事件序列（3,990 張）用完。評估只用兩個**已曝光**的合成夾具：E1（#97 P1，6 個 DEV base，24 條件）與 E2（#99 頻率夾具，12 base）。結論僅限這兩個夾具，且 n=6／12 base。")
w("- **RAWD 臂第一次執行 3 個 run 在第一次 forward 崩潰**（guide 維度 32 與寫死的 `din=64` 不符，沒有任何優化步驟執行）；修正 `train.py`／`score_pilot.py`（`din`＝guide 維度，與協議 §4 一致）後重跑。崩潰日誌保留為 `training/runs/RAWD_s*.crash_din64.log`。其他臂與超參數不受影響，沒有調參。")
w("- **bootstrap 種子**：分析腳本初版以「對比出現順序」決定種子，加入事後對比後 BURST C3 的 4,000 次 bootstrap 下界由 +0.0007 變為 −0.0002（邊界個案）。已改為**以 (set, contrast, metric) 的雜湊決定種子**並重跑，下界為 +{:.4f}；同時報 40,000 次 bootstrap 的下界 {:+.4f} 作對照。兩次判定在邊界上不穩，這是本結論「薄」的原因之一。".format(row('E2-BURST', 'C3').lo, row('E2-BURST', 'C3').lo_40k))
w("- **分析腳本 v1／v2**：`analyze_pilot.py`、`compile_ledger.py` 在 checkpoint 凍結的 commit（`f469ab9`）就已推送；為維持 append-only，之後的修改（確定性 bootstrap 種子、40,000 次檢查、事後對比、延遲欄位）以新檔 `analyze_pilot_v2.py`、`compile_ledger_v2.py` 提交，v1 原樣保留。本檔的數字全部由 v2 產生。")
w("- **事後對比**（`h*`，不在協議內）是看到 C1–C5 後為了檢查「簡單對照做了什麼」而加，標為探索性；協議的判定規則只用 C1–C5。")
w("- 訓練讀出（P-scale）與評估讀出（完整 LMP）不同；adapter 以 fp16 快取 token 訓練、以 fp32 token 評估（E1／E2 快取為 float32）。")
w("- 每個臂只有 3 個 seed，且 seed 間差異大（§5）；E1 的 LOBO 名目 1% 門檻只由其餘 5 個 base 的 N0/N1（10 條正常序列）校準，實測 FAR 明顯偏離名目值（§3）。")
w("- 文獻（PRISM、VETime、時頻 adapter 等）本輪未重新核對，**不宣稱新穎性**。\n")

# ------------------------------------------------------------------ budget
w("## 2. 預算與 ledger（實測）\n")
tr = pd.DataFrame(led["training"])
w("| 項目 | 預算 | 實測 |\n|---|---|---|")
w(f"| 新 global encode | ≤ 4,000 張 | **{led['encode']['images']:,}** 張（190 條序列 × 21 views；GPU encode {led['encode']['encode_gpu_seconds']:.1f} s，process wall {led['encode']['process_wall_seconds']:.0f} s） |")
w(f"| 可訓練參數／候選 | ≤ 1M | `AD-MOR/STFT/NONE` {int(tr[tr.arm=='MOR'].params.iloc[0]):,}、`AD-RAWD` {int(tr[tr.arm=='RAWD'].params.iloc[0]):,}、`AD-NUMONLY` {int(tr[tr.arm=='NUMONLY'].params.iloc[0]):,} |")
w(f"| seed | 主候選 ≤ 3、控制同預算 | 5 臂 × 3 seed = {len(tr)} run；無變體 |")
w(f"| 訓練 GPU busy | — | {led['training_gpu_seconds_total']:.0f} s（{led['training_gpu_seconds_total']/3600:.2f} h）；smoke（40 steps，僅 train）{led['smoke_run']['gpu_busy_seconds']:.1f} s |")
w(f"| 評估打分（CPU LMP 讀出為主；GPU 只做 adapter 與 P 讀出） | — | wall {sled['wall_seconds']:.0f} s；LMP 讀出 {sled['lmp_calls']:,} 次共 {sled['lmp_cpu_seconds']:.0f} s CPU |")
w(f"| **GPU device-hours（保守：把 encode process wall＋smoke＋全部訓練＋整段打分 wall 都算 GPU）** | ≤ 4 | **{led['gpu_device_hours_conservative']:.2f} h** |")
w(f"| 評估路徑重現檢查 | — | 每 12 條取 1 條（{sled['parity_n']} 條，E1＋E2）重算 `BASE_P`／`BASE_LMP`，與封存分數最大絕對差 {sled['parity_max_abs_p']:.1e}／{sled['parity_max_abs_lmp']:.1e} |\n")
w("訓練摘要（val 指標＝22 條 val 正常＋40 條 val 事件序列上 P-readout 的事件序列平均 point AP；`step0` 對零初始化臂就是原 `BASE_P`，不是選模候選）：\n")
w("| 臂 | seed | steps run | best step | val AP step0 | val AP best | GPU s | 相對殘差 ‖Δ‖²/‖x‖²（best step 附近） |\n|---|---|---|---|---|---|---|---|")
for key, d in runs.items():
    l, lg = d["ledger"], d["log"]
    near = [r["delta"] for r in lg if abs(r["step"] - l["best_step"]) <= 10]
    w(f"| {l['arm']} | {l['seed']} | {l['steps_run']} | {l['best_step']} | {l['val_ap_step0']:.4f} | {l['best_val_ap']:.4f} | {l['gpu_busy_seconds']:.0f} | {np.mean(near):.2f} |")
w("")
w("相對殘差遠大於 1 表示 adapter 的 Δ 比原 token 還大（原 token 的角色被大幅改寫）；此為協議固定的 `w_delta=0.05` 下的結果，未調整。val 上 `AD-STFT` 最高、`AD-MOR` 與 `AD-NONE` 相近；val 選到的 step 常在 early stop 的邊緣，val 上的提升幅度小（約 +0.01～+0.07 AP）。\n")

# ------------------------------------------------------------------ levels
w("## 3. 水準表（seed 平均後再對 base 平均；名目 1% LOBO 門檻）\n")
arms_show = ["BASE_LMP|-", "BASE_P|-", "AD-MOR|LMP", "AD-MOR|P", "AD-NONE|LMP", "AD-STFT|LMP", "AD-RAWD|LMP", "AD-NUMONLY|LMP", "AD-MOR[g0]|LMP", "AD-MOR[gshift]|LMP",
             "RK(LMP+AD-MOR)|LMP", "GO_MORLET|-", "GO_STFT|-", "GO_RAWD|-", "RK(LMP+GO_MORLET)|-", "RK(LMP+GO_STFT)|-", "ZC5(LMP+GO_MORLET)|-", "NUM_knn1_m4|-", "RK(LMP+NUM)|-"]
w("### 3.1 E1（#97 P1，6 個 DEV base）WS 條件\n")
w("| 臂 | VUS-PR | point AP | weak local AP | weak recall | strong coverage | 正常序列 point FAR（名目 1%） | 正常 false episodes/1k |\n|---|---|---|---|---|---|---|---|")
for a in arms_show:
    if np.isnan(lv("E1", "WS", a, "vus_pr_all")):
        continue
    w(f"| {disp(a)} | {lv('E1','WS',a,'vus_pr_all'):.3f} | {lv('E1','WS',a,'ap_all'):.3f} | {lv('E1','WS',a,'ap_weak_local'):.3f} | {lv('E1','WS',a,'recall_weak@0.01'):.3f} | {lv('E1','WS',a,'cover_strong@0.01'):.3f} | {lv('E1','N',a,'far_point@0.01')*100:.2f}% | {lv('E1','N',a,'fa_ep_per_1k@0.01'):.2f} |")
w("")
w("### 3.2 E2（#99 頻率夾具，12 base）\n")
w("| 臂 | BURST VUS | FREQ VUS | PHASE VUS | BURST weak recall | FREQ weak recall | PHASE weak recall | 正常 point FAR | 正常 false ep/1k |\n|---|---|---|---|---|---|---|---|---|")
for a in arms_show:
    if np.isnan(lv("E2", "BURST", a, "vus_pr_all")):
        continue
    w(f"| {disp(a)} | {lv('E2','BURST',a,'vus_pr_all'):.3f} | {lv('E2','FREQ',a,'vus_pr_all'):.3f} | {lv('E2','PHASE',a,'vus_pr_all'):.3f} | {lv('E2','BURST',a,'recall_weak@0.01'):.3f} | {lv('E2','FREQ',a,'recall_weak@0.01'):.3f} | {lv('E2','PHASE',a,'recall_weak@0.01'):.3f} | {lv('E2','N',a,'far_point@0.01')*100:.2f}% | {lv('E2','N',a,'fa_ep_per_1k@0.01'):.2f} |")
w("")
w("說明：E1 的 `NUM_knn1_m4` 與 `RK(LMP+NUM)` 只在 E1 有（E2 沒有封存的 NUM 分數）；`GO_*` 是 guide 特徵本身的 kNN（無 CLIP）。`AD-NUMONLY` 是同監督、token 輸入置零的 numeric-only adapter（參數 0.14M，隨機初始化）；它在 E1／E2 都遠低於其他臂。\n")

# ------------------------------------------------------------------ paired
w("## 4. 預先登記的對比與判定\n")
w("配對 percentile bootstrap（4,000 次；括號為 95% CI），單位 base，3 個 seed 先在 base 內平均；主指標 VUS-PR。`n_pos` 為差值為正的 base 數。\n")
w("| 對比 | E1-WS（n=6） | E2-FREQ（n=12） | E2-BURST（n=12） | E2-PHASE（n=12） |\n|---|---|---|---|---|")
names = {"C1": "C1 `AD-MOR − BASE_LMP`", "C2": "C2 `AD-MOR − RK(LMP+GO_MORLET)`（簡單融合）", "C3": "C3 `AD-MOR − AD-NONE`（guide 的貢獻）", "C4": "C4 `AD-MOR − AD-STFT`（wavelet 特異性）", "C5": "C5 `AD-MOR − AD-MOR[guide 錯位 120]`（對齊交互）"}
for c, nm in names.items():
    w(f"| {nm} | " + " | ".join(ci(s, c) for s in ("E1-WS", "E2-FREQ", "E2-BURST", "E2-PHASE")) + " |")
w("")
w("E1-WS 的 weak local AP（次指標）：" + "；".join(f"{c} {ci('E1-WS', c, 'ap_weak_local')}" for c in ("C1", "C2", "C3", "C4", "C5")) + "。\n")
w("**機械判定（協議 §6）**：\n")
w("| 事件族 | 規則 1：增量存在（C1、C2、C3 的 CI 下界 > 0 且 C5 點估計 > 0） | 規則 2：wavelet 特異（再加 C4 下界 > 0） |\n|---|---|---|")
for s in ("E1-WS", "E2-FREQ", "E2-BURST", "E2-PHASE"):
    w(f"| {s} | {'**成立**' if dec[s]['increment'] else '不成立'} | {'**成立**' if dec[s]['wavelet_specific'] else '不成立'} |")
w("")
g = {(x["set"], x["metric"]): x for x in dec["guards"]}
w(f"代價守衛（規則 3；`AD-MOR` 相對 `BASE_LMP`）：E1-WS strong coverage 差 {dec['E1-WS']['e1_strong_cov_diff']:+.4f}（≤0.05 的下降限制：通過）；正常序列實測 point FAR E1 {g[('E1','far_point@0.01')]['ad_mor']*100:.2f}% vs {g[('E1','far_point@0.01')]['base_lmp']*100:.2f}%（比值 {g[('E1','far_point@0.01')]['ratio']:.2f}）、E2 {g[('E2','far_point@0.01')]['ad_mor']*100:.2f}% vs {g[('E2','far_point@0.01')]['base_lmp']*100:.2f}%（{g[('E2','far_point@0.01')]['ratio']:.2f}）；false episodes/1k E1 {g[('E1','fa_ep_per_1k@0.01')]['ad_mor']:.2f} vs {g[('E1','fa_ep_per_1k@0.01')]['base_lmp']:.2f}（{g[('E1','fa_ep_per_1k@0.01')]['ratio']:.2f}）、E2 {g[('E2','fa_ep_per_1k@0.01')]['ad_mor']:.2f} vs {g[('E2','fa_ep_per_1k@0.01')]['base_lmp']:.2f}（{g[('E2','fa_ep_per_1k@0.01')]['ratio']:.2f}）；皆在 2× 之內，**守衛通過**，但 E1 的實測 FAR 高於名目值，名目門檻在 adapter 分數上校準較差。\n")
w("### 4.1 其他協議內／外的對比（VUS-PR，探索性）\n")
w("| 對比 | E1-WS | E2-FREQ | E2-BURST | E2-PHASE |\n|---|---|---|---|---|")
ex = [("x1", "x1 `AD-MOR − AD-MOR[guide=0]`（推論期置零）"), ("x2", "x2 `AD-MOR − AD-RAWD`"), ("x3", "x3 `AD-MOR − AD-NUMONLY`"), ("x5", "x5 `RK(LMP+AD-MOR) − BASE_LMP`（anchor 融合）"),
      ("p1", "p1 `AD-MOR[P] − BASE_P`"), ("p3", "p3 `AD-MOR[P] − AD-NONE[P]`"),
      ("h1", "h1 **事後** `AD-MOR − RK(LMP+GO_STFT)`"), ("h3", "h3 **事後** `AD-NONE − BASE_LMP`"), ("h4", "h4 **事後** `AD-STFT − BASE_LMP`"), ("h5", "h5 **事後** `AD-STFT − AD-NONE`"),
      ("h9", "h9 **事後** `RK(LMP+GO_STFT) − BASE_LMP`"), ("h10", "h10 **事後** `RK(LMP+GO_MORLET) − BASE_LMP`"), ("h7", "h7 **事後** `AD-MOR − RK(LMP+NUM)`")]
for c, nm in ex:
    cells = []
    for s in ("E1-WS", "E2-FREQ", "E2-BURST", "E2-PHASE"):
        try:
            cells.append(ci(s, c))
        except Exception:
            cells.append("—")
    w(f"| {nm} | " + " | ".join(cells) + " |")
w("")

# ------------------------------------------------------------------ seeds
w("## 5. seed 間離散度\n")
sp = SP.pivot_table(index=["set", "contrast"], columns="seed", values="diff").round(4)
w("每個 seed 單獨的配對差（VUS-PR，base 平均）：\n")
w("| 事件族 | 對比 | seed 0 | seed 1 | seed 2 |\n|---|---|---|---|---|")
for (s, c), r in sp.iterrows():
    w(f"| {s} | {c.replace('|LMP','').replace('|-','')} | {r.iloc[0]:+.4f} | {r.iloc[1]:+.4f} | {r.iloc[2]:+.4f} |")
w("")
w("FREQ 的 `AD-MOR − AD-NONE` 在三個 seed 的符號不一致，BURST 的同一對比三個 seed 皆為正（+0.15／+0.04／+0.03）但幅度差 5 倍；3 個 seed 不足以收斂，且這是 12 個 base 內的配對差。\n")

# ------------------------------------------------------------------ interpretation
w("## 6. 判讀：正負證據\n")
w("**支持特徵層增量的證據**\n")
w(f"- BURST：`AD-MOR` 相對 LMP、簡單融合（Morlet guide-only）、錯位 guide、STFT guide adapter 的 VUS 差都為正（C1 {ci('E2-BURST','C1')}、C2 {ci('E2-BURST','C2')}、C4 {ci('E2-BURST','C4')}、C5 {ci('E2-BURST','C5')}）；推論期把 guide 置零或錯位 120 點使 VUS 由 {lv('E2','BURST','AD-MOR|LMP','vus_pr_all'):.3f} 降到 {lv('E2','BURST','AD-MOR[g0]|LMP','vus_pr_all'):.3f}／{lv('E2','BURST','AD-MOR[gshift]|LMP','vus_pr_all'):.3f}，即這個 adapter 在 BURST 上實際使用了時間對齊的 guide（**PHASE 相反**：x1 {ci('E2-PHASE','x1')}、C5 {ci('E2-PHASE','C5')}，置零或錯位的 guide 反而較好，即對齊的 guide 在 PHASE 略有害）。BURST 是「短（24 點）相干窄頻 packet 取代含抖動的正常 packet」，和 Morlet 能量最接近。")
w(f"- 在 E2 三族，**同監督的 CLIP adapter 相對原 LMP 都有提升**（`AD-NONE − BASE_LMP`：FREQ {ci('E2-FREQ','h3')}、PHASE {ci('E2-PHASE','h3')}；`AD-MOR`：{ci('E2-FREQ','C1')}、{ci('E2-PHASE','C1')}、BURST {ci('E2-BURST','C1')}），而且 anchor 融合 `RK(LMP+AD-MOR)` 在三族仍高於 LMP（x5：FREQ {ci('E2-FREQ','x5')}、BURST {ci('E2-BURST','x5')}、PHASE {ci('E2-PHASE','x5')}）。也就是說：以「頻率／相位／突發」類合成事件做 synthetic-supervised 訓練，能提升凍結 CLIP 在另一個生成器的同類事件上的排序；這個效應**不需要 guide**（FREQ、PHASE）。")
w("")
w("**不支持的證據**\n")
w(f"- BURST 的增量**被一個簡單對照涵蓋**：固定 STFT guide-only 與 LMP 的 rank 融合 `RK(LMP+GO_STFT)` 的 VUS {lv('E2','BURST','RK(LMP+GO_STFT)|-','vus_pr_all'):.3f} 與 `AD-MOR` {lv('E2','BURST','AD-MOR|LMP','vus_pr_all'):.3f} 差 {ci('E2-BURST','h1')}（CI 跨 0；CI 含 0 不是等價，但點估計接近 0）。協議預先登記的簡單融合用的是 Morlet guide-only（C2，較弱），事後才看到 STFT 版較強；依「只要簡單融合已涵蓋增量就不宣稱 adapter 新穎性」的原則，BURST 上**不宣稱 adapter 超過簡單融合**。另外，同一個 STFT 融合在 FREQ（{ci('E2-FREQ','h9')}）與 PHASE（{ci('E2-PHASE','h9')}）並不穩定，因此簡單融合對融合規則與 guide 選擇敏感。")
w(f"- **wavelet 特異性（C4）只在 BURST 成立；FREQ 的點估計反向（CI 含 0）**（FREQ C4 {ci('E2-FREQ','C4')}、`AD-STFT − AD-NONE` {ci('E2-FREQ','h5')}）：固定窗 STFT 在 FREQ 與 E1 都不輸 Morlet（E1 C4 {ci('E1-WS','C4')}，STFT 較好）。Morlet 的優勢是 BURST 一族、一個夾具的結果，不能推廣為「小波特異」；且兩者的支援只匹配到**平均 eff99**，各 band 的支援不同。")
w(f"- **同家族 DEV（E1）上 adapter 變差**：VUS {ci('E1-WS','C1')}、P readout `AD-MOR[P] − BASE_P` {ci('E1-WS','p1')}；weak local AP {ci('E1-WS','C1','ap_weak_local')}；`AD-NONE` 同樣變差（h3 {ci('E1-WS','h3')}），所以不是 guide 的問題；推測是 adapter 在與訓練生成器不同的 AR2/SEAS/RWS 上泛化／校準不佳（實測 FAR 5.5% vs 3.2%，未另行驗證原因）。簡單的數值融合在 E1 明顯勝出（`AD-MOR − RK(LMP+NUM)` {ci('E1-WS','h7')}）。")
w("- 只有 guide 的 `AD-NUMONLY`（同監督）在三個夾具都遠低於其他臂，即沒有 CLIP token 時這個小型 guide 解碼器不可用；這同時說明 `AD-MOR` 的有用部分仍是 CLIP token，而 guide 只是調整它。")
w("- adapter 的 Δ 相對原 token 很大（§2 的相對殘差），表示「保留 LMP anchor」靠的是零初始化與 anchor 融合分數，而不是 token 保持不變。anchor 融合 `RK(LMP+AD-MOR)` 在 E1 的 strong coverage 與 recall 大幅下降（見 §3.1），不能當作安全的部署形式。\n")

w("## 7. 判定與建議\n")
w("1. **特徵層增量是否存在？** 在已曝光、小 n 的夾具上，**窄而不穩**：只有 BURST 一族在預先登記規則下成立（C3 邊界），而且被事後的 STFT 簡單融合涵蓋；FREQ／PHASE 的提升來自 synthetic-supervised 的 CLIP-only token 調整，不是 guide；同家族 DEV（E1）上 adapter 有明顯代價。**不足以宣稱「時頻 guide adapter 超過簡單融合」，也不宣稱 wavelet 特異性或新穎性。**")
w("2. **在哪個事件族／代價**：BURST（短、窄頻、相干 packet）；代價是需合成事件標籤與少量 encode（3,990 張）、約 0.26M 參數與每序列 0.7 ms GPU 前向、以及 E1 類資料上排序與 FAR 校準變差。")
w("3. **若要繼續（需另行授權）**：(a) 先取得**獨立、未曝光**的 R2 held-out seed（不重用 E1／E2）與更多 base（n≥30）重測 BURST 的 C3 與 STFT 簡單融合對照；(b) 把 `AD-NONE` 的「合成事件監督 CLIP-only adapter」當成獨立問題（它在 FREQ／PHASE 上有穩定提升，但在 E1 變差），並檢查訓練事件族與評估族的重疊程度（本 pilot 的 train `FQT` 與 E2 概念相近）；(c) 在 loss 加入 E1 類型的弱局部事件與 FAR 校準項，或限制殘差幅度（本 pilot 的 Δ 偏大）；(d) 任何下一步都先以 #101 的 operating-point 契約重評 FAR。若 (a) 的獨立資料上 C3 的下界仍不為正，則停止 guide adapter。")
w("4. 本 pilot 的結論**不推翻** PR #99 的停止決定：它只補上「特徵層 adapter 曾未被測」這一格，結果是有限、不穩、且被簡單對照部分涵蓋。\n")

w("## 8. 檔案與重放\n")
w("- 協議：`PILOT_PROTOCOL.md`；源碼 `code/`（`guides.py`、`pilot_events.py`、`pilot_data.py`、`adapter.py`、`train.py`、`run_all.sh`、`score_pilot.py`、`numeric_controls.py`、`metrics_pilot.py`、`analyze_pilot.py`（凍結 checkpoint 當時的 v1，保留）／`analyze_pilot_v2.py`（本檔所用）、`make_manifest.py`、`compile_ledger.py`（v1）／`compile_ledger_v2.py`（本檔所用）、`build_results.py`）；測試 `tests/`（17 項，kuo 上全過）。")
w("- split／雜湊：`split_manifest.json`（train/val 正常、190 條事件序列的規格與 raw／canvas／image hash、E1／E2 清單與檢查）、`hashes.sha256`（teacher／P1／頻率夾具快取、事件 token、15 個 checkpoint、程式的 sha256）、`results/scores_hashes.sha256`（所有評估分數與 `eval_rows.csv.gz`）。checkpoint（15 個，各約 1 MB）在 `training/runs/*.pt`；事件 token（1.6 GB）、評估分數 npz（89 MB）留在 kuo `~/i98_adapter/pilot/`，以 hash 登記。")
w("- ledger：`ledger_training.json`（凍結 checkpoint 當時）、`ledger.json`（含評估打分與延遲）；結果 CSV：`results/{paired.csv,levels.csv,seed_spread.csv,decision.json,eval_rows.csv.gz}`。")
w("- 重放（kuo）：`python pilot_data.py <weights> ../data` → `bash run_all.sh` → `python make_manifest.py ...` → `python score_pilot.py ../runs ../scores` → `python metrics_pilot.py ../scores ../eval_rows.csv.gz`；本地：`python code/analyze_pilot_v2.py results/eval_rows.csv.gz results`、`python code/compile_ledger_v2.py . results/score_ledger.json`、`python code/build_results.py`。")
Path("ADAPTER_PILOT_RESULTS.md").write_text("\n".join(L) + "\n")
print(len(L))
