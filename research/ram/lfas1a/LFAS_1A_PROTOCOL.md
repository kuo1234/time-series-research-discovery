# LFAS-1a 封存協定（RAM-0 v1 §2–§5 的執行版）

> **狀態：封存，尚未執行。** 本 commit 推送後才會在 kuo 上執行。
> **授權：** owner 於 2026-11-04 在 RAM-0 v1（`605f335`，Issue #60 comment 6626355778）之後指示「授權執行」。此時 Reviewer 尚未對 v1 作出允許 LFAS-1a 的判定（上一輪 gate 為 `RAM_0_REVISE_BEFORE_SEAL / NO_EXECUTION`）。**這是 owner 決定，覆蓋 Reviewer 的 NO_EXECUTION，不是 Reviewer PASS。** 結果將與設計一起交 Reviewer 聯合審查（與 E-CTX／E-LAYER／E-HYB 相同的模式）。
> **範圍：** CPU only、0 encode、不 import torch、不下載、不渲染。只讀 kuo 上已快取的 P1（以及條件性的 P3）arm 逐點分數，與 repo 已提交的逐序列 VUS 表。上限：單一 job、≤ 30 分鐘 wall。

## 1. 輸入（全部在執行前固定）

| 輸入 | 來源 | 檢查 |
|---|---|---|
| P1 分數 | kuo `$HOME/vlm4ts_phase_r/p1_masking/scores/SYNP1_{TT,RG,OU}/*.npz`（435 檔） | 每檔 sha256 必須等於已提交的 `mm/p1_masking_design/out/scores_manifest.json`；任何不符 → `TECH_STOP_P1_MANIFEST`（exit 3） |
| P1 逐序列 VUS／rare_top_frac | 已提交 `mm/p1_masking_design/out/p1_per_series_arm.csv`（P1 結果 fc617e8 之後的 main） | join 後必須 435 條、15 個 (背景, seed) cluster；否則 `TECH_STOP_JOIN`（exit 4） |
| P3 分數（條件性） | kuo `$HOME/vlm4ts_phase_r/p3_holdout/scores/HOLD_*/*.npz`（161 檔） | sha256 對已提交 `mm/p3_holdout_run/out/scores_manifest.json`；**只在 H-B1 = `LFAS_SYNTH_GAIN` 時才讀取** |
| P3 逐序列 VUS（條件性） | 已提交 `mm/p3_holdout_run/out/p3_per_series_arm.csv`@ba37afc | 同上 |

## 2. 規則（逐字對應 v1；腳本 `lfas_1a.py` 為唯一實作）

| v1 條目 | 實作 |
|---|---|
| §2 S1′ | `s1_stat`：有效點 < 99% → `NOT_EVALUABLE_FINITE`；n_top = ⌈q·n_valid⌉ < 10 → `NOT_EVALUABLE_SHORT`；`np.lexsort((t, −score))` 取前 n_top；S1′ = 1 − Jaccard；記錄邊界平手數與 >50% 旗標。q = 0.10 主要，0.05 敏感度。S2 = 1 − Spearman（描述） |
| §3 路由 | S1′ ≥ t → `AP_k3_ovl`，否則 `AP_k1_ovl`；NaN → k3。leave-one-background-out：在另外兩個背景的 H1 序列上，從 {−∞, 校準 S1′ 十分位數 10–90%, +∞} 選平均 VUS 最大的 t；平手（≤ 1e−12）選 k1 比例較小者 |
| §4 H-B0a | H1 360 條 Spearman(S1′, R)；PASS iff ρ > 0 且 cluster CI 下界 > 0 |
| §4 H-B0b | FE = P(k3 \| H4 RARE) − P(k3 \| H1 R=1·L=120)，30 對（腳本檢查背景／seed／形狀一一配對）；PASS iff FE ≤ 0.10（點估計） |
| §4 H-B0c | RARE 上 rare_top_frac(LFAS) − rare_top_frac(k3) 的平均；PASS iff ≤ 0.05，否則 `RARE_NORMAL_FP_GUARD_FAIL` |
| §4 H-B1 | Δ = mean VUS(LFAS) − mean VUS(always-k3)，H1 360 條 out-of-fold。H-B0a 或 H-B0b 失敗 → `NOT_EVALUATED_GATE_FAIL`，整體 `LFAS_STOP_H_B0`（Δ 仍在 tradeoff 表中公開）；否則 CI 下界 > 0 且 H-B0c PASS → `LFAS_SYNTH_GAIN`，其他 → `LFAS_SYNTH_NO_GAIN` |
| §4 統計 | 15 個 (背景, seed) cluster bootstrap，2,000 次，percentile 95%；seed 20261104（各對比固定偏移）；閾值在 bootstrap 中視為固定（CI 偏窄） |
| §4 tradeoff | H1 全體、依 R、依 L、依背景、H2、H4、CLEAN：M0、k1、k3、med_ovl、MP_k3、DIFF、LFAS、random routing（解析期望 π·k1 + (1−π)·k3，只限 H1）、oracle {k1,k3}、k1 路由比例、S1′ 平均／中位數 |
| §4 H-B2 | 只在 H-B1 = `LFAS_SYNTH_GAIN` 時：用 P1 三個背景的全部 H1 以同一準則校準 t_final，凍結後路由 P3 UCR／WSD；描述值與 series bootstrap 95% CI，標 `EXPLORATORY_DESCRIPTIVE`。否則 `H_B2_NOT_RUN` |

## 3. 不允許的事

- 依結果改 q、閾值候選、arm、gate 界限、cluster 定義或 bootstrap 設定。
- H-B0 失敗後讀 P3，或在 P3 上調任何參數。
- 用 q = 0.05 或 S2 的結果取代主要判定。
- 把結果寫成確認、新穎性或 reliability-aware memory 的證據（LFAS 是 router；P1 只支持既有合成設計內的 exploratory falsification）。

## 4. 執行前驗證

- 腳本以**隨機假資料**（同樣的 435 條 P1 序列名稱與設計因子、隨機分數與隨機 VUS；以及假 P3）做過端對端測試：兩條路徑（`NO_GAIN` 與強制 `GAIN` → H-B2）都可執行；S1′ 與手算一致。**沒有讀任何真實 P1／P3 分數或 VUS 值。**

## 5. 輸出

`run.log`、`lfas_result.json`、`lfas_s1_p1.csv`、`lfas_p1_routing.csv`、`lfas_tradeoff_p1.csv`、`lfas_tradeoff_p1_q05.csv`；條件性：`lfas_s1_p3.csv`、`lfas_p3_routing.csv`。
