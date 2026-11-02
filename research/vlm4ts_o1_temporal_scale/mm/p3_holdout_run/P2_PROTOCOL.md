# P2：UCR／WSD sequence-disjoint 驗證的凍結協定（封存，2026-11-02；P1 與 P3 都尚未執行）

> 狀態：**封存**。在 P1 執行之前、在任何 UCR/WSD 標籤被讀取之前，與 P1/P3 的全部程式在同一個 commit 封存。之後只能以勘誤追加。
> 授權：owner 2026-11-02「都跑 上kuo」。P1（上限 45,000 次 encode）與 P3（上限 82,297 次 encode）各在 ssh:kuo 上一次性執行；0 API 呼叫，不下載新資料。
> 定位：結果只能標為 `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`（UCR 與 WSD 的 Eva 部分都讀過），不是全新 family 的 holdout。

## 1. 資料（P0 凍結名單，不可再改）
- 來源：[`../p0_holdout_audit/out/p0_frozen_list.csv`](../p0_holdout_audit/out/p0_frozen_list.csv)（sha256 `21d8e497…5467`）：UCR 83 條、WSD 79 條。
- **成本政策（不看標籤，在此固定）：** `n_windows ≤ 4000`。只排除 1 條 UCR（14,958 個窗口；patch 距離張量約 200 GB，無法計算）。
- 最終範圍：**UCR 82 條、WSD 79 條，共 82,297 次 encode。**
- 準備方式：[`p3_prepare.py`](p3_prepare.py) 只讀 `Data` 欄，並逐條驗證 sha256 等於 P0 的 `sha_raw`；不符就整個 STOP。序列以 `<family>_<oid>` 命名；**不寫 `anomalies.csv`**（`run_p3.sh` 會檢查）。
- 標籤**只在** [`p3_metrics.py`](p3_metrics.py) 中讀取，而且必須在 `scores_manifest.json` 與 `baselines.json` 都存在之後。

## 2. 方法與 arm（全部凍結）
- **ViT4TS**：共用計分器 [`../p1_masking_design/mmx_score.py`](../p1_masking_design/mmx_score.py)，原樣 import 封存的 `mm1/mm_score.py`（sha256 與 MM-D/RXF 相同）。
  - w240/s60、ViT-B-16-plus-240、FIXED harmonic。
  - Arm：M0（= FIXED，論文 median）、AP_{k1,k3,med}_{self,ovl}。
  - 政策：`n_windows ≥ 10`（P3 的最短序列是 108）。
- **數值對照**：[`p3_baselines.py`](p3_baselines.py)，與 E-EXPAND 相同（MinMax，TSB-AD 1.5，`Optimal_Uni_algo_HP_dict`）：DIFF、MP（MatrixProfile）、POLY。
- **事先指定「必須擊敗的最強數值對照」：** 依 E-EXPAND 在**已讀** Eva 序列上的 family 平均 VUS：UCR → **MP**（0.340，FIXED 為 0.226）；WSD → **POLY**（0.411，FIXED 為 0.684）。不在 holdout 上挑選。

## 3. 主要 arm C* 的條件規則（在 P1 執行前固定）
- **若 P1 `H1a_K3_ANTI_MASKING` = `SUPPORTED`，則 C* = AP_k3_ovl（OEWK）；否則 C* = AP_k1_ovl。**
- 理由：
  - MM 提案 v2 選 k=3 的唯一理由是抗重複異常的 masking，P1 是這個理由的獨立否證測試。
  - 在已讀 NAB 上兩者沒有差別（AP_k1_ovl 0.4867 vs OEWK 0.4830）。
  - 理由不成立時取較簡單的 k=1。
- 不論 C* 是哪一個，另一個 k 都要報告（次要指標 S2）；不得依 P3 結果改選。

## 4. 主要估計量與判定（各 family 分開，不合併）
- 單位：每條序列的 VUS-PR（TSB-AD `generate_curve(label, score, find_length_rank(x,1), 'opt', 250)[7]`），沒有標記事件的序列不計入 VUS。
- **主要：** Δ_f = mean_s [VUS(C*) − VUS(M0)]。
  - 以 P0 的 `stat_cluster_final` 做 cluster bootstrap（10,000 次，seed 20261102）。
  - 兩個 family 用 Bonferroni，取 **97.5%** 百分位 CI。
- 判定：
  - mean ≥ 0.02 且 97.5% CI 下界 > 0 → `MEMORY_GAIN_CONFIRMED`。
  - 97.5% CI 上界 < 0 → `MEMORY_GAIN_HARM`。
  - 其他 → `MEMORY_GAIN_INCONCLUSIVE`。
- **主要次要指標（95% CI，三種結果標籤）：**
  - **S1 機制：** C* − AP_{k*}_self（排除重疊窗口的效果）→ `SUPPORTED`／`CONTRADICTED`／`NOT_DISTINGUISHABLE`。
  - **S3 必須擊敗的對照：** C* − {UCR: MP, WSD: POLY} → `BEATS`／`LOSES`／`NOT_DISTINGUISHABLE`。
- 描述性指標：
  - S2：C* − 另一個 k。
  - AP_k3_ovl − AP_k3_self、M0 − 最強對照、另一個 k − M0。
  - UCR 依 domain 分層（Medical／Facility／HumanActivity）。
  - 固定 α = 0.01 的 Orion pooled TP/FP/FN 與 F1。
  - 成本（encode 秒數、arm 秒數、GPU 峰值）。
- 「論文增量」的最低要求是 S3 = `BEATS`，或至少在 ViT4TS 有優勢的 family（WSD）上主要判定為 CONFIRMED。這只是解讀，不是額外的閘門。

## 5. 閘門與 STOP
1. 私有對照表 sha256 前綴 `aa4ee5276b1f22a1` 不符 → STOP。
2. 任何一條序列的 `Data` sha256 與 P0 不符 → STOP。
3. 渲染出的窗口數 ≠ 82,297 → STOP。
4. M0 在 A3 TS2/TS4 上與 E-ALIGN FIXED 的差 > 1e−6 → STOP。
5. encode 超過上限 → STOP。
6. claim 檔存在（已執行過）→ STOP，不重跑。
7. 數值對照失敗只記錄，不重跑、不改參數。

## 6. 不允許的事
- 依結果改 C*、k、成本政策、名單或對照。
- 把 P3 結果與已讀資料合併報告。
- 把 `NOT_DISTINGUISHABLE` 寫成等價。
- 把 WSD 結果當成 UCR 的證據，反之亦然。
