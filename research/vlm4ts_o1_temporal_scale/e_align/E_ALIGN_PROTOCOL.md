# E-ALIGN：上游定位錯位對 G1 增益的貢獻分解（預先登記）

- 狀態：**PRE-REGISTERED**。本檔與腳本於任何 Stage 0／1 計算之前 push；判定規則在讀取任何新結果前固定。
- 授權：owner 於 2026-10-27 對話中授權「先授權你執行下一個實驗，完成後分析並整理一下然後發 draft pr」。執行範圍 = 本檔 §2–§5；A4 只在 §5 條件成立時下載與使用（同一官方 HF 發佈、同一 pinned commit，僅存於 kuo 私有目錄）。
- 來源：獨立審查報告（2026-10-27）Part 8；機制證據見 Part 2 D1/D2。
- 上游：`ZLHe0/VLM4TS@0be0fc5`，`src/models/model_utils.py`（git blob `1c2468d7…`）。**不修改上游**；FIXED arm 以文字替換產生，並 assert 恰好替換一次。

## 1. 問題與假說

`patch_scale.make_mask` 以 0 基的 patch ID 建 board（L26），`harmonic_aggregation` 卻檢查 `torch.isin(idx+1, mask_patch)`（L51）。結果是 Large/Mid 圖相對 Patch 圖整體早一個 patch，第 14 欄換列取下一列，(14,14) 為 NaN。這個錯位在移植 `zqhang/Accurate-WinCLIP-pytorch` 時引入：原碼用 1 基 board 搭配 `idx+1`。

- **H_A**：此錯位是 w240 在 Yahoo A3 點異常上點級排序差的重要原因。修正它（單一索引、1 倍成本）可收回 G1 差距的一部分。
- **H_0**：錯位在真實 CLIP token 上的影響可忽略。

本實驗是**診斷**，不是方法貢獻：修正上游錯誤本身不得宣稱為新穎性。

## 2. Stage 0（0 次 encode，CPU）

- 資料：Phase R w240 的 `_agg.npy`（A3 100 條）、G1-B w28 的 `_agg.npy`（pilot20＋confirm80）、Phase R 的 `data/raw/anomalies.csv`。
- 事件選取：A3 事件 [a,b] 中 b−a ≤ 1，且 ±40 點內沒有其他事件。
- 指標：offset = argmax_{t∈[a−40, b+40]} s(t) − a，分別對 raw（`align_anomaly_vector`）與 EWMA（上游 `compute_detection_intervals` 的平滑輸出）計算，arm 為 A（w240）與 B（w28）。
- H_A 預測：A raw 的中位數落在 [−12, −3]；A EWMA 的 |中位數| ≤ 3；B raw 的中位數落在 [−3, 0]。
- **判定**（只看 A raw 的中位數 m）：
  - |m| ≤ 2 → `E_ALIGN_STOP_NEGLIGIBLE`，不執行 Stage 1。
  - m ≤ −3 → `STAGE0_SUPPORTS_SHIFT`，執行 Stage 1。
  - m ≥ +3 → `STAGE0_CONTRADICTS_DIRECTION`，不執行 Stage 1。
  - 其他情況 → `STAGE0_AMBIGUOUS`，不執行 Stage 1。
- 腳本：`e_align_stage0.py`。

## 3. Stage 1（GPU，kuo GB10）

- 三個 arm 共用同一次 encoder pass 的 token（`e_align_stage1_score.py`）：
  - `ORIG`：上游原樣。
  - `FIXED`：只把 `isin(idx+1)` 改成 `isin(idx)`。
  - `PONLY`：只用 Patch 分支，對應論文「去掉 multi-scale pooling」的消融。
- 輸入：原 run 已保存的 `<f>_line_img.npy`（影像 byte 相同）。memory 維持上游的全窗逐位置 median；拼接、時間映射、EWMA、門檻、評估器一律不變。
- 資料集：
  - `A3_w240`：100 條。
  - `NAB_w240`：Art 6＋AdEx 5，描述性。
  - `A3P20_w28`：G1 pilot 20 條，描述性，預測 |ΔM1(FIXED−ORIG)| < 0.02。
- **Parity gate**：每條序列 ORIG 與原 run 的 `_agg.npy` 必須滿足 max|Δ| ≤ 1e-4；checkpoint SHA-256 `f65b63da…706840`。任一條不符 → `E_ALIGN_TECH_FAIL`（exit 7），不解讀任何指標。
- 成本上限：A3 2,500＋NAB 500＋w28 4,740 ≈ 7,740 次 encode；wall 上限 1 小時。

## 4. 指標與判定（`e_align_stage1_metrics.py`）

- **主指標**：A3 100 條的 macro ΔM1(FIXED−ORIG)，其中 M1 = AP(點標籤, raw 對齊分數)，與 G1 定義相同。CI 用 series-level paired bootstrap（2,000 次，seed 20261027，95% percentile）。
- **次指標**（描述性，不改判定）：
  - M2（EWMA AP）。
  - PONLY−ORIG。
  - 收回比例 = ΔM1(FIXED−ORIG) ÷ macro(M1_G1B − M1_ORIG)，同 100 條。
  - 容差 k = 0/7/15 下事件 AUC≥0.99 的比例。
  - 帶號偏移。
  - 固定 α∈{0.1, 0.01, 0.001} 的 pooled TP/FP/FN 與 F1，repo 計數與 Orion unweighted 計數並列。
- **A3 判定**：
  - `A3_MATERIAL`：Δ ≥ 0.05 且 CI 下界 > 0。
  - `A3_MINOR`：0.02 ≤ Δ < 0.05 且 CI 下界 > 0。
  - 其他情況為 `A3_NEGLIGIBLE` → 最終判定 `ARTIFACT_NEGLIGIBLE`。

## 5. A4 複製（只在 A3_MATERIAL 或 A3_MINOR 時執行）

- 資料：`e_align_prepare_a4.py` 從官方 HF 發佈（commit `02e73028…`）取 A4 100 條。事件規則同 Phase R B5（`anomaly==1` 的連續區段；`changepoint` 不算異常）。必須得到 100 條、835 個事件，否則為 `A4_DATA_MISMATCH`，不使用 A4。
- 渲染：上游 `preprocess.py`，w240、step ratio 4。其後同 §3 的 ORIG／FIXED／PONLY（`A4_w240`）。
- **判定**：
  - `A4_REPLICATES`：Δ ≥ 0.03 且 CI 下界 > 0。
  - 最終判定：
    - MATERIAL＋REPLICATES → `ARTIFACT_MATERIAL`。
    - MATERIAL＋未複製 → `ARTIFACT_A3_ONLY`。
    - MINOR＋REPLICATES → `ARTIFACT_MINOR`。
    - MINOR＋未複製 → `ARTIFACT_MINOR_A3_ONLY`。

## 6. 解讀邊界（事先聲明）

- 此實驗只回答「上游錯位對 w240 點級排序的貢獻」，不評估任何新方法，也不代表 ViT4TS 勝過任何非視覺基線。
- A3 是已被大量探索的資料。FIXED 沒有任何可調參數，因此只把 A4 當作 confirm。
- 若 `ARTIFACT_MATERIAL`：G1 的「時間尺度增益」敘述必須降級，之後的 O1 比較應以 FIXED 為基準。若 `ARTIFACT_NEGLIGIBLE`：G1 的解讀維持，D1 只作為實作缺陷記錄。
- 所有原始序列、標籤、逐點分數都留在 kuo；repo 只提交彙總與逐序列指標。
