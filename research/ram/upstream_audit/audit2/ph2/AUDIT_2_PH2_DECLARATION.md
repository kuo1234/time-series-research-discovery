# AUDIT-2 PH2 — 斜率配對的增量資訊檢定：預先宣告

> **事後、探索性，`A3_READ`。** 依 Reviewer 6634681470（`SLOPE_CONTROL_NEXT / OPEN_EXPLORATION_AUTHORIZED`）設計，在執行**之前**提交。不得把結果升格為論文確認性改善。

## 1. 唯一的問題

在同一批 patch、同一套標籤契約、同一組依序列分組的 fold 下：控制局部數值幾何（斜率、形狀）之後，A0 CLIP token 是否還帶有**可跨序列利用的額外**事件資訊？

- 若沒有 → 解讀為可能的 slope shortcut，不宣稱新的上游機制。
- 若有 → 才探索 label-free 的 memory／scoring 使用方式，並在 A3 以外的資料族驗證。

## 2. 固定不變的部分（與封存 L1／PH1 相同）

L0 manifest `65f074da…7568`；A1～A3 標籤與 null（K = 100 次重新放置）；fold = 序列序號 mod 5；seed 20261104。執行時會 assert：PH2 重建的標籤與封存的 `audit2_core.series_labels` 在觀測與第一個 null 上逐元素相同。

## 3. 臂（全部在同一批正負 patch 上）

| 臂 | 輸入 | 學習器 |
|---|---|---|
| SLOPE | 產生該 patch 的時間點的 \|Δz⁻\| + \|Δz⁺\| | 不訓練，直接當分數 |
| GEO | 13 個 label-free 局部幾何特徵：Δz⁻、Δz⁺、兩者絕對值與總和、二階差分、z、±8 點的標準差與範圍、兩段線的像素長度、點與 patch 中心的垂直距離、patch ink 比例 | HistGradientBoosting（300 輪、lr 0.1、31 葉、balanced） |
| GEO_CLIP | GEO＋CLIP PCA-64（PCA 只在訓練折擬合） | 同上 |
| CLIP_HGB | CLIP PCA-64 | 同上（與 GEO 用相同學習器） |
| CLIP_LIN | CLIP PCA-64＋z-score＋logistic（= PH1 的 CLIP 臂） | 重現檢查：序列內 AUROC 應等於 PH1 的 0.93480 |
| CNN | 16×16×3 原始像素 | 小型 CNN（3 層 conv＋2 層 fc，8 epochs，Adam 1e−3，batch 512，pos_weight 平衡，seed 固定），作為較強的像素對照 |

## 4. 估計量與判定（事前固定）

- **主要：** Δ_inc = 序列內 AUROC(GEO_CLIP) − 序列內 AUROC(GEO)。CI 用序列配對 bootstrap（`default_rng(20261104)`，10,000 次，95%）；另報告 null 下 Δ_inc 的分佈。
- **校準：** GEO、GEO_CLIP、CNN 三臂的序列內 null 平均都在 0.50 ± 0.02，且有效 null ≥ 95。否則 `PH2_PIPELINE_SUSPECT`。

| 標籤 | 條件（校準成立時） |
|---|---|
| `PH2_CLIP_INCREMENT` | Δ_inc 的 CI 下界 > 0.02 |
| `PH2_CLIP_HURTS` | CI 上界 < −0.02 |
| `PH2_SLOPE_SHORTCUT_SUFFICIENT` | CI ⊂ (−0.02, 0.02) |
| `PH2_INCONCLUSIVE` | 其他 |

**次要（只描述）：**
- 各臂的合併與序列內 AUROC、null；
- 對比 CLIP_HGB − GEO、CLIP_HGB − CNN、CNN − GEO、GEO − SLOPE、CLIP_LIN − CNN；
- 依斜率三分位（低／中／高；切點由全部已標記 patch 的斜率決定）的序列內 AUROC；
- 正例 patch 超過該序列負例第 95 百分位的比例（事件層命中的代理指標）。

## 5. 防止挑選

- 所有臂、對比與分層都在這份文件裡事前列出，全部報告，不依 PH1 的 +0.311 回頭挑特徵或子群。
- GEO 的特徵清單在看到 PH2 結果之前固定；不增刪。
- 若 CLIP_LIN 無法重現 PH1（差 > 1e−9），標 `PH2_REPRODUCTION_FAIL`，不作結論。

## 6. 限制

- A3 已讀；監督式 probe；patch 層級，不是 VUS-PR；沒有 encoder 因果。
- CNN 只看 16×16 patch，CLIP 看整窗 context。CLIP − CNN 的差同時包含「表示」與「context」兩種來源，分不開。
