# E-ENC：同管線編碼器替換對照——在 X 上開發、在 Z 上一次確認（預先登記）

- 狀態：**PRE-REGISTERED**。本檔與 `e_enc/` 腳本在讀取 Z 之前 commit 並 push；判定規則事後不改。
- 授權：owner 於 2026-10-28 回覆「照你建議的跑」，指 E_EXPAND_RESULT §5 第 4 點：「同時間範圍、同前處理的非視覺特徵對照，在 X 上設計，在 Z 上一次確認」。
- 動機：E-EXPAND 在 X 上，FIXED（CLIP）是 macro VUS-PR 最高的單一方法（0.459）。但 PH1 顯示，非視覺基線做 240 點平滑後差距縮小，CI 含 0。要分清楚 ViT4TS 的分數是來自**預訓練 CLIP 特徵**、**ViT 架構**、**渲染成圖**，還是只來自**管線本身**（窗口、median memory、跨 patch 最小 cosine、多尺度池化、拼接）。

## 1. 問題

- **C1（主要，Z）**：在同一條管線、同樣時間範圍下，預訓練 CLIP 特徵是否勝過最強的非 CLIP patch 特徵 COMP？
  - COMP 在 X 上從 {RVIT, PIX, RAWV} 中選出，規則事先固定：X macro VUS-PR 最高者。
- **C2（Z）**：FIXED 是否勝過「在 X 上最好的 240 點平滑非視覺基線」？由程式從 PH1 結果中選出，預期是 Sub-PCA_S240。
- **C3（Z）**：FIXED 是否勝過「在 X 上最好的原始非視覺基線」？由程式從 E-EXPAND 結果中選出，預期是 Sub-PCA。

## 2. 資料

- **開發集**：P（247 條）與 X（188 條），都已讀過。渲染圖與 CLIP 分數重用 E-EXPAND 的檔案；只新算三組對照。
- **確認集 Z（首次讀取，只用一次）**：TSB-AD-U Eva 中預留的 7 族：Daphnet、Exathlon、LTDB、MITDB、NEK、SVDB、TODS，共 85 條。
  - 來源是 E-EXPAND 已下載的 zip，會核對 SHA-256 與 E-EXPAND 相同。
  - T < 480 的序列排除；窗口總數 > 150,000 時，依長度由長到短剔除（在讀取任何標籤統計之前）。

## 3. 四組對照（只換 15×15 patch token 的來源，其他完全相同）

| arm | patch token |
|---|---|
| CLIP（= FIXED） | open_clip ViT-B-16-plus-240，laion400m_e31（既有） |
| RVIT | 同架構、同 vision_cfg，**隨機初始化**（`torch.manual_seed(20261029)`），無預訓練權重 |
| PIX | **同一張渲染圖**的原始 16×16×3 像素 patch（768 維） |
| RAWV | **同一窗口**的原始值：上游 `preprocess_time_series`（detrend＋全序列 min-max）。patch 欄 c 是第 [16c, 16c+16) 個時間點的 16 個值，同一欄的每一列都用這個值 |

- 共同的下游流程與 FIXED 相同：
  - L/M 用上游 `multi_scale_aggregation`（3×3、2×2 平均池化）；
  - 逐位置 median memory（每條序列算一次，E-EXPAND Amendment 3 的方式，輸出逐位元相同）；
  - 上游 `few_shot`（最小 cosine）；
  - `isin(idx)` 版本的 harmonic aggregation；
  - (L+M+P)/3、bilinear 放大、上游 `stitch_anomaly_maps(4, 0.25)`、`align_anomaly_vector`。
- **Harness gate**：用同一份程式碼、但輸入 CLIP token，必須重現已存的 E-ALIGN FIXED 分數（A3 TS2、TS4，max|Δ| ≤ 1e-6）。不通過即 `EE_TECH_FAIL`。
- Z 上另外重新計算：
  - CLIP 的 ORIG／FIXED／PONLY（與 E-EXPAND 相同的 `ex_score.py`）；
  - 10 個非視覺基線（相同的 `ex_baselines.py`、`ex_tsfm.py`）；
  - 這 10 個基線的 S240 版本（置中滾動平均，寬 240）。

## 4. 指標與推論

- VUS-PR 用 TSB-AD `generate_curve('opt', 250)`，窗口為 find_length_rank；AP 只作描述。
- 推論單位為序列；族層級 cluster bootstrap（2,000 次，seed 20261029）。
- Z 只有 7 族，因此 C1 另外報告序列層級 bootstrap 作為敏感度分析，**不作為判定**。

## 5. 預登記判定（Z）

| ID | 估計量 | 標籤 |
|---|---|---|
| **C1** | macro[VUS(FIXED) − VUS(COMP)] | CI 下界 > 0 → `CLIP_INCREMENT_CONFIRMED`；CI 上界 < 0 → `CLIP_WORSE_THAN_<COMP>`；其他 → `CLIP_INCREMENT_INCONCLUSIVE` |
| C2 | macro[VUS(FIXED) − VUS(best_S240_from_X)] | `LEAD_OVER_SMOOTHED_BASELINE_CONFIRMED`／`BEHIND_SMOOTHED_BASELINE`／`…_INCONCLUSIVE` |
| C3 | macro[VUS(FIXED) − VUS(best_raw_from_X)] | `LEAD_OVER_RAW_BASELINE_CONFIRMED`／`BEHIND_RAW_BASELINE`／`…_INCONCLUSIVE` |

### 事先承認的解讀

- 若 C1 為 CONFIRMED：在這條管線中，預訓練 CLIP 特徵對 COMP 有可確認的增量。
- 若 COMP 追平或勝過 CLIP，代表 ViT4TS 的效果主要來自管線（窗口＋median memory＋跨 patch 匹配＋拼接），不是視覺特徵。此時要比較的對象應是「不經過 CLIP 的同一條管線」。
- 在 X 上的開發比較（CLIP 對每個 arm）只作描述。Z 用過之後，本專案就沒有乾淨的 TSB-AD-U 確認集了。

## 6. 技術 gate

- Harness ≤ 1e-6；PARITY ≤ 1e-4；provenance 正確。
- Z 的資料 SHA 與 E-EXPAND 相同；Z 窗口總數 ≤ 150,000。
- 每個 arm 的窗口數必須等於渲染圖數。
- 基線若發生例外，記為 FAILED，並列出。

## 7. 冒煙測試（只用 dev 的 A3 3 條序列）

- 結果記在 §8。

## 8. 冒煙測試結果（只用 dev 資料；在 commit 本檔之前完成）

- kuo job `6c9a586f`：只跑 A3 的 3 條序列，**沒有讀取任何 Z 資料**（zip 中的 Z 成員沒有被開啟）。
- Harness：A3 TS2、TS4 的 CLIP-through-E-ENC 與已存 FIXED 的 max|Δ| = **0.0**。
- RVIT、PIX、RAWV 在 TS1–TS3 上的輸出形狀正確、數值非退化。dev 值只作除錯，不構成任何判定。
- 冒煙之後腳本沒有修改，以 `SHA256SUMS` 核對。`ex_score.py`、`ex_baselines.py`、`ex_tsfm.py` 是 E-EXPAND 版本的原樣複製（SHA 相同）。`ex_sets.py` 是加入 Z 群組的超集。
