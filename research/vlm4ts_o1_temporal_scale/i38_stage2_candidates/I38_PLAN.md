# Issue #38 執行記錄（執行前提交）

> 這是 Issue #38 的執行前記錄，不是多階段 PASS/STOP 協定。所有判定都是描述性的，可以同時成立。

## 1. Preflight 結果

**可重播的輸出（kuo，`$HOME/vlm4ts_phase_r`）**

已保存的 ViT4TS stitched 分數，每條序列一個 `npz`，鍵為 `ORIG`／`FIXED`／`PONLY`：

| 集合 | 路徑 | 序列數 | 窗長／步長 |
|---|---|---|---|
| A3 | `e_align_20261027/scores/A3_w240/` | 100 | 240／60 |
| NAB Art＋AdEx | `e_align_20261027/scores/NAB_w240/` | 11 | 240／60 |
| A3 G1 pilot | `e_align_20261027/scores/A3P20_w28/` | 20 | 28／7 |
| A4 | `e_confirm/out/scores/A4/` | 100 | 240／60 |
| NABU | `e_confirm/out/scores/NABU/` | 34 | 240／60 |

因此**不需要任何新的 image encode**。

**真正送進 Stage 2 的介面（0be0fc5）**

1. `evaluation.py:146-149`：`evaluate_detections_window` 對每個 α 呼叫 `compute_detection_intervals(aligned, α, smoothing=True)`。
   - 平滑：causal EWMA，span = max(1, int(0.01T))。
   - 門檻：全域 μ + z·σ，z = norm.ppf(1−α)，σ 為母體標準差。
   - 區間：取 `scores > threshold` 的連續段，padding = 0，不合併。
   - 輸出寫入 `<file>_vision_metrics_windowwise.json`，欄位為 `detected_intervals`，是 0-based、含端點的時間索引。
2. `VLM_inference.py:98-131` 讀取 `det_data[str(alpha)]["detected_intervals"]`，在 prompt 末尾附一行 `Vision-based model detected intervals (alpha=…): [...]`，再附上 `<file>_timeseries_raw.png`。
3. `<file>_timeseries_raw.png` 由 `visualization.py` 的 `plot_time_series_with_anomalies` 產生（`save_ts_original`）。它畫的是**原始 CSV 的 value**，x 軸是索引，dpi 100，figsize 為 1200×342 px，加上中點刻度。圖上**不畫候選區間**。
4. 每條序列、每個 α 各呼叫一次 `gpt-4o-2024-08-06`。prompt 允許 VLM 刪除與**新增**區間。

**Smoke 測試（kuo job `5f8f6cf8`）**：每組 1 條序列，只看輸出形狀與 parity。
- 用 replay 重建的 ORIG+causal 候選，與 Phase R 實際寫出的 `_vision_metrics_windowwise.json` 在 3 個 α 下**逐區間相同**（2/2 條）。
- 分數存檔的 SHA 前後一致。

## 2. 樣本與預算

**樣本**：每個集合取全部序列，不依分數或標籤挑選。
- 主要：A3 w240（100 條，已讀，探索用）、NAB Art＋AdEx（11 條，已知反例）。
- 補充、描述：A3 w28 pilot20、A4、NABU。A4 與 NABU 是已讀過的 E-CONFIRM 資料，只作描述，不作 confirm。

**預算**：0 次 encode、0 次 VLM／API 呼叫、0 次訓練。只用 CPU，預估 < 10 分鐘。

**案例圖**（事先固定）：
- A3Benchmark-TS2、A3Benchmark-TS4：G1 pilot 的前兩個 ID。
- art_daily_flatmiddle、exchange-2_cpc_results：既有的 NAB 決定性抽查 ID。

## 3. 比較與指標

**比較**
- 主要：ORIG+causal vs FIXED+causal。
- 離線診斷：ORIG+ZP vs FIXED+ZP。
- 補充：PONLY。

**操作點**：主要 α = 0.01；α = 0.1 與 0.001 只作敏感度分析。不做逐序列選 α。

**逐序列、逐臂、逐路徑、逐 α 記錄**
- 候選數、候選 TP／FP 區間數（是否與任何 GT 重疊）、寬度（總和、中位、最大）。
- 事件命中數：每個 GT 事件只算一次。
- Orion unweighted 的 tp／fp／fn。
- 近失數：未命中，但與最近候選的距離 ≤ 3 點。
- raw AP、post AP（平滑後分數）。

**逐事件轉移（ORIG → FIXED，同路徑、同 α）**

每個事件分為 both／neither／lost／gained。對 lost 與 gained 的事件，依下列順序歸因：
1. **NEAR_TIMING**：失去該事件的那一臂，在 ±3 點內有候選，屬於時間定位問題。
2. **THRESHOLD_SHIFT**：該臂平滑後分數在事件上的最大值，高於另一臂的門檻但低於自己的門檻。也就是「門檻移動」，不是分數不夠高。
3. **SCORE_BELOW**：其餘情況，平滑後分數在事件上不夠高。

同時記錄失去事件那一臂在 ±20 點內的平滑峰位偏移。

## 4. 描述性判定（主要 α = 0.01，pooled；可並存）

符號定義（FIXED − ORIG）：dRaw = macro raw AP 差；dRec = pooled 事件召回差；dFP = pooled 候選 FP 區間數差；dF1 = pooled Orion F1 差。

| 判定 | 條件 |
|---|---|
| `INTERVAL_GAIN_OBSERVED` | dRec > 0 且 dFP ≤ 0；或 dF1 > 0 且 dRec ≥ 0 |
| `TRADEOFF` | dRec 與 dFP 同號且都不為 0，且不符合 INTERVAL_GAIN |
| `SCORE_ONLY_GAIN` | dRaw > 0，但 dRec ≤ 0 且 dF1 ≤ 0 |
| `NO_OBSERVED_GAIN` | dRaw ≤ 0、dRec ≤ 0、dF1 ≤ 0 |
| `ARTIFACT_BLOCKED` | 缺少分數檔，或 Stage 2 輸入 parity 失敗 |

**Parity 檢查**
- ORIG+causal 候選必須與 Phase R 的 `_vision_metrics_windowwise.json` 相同（A3 與 NAB，凡是檔案存在者）。
- causal 路徑的 Orion 計數必須與已提交的 `baseline_audit/results/paper_f1_per_series_counts.csv` 相同。
- raw AP 與 causal AP 必須與 `e_align`／`e_confirm` 已提交的逐序列值相同。

**不在範圍內**：VLM／API、Stage 2 的實際效果（記為 `NOT_ASSESSED_END_TO_END`）、新資料、任何新的方法變體。
