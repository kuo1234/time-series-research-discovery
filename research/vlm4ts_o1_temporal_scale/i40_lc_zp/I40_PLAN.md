# Issue #40 執行前記錄（精簡）

這是探索性的機制研究，不是方法開發。授權範圍：0 次新 encode、0 次 VLM／API、0 次訓練、0 個新資料集。

## 輸入與重用

- **輸入**：沿用 PR #39 的已存 stitched 分數（ORIG／FIXED），也就是 kuo 上的 `e_align_20261027/scores/*` 與 `e_confirm/out/scores/*`。
- **重用的上游函式**：`align_anomaly_vector`、`compute_detection_intervals`，時間索引與 α 都與 PR #39 相同。
- **平滑路徑**：逐字照抄 E-CONFIRM `ec_metrics.py` 的定義，不重新定義、不換超參數。
  - **causal**：上游做法，`smoothing=True`，EWMA span = max(1, int(0.01T))。
  - **LC**：把 causal 輸出提前 L = `int(round((span−1)/2))` 點，用 Python 的 round；最後 L 點以 causal[T−1] 填補；再以 `smoothing=False` 取門檻與區間。
    - L 值：A3 為 8（span 16）；NAB 依序列長度而定。
    - **LC 用到 L 個未來樣本**，時間 t 的告警最早要到 t+L 才能發出。它不是零延遲的線上方法。
  - **ZP**：0.5 ×（前向 EWMA ＋ 反向 EWMA），span 相同，再以 `smoothing=False` 處理。只能離線使用。

## 比較臂

六臂：ORIG／FIXED × causal／LC／ZP。

主要的配對轉移：
1. ORIG+causal → FIXED+causal
2. FIXED+causal → FIXED+LC
3. FIXED+LC → FIXED+ZP
4. ORIG+causal → FIXED+LC
5. ORIG+causal → FIXED+ZP
6. 對照：ORIG+causal → ORIG+LC、ORIG+LC → ORIG+ZP

**α**：0.01 為主，0.1 與 0.001 作敏感度分析。不逐序列選 α，也不掃描 L。

## 資料集

每個集合取全部序列，與 PR #39 相同。
- 主要：A3 w240（100 條）、NAB Art＋AdEx（11 條）。
- 補充、探索：A3 w28 pilot20、A4、NABU。

## 指標

**逐序列、逐臂**
- 事件命中／總事件數；
- 候選數、FP 候選數，其中緊接在事件後 1–3 點的「晚影子」FP 與緊接在事件前 1–3 點的「早影子」FP 分開計；
- pooled Orion F1；
- raw AP、post AP；
- 門檻值、平滑後分數的標準差。

**逐事件、有號、旗標彼此不互斥**
- **幾何**：最近候選的有號 gap，分為：
  - OVERLAP（有重疊）；
  - LATE_1_3（候選整段在事件後 1–3 點）；
  - EARLY_1_3（整段在事件前 1–3 點）；
  - FAR（更遠）；
  - NONE（該序列沒有候選）。
  - 早晚距離相同時，記為晚。
- **門檻**：THRESHOLD_SHIFT 表示失去事件那一臂的事件最大值，高於另一臂的門檻但不高於自己的門檻；SCORE_BELOW 表示不高於兩臂中較低的門檻。這兩個旗標和幾何類別**可以同時成立**。
- **其他**：平滑峰位偏移（±20 點內）；兩臂都命中的事件，其候選起點與終點的位移。

**Label-free toy**：固定 3 種形狀（脈衝、半寬 8 的三角、半寬 16 的三角），T = 1680，事件位置 800。量測 causal／LC／ZP 的峰位、半高起訖與重心。不用 GT，也不調參。

**Parity**
- ORIG+causal 對 Phase R 的 Stage 2 輸入檔：111/111。
- causal 路徑的計數對 PR #39 的 `i38_series_arm.csv`。
- LC 與 ZP 的 pooled Orion 計數對 E-CONFIRM 的 `ec_per_alpha.csv`（A3、NABDEV、A4、NABU）。
- AP 對 E-CONFIRM 的 `ec_per_series.csv`。

## 描述性回答的規則（α = 0.01，pooled）

**H-A（LC 能否挽回 causal 下的退步）**
- `LC_RECOVERS`：FIXED+LC 的事件召回 ≥ ORIG+causal，且 FP 候選 ≤ ORIG+causal。
- `LC_PARTIAL`：FIXED+LC 的召回 > FIXED+causal，但不符合 RECOVERS。
- `LC_NO_RECOVERY`：其餘情況。
- 另外報告：在 ORIG+causal → FIXED+causal 中失去、且屬於 LATE_1_3 的事件，有幾個在 FIXED+LC 下被找回。

**H-ZP（ZP 是否還有 LC 以外的增量）**
- 報告 FIXED+ZP − FIXED+LC 的事件增減、FP 差、F1 差。
- 依幾何與門檻旗標分解，並與 ORIG 對照臂（ORIG+LC → ORIG+ZP）比較。
- 無法從這些量歸因的部分，標為 `UNIDENTIFIED`。
