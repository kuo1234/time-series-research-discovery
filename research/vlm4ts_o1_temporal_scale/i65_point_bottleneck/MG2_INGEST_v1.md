# M-G2 SKAB label 隔離式 ingest v1（封存於執行前）

> **授權：** owner 2026-11-09 在對話中回覆「授權」，授權 `MG2_SOURCE_ELIGIBILITY_AUDIT.md` §6 的 label 隔離式 ingest。
> **範圍：** 下載與 label-blind 統計。**不授權**：讀標籤、任何 encode／CLIP／token、M-G2 跑分。
> **runner：** `mg2_ingest/skab_ingest.py`，sha256 見 `mg2_ingest/SHA256SUMS_SEAL`。
> **執行環境：** kuo 系統 python3；一次性 claim 檔 `$RUN/mg2_ingest.claim`。
> **事前 smoke：** 執行前在 kuo 以 `MG2_SMOKE=1` 跑過一次。只用 3 個合成 CSV，不下載、不寫 claim，結果 `DONE`、parity 通過。

## 1. 程序

1. **核對：** 依 `mg2_source_audit/skab_tree_b2c0d46.json` 下載 `waico/SKAB@b2c0d46` 的 35 個 `data/*.csv`，逐檔核對 bytes 與 git blob sha1。任一不符即 `TECH_STOP`。
2. **隔離：**
   - 原始 CSV 立即移入 `$RUN/mg2_skab_20261109/quarantine/`，權限 0400；
   - `anomaly`、`changepoint` 欄以原字串寫成 `*.labels.txt`，同樣移入隔離區；
   - 兩者都只記錄 sha256，**不解析、不計數、不印出**。
3. **輸出（只含 label-blind 資訊）：**
   - 逐檔：T、窗口數 n、stitched 長度 L 與 T − L、最小 |V|、|V| < 3 的 query 數、時間戳解析失敗數、間隔分布、重複與非單調數、起訖時間與日期；
   - 逐 channel：非有限值數、標準差、不同值數、min／max、合格與否、`find_length_rank` 窗口；
   - header 與分隔符。
4. **evaluator 格式核對（只用合成標籤）：** 對每個合格 session 長度 T，放一段長度 10%·T 的合成區段。
   - 核對 `align_anomaly_vector` 對 stitched 長度 L 的輸出長度為 T；
   - 核對直接向量與 `g1_pilot_metrics.labels` 區間路徑的標籤完全相同；
   - 在各合格 channel 的 `find_length_rank` 窗口下，`generate_curve(…,'opt',250)` 的 VUS 都有限且落在 [0, 1]。

## 2. 事前固定的判定規則

**評估集合：** 34 個異常檔，事前排除 `valve1/1.csv`（Plan B 曝露），得 33 個 session。`anomaly-free.csv` 只統計，不進入 AP。

**channel 與 session 合格（label-blind）：**
- channel 合格條件：0 個非有限值、標準差 > 0、不同值 ≥ 10。
- 合格 channel < 4 的 session 標為 `SESSION_DEGENERATE`，排除於 M-G2 集合。

| 項目 | 通過條件 |
|---|---|
| **B1 資料品質** | T ≥ 240；時間戳全部可解析；`SESSION_DEGENERATE` ≤ 20%（≤ 6 個）。重複或非單調時間戳只記錄，依列序處理，不作阻擋 |
| **B2 有效分組與精度** | **主要 cluster = session 起始的日曆日期**：同一天在同一 testbed 上的實驗視為相依。n_eff = 合格 session 的不同起始日期數。規劃用半寬 1.96·SD/√n_eff，SD ∈ [0.1045, 0.1317]（`MG2_SOURCE_ELIGIBILITY_AUDIT.md` §5）<br>• n_eff ≥ 27（SD 上限下半寬 ≤ 0.05）→ `B2_PASS`<br>• 17 ≤ n_eff < 27 → `B2_LOW_PRECISION`<br>• n_eff < 17 → `B2_FAIL_PRECISION`<br>session 層（n = 33）的半寬只作敏感度，不改判定 |
| **B3 README 對應** | 只記錄檔名編號與 README 是否一致，不阻擋。子類型不作 stratum |
| **evaluator** | 全部 parity `ok` |

**總判定：**
- `MG2_SOURCE_ELIGIBLE`：B1、B2、evaluator 都通過。
- `MG2_SOURCE_ELIGIBLE_LOW_PRECISION`：B2 為 `B2_LOW_PRECISION`，其餘通過。由 owner／Reviewer 決定是否值得耗用 confirm。
- `SKAB_NOT_SUITABLE`：B1 或 evaluator 失敗，或 B2 為 `B2_FAIL_PRECISION`。此時依 Reviewer 的規則，只比較**一個**其他外部候選的 metadata。

**無論哪一種判定，本步驟都不讀標籤、不跑分。**
