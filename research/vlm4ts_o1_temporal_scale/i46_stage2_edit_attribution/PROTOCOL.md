# Issue #46 協定：Stage 2 區間編輯歸因與安全回退（PR #45 零模型呼叫反事實重播）

> 本文件與 `edit_ledger.csv`、`policy_predictions.json` 在**讀取任何 GT 之前**提交（P0/P1 封存）。GT 只在之後的 `parity`／`eval` 模式（kuo）讀取，結果以獨立 commit 追加，不回改本文件已封存的段落。

## 0. 範圍與硬限制
- 研究問題：VLM 對 Stage 1 區間的**新增／刪除／邊界調整**各自何時有真實增量、何時有害。不開新 prompt、不換模型、不調門檻。
- 來源：PR #45 `research/vlm4ts_o1_temporal_scale/i44_stage2_paper_protocol/` @ `e32457c72d04f522559658e65203c1faf6e26b93`，**唯讀**；不修改 #45 任何檔案。
- **0 次 VLM／NVIDIA／API／Ollama 生成、0 次 ViT/CLIP encode、0 training、0 下載**。不讀、不寫、不輪替任何金鑰。
- Stage 1 = **ORIG+causal**（#45 `prep/requests.json` 的 `stage1` 欄；#43 FIXED 不混入）；α ∈ {0.1, 0.01, 0.001}；12 序列（8 A3、3 NAB 長事件、1 正常對照）× 3 α × 2 arm = 72 格。
- 全部資料已讀過（exploratory）；無 confirm set。任何 policy 的優勢只稱 **`DIAGNOSTIC_UPPER_BOUND / EXPLORATORY`**。
- 主 arm：**LOCAL_Q4**（`llama3.2-vision:90b` Q4_K_M，36/36 回覆）；次 arm：**NIM**（`meta/llama-3.2-90b-vision-instruct`，9 筆 5xx）。兩者都不是 GPT-4o，分開報告，不混報。

## P0. 資料契約（已執行，label-free）
`python i46_attr.py preflight ../i44_stage2_paper_protocol .` → [`preflight.json`](preflight.json)、[`preflight_manifest.csv`](preflight_manifest.csv)
- #45 `SHA256SUMS` 對 requests/manifest/parity/腳本/結果 CSV 與 72 個回覆檔全部相符；每個回覆的 `prompt_sha`、`image_sha` 與 requests.json 相符。
- Stage 1 全部排序、互不重疊、在 [0, T−1] 內；空候選格 2 個：`A3Benchmark-TS58|0.001`、`art_load_balancer_spikes|0.001`。
- 回覆四類（互斥）：

| arm | (a) HTTP 5xx／transport | (b) HTTP 200 但無法解析 | (c) 可解析但 schema invalid | (d) schema VALID |
|---|---|---|---|---|
| LOCAL_Q4 | 0 | 3 | 0 | 33 |
| NIM | 9 | 8 | 0 | 19 |

  - (b) 依上游 `parse()`：`none`／`invalid` 回傳 `{}`，`schema()` 記為 `MISSING_interval_index`；(c) 在本批次為 0。VALID = `schema ∈ {VALID, VALID_EXTRA_KEYS}`，與 #45 的 schema_invalid 計數一致。
  - schema-valid 且 `interval_index == []`（模型判定清空）：LOCAL `A3Benchmark-TS58|0.001`（Stage 1 亦空）、LOCAL `A3Benchmark-TS10|0.01`（刪 2 候選）。這兩格與 (a)/(b) 的「錯誤→空輸出」**分開處理**。
  - 索引：confidence 長度在 VALID 回覆全部相符；越界 0、起訖顛倒 0、型別錯 0；NIM 截斷 1；完全重複 0；NIM 有 1 對 VLM 區間彼此重疊（不同值）。
- #45 報表的無條件重現（`parity` 模式，kuo）：把**未修改**的 `i44_stage2.evaluate` 套在複製出的暫存目錄，逐列比對 `results_*/i44_series_alpha_variant.csv`（除 wall/tokens）與 `i44_aggregate.csv` 的計數與 F1。任何不等 → `ATTRIBUTION_PREFLIGHT_BLOCKED`，停止，不以新數字替代原件。另外，`eval` 模式中 S1_ONLY／FULL_RAW／CONF_STRICT／CONF_LENIENT 四個 policy 須與 #45 的 STAGE1／RAW／CONF_STRICT／CONF_LENIENT 逐格計數相等。

## P1. Label-free 區間編輯辨識（已執行並封存）
`python i46_attr.py ledger ../i44_stage2_paper_protocol .` → [`edit_ledger.csv`](edit_ledger.csv)、[`policy_predictions.json`](policy_predictions.json)、[`edit_ledger_type_counts.csv`](edit_ledger_type_counts.csv)
- 只對 (d) schema-valid 回覆做匹配；(a)/(b)/(c) 的每個 Stage 1 候選記為 `UNEVALUABLE_RESPONSE`，**不產生任何 DELETE**。
- VLM 區間先套 #45 `evaluate()` 完全相同的清理（型別、顛倒、越界丟棄、截斷）。
- 圖：Stage 1 節點 ↔ VLM 節點，0-based inclusive overlap（`not (a.e < b.s or b.e < a.s)`；相接不重疊 = 無邊）；完全相同的 VLM 區間彼此連邊。取連通分量：

| 分量 | 類型 |
|---|---|
| 1 S ↔ 1 V，[s,e] 完全相同 | KEEP |
| 1 S ↔ 1 V，有 overlap、[s,e] 不同 | BOUNDARY_EDIT（記 Δstart、Δend、長度、IoU） |
| 1 S，無 V | DELETE |
| 1 V，無 S | ADD |
| 1 S ↔ ≥2 V | SPLIT |
| ≥2 S ↔ 1 V | MERGE |
| ≥2 S ↔ ≥2 V，或分量內有完全重複 V | COMPLEX |
| 兩邊皆空 | NO_INTERVALS_BOTH_EMPTY |

- 分量依 (最小 start, 最小 end, 類型) 排序；與輸入順序無關（測試含 50 次隨機打亂）。匹配函式的參數不含任何 GT／事件／F1／confidence 過濾結果（測試檢查簽名）。
- 合成零 GT 測試：[`test_i46_matching.py`](test_i46_matching.py)（`python test_i46_matching.py`，27 項 OK）：同段、微移、不相交、相接不重疊、單點重疊、空候選、VLM 空列表、兩邊皆空、重複、1→2、2→1、2→2 鏈、巢狀、同 start tie、越界／截斷／顛倒／型別、失敗回退、同一事件被兩個預測命中只算一次。
- 封存結果（schema-valid 回覆中的分量數）：

| arm | KEEP | BOUNDARY_EDIT | DELETE | ADD | SPLIT | MERGE | COMPLEX | 兩邊皆空 |
|---|---|---|---|---|---|---|---|---|
| LOCAL_Q4 | 58 | 22 | 34 | 14 | 0 | 0 | 0 | 1 |
| NIM | 18 | 12 | 22 | 27 | 3 | 2 | 0 | 0 |

  注意：#45 的 `n_deleted`／`n_added` 把每次 BOUNDARY_EDIT 同時算成 1 刪 + 1 增（LOCAL 刪 56 = 34 DELETE + 22 BOUNDARY_EDIT），本協定改用分量。

## P2. 反事實重播 policy（固定定義，0 模型呼叫；每個 arm 分開）
| Policy | 定義 |
|---|---|
| `S1_ONLY` | Stage 1 原樣 |
| `FULL_RAW` | 所有清理後 VLM 區間；失敗回覆 → 空（= #45 RAW，上游行為） |
| `FULL_PAPER_CONF_STRICT` / `_LENIENT` | = #45 CONF_STRICT／CONF_LENIENT（丟 confidence=1） |
| `SAFE_FALLBACK_RAW` | (d) 時 = FULL_RAW；(a)(b)(c) 時 = S1_ONLY |
| `SAFE_FALLBACK_CONF` | (d) 時 = CONF_STRICT；否則 S1_ONLY（與 RAW 版分開報） |
| `DELETE_ONLY` | S1 去掉 DELETE 分量的候選；其他全不動 |
| `ADD_ONLY` | S1 ∪ ADD 分量的 V |
| `BOUNDARY_ONLY` | 每個 BOUNDARY_EDIT 的 S 以其 V 取代 |

- 三個 type policy 只在 (d) 定義，失敗時回傳 S1，所以 `SAFE_+_TYPE` 與 type policy **等價**，不另列。
- SPLIT／MERGE／COMPLEX 在所有 type policy 中保持 Stage 1 原樣，只在 FULL_RAW 中生效並做診斷。
- type policy 使用 RAW 區間（不套 confidence 過濾）；這是事先固定的選擇。

## P3. GT 歸因（kuo，GT 只在此讀取）
`python i46_attr.py parity <RUN> <I44> out/` 與 `python i46_attr.py eval <RUN> <I44> out/`
- 逐格（arm × series × α × policy）：Orion unweighted TP/FP/FN、P/R/F1、repo pair-count TP/FP/FN、event hit、相對 S1 的 new/lost recall、候選 FP 數。分層 A3_point／NAB_long／NORMAL_CONTROL（只看 FP）／ALL_ANOMALOUS；pooled 同時列逐序列 好/壞/同 次數。
- 分量 × GT：DELETE 是否刪 FP（`s_tp=0`）或刪 TP，以及刪掉後真正失去的事件數（該事件不被其他 S1 候選覆蓋）；ADD 是否命中 GT，以及相對**全部** S1 的真正新增事件數（命中 GT 不等於新增召回）。
- BOUNDARY_EDIT 配對品質：只有 S 與 V 都恰好命中**同一個**事件時才算 `SAME_SINGLE_EVENT`，報 signed/absolute start/end 誤差、IoU（點事件 IoU 不作唯一指標）、是否包含事件、TOWARD/AWAY/SAME 方向；`HIT_LOST`、`HIT_GAINED`、`FP_TO_FP`、`MULTI_OR_SWITCHED_EVENT` 另列，不進同事件平均。
- F1-max 以測試標籤挑 α，只作不可部署參照。
- 不訓練、不搜尋 selective-edit gate；最多提出 ≤2 個 label-free 可否證假說，留待前瞻 protocol 與未讀資料。

## 判定（事先固定）
- `ATTRIBUTION_PREFLIGHT_BLOCKED`：parity 任一不等或來源缺漏。
- `ATTRIBUTION_PASS_LOCAL_GAIN`：parity 通過，且主 arm（LOCAL_Q4）至少一種 type policy 在某一層（A3_point 或 NAB_long）、至少一個 α 相對 **S1_ONLY** pooled Orion F1 提高，且增益不只來自 1 條序列（≥2 條序列變好）。
- `ATTRIBUTION_PASS_NO_CLEAR_GAIN`：parity 通過，但沒有 type policy 滿足上一條（僅 1 條序列的變化、或只追平 S1、或只是減少 FULL_RAW 自身的退步）。
- `ATTRIBUTION_INCONCLUSIVE`：parity 通過但歸因本身無法定義（例如主 arm 簡單分量太少）。
- 任何判定都不是整條 VLM4TS 研究的 STOP；都只是 12 條已讀序列上的 exploratory 診斷。
