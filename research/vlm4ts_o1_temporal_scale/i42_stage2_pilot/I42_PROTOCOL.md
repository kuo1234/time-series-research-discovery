# Issue #42 執行前協定（精簡；在任何正式模型呼叫之前 push）

本研究是探索性的極小 Stage 2 pilot，不是方法確認，也不是新穎性宣告。所用的 12 條序列先前都已讀過，所有結果只作探索。

## 1. 來源核對（0 次模型呼叫）

**真實 Stage 2 程式**
- 來源：`ZLHe0/VLM4TS@0be0fc5` 的 `src/models/VLM_inference.py`。kuo 上的 checkout 未修改此檔，SHA-256 為 `f51d02c8…0ba9`。
- `base_prompt` 以 AST 從原檔直接取出，**沒有改寫**。

**原始呼叫方式**
- 每條序列、每個 α 呼叫一次 `client.responses.create(model="gpt-4o-2024-08-06", input=[user: text + image])`，沒有 system 訊息、temperature 或 seed。
- 候選是 `_vision_metrics_windowwise.json[str(α)]["detected_intervals"]`，0-based、含端點。
- prompt 允許 VLM 保留、刪除與新增區間；要求的回覆是 `{"interval_index": [[s,e],…], "confidence": [...]}`。
- 回覆解析：先試 `json.loads`，失敗再用 regex `\{.*\}` 擷取。
- 空候選時仍會呼叫，候選行顯示 `[]`。

**圖像**
- 由 `visualization.py`（SHA-256 `d95da8a3…c16c`）中原樣的 `plot_time_series_with_anomalies` 產生 `_timeseries_raw.png`，畫原始 CSV 值，1200×342。
- 本次呼叫時 `anomaly_intervals=None`，所以 GT 不會進入渲染器。上游這張圖本來就不畫 GT。

## 2. 模型與費用（預算閘門）

- 沒有任何付費 API 的既有核准額度：repo 中沒有 OpenAI 憑證，也沒有費用授權。依 Issue 規定，**不使用 GPT-4o**，`gpt-4o-2024-08-06` 的實驗記為 `VLM_BUDGET_APPROVAL_REQUIRED`。
- 改用 Issue 允許的**本地、非付費 VLM**：kuo 上 ollama 的 `mistral-small3.2:latest`（Mistral Small 3.2，24B，Q4_K_M，具視覺能力）。
  - 資料不離開 kuo，費用為 **US$0**。
  - 結果**不同於原論文的 GPT-4o**，不得與 GPT-4o 的結果混報。
- **三臂共用同一模型與解碼設定**：`temperature 0`、`seed 20261029`、`num_ctx 16384`、`num_predict 1024`；native `/api/chat`、stream=false。
  - 加入一則**空的 system 訊息**：沒有 system 訊息時，ollama 會注入 Mistral Modelfile 內建約 500 token 的「Le Chat」system prompt。這是相對原版（無 system 訊息）的偏離，已在此宣告。
  - 輸出不保證完全 deterministic。
- **呼叫上限**：40 次，以計數檔強制執行。計畫為 1 次 smoke（合成的 label-free 序列，測 B2 格式）加 36 次正式呼叫，共 37 次。
  - 呼叫順序固定：`numpy default_rng(20261029).permutation(36)`，讓三臂交錯。
  - 失敗不自動重試；只有在介面錯誤時，才在上限內手動補呼叫一次，並記錄。

## 3. 樣本（已凍結：[prep/manifest.csv](prep/manifest.csv)）

| 角色 | 選樣規則 | 序列 |
|---|---|---|
| A3 點異常 | 100 條 A3 依 `sha256(name + "\|i42")` 升冪排序，取前 8 條 | TS37、TS64、TS58、TS10、TS31、TS100、TS69、TS56 |
| NAB 長事件 | Art 與 AdEx 各依同一雜湊取 1 條 | art_load_balancer_spikes、exchange-4_cpm_results |
| NABU 長事件 | 排除對照序列後，依同一雜湊取 1 條 | TravelTime_451 |
| 正常對照 | 事先宣告：已知沒有事件的 NABU 序列 | ec2_cpu_utilization_c6585a |

- 所有序列都**已被歷史研究讀過**，只能作探索。
- Stage 1 候選固定為 **FIXED+causal、α = 0.01**，取自 PR #39 replay（kuo job `dd8007dc`）。這組候選與 Phase R 的上游 Stage 2 輸入格式逐區間一致。
- 12 條序列都有候選，數量為 1–11 個。

## 4. 三臂

所有臂共用同一組候選、同一張全序列圖、同一個 base prompt 與同一行候選文字。

- **B0（原版）**：`base_prompt + "\n" + 候選行`，再加全序列圖。
- **B1（未標註的局部圖）**：B0 的內容，再加 K = 2 張局部圖，以及 1 句說明：
  > "Additional images: the 2nd and following images are zoomed views of the same raw time series around the preliminary windows, in the order listed above."
  - 局部圖的選取：依候選的時間順序取前 K 個；候選少於 K 時，就用實際數量。
  - 裁切範圍：候選 [s, e] 向左右各延伸 w = max(60, e − s + 1) 點，超出序列時截到端點。
  - 圖像：600×300 px，原始值、黑線；y 軸範圍為裁切內資料的範圍加 5%，保留 y 軸刻度。**x 軸沒有刻度**，標籤只寫 "zoomed view"。
- **B2（時間對齊）**：與 B1 **同一批裁切、同樣的線條與 y 軸**，只加上：
  - x 軸以全序列的原始 0-based 索引標刻度（MaxNLocator，8 格，整數）；
  - 在 s 與 e 畫紅色虛線；
  - x 軸標籤寫 `original time index (zoom of [a, b]); window [s, e]`；
  - 文字多一句：
    > "In each zoomed view the x-axis shows the original 0-based time index of the full series, and red dashed lines mark the start and end index of that preliminary window."
  - B2 **沒有**提供 GT、分數、信心、延遲或異常類別。

**主要比較是 B2 − B1**，代表時間對齊的增量。B1 − B0 是額外局部細節的效應，B2 − B0 是整體效果。

## 5. Zero-call parity（[prep/parity.json](prep/parity.json)）

- B0 的 prompt = 上游 base_prompt + 候選行 ✓
- 所有臂的候選文字相同 ✓
- 同一序列在三臂中的全序列圖 SHA 相同 ✓
- GT 沒有傳給任何渲染器 ✓
- **索引↔像素映射測試**：在 B2 的 PNG 中找出紅色虛線所在的像素欄，與 `ax.transData` 對 s、e 的預期位置相比，誤差 ≤ 1.5 px。結果 **22/22 張局部圖通過**。
- 共 36 個請求。各臂的局部圖 SHA 記錄在 manifest。

## 6. 評估（標籤只在 eval 階段讀取）

**解析**：與上游相同，先 `json.loads`，再試 regex。
- 型別錯誤或 s > e 的區間：丟棄並計數。
- 整段超出範圍：丟棄並計數；部分超出：截到端點並計數。

**指標**
- 每條序列、每臂：Orion unweighted 的 TP／FP／FN；事件命中，以及相對 Stage 1 的新增召回與失去召回；FP 預測數。
- 相對 Stage 1 候選：保留、刪除、新增的區間數，各自是 TP 還是 FP。
- 命中事件的有號邊界偏移（預測 − GT）。
- 失敗率：invalid JSON、越界、原樣照抄 Stage 1 的比例。
- 成本：prompt／output tokens 與 wall time。

**分組**：A3 點異常（8 條）、NAB 長事件（3 條）、正常對照（1 條，只看 FP）。

**描述性判定**（主要看 A3 點異常的 B2 − B1，可並存，只作描述）：
- `LOCAL_GAIN_OBSERVED`：B2 相對 B1 的 Orion F1 較高，或事件命中多且 FP 不增加。
- `EXTRA_DETAIL_ONLY`：B1 > B0，但 B2 ≤ B1。
- `NO_ALIGNMENT_GAIN`：B2 ≤ B1，而且 B1 ≤ B0。
- `INCONCLUSIVE`：差異只來自 1 條序列，或模型大多原樣照抄 Stage 1，或模型對 prompt 不敏感。

**不在範圍內**：多次 seed、掃描 prompt 或模型、擴大樣本、GPT-4o 呼叫。
