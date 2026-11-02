# Issue #48 協定（呼叫前封存）：GPT-4o 重播 #45 凍結請求

- 授權：owner 在對話中授權（2026-10-30），使用 owner 提供的中轉 key `GITHUBFREEKEY`，經 `api.chatanywhere.org` 中轉，owner 確認後端是 OpenAI 官方端點；每日上限 100 次。今日已用 1 次（合成正弦＋尖峰圖的可用性測試，回報 `gpt-4o-2024-11-20`，不含專案資料）。
- 輸入（全部來自 #45 @ `e32457c`，唯讀）：`prep/requests.json` 的 36 個請求（12 序列 × α ∈ {0.1, 0.01, 0.001}），Stage 1 = ORIG+causal；12 張凍結圖片 SHA-256 與 manifest 全部相符；prompt 由 `code_prompt.txt`／`paper_prompt.txt` 加上同一行上游候選文字重建，SHA 與 #45 的 `code_prompt_sha`／`prompt_sha` 84/84 相符（[freeze.json](freeze.json)、[calls.json](calls.json)）。

## Arm 與預算（固定，硬上限 84）
| 順序 | arm | prompt | 次數 |
|---|---|---|---|
| 0–35 | `CODE` | 作者程式 `VLM_inference.py` 的 base_prompt（作者發佈的系統） | 36 |
| 36–71 | `PAPER` | 論文附錄 prompt（= #45，與 LOCAL_Q4／NIM 可比） | 36 |
| 72–83 | `CODE_REP` | `CODE` 在 α=0.01 的 12 筆再抽樣一次 | 12 |

## 呼叫內容與宣告的偏離
- 內容：單一 user message = prompt 文字 + 同一張 PNG（data URL）；**不設任何解碼參數**（上游 `client.responses.create(model=..., input=payload)` 也沒有設）。
- 偏離 1：上游固定 `gpt-4o-2024-08-06`；中轉站 `/v1/models` 只列 `gpt-4o` 別名（測試時解析為 `2024-11-20`）。每筆回覆記錄 `model_returned`。
- 偏離 2：上游用 Responses API；這裡用 chat.completions（內容相同）。
- 標示：結果一律稱 **GPT-4o（經中轉，非 2024-08-06 snapshot）**，不與 #45 Llama、#43 Mistral 混報，也不稱為論文 Table 1 的重現。

## 停止與失敗規則
- 5xx／transport：記錄後繼續，不重試。任何 4xx（含 401/402/403/429 與配額錯誤）：立即停止，不重試、不換 key。
- 不記錄 key 與 response headers。圖片與 prompt 不含 GT。

## 分析（事先固定）
1. Label-free（不讀 GT）：四類回覆分類（5xx／200 但無法解析／schema invalid／VALID）。CODE prompt 沒有要求 `abnormal_description`，因此 CODE arm 缺這個欄位仍算 VALID。再用 #46 的 `i46_attr.match` 建 edit ledger 與 policy 預測，並計算 CODE vs CODE_REP 的輸出一致率。
2. GT（只在 kuo）：用 #46 同一套 scorer 計算 S1_ONLY／FULL_RAW／FULL_PAPER_CONF_*／SAFE_FALLBACK_*／DELETE_ONLY／ADD_ONLY／BOUNDARY_ONLY 的 Orion 與 repo F1、事件新增／失去、逐序列好壞；並做編輯 × GT 歸因與邊界配對。
3. 主要比較：CODE FULL_RAW vs S1_ONLY（作者系統）；PAPER vs #45 LOCAL_Q4／NIM（同 prompt、不同模型）；#46 的 H1（DELETE_ONLY 只在非點異常有益）在 GPT-4o 上是否同向。12 條已讀序列，只作 exploratory。
4. 判定標籤（可並存、描述性）：`GPT4O_STAGE2_GAIN_OBSERVED`／`GPT4O_STAGE2_NO_GAIN`／`GPT4O_INCONCLUSIVE`（依層 × α 報告）；`H1_SAME_DIRECTION`／`H1_NOT_SUPPORTED`。增益若只來自 1 條序列，或小於 CODE vs CODE_REP 的抽樣差，記為 INCONCLUSIVE。
