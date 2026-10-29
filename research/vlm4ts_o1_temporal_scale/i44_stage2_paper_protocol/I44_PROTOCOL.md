# Issue #44 執行前協定：依原論文 Prompt 重建 VLM4TS Stage 2（替代模型：NVIDIA 免費 VLM）

> 定位：**`PAPER_PROTOCOL_REPRODUCTION_WITH_SUBSTITUTE_MODEL`**。論文主用 GPT-4o；本研究以 NVIDIA 免費端點上的 `meta/llama-3.2-90b-vision-instruct` 替代。這**不是** paper-model-exact reproduction，不得宣稱重現論文 F1，也不得與 GPT-4o 結果或 #43 的 local Mistral 結果混報。
> 本文件在**任何正式（36 次）模型呼叫之前** push。到 push 為止已用 4 次 smoke 生成（全部是 label-free 的合成序列），正式呼叫為 0 次。

## P0. 來源核對（0 次模型呼叫）

### P0.1 論文來源
| 版本 | SHA-256 | 頁數 | 內容 |
|---|---|---|---|
| AAAI 2026 正式版（ojs.aaai.org/…/39319/43280） | `f71c1d8c15ff2bc60b0665785c90b648c5805a81632be0ddf7ee42fd47348446` | 9 | §Method「Textual Input」p4–5：(1) 列出 Â 並提醒它們來自 local shape matching；(2) 只確認偏離全域模式的區間；(3) 剔除與整體行為一致的假陽性；(4) 建議 ViT4TS 漏掉的區間；confidence 1–3。p5 明文：**「We discard any interval with confidence = 1 to produce our final detection」**。正文寫「See the Appendix for the full prompt」，但**AAAI PDF 不含附錄**。 |
| arXiv 2506.06836**v2** | `71a88d513e561c4ebfc843b7628c0904f59e711e7d4821a546763a61a9329167` | 18 | 正文 p4–5 與 AAAI 版逐字相同；**附錄「VLM4TS Prompt」方框在 p13**。 |
| arXiv 2506.06836v1 | `787a17354a44a4a24c1055f4f6b7491b6d5f5475581c6c33dc10dcf565ed6140` | 19 | 附錄 A.4「VLM4TS Prompt」方框在 p15；正文 p5 有同一條 discard 規則。 |

- 附錄方框經 PyMuPDF 抽字後，v1 與 v2 在空白正規化後**只差一個斷字**（`consis- tent`）。
- v2 抽字時，`where:` 段落中的鍵名底線遺失（`interval index`）；v1 與 v2 的 JSON 區塊都顯示 `interval_index`、`abnormal_description`，因此採用帶底線的寫法。
- 逐字轉錄存於 [paper_prompt.txt](paper_prompt.txt)，SHA-256 `94c70f49…ec2b`。它與 v1、v2 抽字在空白正規化後**完全相等**（程式驗證）。
- 轉錄時的排版決定：保留 PDF 的換行結構與 `•` 項目符號；PDF 中的粗體標題（如「Response format」）改為獨立一行純文字；把 JSON 區塊中因排版斷行的 `"confidence": [c1,c2,...],` 併回一行。
- 判定：**`PAPER_PROMPT_SOURCE_VERIFIED`**。附錄確有 `abnormal_description`（<100 字的段落）與 1–3 confidence；confidence=1 丟棄規則出自正文。

### P0.2 四向契約對照（PAPER / CODE / I42 / TARGET = I44）
CODE 指 `ZLHe0/VLM4TS@0be0fc5` 的 `src/models/VLM_inference.py`（SHA-256 `f51d02c8…0ba9`）、`src/evaluation/evaluation.py` 與 `src/run_VLM4TS.sh`。CODE 的 base_prompt 以 AST 原樣抽出，存於 [code_prompt.txt](code_prompt.txt)（SHA-256 `194674ba…887b`），本研究**不送出**此版本。

| # | 項目 | PAPER（附錄＋正文） | CODE（0be0fc5） | I42（#43） | **I44（本研究）** |
|---|---|---|---|---|---|
| 1 | Prompt 本文 | 附錄方框（純文字、`•` 條列） | Markdown 版本：粗體、反引號、```` ```json ```` 片段；第 2 項多了「locally odd but globally normal / statistically or contextually anomalous but visually subtle」說明 | CODE 原文；B1/B2 另加 1–2 句 | **PAPER 逐字** |
| 2 | `abnormal_description` | **必填**（<100 words） | **沒有**此欄位 | 沒有 | 必填；保存並計數，但**不作為偵測**計分 |
| 3 | confidence 刻度 | 1/2/3，各附文字描述 | 1/2/3，另附百分比（≈50–70%、70–95%、>95%） | CODE | PAPER |
| 4 | 空結果 | 未明說 | 「If there are no anomalies, return [].」 | CODE | PAPER（未明說） |
| 5 | confidence=1 丟棄 | **正文明定要丟棄** | **沒有實作**：`evaluation.py` 只把 `confidence` 附在紀錄上，`interval_index` 全部原樣計分 | 未套用 | 兩版並報：**RAW**（同 CODE）與 **CONF**（同 PAPER，丟棄 c=1） |
| 6 | 候選如何加入 | 「lists the initial proposals Â」，格式未給 | `base_prompt + "\n" + f"Vision-based model detected intervals (alpha={alpha_str}): {detected}"` | CODE 格式，只用 α=0.01 | **與 CODE 逐字相同**（論文未給格式；不自創） |
| 7 | Stage 1 | ViT4TS | ORIG（含 idx+1 位移）＋causal EWMA＋μ+zσ | FIXED+causal | **ORIG+causal**（作者原系統） |
| 8 | α | 3 個 α 下的 F1-max | `run_VLM4TS.sh`：`alpha_list=(0.1 0.01 0.001)`，每個 α 各呼叫一次 | 只用 0.01 | 0.1 → 0.01 → 0.001，各呼叫一次 |
| 9 | 影像 | 單張全長折線圖，含刻度 | `<file>_timeseries_raw.png`，1200×342，原始值，無候選、無 GT | 同左，另加 B1/B2 局部圖 | 與 CODE 同一張圖（沿用 i42 已驗證 SHA 的 PNG）；**無 crop、無紅線** |
| 10 | 模型 | GPT-4o | `gpt-4o-2024-08-06`，Responses API | local `mistral-small3.2`（ollama） | **NVIDIA `meta/llama-3.2-90b-vision-instruct`**（替代） |
| 11 | 訊息結構 | — | 1 則 user 訊息：[`input_text` prompt, `input_image` data URI]；沒有 system 訊息 | 加入空的 system 訊息；ollama `images` 欄位 | 1 則 user 訊息：[`text`, `image_url` data URI (base64 PNG)]；沒有 system 訊息 |
| 12 | 解碼 | — | 未設定，即 OpenAI 預設 `temperature=1`、`top_p=1`，無 seed | T=0、seed、num_ctx 16384 | **T=1.0、top_p=1.0**（顯式設為 OpenAI 預設值）、`max_tokens=2048`、無 seed、單次生成；另加 `nvext.guided_json`（見偏離 D3） |
| 13 | 解析 | — | 先 `json.loads`，失敗再用 regex `\{.*\}`（DOTALL）；再失敗就給 `{}`，等於沒有偵測 | CODE | CODE，並另加 schema 檢查旗標 |
| 14 | 空候選 | — | 仍然呼叫，候選行為 `[]` | — | 仍然呼叫（共 2 筆：TS58 α=0.001、art_load_balancer_spikes α=0.001） |
| 15 | 評估 | 依各資料集合併 TP/FP/FN（repo pair-counting），每個 α 算 F1，再取 3 個 α 的 max | `make_window_eval_record`（pair-counting） | Orion unweighted | Orion unweighted（主）＋ repo pair-counting；逐 α 報告；F1-max 只作「以測試標籤取 max」的參照 |

### P0.3 宣告的偏離
- **D1 模型**：以 Llama-3.2-90B-Vision 替代 GPT-4o。Llama 3.2 Vision 依官方說法每次只接受 1 張影像，而原版本來就只傳 1 張，所以不受影響。
- **D2 解碼**：NIM 與 OpenAI Responses API 的取樣實作不同。即使 T 與 top_p 相同，分佈也不等同；結果不具決定性，且只有單次樣本。
- **D3 `nvext.guided_json`**：這是在 smoke 1–3 之後、未看任何標籤時決定的。
  - 請求中附上論文本身 3 個鍵的 JSON schema，作為 NIM 的受限解碼要求；Prompt、影像與候選行都不變。
  - **smoke 4 顯示此參數雖被接受，但沒有被強制**：回覆仍是自然語言加結尾 JSON。因此它的實際作用未經證實，不可視為格式保證。
  - 正式呼叫仍附上此參數，讓 36 次條件一致。
- **D4 NABU 兩條（TravelTime_451、ec2_cpu_utilization_c6585a）的候選來源**：Phase R 沒有這兩條的上游 JSON，因此改用 PR #39 replay 的 `ORIG|causal|α`（以上游 `compute_detection_intervals` 重算保存的 ORIG 分數）。其餘 10 條的 30 組 α 直接取自 Phase R 上游 JSON，且與 replay **30/30 逐區間相同**。
- **D5 樣本**：12 條序列全部是已讀資料，只作探索，不作確認。

## P1. NVIDIA 金鑰與免費端點 gate（詳見 [nvidia_gate.json](nvidia_gate.json)）
- **金鑰**：`KEY_PRESENT: true`，使用既有、已配置的 credential（每個 cell 以環境變數注入）。金鑰沒有被印出、記錄或提交；只放在送往 `integrate.api.nvidia.com` 的 Authorization header。response header 不保存；錯誤訊息中如有 `nvapi-…` 會先遮蔽。
- **模型列表**：`GET /v1/models` 回 HTTP 200，共 84 個模型。可列出不代表可免費呼叫。
- **免費證據**：build.nvidia.com 模型目錄（2026-10-29）把 `llama-3.2-11b-vision-instruct` 與 `llama-3.2-90b-vision-instruct` 標為 **Free Endpoint**。模型頁註明此為受 NVIDIA API Trial Terms of Service 規範的 trial service。實際使用權以 smoke 2–4 的 HTTP 200 為證。全程沒有出現 401/402/403/429。
- **事先宣告的優先序**：90B → 11B。不使用 GT 或 F1 選模。

| smoke | 模型 | guided_json | HTTP | 解析（上游邏輯） | schema | 觀察 |
|---|---|---|---|---|---|---|
| 1 | 90B | 否 | TRANSPORT（300 s 逾時） | — | — | 介面層失敗；之後把 timeout 改為 900 s |
| 2 | 11B | 否 | 200 | invalid | — | JSON 後面接著退化的亂碼；把尖峰定位在 350（實際在 300），漏掉 450–470 |
| 3 | 90B | 否 | 200 | none（Markdown 條列） | — | 兩個合成異常都抓到，也刪掉假候選；但輸出不是 JSON |
| 4 | 90B | 是（未被強制） | 200 | regex | **VALID** | `[[296,305],[450,500],[580,590]]`，conf `[3,2,3]`；第三段是 FP |

- **選定模型**：`meta/llama-3.2-90b-vision-instruct`。依據：(a) 免費且有權限 ✓、(b) 看得懂圖 ✓、(d) 5,211 prompt tokens 被接受 ✓；(c) JSON 合規為**邊緣**（1/2）。
- **判定**：`FREE_NVIDIA_VLM_AVAILABLE`，附註「JSON compliance marginal」。

## P2. 凍結的重現設計
- **樣本**：與 #42 相同的 12 條（[prep/manifest.csv](prep/manifest.csv)），即 8 條 A3、2 條 NABDEV（Art、AdEx）、1 條 NABU 異常、1 條 NABU 正常對照。不重新選樣。
- **請求**：[prep/requests.json](prep/requests.json)，共 36 筆（12 × 3 α），依 manifest 順序、α 由大到小。每筆都記錄 prompt SHA、影像 SHA、Stage 1 候選與來源。
- **parity**：見 [prep/parity.json](prep/parity.json)。
  - 上游檔案 SHA：VLM_inference `f51d02c8…`、visualization `d95da8a3…`。
  - Phase R 與 replay 30/30 相同。
  - 12 張影像的 SHA 與 i42 manifest 相同；GT 沒有進入任何渲染器。
- **容量**：總上限 40 次生成，已用 4 次 smoke，**剩下正好 36 次**，等於正式請求數，所以**沒有任何重試空間**。
  - 失敗（逾時、HTTP 錯誤、無法解析）原樣記錄，並以上游規則計分：無法解析就是 `{}`，等於沒有偵測。
  - 遇到 401/402/403/429 立即停止，不重試；每次呼叫間隔 3 秒。
- **費用**：免費端點，預期 US$0。
- **評估**（標籤只在 kuo 的 eval 階段讀取；腳本 [i44_stage2.py](i44_stage2.py)）：
  - 變體：`STAGE1`（ORIG+causal 候選本身，即 Stage-1-only 對照，也是 no-VLM echo arm）、`RAW`（VLM 全部區間，同 CODE）、`CONF_STRICT`（丟棄 c=1；schema 無效時保留 0 個區間，不補造 confidence）、`CONF_LENIENT`（丟棄 c=1；schema 無效時退回 RAW）。
  - 指標：每條序列 × 每個 α × 每個變體，報 Orion unweighted TP/FP/FN、事件命中、P/R/F1、repo pair-count F1；相對 Stage 1 的 keep/delete/add、邊界修改、新增或失去的召回；c=1 移除數及其中的 TP 數；JSON/schema/索引錯誤；tokens 與 wall time。
  - 分組：A3_point（8 條）、NAB_long（3 條）、NORMAL_CONTROL（1 條，只看 FP）。
  - F1-max：依論文規則，取 3 個 α 中 pooled repo-count F1 的最大值，**只作參照**，因為是用測試標籤選 α，不是可部署的選模策略。
- **描述性判定**（可並存）：
  - `PROTOCOL_REPLAY_PASS`：36 筆都有合法回覆，且 schema 有效、逐 α 對帳完整。
  - `REPRO_PARTIAL`：任何缺口，例如 schema 無效、逾時。
  - Stage 2 相對 Stage 1 的局部增量：`LOCAL_GAIN_OBSERVED`（某組在某 α 下 Orion F1 提高，或命中增加且 FP 不增加）／`NO_OBSERVED_GAIN`／`INCONCLUSIVE`（差異只來自 1 條序列，或模型大多照抄 Stage 1）。
  - 替代模型的失敗**不可外推**為 GPT-4o 或 VLM4TS 的失敗。

**不在範圍內**：調整 prompt、crop、CoT、few-shot、多 seed、多模型掃描、擴大樣本、新的 ViT encode、GPT-4o 呼叫、合併 PR。

---

## 附錄 A（正式呼叫開始後追加；以上各節不改動）

### A1. NVIDIA key 輪替（owner 指示，2026-10-29）
- 前 2 筆正式請求（TS37 α=0.1、0.01）使用單一 key。之後我在兩次呼叫之間的間隔停下程序，沒有浪費任何生成；續跑時依請求序號在 4 把既有 key 間輪替（`NVIDIA_API`、`_1`、`_2`、`_3`）。
- 回覆檔只記錄 `key_slot`（0–3）。輪替只影響傳輸，不改變 prompt、影像、解碼或模型。

### A2. 伺服器端 5xx
- 已觀察到 HTTP 504（gateway timeout，約 302 s）與 HTTP 500。它們是伺服器端錯誤，不屬於 401/402/403/429 的停止條件。
- 依 §P2 不重試，總上限 40 次中已無餘額。這些請求依上游規則計分：沒有回覆就是沒有偵測；另外單獨計數，並在所有表格中標示。

### A3. LOCAL_Q4 arm（owner 授權：「跑本地 36 次，獨立 arm 報告」）
- **模型**：`llama3.2-vision:90b`（ollama library，ID `bee2a956f3a8`，Q4_K_M，50.86 GiB GGUF），即 Meta Llama 3.2 90B Vision Instruct 的量化版，**不等於** NIM 端的部署。
- **服務**：kuo（GB10）上使用者空間的 ollama **0.12.6**，port 11435。現有的 0.35.1 載入時回報 `unknown model architecture: 'mllama'`，產生 0 個 token。
- **輸入**：與 NIM arm 相同的 36 筆 [prep/requests.json](prep/requests.json)，包括同一個 prompt SHA、影像 SHA、ORIG+causal 候選。
- **呼叫**：1 則 user 訊息，內容為 prompt 文字加 1 張 base64 影像（ollama `images` 欄位）；沒有 system 訊息（Modelfile template 沒有預設 system）。
- **解碼**：`temperature 1.0`、`top_p 1.0`（覆蓋 Modelfile 的 0.6／0.9，與 NIM arm 一致）、`num_predict 2048`、`num_ctx 16384`；不設 `format`（不強制 JSON）、不設 seed，單次生成。
- **上限**：38 次。已用 1 次載入失敗（0 token）與 1 次合成 smoke；正式 36 次。不重試。
- **smoke 結果**：JSON 直接可解析，schema VALID。但它保留了假候選 [100,112]、刪掉真正的尖峰 [296,305]，也漏掉 450–470。此結果只作 capability 紀錄，不影響是否執行。
- **報告**：與 NIM arm **分開成欄**；不拿來填補 NIM 的 5xx，也不與 GPT-4o 或 #43 的結果混報。評估方式與 §P2 相同（STAGE1／RAW／CONF_STRICT／CONF_LENIENT）。資料不離開 kuo，費用 US$0。
