# Issue #44 結果：依原論文 Prompt 重建 VLM4TS Stage 2（替代模型）

> 定位：**`PAPER_PROTOCOL_REPRODUCTION_WITH_SUBSTITUTE_MODEL`**。兩個 arm 都是 Llama-3.2-90B-Vision，**都不是 GPT-4o**；兩者彼此不混報，也不與 GPT-4o 或 #43 的 Mistral 結果混報。
> 樣本是 12 條已讀序列，只作探索，不作確認。替代模型的失敗**不可外推**為 GPT-4o 或 VLM4TS 的失敗。

## 1. 判定（描述性，可並存）
| 項目 | 判定 |
|---|---|
| 論文 Prompt 來源 | **`PAPER_PROMPT_SOURCE_VERIFIED`**：arXiv v1 p15／v2 p13；confidence=1 丟棄規則出自正文 p5（AAAI 版 PDF 不含附錄） |
| NVIDIA 免費 VLM | **`FREE_NVIDIA_VLM_AVAILABLE`**：`meta/llama-3.2-90b-vision-instruct`，Free Endpoint，HTTP 200，費用 US$0 |
| NIM arm 重現完整度 | **`REPRO_PARTIAL`**：HTTP 200 共 27/36，其中 schema VALID 僅 19/36。另有 8 次 HTTP 504 與 1 次 HTTP 500（伺服器端），依規則不重試 |
| LOCAL_Q4 arm 重現完整度 | **`REPRO_PARTIAL`**：36/36 都有回覆，schema VALID 33/36；另 3 筆是純文字、沒有 JSON |
| A3 點異常的 Stage 2 增量 | **`NO_OBSERVED_GAIN`**：兩個 arm、三個 α、四種變體，pooled Orion F1 全部低於 Stage 1；逐序列看，Stage 2 較好的最多只有 1/8 條 |
| NAB 長事件的 Stage 2 增量 | **`INCONCLUSIVE`**：少數 α 有正差，但都只來自 1–2 條序列，且只是刪掉 1 個 FP 或新增 1 個 TP（見 §4） |
| 正常對照（只看 FP） | 兩個 arm 在 α=0.1 都把 FP 從 14 降到 5（單一序列，只作描述）；NIM 在 α=0.01（504）與 α=0.001（回覆無 JSON）的 FP=0 都是空輸出假象；LOCAL 在 α=0.01 與 0.001 的 FP 與 Stage 1 相同 |
| confidence=1 丟棄規則 | **沒有帶來增量**：NIM 丟掉 11 個區間，其中 6 個是 TP；LOCAL 丟掉 6 個，其中 3 個是 TP |

**結論：`PROTOCOL_REPLAY_PASS` 未達成。** 論文 Prompt、同一張圖、同一組 ORIG 候選、三個 α、confidence 規則、單一固定模型都已到位；缺的是「每筆都有合法回覆」這一項。在這兩個替代模型上，Stage 2 沒有在 A3 帶來任何增量；NAB 與正常對照上看到的差異都不足以下結論。

## 2. 實際執行
| | NIM arm | LOCAL_Q4 arm（owner 追加授權） |
|---|---|---|
| 模型／服務 | `meta/llama-3.2-90b-vision-instruct`（NVIDIA Free Endpoint，`integrate.api.nvidia.com`） | `llama3.2-vision:90b`（ollama `bee2a956f3a8`，Q4_K_M）；kuo GB10，使用者空間 ollama 0.12.6 |
| 生成次數 | 共 40 次（上限 40）＝ 4 次合成 smoke ＋ 36 次正式 | 共 38 次（上限 38）＝ 1 次載入失敗（0.35.1 不支援 `mllama`，0 token）＋ 1 次合成 smoke ＋ 36 次正式 |
| 回覆狀態 | 200：27；504：8；500：1 | 200：36 |
| 解析（上游邏輯） | regex 19；none 7；invalid 1；無回覆 9 | json 4；regex 29；none 3 |
| tokens（prompt／completion） | 140,936／9,387 | 15,220／8,005（mllama 的影像走 cross-attention，影像 token 不計入） |
| 總 wall time | 5,226 s（含失敗請求） | 2,416 s |
| 費用 | US$0（免費端點） | US$0（本地，資料不離開 kuo） |
| key | 4 把既有 key 依請求序號輪替（owner 指示；自第 3 筆起） | — |

## 3. Pooled 結果（Orion unweighted；TP/FP/FN；5xx 與無法解析的回覆依上游規則視為沒有偵測）
| 組 | α | 方法 | TP/FP/FN | P | R | Orion F1 | repo F1 | 5xx |
|---|---|---|---|---|---|---|---|---|
| A3（8 條） | 0.1 | Stage 1（ORIG+causal） | 30/13/25 | 0.698 | 0.545 | **0.612** | 0.612 | — |
| | | NIM RAW | 20/2/35 | 0.909 | 0.364 | 0.519 | 0.519 | 3 |
| | | NIM CONF | 18/2/37 | 0.900 | 0.327 | 0.480 | 0.480 | 3 |
| | | LOCAL RAW | 20/15/35 | 0.571 | 0.364 | 0.444 | 0.444 | 0 |
| | | LOCAL CONF | 20/14/35 | 0.588 | 0.364 | 0.449 | 0.449 | 0 |
| | 0.01 | Stage 1 | 20/2/35 | 0.909 | 0.364 | **0.519** | 0.519 | — |
| | | NIM RAW／CONF | 11/8/44；11/6/44 | 0.579；0.647 | 0.200 | 0.297；0.306 | | 2 |
| | | LOCAL RAW／CONF | 13/5/42；12/4/43 | 0.722；0.750 | 0.236；0.218 | 0.356；0.338 | | 0 |
| | 0.001 | Stage 1 | 16/1/39 | 0.941 | 0.291 | **0.444** | 0.444 | — |
| | | NIM RAW／CONF | 3/3/52；3/2/52 | | 0.054 | 0.098；0.100 | | 1 |
| | | LOCAL RAW／CONF | 10/6/45；7/6/48 | | 0.182；0.127 | 0.282；0.206 | | 0 |
| NAB 長事件（3 條） | 0.1 | Stage 1 | 5/11/1 | 0.312 | 0.833 | **0.455** | 0.455 | — |
| | | NIM RAW＝CONF | 1/3/5 | | | 0.200 | | 1 |
| | | LOCAL RAW／CONF | 2/4/4；2/3/4 | | | 0.333；0.364 | | 0 |
| | 0.01 | Stage 1 | 4/5/2 | 0.444 | 0.667 | 0.533 | 0.588 | — |
| | | NIM RAW／CONF | 2/4/4；0/3/6 | | | 0.333；0.000 | 0.556；0.000 | 1 |
| | | LOCAL RAW＝CONF | 4/4/2 | 0.500 | 0.667 | **0.571** | 0.625 | 0 |
| | 0.001 | Stage 1 | 1/2/5 | | | 0.222 | | — |
| | | NIM RAW＝CONF | 2/8/4 | | | **0.250** | | 0 |
| | | LOCAL RAW＝CONF | 1/2/5（與 Stage 1 相同） | | | 0.222 | | 0 |

- NIM 在 A3 α=0.1 的 precision 升到 0.909，主要來自 3 筆 504 被當成空輸出。只看 schema 有效的 5 筆時，FP 反而從 1 增為 2（見 §5）。
- **F1-max**（論文規則：pooled repo-count F1 在 3 個 α 中取最大；**以測試標籤選 α，只作參照，不可部署**）：

| 組 | Stage 1 | NIM RAW | LOCAL RAW |
|---|---|---|---|
| A3 | 0.612 | 0.520 | 0.444 |
| NAB 長事件 | 0.588 | 0.556 | 0.625 |
| 全部異常序列（11 條） | 0.583 | 0.483 | 0.431 |

  Stage 1 只有 8 條 A3 時得到 0.612，與論文 Table 1 的 A3 ViT4TS 0.614 數值接近；但樣本不同，**不視為重現**。

## 4. 行為與增量來源
- **編輯行為**（只計 schema 有效的回覆）：
  - NIM（19 筆）：原樣照抄 Stage 1 僅 1 筆；新增 46 個區間，其中 14 個 TP；刪除 40 個候選，其中 16 個 TP；邊界修改 19 次。
  - LOCAL（33 筆）：照抄 13 筆；新增 36 個，其中 7 個 TP；刪除 56 個，其中 22 個 TP；邊界修改 22 次。
  - 這與 #43 的 Mistral 不同（#43 是 0 次邊界修改、大多照抄）。兩個模型都會實際改動候選，但**刪除的候選中約四成是真事件**，新增區間的命中率也低。
- **索引錯誤**：只有 1 次越界截斷（NIM），沒有型別錯誤或起訖顛倒。
- **`abnormal_description`**：NIM 19 筆、LOCAL 33 筆有此欄。只保存，不計分。
- **NAB 正差的來源**：
  - LOCAL α=0.01：只來自 `exchange-4_cpm_results` 刪掉 1 個 FP（FP 5→4）。
  - LOCAL α=0.1：art 與 TravelTime 共 2 條減少了 FP，但 exchange-4 輸出純文字（無法解析，等於清空），失去 3 個 TP，所以 pooled 結果仍下降。
  - NIM α=0.001：只來自 art_load_balancer_spikes 新增 1 個 TP，同時多了 6 個 FP。
  - 依事先宣告的規則，「差異只來自 1 條序列」即判 `INCONCLUSIVE`。
- **逐序列統計**（RAW 相對 Stage 1 的 Orion F1；較好／較差／相同）：

| 組 | α | NIM | LOCAL |
|---|---|---|---|
| A3 | 0.1 | 1／5／2 | 1／5／2 |
| A3 | 0.01 | 0／7／1 | 0／4／4 |
| A3 | 0.001 | 0／7／1 | 1／4／3 |
| NAB | 0.1 | 0／2／1 | 2／1／0 |
| NAB | 0.01 | 1／2／0 | 1／0／2 |
| NAB | 0.001 | 1／0／2 | 0／0／3 |

## 5. Post-hoc（未事先宣告，只作描述）：只看 schema 有效的請求
- 這組比較**以回覆狀態篩選，與標籤無關**，用來分開「伺服器失敗」和「模型判讀」兩種原因。
- NIM A3 α=0.1（5 筆）：Stage 1 為 0.714，RAW 為 0.702，CONF 為 0.655；α=0.01（5 筆）：0.612、0.423、0.440。
- LOCAL A3 α=0.1（8 筆）：0.612、0.444、0.449。
- 方向不變：即使排除失敗請求，Stage 2 在 A3 仍低於 Stage 1。
- 完整數字見 `i44_posthoc_schema_valid_subset.csv`。

## 6. 限制與自我審查
1. **替代模型**：兩個 arm 都不是 GPT-4o。Llama-3.2-90B-Vision 的格式遵循與視覺定位都明顯較弱：smoke 中 11B 退化成亂碼，LOCAL 的判讀方向相反。這些結果**不能**用來評斷原論文的 Stage 2。
2. **NIM 端不穩**：9/36 次 5xx，加上 8/27 次回覆沒有 JSON。依上游規則，這些都等於沒有偵測，會明顯壓低 recall。`guided_json` 雖被接受，但實際上沒有強制格式。
3. **單次取樣，T=1**：與 GPT-4o 的預設相同，但雜訊大，沒有多 seed。
4. **樣本小且已讀**：A3 共 55 個事件，NAB 共 6 個事件，正常對照只有 1 條。不做顯著性檢定，也不外推。
5. **LOCAL 的量化與服務方式**：Q4_K_M 與 NIM 部署不同；兩個 arm 的差異不能只歸因於量化。
6. **評估程式修正**：第一次評估 LOCAL arm 時，因為 ollama 的 token 欄位在頂層而失敗。修正 `i44_stage2.py` 的讀取方式後，重新評估兩個 arm；指標定義沒有改變，NIM arm 的數字與第一次評估相同。

## 7. 檔案
- `i44_two_arm_aggregate.csv`：arm × 組 × α × 變體的 pooled 指標，含失敗計數。
- `i44_two_arm_f1max_label_chosen.csv`：論文規則的 F1-max（以標籤選 α，只作參照）。
- `i44_per_series_compact.csv`：逐序列 × α 的 Stage 1／RAW／CONF 的 TP/FP/FN，含 HTTP 與 schema 狀態。
- `i44_posthoc_schema_valid_subset.csv`：§5 的事後子集分析。
- `results_nim/`、`results_local/`：兩個 arm 的評估輸出。
- `responses_nim/`、`responses_local/`：原始回覆（不含 header 或 key；NIM 只記錄 `key_slot` 0–3）。

**不在本 PR 的範圍**：調整 prompt、選模、擴大樣本、重試 5xx、GPT-4o 呼叫、合併 PR。下一步由 owner 決定。
