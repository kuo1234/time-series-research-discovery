# VLM4TS / ViT4TS 機制審計（mechanism audit）

- 日期：2026-10-24；範圍：純閱讀與 CPU 分析（無模型推論、無 GPU、無付費 API、無訓練、無 commit/comment）。
- 論文：arXiv 2506.06836（v1 2025-06-07；v2 2025-11-25，附 AAAI 2026 Oral 註記；本審計讀的是 alphaXiv 提供的最新版全文含附錄）。AAAI 正式出版版（doi 10.1609/aaai.v40i26.39319）與 arXiv v2 是否逐字相同：**UNVERIFIED**。
- 程式碼：github.com/ZLHe0/VLM4TS。**main HEAD = 8ab8c16414eb2c1a861dfc3e76f458180035a879（與 pinned SHA 相同，截至 2026-10-24 未前進；repo pushed_at 2026-02-13）**。另外讀了「論文時期」程式碼 0be0fc57112debc488b646202884547465d4a0fa（2025-11-08，重構前最後一版）與 bb65ebfe（2025-05-23 初版）。
- 本文以 `HEAD:path:line` 表示 8ab8c16 的位置，以 `0be0fc5:path:line` 表示論文時期版本；`Table N / App. X` 指論文。所有「計算值」可由本檔附屬檔重現（見 §9）。
- 標記：**UNVERIFIED** = 沒有證據可查；**HYPOTHESIS** = 合理推論但未被資料證實；**PROVISIONAL** = 依賴部分或替代資料（見 §8 deviations）。

---

## 0. 結論摘要

1. **可重現性：部分可重現（PARTIAL）。** HEAD 的預設設定無法重現論文表格：骨幹、解析度、指標彙整三處都與論文時期程式碼不同（§2.2）。論文時期 Stage 1 在原則上可在 0be0fc5 重跑（deterministic，CPU 可行），但該版有 9 個已關閉的 issue（缺檔、缺參數），且 requirements 未釘版本；Stage 2 依賴付費 GPT-4o、無 temperature/seed、HEAD 使用未釘版的 `gpt-4o` 別名，**無法逐位元重現**。repo 沒有釋出任何預測、分數或結果檔。`run_experiments.sh` 只列 7 個資料集（NAB 5 + MSL + SMAP），**漏掉 YAHOO A1–A4**，但這四個資料集在 Orion bucket 的 `datasets.csv` 中存在（已驗證）。
2. **論文指標是「pooled micro F1，再對每個資料集取 max over α」**：Table 1 的 132 個格子（12 方法 × 11 資料集）與 Tables 13–15 的 per-α F1 取最大值 **0 個不一致**；ViT4TS/VLM4TS 的 66 格中 64 格滿足 F1 = 2PR/(P+R)（Tables 7–9 與 13–15），另 2 格是 Table 7 VLM4TS-Tweets 的 precision 在 α=0.1/0.001 被對調（論文筆誤，已用 Table 13 還原）。HEAD 的 `aggregate_results.py` 卻是「每條訊號先取 max over α 再平均」，**會產生較樂觀且不同的數字**，不能用來對照 Table 1。
3. **VLM4TS 的 +24.6% 平均優勢幾乎全來自 NAB 五個小資料集**（共 94 個事件，只占全部 2349 個事件的 4.0%）。在 NASA + YAHOO 六個資料集上，VLM4TS 平均 F1-max = 0.666，低於 AER 的 0.686 與 LSTM-DT 的 0.682（計算自 Table 1）；以事件數加權，VLM4TS 相對各資料集最佳 baseline 的平均差為 −0.115（資料集平均則為 +0.103）。A3 + A4 占 75.5% 事件，且是兩階段方法輸給 AER/LSTM-DT 的地方（−0.214 / −0.140）。
4. **論文自己已給出一個 oracle 證據：A3/A4 的弱點是 Stage 1 的時間尺度。** App.「Choice of Patch Size」把 window 由 224 改為 28，ViT4TS 的 F1-max 在 A3 由 0.614 升到 0.906、A4 由 0.565 升到 0.844；作者稱 data-driven/adaptive patch sizing 是 promising direction。我另用 Orion 標籤算出：A3/A4 有 99.6%/99.8% 的事件長度為 1；在 240 點 window 下 64–70% 的 window 含 ≥1 個事件、32–39% 含 ≥2 個；window=28 時降為 13–15% 與 1%（§7.2）。
5. **Top-5 排名（細節見 §6）：** (1) A2 時間尺度的 label-free 選擇/融合；(2) A3 reference memory 的 median-prototype 壓縮損失（Table 5 all-pairs 平均 +0.040）；(3) A7 Stage-2 的證據界面（逐候選放大 + add/delete 拆解）；(4) A5 scale fusion／row aggregation（論文與程式碼不一致，但近似超參數，需謹慎）；(5) A6 threshold/α 無法 label-free 決定。第 4、5 項與審稿人的「不要 tuning／preprocessing」規則有衝突風險，已在 CSV 標明。
6. **被證據否定的假說：** 「transductive memory 被異常污染」在這個 benchmark 上不成立：以每個 patch 位置為單位的污染率約等於異常足跡占比 2–12%（遠低於 median 的 50% breakdown point）。因此 A3 候選應表述成「median prototype 壓縮／多模態抹平」而非「污染」。

---

## 1. 論文內容摘錄（arXiv 2506.06836 最新版）

### 1.1 版本差異（v1 → v2/AAAI）
- Table 1–3 的數值在 v1 與最新版完全相同（ViT4TS 0.612±0.116、VLM4TS 0.659±0.127；Table 3 同）。
- 最新版新增：TimesFM2 baseline、ITF-TAD（spectrogram）比較（Table 12）、Qwen-2.5-72B 作為 VLM（Tables 10–11）、per-α precision/recall（Tables 7–9）、**window=28 的 patch-size 實驗（A3/A4）**、multivariate 延伸的初步實驗（MSL 0.619→0.660，單一資料集；v1 寫「留待未來」）、`Table 5` 的 all-pairs 與 q 消融。
- A3/A4 弱點的歸因改變：v1 把原因寫成 VLM4TS 的「conservative thresholding」（paper_v1 約 L557–560）；最新版改為「密集點異常被當作較大 pattern 的波動」並在 App. 指出 Stage 1 在 A3/A4 的 recall 低（Table 9）與 patch/window 尺度問題。
- AAAI 版與 arXiv v2 的差異：**UNVERIFIED**。

### 1.2 Benchmark 與資料（App. Table 4；我用 Orion `datasets.csv`/`anomalies.csv` 核對）
| 組 | 資料集 | 訊號數 | 事件數（Orion 標籤 = Table 4） | 平均事件長度（pts，Table 4 異常點/事件） | 異常點占比 |
|---|---|---|---|---|---|
| NASA | MSL | 27 | 36 | 215.7 | 5.9% |
| NASA | SMAP | 53 | 67 | 816.4 | 9.7% |
| YAHOO | A1 | 67 | 178 | 9.4 | 1.8% |
| YAHOO | A2 | 100 | 200 | 2.3 | 0.3% |
| YAHOO | A3 | 100 | 939 | 1.0 | 0.6% |
| YAHOO | A4 | 100 | 835 | 1.0 | 0.5% |
| NAB | artificialWithAnomaly | 6 | 6 | 403.0 | 10.0% |
| NAB | realAdExchange | 5 | 11 | 72.3 | 10.0% |
| NAB | realAWSCloudwatch | 17 | 30 | 210.4 | 9.3% |
| NAB | realTraffic | 7 | 14 | 111.4 | 10.0% |
| NAB | realTweets | 10 | 33 | 474.3 | 9.9% |

- 11 個資料集的事件數與 Orion 標籤逐一吻合（A4：835 = 833 點 + 2 集體；論文文字寫 8.37/signal，標籤算出 8.35）。NAB 異常占比約 10% 是 NAB 標註窗的建構方式（HYPOTHESIS：來自 NAB window 定義，未在論文中說明）。完整統計見 [vlm4ts_dataset_geometry.csv](evidence/vlm4ts_dataset_geometry.csv)。
- NAB 有三個資料集的事件數 ≤ 14（Art 6、AdEx 11、Traf 14），F1 的最小增量約 0.05–0.1。
- 序列長度用 Table 4 總點數 ÷ 訊號數估計（PROVISIONAL，沒有下載序列本體）。

### 1.3 指標定義（App.「Data Preprocessing, Postprocessing and Evaluation」）
- 預處理：min-max 到 [0,1] 並去除最小平方線性趨勢；**A4 另外「在已知 change point 前後各自標準化」**（這在兩個版本的程式碼裡都找不到，grep 'change' 無命中）。
- 後處理：EWMA 平滑 → Gaussian 門檻 τ = μ + z_α σ，α ∈ {0.10, 0.01, 0.001}；報告 unweighted contextual F1 與 F1-max（max over α）。不做 interval padding。
- TP/FP/FN 公式（論文）：TP = 與任一真實區間重疊的**偵測區間**集合；FP = 與所有真實區間皆無重疊的偵測區間；FN = 沒有任何偵測區間重疊的真實區間。
- 事實檢查（計算）：Table 1 = 每個資料集「pooled P/R 的 F1」對 α 取 max；詳見 §0.2。Table 5 的 `default` 列等於 ViT4TS 的 Tables 13–15 以組別平均後的 per-α 值（9/9 格一致）。
- Table 3 與 Table 5 的彙整方式不同（Table 3 = 先對每個資料集取 max over α 再平均；Table 5 = 先對組內資料集平均每個 α 再看各 α）。

### 1.4 主結果與弱點（Table 1、2；我的計算）
- 平均 F1-max：ViT4TS 0.612、VLM4TS 0.659；最佳 baseline LSTM-DT 0.529（+24.5% 與論文 24.6% 相符）、AER 0.527。
- VLM4TS 在 9/11 資料集最佳；輸的兩個是 A3（0.497，最佳 AER 0.711）與 A4（0.474，最佳 AER 0.614）。MSL 領先 +0.004、SMAP +0.020、A2 +0.024，幾乎打平。
- ViT4TS 在 Table 1 的 12 個方法中排名前二的資料集數：我算出 7 個（Art, AWS, AdEx, Traf, Tweets, A2, A4），論文文字寫 6 個（原因 UNVERIFIED）。
- **per-α 的操作點分散**（Tables 13–15）：ViT4TS 各資料集的最佳 α 為 {0.1: 3, 0.01: 4, 0.001: 4}；A1/A3/A4 偏好 0.1（異常密集）；各資料集 F1 對 α 的 max−min 平均 0.190（ViT4TS）、0.127（VLM4TS）。
- 固定 α 的資料集平均 F1（不做 per-dataset oracle）：ViT4TS 0.484 / 0.561 / 0.495（α=0.1/0.01/0.001）、VLM4TS 0.591 / 0.607 / 0.589、最佳 baseline 0.422（LSTM-DT）/ 0.489（AER）/ 0.514（AER）。per-dataset oracle α 比最佳單一 α 高 0.050（ViT4TS 0.611 vs 0.561）與 0.052（VLM4TS 0.659 vs 0.607）。
- VLM4TS 相對 ViT4TS：33 個（資料集×α）格子中 24 格較高、9 格較低；較低的格子是 A3/A4 的三個 α 全部（−0.117/−0.047/−0.029 與 −0.091/−0.054/−0.022）加上 SMAP α=0.001（−0.037）、A2 α=0.001（−0.018）、Traf α=0.001（−0.009）。
- **Stage 2 的行為依 α 而變**（Tables 7–9，已還原 Tweets 筆誤）：α=0.1 時平均 precision +0.171、recall −0.056（過濾器）；α=0.001 時平均 recall +0.208（11 個資料集中 9 個上升，Art +0.666、AdEx +0.454）、precision −0.109（補漏）。論文沒有「只允許刪除」的消融，**無法分辨 VLM 的 add 與 delete 各貢獻多少（UNVERIFIED）**。

### 1.5 消融（Tables 3、5；App. patch size；Tables 10–11）
| 變體 | NAB | NASA | YAHOO | 來源 |
|---|---|---|---|---|
| ViT4TS（default） | 0.555 | 0.635 | 0.671 | Table 3 |
| w/o patch-level（[CLS]） | 0.519 | 0.578 | 0.541 | Table 3 |
| w/o cross-patch（位置對齊） | 0.504 | 0.613 | 0.514 | Table 3 |
| w/o column-wise（row-wise） | 0.523 | 0.624 | 0.565 | Table 3 |
| w/o multi-scale | 0.534 | 0.582 | 0.677 | Table 3（YAHOO 反而較高） |
| w/o ViT4TS（VLM 直接看全序列） | 0.539 | 0.517 | 0.292 | Table 3 |
| VLM4TS | 0.649 | 0.696 | 0.651 | Table 3 |

Table 5（per-α，組內平均；我計算相對 default 的差）：
| 變體 | 9 格平均 Δ | 上升格數 | max-over-α Δ（NAB / NASA / YAHOO） |
|---|---|---|---|
| all-pairs（逐 window median-of-min，排除自身） | **+0.040** | 8/9 | +0.060 / +0.039 / +0.041 |
| q = 12.5% | −0.004 | 3/9 | −0.007 / −0.001 / −0.014 |
| q = 50% | +0.016 | 7/9 | +0.040 / +0.034 / +0.015 |
| w/o [CLS] | −0.053 | 1/9 | |
| w/o cross-ref | −0.079 | 0/9 | |
| w/o multi-scale | −0.027 | 4/9 | |
| w/o patch-level | −0.123 | 2/9 | |

- 論文未做的消融：temporal window 掃描（僅 A3/A4 的 28）、feature layer、CLIP 正規化、OpenAI vs LAION、scale fusion 規則、EWMA span、threshold 統計量、Stage-2 add-only/delete-only、VLM 重複呼叫的變異、normalization（global min-max）。
- VLM 骨幹（Tables 10–11）：Claude-3.5/Gemini-2.0/Qwen-2.5-72B 相對 GPT-4o 在各資料集 −19.8% 到 +20.0% 之間擺動，在 A3/A4 反而 +3.4% 到 +12.0%（Claude、Gemini、Qwen A4）。單次執行，**無重複與信賴區間（UNVERIFIED）**。
- 骨幹/解析度（Figure 4，圖像內容我只讀到文字）：ViT-B/32 在 NAB −14.89%、YAHOO −8.99%；ViT-H/14 在 YAHOO 較佳但 CPU 每序列 >50 s；誤差線為 3 次重複（僅 ViT4TS）。

### 1.6 成本（Table 2、6）
- Token：VLM4TS 平均 1212/序列；baselines 平均 36,286 → 比例 29.9×（正文「30×」正確；摘要與 Remark 的「36×」不符，疑為把 36k tokens 當成倍數）。TAMA 只在 20% 的序列上執行（App.），與 VLM4TS 的比較不對等。
- 時間（V100）：ViT4TS 2.3–44.4 s/序列，VLM4TS 5.5–48.5 s；CPU 上 ViT-B/32 <2 s，ViT-H/14 >50 s（YAHOO）。

### 1.7 論文自述的限制與未來工作
- prompt 策略簡單（chain-of-thought、RAG 為未來）；只做 univariate（multivariate 延伸僅 MSL 初探）；「VLM4TS 假設異常稀疏」；「data-driven/adaptive patch sizing」為未來方向（App. patch size）；VLM 在 A3/A4 的保守過濾。

### 1.8 論文內部不一致
- Table 7 VLM4TS-Tweets precision（α=0.1/0.001）疑似對調：由 P/R 算出 F1 為 0.727/0.463，Table 13 為 0.486/0.686。
- 摘要「36×」vs 正文「30×」；「top-two on 6 datasets」vs 我算的 7。
- 方法段說 VLM4TS「將每個 candidate 以更大的時間尺度重新繪圖」，但視覺輸入段與程式碼都是**整條序列單一張圖**（見 D15）。
- Table 6 與方法段寫 224×224 window、stride 56；程式碼為 240（見 D2）。

---

## 2. 程式碼審查（8ab8c16；與 0be0fc5 比對）

### 2.1 repo 狀態
- 提交歷史：bb65ebfe（2025-05-23，匿名審稿初版）→ 623c567（README）→ 0be0fc5（2025-11-08，「Fix bugs raised by @jc4000」，只動 vision_inference.py 與 preprocess.py）→ f8fe155（2025-12-18，大重構）→ PR #10 merge c2890c1（2025-12-23）→ 8ab8c16（2026-02-13，logo）。**arXiv v2（2025-11-25）早於重構，所以 HEAD 不是產生論文表格的程式碼。**
- 兩個 branch：main、test-pipeline（已合併）。無 tag。無 LICENSE 檔（README.md:117 稱 MIT，GitHub license 欄位為 null；法律狀態 UNVERIFIED）。
- Issues #1–#9 皆已關閉，內容為缺檔／缺參數（`datasets_multivariate.csv`、`anomalies.csv`、`--semi_supervised`、輸出檔不存在等）。**Issue #9（2025-12-15）：使用者指出論文報告 F1-max，但 repo 找不到計算 F1-max 的程式碼；作者 2025-12-23 回覆新的 `aggregate_results.py` 提供 F1-max**——即論文時期 repo 並沒有 F1-max 程式碼。
- 無釋出結果：HEAD 檔案樹沒有 results/、分數、預測或 per-signal 輸出。

### 2.2 論文時期（0be0fc5）vs HEAD（8ab8c16）
| 項目 | 論文時期 0be0fc5 | HEAD 8ab8c16 | 論文文字 |
|---|---|---|---|
| 骨幹 | `ViT-B-16-plus-240`，`laion400m_e31`（`clip_vision.py:61,87`） | `ViT-B-16`，`pretrained='openai'`（`clip_vision.py:61,87`） | ViT-B/16、LAION-400M（App. Model Setup） |
| 影像大小 | 240×240（15×15 patch） | 224×224（14×14 patch） | 224×224 |
| window 長度 | 240（`evaluation.py:20`、`preprocess.py:268`） | 類別預設 224（`vit4ts.py:76`），**runner 用 240**（`run_experiment.py:81`） → 240 點塞進 224 px（0.933 px/pt） | 224，stride 56 |
| Stage-1 核心（memory、距離、harmonic、stitch、threshold、align） | — | **與 0be0fc5 逐字相同**（去除空白後比對 `aggregate_anomaly_map`、`stitch_anomaly_maps`、`harmonic_aggregation`、`build_memory`、`compute_detection_intervals`、`align_anomaly_vector`；`few_shot`→`compute_patch_dissimilarity` 只改名與註解） | |
| 指標核心 `window_wise_metrics`、`intervals_overlap` | `evaluation_utils.py:291,310` | `evaluate.py:32,11`（去除空白後相同） | |
| 彙整 | `evaluation.py:158` `aggregate_metrics`：跨訊號**加總 TP/FP/FN**，再對每個 α 算 P/R/F1 | `aggregate_results.py:102-106`：**每訊號 max over α 再取平均** | pooled per-α F1 → max over α（由 Tables 13–15 還原） |
| VLM 模型 | `gpt-4o-2024-08-06`（`VLM_inference.py:132`） | `'gpt-4o'` 別名（`vlm4ts.py:55`） | 2024-08-06 |
| Stage-1 空集合 | 仍呼叫 VLM（無跳過，VLM 可新增區間） | **跳過 VLM**（`vlm4ts.py:110,137`） | 未說明 |
| VLM 失敗 | 缺結果 → `interval_index` 取空列表（`evaluation.py:113`），視為無偵測 | 退回 ViT4TS 提案（`vlm4ts.py:156`） | 未說明 |
| requirements | 無版本釘選 | 釘選（torch 2.9.1、open_clip_torch 3.2.0、openai 2.11.0 …） | |
| 評估資料來源 | `data/raw/<dataset>/`（手動準備 Orion 格式） | `download_data.py` 從 `sintel-orion.s3.us-east-2.amazonaws.com` 下載 | Orion |

### 2.3 逐軸行為（HEAD:file:line）
**A1 rendering/normalization**
- 線性去趨勢 `preprocess.py:31`（`scipy.signal.detrend` 於整條序列），全域 min-max `preprocess.py:34-40`；y-limits 固定 (0,1)：`vit4ts.py:171` → `preprocess.py:113`。線寬 1、marker `*` 大小 0.1、黑色、無座標軸；figure = image_size/dpi（dpi=100）→ 1 point ≈ 1 pixel column 只在 window = image 寬時成立（論文時期 240/240 成立；HEAD 240/224 不成立）。
- 影像以 `ToTensor()`（[0,1]）直接餵入（`preprocess.py:129`），**沒有 CLIP 的 mean/std Normalize**；`create_model_and_transforms` 回傳的 preprocess 被丟棄（`clip_vision.py:85` 的 `_`）。論文時期同樣沒有（`draw_image.py:152`）。論文沒有提到。
- VLM 用的整條序列圖用**原始值**（未去趨勢）：`vlm4ts.py:146`。

**A2 window/temporal scale**
- stride = int(window/4)（`vit4ts.py:167`）；n_windows 向下取整（`vit4ts.py:169`）→ 尾端最多 step−1 個點不在任何 window，後續以最後兩點斜率**線性外插**（`model_utils.py:415-425`）。
- 「multi-scale」只是 patch token 的空間平均（`clip_vision.py:33-34`：kernel 48/32 px、stride = 1 patch → 3×3 與 2×2 池化），不是時間尺度。
- 重疊 window 的覆蓋數：中段每點 4 個 window，前後各 3 個 stride（240/60 時為 180 點）覆蓋 <4 個；Yahoo 序列有 21–25% 的長度落在這個區域（§7.3）。論文 VLM prompt 明寫「The very first segment may appear atypical due to slicing」（`vlm4ts.py:337`），顯示作者觀察到邊緣偽影。

**A3 reference memory**
- `build_memory(self.model, test_dataloader, …)`（`vit4ts.py:287`）以**同一條序列的全部 window（含被評分者）**建庫；逐張 batch=1 編碼（`model_utils.py:154`）。
- `torch.median(mem, dim=0)`（`model_utils.py:84`）：對每個 patch 位置、**每個特徵維度**取跨 window 的中位數 → 每個尺度只有一組 N 個 prototype（patch 196、2×2 池化 169、3×3 池化 144）；它是逐維中位數合成向量，不是任何真實 token。每個測試 window、每個尺度都**重新計算一次 median**（`model_utils.py:78-84` 在 `for cls in cls_names` 迴圈內），整體成本 O(L²)。
- 論文的 all-pairs 變體（`S_i[p] = median_{j≠i} min_r (1−cos)`，排除自身）**沒有在 repo 中**；median-reference 版本包含被評分者自己。論文時期 `few_shot` 有註解 `## TEST MEAN`（`0be0fc5:model_utils.py:101`），表示作者試過 mean-reference（結果 UNVERIFIED）。

**A4 patch matching/distance**
- 對每個測試 token 取到 N 個 prototype 的最小 cosine 距離 ×0.5（`model_utils.py:88-94`）；row-wise 選項存在但預設 False 且 runner 不使用（`model_utils.py:49`）。「位置對齊」「all-pairs」「[CLS]」消融程式碼未提供。

**A5 map aggregation & time alignment**
- 三個尺度圖以**算術平均 /3.0**融合（`vit4ts.py:335`）；`harmonic_aggregation`（`model_utils.py:26-40`）只用來把 k×k 池化圖還原到 patch 格（對覆蓋該 patch 的所有池化 token 取 harmonic mean，`1/similarity`，近 0 值主導 → 類似 min）。`nan_to_num` 會把 NaN/Inf 靜默設 0（`vit4ts.py:334-339`）。
- 雙線性上採樣 14×14→224×224（`vit4ts.py:344`）；每欄取「**最大的 25% 列的平均**」（`model_utils.py:199-203`，k=ceil(H·0.25)=56），再對重疊 window 平均（`model_utils.py:207-254`）。

**A6 thresholding/interval extraction**
- EWMA span = max(1, int(0.01·T))（`model_utils.py:301-303`，單向 causal，延遲約 (span−1)/2 = 6.5–78.5 點，§7.3）；全域 μ+zσ（`model_utils.py:321`），z = norm.ppf(1−α)（`model_utils.py:306`），α∈{0.1,0.01,0.001}（`run_experiment.py:235`）。median/MAD 與 sliding 門檻已實作但預設關閉（`model_utils.py:259-261`）。

**A7 Stage-2 VLM verification**
- 整條序列單張圖：1200×342 px、dpi 100（`vlm4ts.py:211-216`），x 軸 tick 加中點；候選區間以索引寫進 prompt；VLM 可保留／刪除／新增（prompt `vlm4ts.py:297-338`）。
- `client.responses.create(model=..., input=...)`（`vlm4ts.py:355`），**無 temperature、seed、重試**；每個訊號每個 α 各呼叫一次（`run_experiment.py:168-175`）→ F1-max 的 max over α 是 3 次獨立隨機呼叫的最大值（對確定性 baseline 不對等的選擇偏誤，大小 UNVERIFIED）。
- 論文：「信心 =1 的區間丟棄」。**程式碼沒有這個過濾**：`vlm4ts.py:170-185` 只把信心放進 severity；`run_experiment.py:185` 只取 start/end；論文時期 `evaluation.py:113` 只取 `interval_index`。

**A8 cost/efficiency**
- 每個 window 編碼兩次（memory pass + scoring pass）；median 對每個測試 window 重算（見 A3）。CPU 上對長序列（SMAP 約 173 window、Tweets 約 261 window）是 O(L²·N·D)。**同輸出的快取修正是純工程，不是研究點。**

**A9 streaming/online/causal**
- 全序列去趨勢與 min-max、memory 含未來 window、全域 μ/σ、VLM 看整條序列：整套流程是 offline。論文定位為 offline/human-in-the-loop；原任務本身是 offline benchmark，所以這**不是原任務中的缺陷**。

**A10 multivariate**
- HEAD 無任何多通道程式碼（grep 'multivariate|channel' 無命中）；論文的多變量延伸只在 MSL 做初步實驗（0.619→0.660），未釋出程式。

**A11 backbone/feature choice**
- 取 `self.model.encode_image(image)` 回傳的 patch tokens（`clip_vision.py:128`）。open_clip 3.2.0 `VisionTransformer._pool` 預設分支先 `ln_post(x)` 再取 `x[:,1:]`，所以是**最後一個 transformer block 輸出（經 final LayerNorm，未過 visual projection）**——不是倒數第二層；論文寫「penultimate feature map」（若指「投影前」則成立；若指倒數第二個 block 則不成立，UNVERIFIED）。
- 論文時期用 `ViT-B-16-plus-240`（width 896、`image_size` 240）與 `laion400m_e31`。

### 2.4 論文–程式碼不一致清單
| # | 論文 | 程式碼 | 影響 |
|---|---|---|---|
| D1 | ViT-B/16、LAION-400M、224 | HEAD：ViT-B-16 + `openai`、224；論文時期：ViT-B-16-plus-240 + laion400m_e31、240 | HEAD 無法重現 Table 1；兩版皆與論文文字不同 |
| D2 | window 224、stride 56 | 類別預設 224；runner 240（HEAD）；論文時期 240/240 | HEAD 引入 240→224 重採樣 |
| D3 | 尺度融合用 harmonic average | 算術平均 /3.0（`vit4ts.py:335`；論文時期同） | 融合規則從未被消融 |
| D4 | 每欄取 q-th quantile（q=0.25；q 大 → 強調大尖峰） | 每欄取最大 25% 列的平均（`model_utils.py:199-203`）；旋鈕方向相反（agg_percent 越大越稀釋尖峰） | Table 5 的 q 消融對應哪一種：UNVERIFIED |
| D5 | 「penultimate」特徵 | 最後一層（含 ln_post，未投影） | UNVERIFIED 語意 |
| D6 | 信心=1 丟棄 | 無此過濾（兩版皆無） | 論文數字是否用過濾：UNVERIFIED |
| D7 | GPT-4o 2024-08-06 | HEAD 用別名 `gpt-4o`；無 temperature/seed | HEAD 無法重現 Stage 2 |
| D8 | 未說明 | HEAD：Stage-1 空集合時跳過 VLM；VLM 失敗退回 ViT4TS 提案 | α=0.001 欄位（VLM 補漏）HEAD 無法重現；VLM 失敗會污染 VLM4TS 指標 |
| D9 | unweighted contextual F1（引 Orion） | `TP += 每個偵測重疊的真實區間數`（`evaluate.py:32`）、閉區間重疊（`evaluate.py:11`） | §4 |
| D10 | Table 1 = pooled F1 再 max over α | HEAD `aggregate_results.py` = per-signal max over α 再平均 | HEAD 彙整不同於論文 |
| D11 | A4 在已知 change point 前後標準化 | 兩版皆無此程式碼 | A4 數字不可重現（且 change point 的來源 UNVERIFIED） |
| D12 | — | `run_experiments.sh:11-19` 僅 7 個資料集，漏 YAHOO A1–A4 | 4/11 資料集需手動執行 |
| D13 | all-pairs、[CLS]、位置對齊、VLM-Long 消融 | 程式碼未提供（只有 `row_wise`，預設關） | Table 3/5 消融不可重現 |
| D14 | 「每個 candidate 以更大時間尺度重繪」（方法段） | 整條序列單張 1200 px 圖（`vlm4ts.py:211`） | |
| D15 | — | CLIP mean/std 正規化被略過（`preprocess.py:129`） | 影響未知（UNVERIFIED） |
| D16 | MIT（README） | 無 LICENSE 檔、GitHub license=null | 法律狀態 UNVERIFIED |

### 2.5 與 lead 提供的四項事實的核對
1. **確認。** `window_wise_metrics` 在 HEAD 與論文時期去除空白後完全相同，所以這就是產生論文數字的計數規則。論文自己的 TP 公式以「偵測區間」為單位，在每個偵測至多重疊一個真實區間時與程式碼相同，所以**碎片化加分是論文定義本身的性質，不只是實作細節**。Orion 的 `_overlap_segment` 則每個真實區間只算一次，且 `_overlap` 用嚴格不等式（`first*second<0`）~~，端點相接不算重疊~~。**（v2 更正：正式入口 `contextual_confusion_matrix()` 先以 `_pad()` 把 `[s,e]` 轉成 `[s,e+1)`，所以端點相接在 Orion 也算重疊；見 §4.1 更正。）**用兩邊的真實函數做 toy 驗證見 §4。論文說 baselines 經 Orion pipeline 評分；ViT4TS/VLM4TS 是否用同一評估器：**UNVERIFIED**。
2. **確認，且補充：** HEAD `aggregate_results.py:102-106` 是 per-signal max over α；但**論文 Table 1 並不是這種彙整**（上述 0/132 檢查），論文時期程式碼是 pooled。所以 HEAD 的 F1-max 與論文不同，而論文時期 repo 根本沒有 F1-max 程式碼（issue #9）。論文用語「maximum F1 over these z_α」沒有指明粒度。
3. **確認，且補充：** `run_experiment.py:81`（VLM 分支同值）用 window_size=240 而影像 224；論文時期是 240/240，所以這是 HEAD 重構引入的差異。VLM 驗證每訊號每 α 各一次。
4. **確認，且補充：** median 是逐特徵維度、對每個測試 window 重算；N 為 196/169/144（224 px）；memory 含被評分 window；論文 all-pairs 變體排除自身但程式碼未提供。

---

## 3. 可重現性狀態（誠實版）
| 面向 | 狀態 | 依據 |
|---|---|---|
| 資料 | 可取得 | Orion bucket `datasets.csv` 列有 NASA 2、YAHOOA1–A4、NAB 5（已驗證標籤與 Table 4 事件數吻合）；Yahoo S5 原始授權（Webscope）與 bucket 再散布的授權：UNVERIFIED |
| Stage 1（ViT4TS） | **部分可重現** | 需回到 0be0fc5 並補 issue #1–#9 的缺漏，或在 HEAD 手動改回 `ViT-B-16-plus-240`/`laion400m_e31`/240 px/240 window；deterministic（GPU 非決定性除外）；本審計未執行 |
| Stage 2（VLM4TS） | **不可逐位元重現** | 付費 GPT-4o、無 temperature/seed、HEAD 用別名；`gpt-4o-2024-08-06` 是否仍可呼叫：UNVERIFIED；Stage-1 空集合行為與論文時期不同 |
| 彙整/F1-max | HEAD 與論文不同 | 見 D10；pooled 版本需自行實作 |
| 消融 | 不可重現 | D13 |
| 預測/分數釋出 | 無 | HEAD 檔案樹 |
| 授權 | 不明確 | D16 |

---

## 4. 評估協議發現（獨立於機制點）
**4.1 TP 定義（碎片化加分、端點相接）** — 以 `window_wise_metrics`（HEAD `evaluate.py`）與 Orion `_overlap_segment`/`_overlap`（sintel-dev/Orion `10b76ac`）的真實函數執行：
| 情境 | repo TP/FP/FN → P/R/F1 | Orion TP/FP/FN → P/R/F1 |
|---|---|---|
| A：10 個真實事件，5 個各被 1 個偵測命中 | 5/0/5 → 1.0/0.5/0.667 | 5/0/5 → 1.0/0.5/0.667 |
| B：同上，每個命中事件被切成 3 個碎片 | 15/0/5 → 1.0/0.75/**0.857** | 5/0/5 → 1.0/0.5/**0.667** |
| C：1 個寬偵測涵蓋全部 10 個事件 | 10/0/0 → 1/1/1 | 10/0/0 → 1/1/1 |
| D：B + 5 個誤報 | 15/5/5 → 0.75/0.75/**0.75** | 5/5/5 → 0.5/0.5/**0.5** |
| ~~E：長度 1 的真實事件 [5,5]，偵測 [5,8]（端點相接）~~ | ~~1/0/0 → 1/1/1~~ | ~~0/1/1 → 0/0/0~~（**錯誤，見下方更正**） |
- 結論：低 α 時門檻交叉產生的碎片會同時抬高 precision 與 recall；ViT4TS 在 α=0.1 的 recall 高達 MSL 0.978、SMAP 0.940、A2 0.980（Table 7/9）是否部分來自此，**UNVERIFIED**（需要偵測區間輸出才能量化）。~~A3/A4 的長度 1 事件在端點相接時 repo 計為命中、Orion 計為漏失。~~

> **更正（v2，2026-10-24，回應 #20 Reviewer 意見）**
> 1. **情境 E 是錯的。** 上表 Orion 欄直接呼叫底層 `_overlap_segment`，沒有先經過正式入口 `contextual_confusion_matrix()` 的 `_pad()`；`_pad()` 會把 inclusive `[s,e]` 轉成 `[s,e+1)`。改用 Orion 公開入口 `contextual_f1_score(..., weighted=False)` 後，`[5,5]` 對 `[5,8]` 在兩邊都是命中（F1 = 1.0）。「端點相接漏判」的結論撤回。
> 2. **情境 B/D 的碎片寫法不精確。** ViT4TS Stage 1 由連續布林遮罩取區間、`anomaly_padding=0`，預測區間互不重疊也不相鄰。所以**單點真實事件**（A3/A4 的 99.6%+）不可能被兩段 Stage-1 預測同時命中，對它們沒有重複計數；這已由合法預測的 toy 驗證（`evidence/e1_toy_table.csv` 的 T6）。重複計數只會發生在**長事件被多段不重疊碎片覆蓋**時（T8/T9：repo 0.857 vs Orion unweighted 0.667），或發生在可能輸出重疊區間的 Stage 2（S1，另列情境）。
> 3. **新增 E1b（已發表表格的整數一致性檢驗；v3 改為窮舉代數整數解）**：用論文 Tables 7–9 的 P/R 與 Orion 事件數，ViT4TS 有 16/33 格、VLM4TS 有 15/33 格**找不到**不含重複計數的整數解，集中在 MSL、SMAP、Tweets、AWS、Art 等長事件資料集；Yahoo A2–A4 全部一致。在每真實區間只計一次的規則下，ViT4TS 的 F1-max 上界比已發表值低：Art 至少 0.102、Tweets 0.060、SMAP 0.042、MSL/AdEx/Traf 0.032、AWS 0.028；A1–A4 為 0。這個推論的前提是：發表值是 pooled、3 位小數、事件數等於 Orion 標籤、轉錄正確。詳見 `evidence/e1_published_pr_integer_consistency.csv`、`evidence/e1_published_f1max_per_truth_bound.csv` 與腳本 `evidence/e1_published_consistency.py`。
> 4. 因此「小窗碎片化是 A3/A4 高 F1 的解釋」降級為 **UNVERIFIED**。E1 的實際風險落在長事件資料集（NAB/NASA），也就是 O1 的 guardrail 資料集。
- 建議：任何新方法對照必須**同時報告 repo 規則與 Orion 規則**，並在同一份偵測輸出上重算 Table 1 的 ViT4TS 列。

**4.2 彙整與 oracle α**：論文 = 資料集層級 pooled F1 對 α 取 max（每個資料集共用一個 α，用標籤選）；HEAD 腳本 = 每訊號用標籤選 α。後者的 oracle 程度更高。

**4.3 max over 3 次隨機 VLM 呼叫**：VLM4TS 的 F1-max 取 3 個 α 各自獨立、取樣溫度預設的 GPT-4o 輸出的最大值；ViT4TS 與 baselines 是確定性。選擇偏誤大小 UNVERIFIED（需要重複呼叫的變異才能量化）。

**4.4 統計力與資料集選擇**：見 §0.3。5 個 NAB 資料集的事件數 6/11/14/30/33；事件加權後的優勢為負。

---

## 5. 逐軸分析
（每軸：缺陷／假設 → 證據 → 論文是否已消融／承認 → 可能受影響資料集 → 單一開關改動 → CPU 最小診斷 → 先行研究風險）

### A1 rendering/normalization
- 缺陷：全域 min-max 含異常點，一個極端尖峰會壓縮其他 window 的正常變化；固定 y-limits 使典型 window 只用畫布的一小部分；線性去趨勢假設對 regime 切換不成立；CLIP 正規化被略過。
- 證據：程式碼（§2.3 A1）。論文**沒有**消融 normalization；A4 的 change-point 標準化暗示作者自己遇到過 regime 問題（程式碼無此步驟）。**HYPOTHESIS**，無 benchmark 內證據。
- 受影響資料集：有極端離群值的序列（NASA、A2？）— HYPOTHESIS。
- 單一開關：把全域 min-max 換成穩健範圍（1–99 百分位截斷，仍為全域，保留跨 window 可比性）。
- CPU 診斷：下載各序列後計算「中央 90% 數值佔畫布高度的比例」；若中位數 >0.5 則此缺陷輕微，放棄。**本次未執行（未下載序列）。**
- 先行研究風險：robust scaling 為標準做法；且屬 preprocessing，審稿人規則下風險高。

### A2 window/temporal scale
- 缺陷：單一固定時間尺度（224/240 點）對次 patch（1 patch ≈ 14–16 點）事件與同 window 多事件失效；「multi-scale」只是空間池化。
- 證據：
  - 論文 App. patch size：window 28 使 ViT4TS A3 0.614→0.906、A4 0.565→0.844；Figure 8；作者列為 future work。
  - Table 4 + Orion 標籤（計算）：A3/A4 事件長度均 =1 占 99.6%/99.8%；有鄰近事件的比例（≤240 點）92%/89%（≤60 點 54%/48%、≤15 點 15%/16%）。
  - 每個 window 含事件比例（計算，[vlm4ts_yahoo_window_density.csv](evidence/vlm4ts_yahoo_window_density.csv)，T 假設為常數）：A3 在 240/60 為 ≥1 事件 70.4%、≥2 事件 39.0%；window=28 降為 14.6% 與 1.0%。A4：64.5%/33.7% → 12.9%/1.0%。A2：33.4%/8.3% → 4.0%/0%。
  - ViT4TS 在 α=0.1 的 recall：A3 0.493、A4 0.461，A2 0.980（Table 9）；Stage 2 不能補救（VLM4TS<ViT4TS 於 A3/A4 全部 6 格）。
- 論文：僅 A3/A4 的 window=28（oracle，事後選擇）；其他 9 個資料集沒有掃描（UNVERIFIED）；Table 3 的 multi-scale 為空間池化。
- 受影響：A3、A4（強）；A1（38% 事件長度 1、中位長度 2；HYPOTHESIS）；A2（已 0.892）。NAB/NASA 事件長 72–816 點，window=28 很可能傷害（HYPOTHESIS）——所以需要**選擇或融合**而非單純縮小。
- 單一開關：把固定 `window_size` 換成 label-free 的 per-series 尺度選擇（或 {28, 56, 112, 224} 的分數融合）；對照組為固定 224、每資料集 oracle 單一 window。
- CPU 診斷（先於任何 GPU）：(a) 標籤層級診斷已完成（上）。(b) CLIP ViT-B/16 在 CPU 上對 A3 的 100 條序列（每尺度約 2.5–5k 張影像）各跑 w∈{224, 28}，同時報告**threshold-free 指標（AUC/VUS-PR）**與 F1-max：若 w=28 的增益已出現在 AUC，則是表徵解析度；若只出現在 F1，則是門檻被密集異常抬高 σ 造成（A6 的 masking，與 A2 的因果需分離）。(c) 終止條件：label-free 選擇器在 A3/A4 選到小 window、在 NAB/NASA 選到大 window 的序列比例 <80%，或選擇後在非 A3/A4 資料集的 F1-max 相對已發表值下降 >0.02。
- 先行研究風險（中）：multi-window/multi-resolution TSAD 與 ACF 週期估計；**VETime（arXiv 2602.16681，Tsinghua/Huawei，2026-02）以 ACF 估計 folding 週期，並以訓練式 1D+2D 融合處理點異常 vs 脈絡異常**——與本點的「同一弱點」重疊，但其解法是訓練式融合（屬 MLLM4TS 類），本點是 training-free 的尺度選擇。

### A3 reference memory
- 缺陷：逐維 median prototype 是壓縮且不是真實 token，會抹平多模態（regime、季節）；memory 含被評分 window。
- 證據：Table 5（上）：all-pairs 相對 default 平均 +0.040（8/9 格上升；max-over-α：NAB +0.060、NASA +0.039、YAHOO +0.041），規模與 Stage 2 對 Stage 1 的平均增益（+0.048，oracle α）相當。作者明說 median 是為了記憶體效率。
- **被否定的假說：污染。** 以 per-position 污染率 ≈ 事件數/訊號 × (平均長度+15)/T 估計（PROVISIONAL）：MSL 0.063、SMAP 0.099、A1 0.046、A2 0.024、A3 0.089、A4 0.080、Art 0.104、AdEx 0.121、AWS 0.100、Traf 0.113、Tweets 0.102，全部遠低於 50%（[vlm4ts_dataset_geometry.csv](evidence/vlm4ts_dataset_geometry.csv) 的 `pos_contam`）。
- 受影響：NAB、NASA（Table 5）；YAHOO α=0.001 反而 −0.018。
- 單一開關：把 memory 建構由逐維 median 換成「保留多模態的緊湊記憶」（每位置 k 個 medoid 或 coreset），同記憶預算下比較；或實作論文的 all-pairs（排除自身）。
- CPU 診斷：先在 NAB 5 個資料集（約 27 萬點）重現 Table 5 的 default vs all-pairs 差距作為**重現閘門**；差距重現不到 50% 則停止。
- 先行研究風險（高）：PatchCore coreset、SPADE/PaDiM kNN、WinCLIP 的 reference association、MuSc 的 mutual scoring。需寫成「median 壓縮誤差」而非貼上現成模組，否則落入審稿人「拼接」規則。

### A4 patch matching/distance
- 缺陷：min over 全部 N 個 prototype（位置無關）可能讓不同垂直帶的 patch 互相匹配（CLIP 位置嵌入只部分編碼位置）；空白 patch 的 prototype 讓大多空白的 patch 得分低。
- 證據：Table 3：cross-patch 優於位置對齊與 row-wise（YAHOO +18.76%/+30.54% 相對）；中間設計（限制在 ±δ 列帶）**未被測試**。**HYPOTHESIS**。
- 單一開關：以 row band ±δ 取代全域 min（`row_wise` 的一般化）。
- CPU 診斷：需 CLIP；先在 YAHOO A2（200 事件）比較 δ∈{0, 2, 14}。
- 先行研究風險（中）：帶位置約束的 patch kNN 已有；增益不確定。

### A5 map aggregation & time alignment
- 缺陷：D3/D4 的論文–程式碼不一致；harmonic 還原為 min-like；邊緣 window 覆蓋不足（21–25% 長度）；尾端線性外插。
- 證據：Table 5 q=50% 在 7/9 格較佳（NAB +0.040、NASA +0.034 at max-α），q=12.5% 無差；Table 3 w/o multi-scale 在 YAHOO 反而較高（0.677 vs 0.671）；融合規則與邊緣從未消融；prompt 的「first segment」提示。
- 單一開關：尺度融合規則（算術→harmonic，即論文宣稱的版本）或 row aggregation 的 q。
- CPU 診斷：標籤層級（已完成）：A3 有 21.6% 的事件在邊緣區（均勻期望 21.4%），A4 20.6%；A2 0%（事件只在 624–896）。其餘需要 CLIP。
- 先行研究風險（低但近似超參數）：審稿人「tuning」風險高。

### A6 thresholding/interval extraction
- 缺陷：Gaussian 門檻的 α 只是名目值；μ、σ 被異常污染（密集異常抬高 σ，masking）；沒有 label-free 的操作點；EWMA span 與 T 成比例（1% T）。
- 證據：最佳 α 在資料集間分散（0.1:3、0.01:4、0.001:4）；A1/A3/A4 偏好 0.1；per-dataset oracle α 比最佳單一 α 高 +0.050/+0.052；median/MAD 與 sliding 選項已實作但關閉（`model_utils.py:259-261`）。
- 單一開關：門檻統計量改為 median/MAD（既有旗標）。
- CPU 診斷：同 A2 的 threshold-free 對照；若 AUC 已高而 F1 低，則門檻是瓶頸。**固定 α 的比較可直接對 Tables 13–15。**
- 先行研究風險（高）：SPOT/EVT、conformal thresholding；且 F1-max 協議下無法超過 oracle，只能在固定或 label-free 協議下比較。

### A7 Stage-2 VLM verification
- 缺陷：整條序列單圖（A3/A4 的單點事件在 1200 px 下寬 0.7 px、A2 1.9 px，其餘資料集 ≥8 px，見 `mean_event_px_at_1200`，PROVISIONAL）；邊界要由 tick 目視估計；信心過濾未實作；無重複呼叫；Stage-1 空集合時 HEAD 不呼叫 VLM。
- 證據：§1.4（9/33 格較差，集中於 A3/A4）；α=0.001 recall +0.208 / α=0.1 precision +0.171 的行為；Tables 10–11 VLM 間差異 ±20%（單次執行）；Table 3 w/o ViT4TS 在 YAHOO 崩到 0.292。
- 論文：未做 add-only / delete-only 消融、未做重複呼叫變異。
- 單一開關：為每個 candidate 額外附一張局部放大圖（開/關）；或單獨的診斷開關「禁止 VLM 新增區間」。
- CPU 診斷：VLM 需付費 API，**本審計未執行**。可先做零成本推論：A3/A4/A2 的事件在 1200 px 下為次像素（已算）。
- 先行研究風險（中）：TAMA（rolling-window VLM）、visual prompting/zoom-in；訓練式 VisAnomReasoner（2605.30344）、AnomSeer（2602.08868）屬 MLLM4TS 類，與 training-free 驗證不同。

### A8 cost/efficiency
- 缺陷：編碼兩次、median 重算 O(L²)。純工程，輸出可保持完全相同（可用 bitwise 比對驗證）。不是研究點。

### A9 streaming/online/causal
- 原任務就是 offline；不列為候選。

### A10 multivariate / cross-channel
- 專案歷史已有四次 multichannel 嘗試停止（G0、dual-stage、#13、#16），**不再提出**。僅記錄事實：論文延伸只在 MSL 初探，repo 無程式碼。

### A11 backbone/feature choice
- 缺陷：最後一層 patch token（CLIP 最後一層的局部性已知較差）；OpenAI vs LAION、feature layer、CLIP 正規化皆未消融。
- 證據：Figure 4 顯示骨幹影響大（B/32 在 NAB −14.89%）；其餘 HYPOTHESIS（來自影像 AD 文獻，非本 benchmark）。
- 單一開關：以 hook 取中間層（例如第 8 層）token。
- CPU 診斷：ViT-B/16 在 CPU 可行；先在 NAB Art + AdEx（小）比較層 {8, 12} 的 per-α F1。
- 先行研究風險（高）：WinCLIP、AnomalyCLIP、MuSc 皆使用中間層。

---

## 6. 排名（依 (a) 證據、(b) 對已發表數字的單一開關可測性、(c) 與 MLLM4TS 式訓練融合的低重疊）
| 排名 | ID | 軸 | (a) | (b) | (c) | 主要風險 |
|---|---|---|---|---|---|---|
| 1 | C01 | A2 | 強：論文自己的 oracle +0.29/+0.28 + 標籤幾何 | 強：`window_size`；Table 1 與 App. 皆有已發表數字 | 低重疊（training-free）；VETime 以訓練式融合處理同一弱點 | window=28 只有 A3/A4 的證據；若被視為 tuning 須對照「每資料集 oracle 單一 window」 |
| 2 | C02 | A3 | 強：Table 5 all-pairs 8/9 格上升 | 強：Table 5 有 default 與 all-pairs 兩列 | 無重疊 | PatchCore 家族；all-pairs 程式碼未釋出需自行實作 |
| 3 | C03 | A7 | 中：A3/A4 的 Stage 2 退步；α 相依的 P/R 行為 | 中：可對 Tables 1、7–9；需付費 API | 低重疊 | 需要預算；重複呼叫變異未知；TAMA/zoom 先行 |
| 4 | C04 | A5 | 中：Table 5 q=50% 7/9 格上升；論文–程式碼不一致 | 強：旋鈕為單一參數 | 無重疊 | 近似超參數（tuning） |
| 5 | C05 | A6 | 中：最佳 α 分散；oracle α +0.05 | 中：需改為固定/label-free 協議才可比 | 無重疊 | SPOT/EVT/conformal 先行；與審稿人「tuning」規則衝突 |
| 6 | C06 | A11 | 弱：無 benchmark 內證據 | 強 | 無重疊 | 影像 AD 先行 |
| 7 | C07 | A4 | 弱 | 中 | 無重疊 | 增益不確定 |
| 8 | C08 | A1 | 弱：HYPOTHESIS | 強 | 無重疊 | preprocessing，審稿人規則下風險高 |
| 9 | C09 | A8 | — | — | — | 純工程 |
| 10 | C10 | A9 | — | — | — | 非原任務缺陷 |
| 11 | C11 | A10 | — | — | — | 專案歷史已停止，不再提出 |

- **建議的下一步（無 GPU）**：C01 的 (b) 與 C02 的重現閘門都只需要 CLIP ViT-B/16 在 CPU 上對小資料集推論，總量級為數分鐘到數十分鐘；但這超出本審計的規則（無模型推論），請 lead 決定。
- 規則一致性：問題先行——C01 的問題（密集/次 patch 事件）是論文自己承認並已用 oracle 設定量化的；C02 的問題（median 壓縮）是論文自己的 Table 5。兩者都不是「先選演算法再找實驗」。若 C01 的 label-free 選擇器失敗，結果照實保留（不得事後延伸視窗、重複調參或換指標來搶救）。

---

## 7. CPU 診斷結果（無模型推論）
### 7.1 論文表格一致性
- Table 1 vs max over α of Tables 13–15：132 格，0 不一致。
- F1 = 2PR/(P+R)（Tables 7–9 → 13–15）：66 格，64 格在 0.001 內，2 格為 Table 7 Tweets 筆誤。檔案：[vlm4ts_paper_f1_per_alpha_parsed.csv](evidence/vlm4ts_paper_f1_per_alpha_parsed.csv)、[vlm4ts_paper_precision_recall_parsed.csv](evidence/vlm4ts_paper_precision_recall_parsed.csv)。
### 7.2 Yahoo 事件幾何與 window 事件密度
檔案：[vlm4ts_yahoo_event_geometry.csv](evidence/vlm4ts_yahoo_event_geometry.csv)、[vlm4ts_yahoo_window_density.csv](evidence/vlm4ts_yahoo_window_density.csv)；腳本：[vlm4ts_label_diagnostics.py](evidence/vlm4ts_label_diagnostics.py)（輸入為 Orion 的 `datasets.csv`、`anomalies.csv` 兩個小文字檔）。
| 資料集 | w/stride | 含 ≥1 事件的 window | 含 ≥2 事件的 window |
|---|---|---|---|
| A3 | 240/60 | 70.4% | 39.0% |
| A3 | 28/7 | 14.6% | 1.0% |
| A4 | 240/60 | 64.5% | 33.7% |
| A4 | 28/7 | 12.9% | 1.0% |
| A2 | 240/60 | 33.4% | 8.3% |
| A2 | 28/7 | 4.0% | 0% |
（A2/A3/A4 的 T 假設為 1421/1680/1680；A1 因長度不一未計。）
### 7.3 資料集幾何
見 [vlm4ts_dataset_geometry.csv](evidence/vlm4ts_dataset_geometry.csv)：平均序列長度、EWMA span（1% T）與延遲、邊緣區比例（前後 180 點占比：Yahoo 21–25%、AdEx 22.6%、其餘 2–16%）、事件在 1200 px 圖上的像素寬度、per-position 污染率。

---

## 8. 未驗證與範圍縮減（deviations）
1. 沒有下載任何序列本體；序列長度 = Table 4 總點數 ÷ Orion 訊號數（PROVISIONAL），Yahoo A2–A4 假設等長；A1 與 NASA/NAB 的長度為平均值。
2. 沒有執行任何 CLIP/VLM 推論，所有「CPU 診斷」中需要模型的項目都只是提案（C01–C07 的 (b)）。
3. 論文以 alphaXiv 文字抽取讀取，**圖（Figure 4、5、8）只讀到說明文字**，圖中數值未讀取。
4. 未讀 AAAI 正式出版版；與 arXiv v2 的差異 UNVERIFIED。
5. 先行研究只做了一次 alphaXiv `discover_papers` 與四篇報告摘要（MLLM4TS 2510.07513、VETime 2602.16681、VisAnomReasoner 2605.30344、AnomSeer 2602.08868）；**沒有做系統性的文獻檢索**，各候選的 prior-art 風險為「技術家族名 + 已知實例」，不代表窮盡。MLLM4TS 內容取自 alphaXiv 自動報告而非全文。
6. 開了一次網路允許（Orion S3 bucket）只為了讀兩個小文字檔（`datasets.csv` 14 KB、`anomalies.csv` 41 KB）。
7. 論文時期程式碼只讀了 0be0fc5 的檔案；初版 bb65ebfe 只比對了檔案清單。

## 9. 檔案
- `vlm4ts_optimization_points.csv`：候選點（本檔 §6 的完整欄位版）。
- [vlm4ts_dataset_geometry.csv](evidence/vlm4ts_dataset_geometry.csv)、[vlm4ts_yahoo_window_density.csv](evidence/vlm4ts_yahoo_window_density.csv)、[vlm4ts_yahoo_event_geometry.csv](evidence/vlm4ts_yahoo_event_geometry.csv)、[vlm4ts_paper_f1_per_alpha_parsed.csv](evidence/vlm4ts_paper_f1_per_alpha_parsed.csv)、[vlm4ts_paper_precision_recall_parsed.csv](evidence/vlm4ts_paper_precision_recall_parsed.csv)、[vlm4ts_label_diagnostics.py](evidence/vlm4ts_label_diagnostics.py)


## 附註（2026-11-04）

- §2.4 **D4**（論文寫 q-th quantile，程式碼是最大 25% 列的平均）：程式碼側已再核對（`model_utils.py` L266–291）。後續 E-CTX 沿用了論文說法，以下四分位數實作 `fused_time`，見勘誤 E-a。
- §2.4 **D5**（penultimate）：程式碼側已以 open_clip v3.2.0 tag（6f93905）逐行核對，A0 是最後一個 block 經 `ln_post`、未投影的 patch token；論文用語的語意仍為 UNVERIFIED。見勘誤 E-b：`research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。
