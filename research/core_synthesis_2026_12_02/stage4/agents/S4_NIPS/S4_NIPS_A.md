# Stage 4 文獻代理 S4_NIPS_A：檢索、視覺引導與路由先例

核查日期：2026-12-07  
交付範圍：RAMSAD、ViRe、RR-MoA；TSAD 檢索／meta-learning 選模先例  
判級：【事實】來源直接支持；【推論】依來源與本研究結果推導；【假說】待實驗驗證。

## 0. 結論摘要

- 【事實】三篇都能在 NeurIPS 2026 官方虛擬議程核實：RAMSAD、ViRe、RR-MoA 均有官方 poster 頁面。相應 arXiv 編號分別為 [2610.20243](https://arxiv.org/abs/2610.20243)、[2609.34652](https://arxiv.org/abs/2609.34652)、[2609.39445](https://arxiv.org/abs/2609.39445)。官方頁面：[RAMSAD](https://neurips.cc/virtual/2026/loc/sydney/poster/151927)、[ViRe](https://neurips.cc/virtual/2026/loc/sydney/poster/153559)、[RR-MoA](https://neurips.cc/virtual/2026/loc/sydney/poster/151748)。
- 【事實】最直接對照 E21 的是 **RAMSAD**：它不是從單一測試序列的 label-free 分數猜 k3 或 x30，而是拿測試序列去查詢一個由歷史序列、已標註 detector 成績構成的知識庫，再遷移相似鄰居的 detector 效能。其選擇器本身不訓練，但前提是知識庫每條歷史序列都已有候選偵測器的標籤化效能表。[論文](https://arxiv.org/html/2610.20243v2)
- 【事實】**ViRe 並非異常偵測**：它用凍結 CLIP 將醫療波形圖編成一個全域視覺 Query，Query 以 cross-attention 從同一筆輸入的數值時間／通道 token 選取證據，再以疾病／診斷類別標籤訓練分類器。它不是檢索歷史序列，也不是把兩個異常分數融合。[論文](https://arxiv.org/html/2609.34652v1)
- 【事實】**RR-MoA 不是 label-free detector selector**：它用未經 encoder instance-normalization 的原始輸入訓練 router，去挑選預測 adapter 專家；訓練目標是 forecasting/imputation 的數值誤差，不是異常偵測效能。[論文](https://arxiv.org/html/2609.39445v1)
- 【推論】因此兩篇監督式方法不能推翻 E21 的結論「本輪 RR 統計量無法預測要用哪個近鄰統計量」；它們只提示：若允許歷史標註或任務訓練訊號，問題可改寫成歷史效能遷移或學習式路由，而不是尋找更好的單一 label-free RR 門檻。E21 的正式結果是 DEV-A 最佳政策退化為固定 PCW-x30、RR 預測效能優劣的 AUROC 為 DEV-A .463、DEV-B .590，組級 Spearman 為 −.130、.001。[Stage 4 §8.8](../../STAGE4_REPORT.md)；[E21 日誌](../S4_MAIN/MAIN_LOG.md)

## 1. 核查方式與狀態

| 論文 | 存在／NeurIPS 2026 核查 | 作者 | 程式碼 |
|---|---|---|---|
| RAMSAD | 【事實】arXiv:2610.20243；NeurIPS 官方 poster 頁列入 2026 議程。OpenReview 論壇連結本次未核實；官方議程足以核實收錄。 | Christos Panourgias、Roberto Stanzione、Adrien Petralia、Themis Palpanas、Paul Boniol | 【事實】[官方 GitHub](https://github.com/Hendrix8/RAMSAD)，MIT。 |
| ViRe | 【事實】arXiv:2609.34652；NeurIPS 官方 poster 頁列入 2026 議程。作者 repo 列有 [OpenReview forum ID](https://openreview.net/forum?id=KUlrtLsdT8)，但本次直接讀取遇到驗證頁，未獨立核實 forum 內容；收錄由官方 NeurIPS 頁核實。 | Guoqi Yu、Juncheng Wang、Shujun Wang（arXiv 與 repo 列三位；NeurIPS 頁面將末位顯示成「Emma, Shujun Wang」，疑似個人資料顯示差異，不據此多列一位作者）。 | 【事實】[官方 GitHub](https://github.com/Levi-Ackman/ViRe)，MIT；含訓練腳本、視覺化程式、訓練 log 與預先計算的 CLIP features。 |
| RR-MoA | 【事實】arXiv:2609.39445；NeurIPS 官方 poster 頁列入 2026 議程。OpenReview 論壇連結本次未核實。 | Hung Phan、Thuy T. Nguyen、Minh Ngoc Dinh、Nhat-Quang Tran | 【事實】論文稱程式碼置於 supplementary material；本次未找到可公開核實的 GitHub／程式碼 URL，故**公開程式碼連結無法核實**。 |

來源：[RAMSAD arXiv](https://arxiv.org/abs/2610.20243)、[RAMSAD NeurIPS](https://neurips.cc/virtual/2026/loc/sydney/poster/151927)、[RAMSAD GitHub](https://github.com/Hendrix8/RAMSAD)；[ViRe arXiv](https://arxiv.org/abs/2609.34652)、[ViRe NeurIPS](https://neurips.cc/virtual/2026/loc/sydney/poster/153559)、[ViRe OpenReview](https://openreview.net/forum?id=KUlrtLsdT8)、[ViRe GitHub](https://github.com/Levi-Ackman/ViRe)；[RR-MoA arXiv](https://arxiv.org/abs/2609.39445)、[RR-MoA NeurIPS](https://neurips.cc/virtual/2026/loc/sydney/poster/151748)。

---

## 2. RAMSAD：Retrieval Over Training

### 問題、方法與資料需求

- 【事實】問題是：異質時間序列沒有通用最佳 TSAD detector，如何對新序列選出較可能有效的 detector／detector 子集，同時避免訓練傳統 meta-selector、或每次跑完整 detector ensemble。方法名稱在論文中展開為 Retrieval-Augmented Model Selection for Anomaly Detection，正式論文標題是 *Retrieval Over Training: Similarity search-based Model Selection for Time Series Anomaly Detection*。[arXiv HTML §1–2](https://arxiv.org/html/2610.20243v2)
- 【事實】實作流程如下：  
  1. 將歷史序列切成固定長片段，主要實作片段長為 `min(series_length, 8192)`，用凍結 TSFM（實作範例為 Chronos-2）取得片段 embedding。  
  2. 新序列同樣切段並編碼；每個 query 段檢索相似的歷史片段。  
  3. 把片段鄰居聚合回歷史序列：對候選歷史序列計算被命中片段的平均距離 `base`，並計算它在多少 query 段出現的頻率 `freq`；依 `base / max(ε, freq)` 排序，取最相近的歷史序列。  
  4. 查詢這些歷史序列的「序列 × detector」效能矩陣，對每個 detector 平均鄰居效能，取平均最高者；若選多個則取前 N 名。  
   論文預設最終取 `k=6` 個歷史序列；評估時 VUS-PR 是主要效能值。[arXiv HTML §3、附錄 B](https://arxiv.org/html/2610.20243v2)；[GitHub README](https://github.com/Hendrix8/RAMSAD)
- 【事實】選擇器不是「完全無標註」：知識庫需要每條歷史序列的標籤，並要先對每條序列計算候選 detector 的效能（論文用 detector VUS-PR 矩陣）。推論時 query 不需要標籤，也不需 query dataset description。這些標籤是透過歷史資料上的 detector 分數與異常標籤計算而來。[arXiv HTML §1、§3.1](https://arxiv.org/html/2610.20243v2)
- 【事實】可選的 semantic alignment 另以 TSFM 段 embedding 與來源資料集文字描述做對比式投影訓練：描述彼此 cosine similarity ≥ .95 者設為多正樣本，同一序列配對遮罩；使用時只需 time-series projection head。它不使用 detector 身分或效能標籤，因此不是訓練 selector，但確實是額外訓練的 embedding alignment 模組。[arXiv HTML §3.2、附錄 B.2](https://arxiv.org/html/2610.20243v2)
- 【事實】知識庫規模／研究設定：TSB-AD 870 條單變量序列、9 個 domain；ID 使用 619 條訓練序列作知識庫（3,264 個片段），251 條測試序列作 query（1,383 個片段）；OOD 為 leave-one-domain-out，目標 domain 從知識庫與 alignment 訓練資料一併排除。候選池 32 個 detector，和 25 種自動化 TSAD 方案比較。[arXiv HTML §4、附錄 D](https://arxiv.org/html/2610.20243v2)；[官方 poster](https://neurips.cc/virtual/2026/loc/sydney/poster/151927)

### 評估與增益

- 【事實】指標為 VUS-PR。ID：RAMSAD 單 detector 平均 .74，優於最佳訓練式 selector SATZilla .69；平均 rank 6.97 vs 8.90。OOD：RAMSAD 單 detector .59，SATZilla .50；相對 ID 下跌 .16，其他 selector 約下跌 .19–.20。RAMSAD 單 detector 的 OOD rank 與全 detector ensemble OE、UADB 未顯著不同。[arXiv HTML §4](https://arxiv.org/html/2610.20243v2)
- 【事實】取 top-10 detectors 作 ensemble，ID VUS-PR 約 .77；OOD 高於全 32 detector 的 OE 約 2%，並快 4.7 倍，且與 oracle 無顯著差異。這是「只跑一小部分 detector、但仍利用歷史表現知識」的計算效益主張，不是單 detector OOD .59 優於 full ensemble。[arXiv HTML §4](https://arxiv.org/html/2610.20243v2)；[官方 repo README](https://github.com/Hendrix8/RAMSAD)
- 【事實】以 frozen Chronos-2 做普通 TSFM embedding 時，ID/OOD 約 .75/.59；原始距離中最強 DTW 約 .69/.44。語意 alignment 對 ID 大致持平、對 OOD 有益。知識庫縮至 10% 時仍在 OOD 勝過 SATZilla；ID 約需 80% 才勝過 SATZilla（20% 起約持平）。這表示效果不是不需資料，而是這個 benchmark 的檢索空間與來源覆蓋在其實驗條件下有效。[arXiv HTML §4、附錄 C/E](https://arxiv.org/html/2610.20243v2)；[repo](https://github.com/Hendrix8/RAMSAD)

### 成功前提、新穎處與本研究關係

- 【事實】RAMSAD 的必要前提是歷史序列有可用標籤、每個候選 detector 在歷史序列上有已計算的成績表，且 query 的 embedding 鄰居在 detector 效能 profile 上具有可遷移性。query 本身無須標籤；選擇器不需再訓練。[論文 §1、§3.1](https://arxiv.org/html/2610.20243v2)
- 【推論】RAMSAD 相對先例的主要差異不是「第一次做 meta-selection」或「第一次用相似性」；而是將時間序列切片，以 TSFM embedding 建檢索空間，再做 segment-to-series 頻率／距離聚合，並把鄰居的 detector 成績轉成序列層級推薦；可選的文字 alignment 專門補 OOD 的語意脈絡。[論文 §2–3](https://arxiv.org/html/2610.20243v2)；[先例整理 §4](#4-tsad-選模與檢索先例)
- 【推論】RAMSAD **可能繞開 E21 的 RR 訊號失敗**，因為它不用 RR 作 query 特徵：它讓測試序列向歷史序列借用經標註的效能 profile。但這是換成監督式歷史遷移，並沒有證明 E21 的 label-free 序列內統計存在可辨識訊號；也可能因資料源／異常機制不相似或異常型態效能排序不一致而失效。Stage 4 的效能受資料族群強烈影響，因此 embedding 相似度能否轉移 `raw/PCW × k3/x30` 的排序需要直接測。[Stage 4 §0、§8.8–9](../../STAGE4_REPORT.md)；[RAMSAD 論文](https://arxiv.org/html/2610.20243v2)
- 【事實】可做但不能稱作獨立確認：DEV-A 可構成帶標註效能知識庫（E20 有 289 條／222 組、四個臂的效能）；DEV-B 可當 query 集，但 Stage 4 已明示 DEV-A／DEV-B 都是歷史曝光資料，DEV-B 另有 4 組進入過選模。即使 query 時不讀 DEV-B 標籤，該結果仍只能是已曝光資料上的探索性重現，不可當新外部驗證。[Stage 4 §0、§2、§8.8](../../STAGE4_REPORT.md)；[E20/E21 日誌](../S4_MAIN/MAIN_LOG.md)

### 最小可行實驗（設計，不執行）

- 【假說】做一個 RAMSAD-lite 選擇器，只在已固定的四個 arm `RAW-k3 / RAW-x30 / PCW-k3 / PCW-x30` 間選擇。知識庫以歷史來源組為單位，為每組記錄各 arm 的 VUS-PR（用標籤計算）；query embedding 僅由原始序列或 frozen TSFM 產生，禁止以 query 標籤、query detector 效能或同來源近重複序列選鄰居。
- 【假說】先用 DEV-A 作知識庫、DEV-B 作一次性 query pilot；方法／`k`／距離函數在看 DEV-B 指標前鎖定（可用論文預設 k=6）。DEV-B 不足以當確認集，後續需要未曝光且來源組互斥的新 cohort。正式確認時，知識庫需在評估前已標註並凍結，query 標籤封存到選擇結果鎖定後才解封。
- 【假說】最小對照：固定 PCW-x30（DEV-A 全體最佳固定臂）、E21 RR、RAMSAD-lite；另報逐序列 oracle 只作上界。主要結果為 group-weighted VUS-PR 差及 group-bootstrap CI，並報對 fixed PCW-x30 的 regret／oracle-gap 回收率；不可只報 query 上選到的臂比例。
- 【假說】運算：若用凍結 Chronos-2，對 KB 與 query 各序列做一次分段 embedding；實際 encode 數為 `Σ_i ceil(T_i/8192)` 個片段，應直接從 manifest 計數，不能從目前輸出的總長度猜值。若先用 Stage 4 已有 CLIP token cache 做池化向量，額外視覺 encode 可為 0，但這是 RAMSAD 檢索機制的適配、不是論文 Chronos-2 複現。效能矩陣能沿用 E20/E21 已算輸出，不需在「建選擇器」時重跑 detector；正式新 cohort 則至少需為知識庫評估四臂。
- 【推論】這個試驗與 E21 的區別是：E21 用每條序列內部一個 x30/k3 分數比（以開發標註校準 τ）做 label-free routing；RAMSAD 以序列間近鄰及其標註效能表做 supervised transfer。兩者即使都叫 retrieval／routing，也不是同一訊號來源。

---

## 3. ViRe：Vision-Informed Retrieval

### 問題、方法與任務性質

- 【事實】ViRe 研究醫療時間序列（MedTS）的**監督式疾病／診斷分類**，不是 TSAD。樣本是多通道 EEG 或 ECG，模型輸出診斷類別；資料依受試者切 train/validation/test，同一 subject 不跨 split。[論文 §1、§3.1、§4.1](https://arxiv.org/html/2609.34652v1)
- 【事實】具體機制：  
  1. 數值分支將多變量訊號沿時間軸切成不重疊片段 token；另沿 channel 軸為每個 channel 的完整 trajectory 建 token，分別經 Transformer encoder。  
  2. 同一筆訊號以 deterministic visualization operator 繪成 waveform image，送進凍結 CLIP vision encoder，得到一個全域視覺 embedding；再由可訓練線性層投到數值 latent dimension。  
  3. 這個全域 embedding 作共享 Query Q；時間與 channel token 分別作 Keys/Values，跑兩個 cross-attention。把兩個 summary 相加後接線性分類頭輸出 logits。故視覺表徵負責「選取數值證據」，最後分類表徵仍來自數值 token。  
   它不是把 CLIP patch tokens 與 TSAD patch tokens 做同序列 kNN，也沒有外部歷史序列庫。[論文 §3.2](https://arxiv.org/html/2609.34652v1)
- 【事實】凍結的是 CLIP encoder；時間／通道 embedding、兩個 numerical Transformer、Query 投影、cross-attention 與分類頭仍需有標籤地訓練。損失為分類 cross-entropy；訓練 augmentation 要同步施加於原始訊號與 waveform rendering。CLIP feature 可先算好並 cache，但推論若不讀 cache，也需執行 rendering 與 CLIP。[論文 §3.2、附錄 D/F](https://arxiv.org/html/2609.34652v1)；[repo README](https://github.com/Levi-Ackman/ViRe)

### 資料與報告增益

- 【事實】六個 subject-independent benchmark：EEG 的 APAVA、ADFTD、TDBrain；ECG 的 PTB、PTB-XL、MIMIC。每個 benchmark 的樣本數為 5,967、69,752、6,240、64,356、191,400、204,370；對應 subjects 約 23、88、72、198、17,596、20,437（依論文 Table 1）。比較十個分類 baseline，含 Medformer；報 Accuracy、Precision、Recall、F1、AUROC、AUPRC，早停看 validation macro-F1，五個 seed，表中的 per-dataset Avg 是六個 metric 的算術平均。[論文 §4.1–4.2](https://arxiv.org/html/2609.34652v1)
- 【事實】ViRe 的整體 Avg 為 82.90，Medformer 77.90，作者報告相對提升 6.42%；五個 benchmark 排名第一，PTB-XL 排第二（比最佳 PatchTST 低 .43 個百分點）。此數字是分類指標彙整，不是 VUS-PR 或異常偵測提升。[論文 Table 2、§4.2](https://arxiv.org/html/2609.34652v1)
- 【事實】在四個資料集的 query ablation，Vision Query 平均增益 7.72%；zero query 1.92%、Gaussian query .76%。Vision cross-attention 的增益高於簡單 Add 4.05% 與 Concat 3.02%。這些比較支持「有內容的視覺 Query 經 cross-attention 選數值 token」在其**監督式分類設定**有效，不足以推出在無監督 anomaly ranking 上會有效。[論文 §4.3，Tables 3–5](https://arxiv.org/html/2609.34652v1)
- 【事實】repo 使用凍結 `convnext_large_d` OpenCLIP；六資料集 CLIP features 已提供下載（約 1.4 GB），所以重訓數值模型可不重算視覺分支；重新產 feature 時則需每筆樣本 render+encode。[ViRe repo](https://github.com/Levi-Ackman/ViRe)

### 成功條件與對 Stage 2–3／E21 的解讀

- 【推論】ViRe 的成效依賴至少三個條件：有足夠帶診斷類別的訓練 subjects；波形圖的視覺形態與預測類別相關；學到的 Query—數值 token attention 能根據類別損失把重要區域挑出來。凍結 CLIP 本身不代表整個方法 zero-shot 或無標註。[論文 §3–4](https://arxiv.org/html/2609.34652v1)
- 【推論】它和 Stage 2–3 的數值／視覺分數融合失敗有關但不矛盾。ViRe 沒有獨立視覺異常分數與數值異常分數再做 late fusion；視覺特徵只做 query，直接在同一個有標籤的分類目標下學習對數值 token 的選擇。Stage 2–3 的失敗是 anomaly score 融合；E21 是選擇單一近鄰聚合規則；任務 loss、決策層級和監督訊號都不同。[ViRe §3–4](https://arxiv.org/html/2609.34652v1)；[Stage 4 §8.3、§8.8](../../STAGE4_REPORT.md)
- 【推論】ViRe 不能直接解釋 E21 為何沒有可辨識的 RR 訊號：ViRe 的 Query 透過 cross-entropy 學出；E21 的 RR 是從已生成的無監督 anomaly scores 計算單一比例，再用 DEV-A 標籤挑門檻。若願意用異常標籤訓練 cross-attention，問題已從 label-free TSAD 改成監督式異常定位／分類。

### 最小可行實驗（設計，不執行）

- 【假說】若研究目標仍是 label-free 偵測，**不建議直接把 ViRe 當作 E21 修補方案**。若要檢驗 vision-query 機制，最小嚴謹版本應另定為「監督式異常定位」研究：用 DEV-A 的 per-window anomaly labels 訓練一個 waveform-CLIP global query + 數值 patch K/V cross-attention scorer；按來源 group 訓練／驗證／測試分割，先鎖定模型，再在未曝光新資料評估。
- 【假說】主要比較：數值-only scorer、凍結 CLIP embedding 直接分數／簡單 score fusion、ViRe-style cross-attention query。報 VUS-PR、AUC-PR 及事件級召回；在完全不把測試 anomaly labels 傳進 query/scorer 的條件下評估。這能分辨收益是視覺特徵本身、late fusion，還是 query-mediated token selection。
- 【假說】資料至少需要有逐點或逐窗異常標註、來源互斥的 train/validation/test cohort，且每類異常要有足夠的訓練事件；目前 DEV-A/DEV-B 已曝光，不適合作為新確認。若用現有 cached ViT patch tokens 做弱化版，可免額外 CLIP encode，但未必重現 ViRe 的全域 CLIP embedding；忠實版則每一個與標籤對齊的波形樣本／視窗都要 render、CLIP encode 一次，數量依所定視窗化協定從資料 manifest 計算。
- 【推論】這個實驗回答的是「有標註時，視覺形態能否學會挑數值證據」，而非「無標註時能否預測應用 PCW-k3 或 PCW-x30」。不應把前者的陽性結果寫成解決 E21。

---

## 4. RR-MoA：Raw-Routed Mixture of Adapters

### 問題、方法與訓練需求

- 【事實】論文研究預訓練時間序列 foundation model 上的 forecasting adapter。一般 MoE router 讀取 encoder hidden states；若 backbone 在 encoder 前做 instance normalization／RevIN，窗口 mean、scale 等可能區分 regime 的統計量被剝除，router 因而只偏好一個 expert，發生 normalization-induced routing collapse。[論文 §1–3](https://arxiv.org/html/2609.39445v1)
- 【事實】RR-MoA 用兩條輸入路徑：凍結 TSFM 產生 hidden states，五個拓樸不同的 adapter experts（mean pooling、last token、max pooling、attention pooling、Conv1d pooling）讀取 hidden states；另一條小型 Conv1d+pooling+linear gate 直接讀 encoder normalization **之前**的輸入，輸出每個 expert logit。取 Top-2 experts，對 logits 做 restricted softmax，再加權合成預測。論文的 gate 約 853 個參數。[論文 §3、Algorithm 1](https://arxiv.org/html/2609.39445v1)
- 【事實】它需要用數值預測目標訓練 router 與 adapters：主要 input window 長度 512、預測 horizon 96（亦測 192/336/720），MSE loss；imputation 也以數值重建為目標。這不是使用異常標籤，但也不是訓練-free 或 query-time label-free 的 selector，而是標準 supervised forecasting/regression 訓練。[論文 §3–4、附錄 A](https://arxiv.org/html/2609.39445v1)
- 【事實】主要 benchmark 為 ETTh1/h2、ETTm1/m2、Weather、Electricity，另有 Traffic 低 signal-ratio 對照；使用 MOMENT-small 為主，並比較其他 TSFM backbone。評估是 forecast/imputation MSE，而非 VUS-PR、AUC-PR 或 anomaly event 指標。資料依時間先後切分。[論文 §4](https://arxiv.org/html/2609.39445v1)

### 報告增益與有效條件

- 【事實】論文報告在 6 個主要資料集、三種 freeze level、三個 seed 的 54/54 比較中，RR-MoA 勝過同 expert pool 中最佳固定 adapter；固定 backbone 的效果相對最佳固定 adapter 改善 26–79% MSE。和 full fine-tuning 比，凍結 RR-MoA 報告 12–79% MSE 優勢。這些數字屬 forecasting/imputation，不是 TSAD 效能。[論文 §4.2](https://arxiv.org/html/2609.39445v1)；[NeurIPS poster](https://neurips.cc/virtual/2026/loc/sydney/poster/151748)
- 【事實】paper 的機制前提是：被 normalization 移除的 mean／scale 對「哪種 adapter 預測較好」有訊息。其 signal-ratio 是依原始資料統計量估出的 dataset-level collapse vulnerability 指標；作者報告它與 collapse risk 有強負相關（Spearman ρ 約 −.88），並在 low-ratio Traffic 對照中不預期有增益。[論文 abstract、§3–4](https://arxiv.org/html/2609.39445v1)；[NeurIPS poster](https://neurips.cc/virtual/2026/loc/sydney/poster/151748)

### 對 E21 與本研究的意義

- 【推論】RR-MoA 提供的是「若路由所需統計被一個上游 normalizer 抹掉，就給 router 一條未正規化輸入路徑」的機制先例。PCW 確實改變 CLIP token 幾何，但 E21 的失敗不是已證明 raw sequence 受 normalization 消去；它是特定 RR（最可疑窗 x30/k3 相對全序列中位數）未能預測 PCW-k3 與 PCW-x30 的序列級效能差，且固定 PCW-x30 已接近／達到可用上界。[Stage 4 §8.8](../../STAGE4_REPORT.md)；[RR-MoA §3](https://arxiv.org/html/2609.39445v1)
- 【推論】要把 RR-MoA 思路搬到本研究，必須把目標改成「以歷史異常標籤訓練 router，依原始序列統計或 raw waveform features 預測哪個 detector arm 較好」。這是有監督的 per-series model selection，不是 E21 的 label-free RR。每個訓練序列的「最佳 arm」要由該序列標註與 arm score 推出，且小樣本／source leakage 會造成嚴重 selector overfit。
- 【推論】和 Stage 2–3 late fusion 不同，RR-MoA 學的是在預測損失下選 adapter 的 gate，不是把兩條各自產生的 anomaly scores 相加；但它也不能直接解決視覺分支與數值分支在無監督 anomaly score 上的融合失敗。[Stage 4 §8.3](../../STAGE4_REPORT.md)；[RR-MoA §3–4](https://arxiv.org/html/2609.39445v1)

### 最小可行實驗（設計，不執行）

- 【假說】作為機制適配而非論文複現：以四個已凍結臂的序列級 VUS-PR 建訓練 target，訓練一個低容量、正則化的 raw-feature gate，輸出四臂權重或選一臂；router 輸入限定為 label-free 的原始 waveform 統計／全域 embedding，不讓它讀 query anomaly labels 或當前 arm 的標籤計分。先在 DEV-A group-wise nested CV 做探索；DEV-B 僅為已曝光 pilot，不宣稱確認。
- 【假說】必須與固定 PCW-x30、E21 RR、RAMSAD-lite 同表比較；另以固定抽樣後的 group bootstrap 報 selector−fixed 差、oracle gap 回收比例及各族群傷害上界。門檻與是否能進外部資料應事先鎖定；若要確認，另取得新的來源組互斥 cohort。
- 【假說】可先用已 cache 的 CLIP/ViT token 與 raw summary，額外 backbone encode 可為 0；但 gate 仍需訓練，且輸出分數需用相同資料契約計算。若照搬原 RR-MoA 的 Conv1d gate，則每條序列需要餵原始窗口特徵，訓練成本很低，真正瓶頸是帶標註獨立來源組數，而非 FLOPs。

---

## 5. TSAD 選模與檢索先例：RAMSAD 新穎處的邊界

### MetaOD（Zhao, Rossi & Akoglu, NeurIPS 2021）

- 【事實】MetaOD 是一般 unsupervised outlier model selection，不是最初為 TSAD 設計。它以歷史 benchmark 上多個 detector 的表現、資料集 meta-features 與 collaborative filtering／matrix factorization 學習模型表現，再為新資料集估計 detector 排名；推論可不讀新資料集標籤。原文強調 selector 曾在 300+ 個模型規模下低於一秒。[NeurIPS paper](https://proceedings.neurips.cc/paper/2021/hash/23c894276a2c5a16470e6a31f4618d73-Abstract.html)；[MetaOD repo](https://github.com/yzhao062/MetaOD)
- 【推論】RAMSAD 的歷史 detector-performance 表不是新概念；與 MetaOD 的關鍵差異是以原始／TSFM 片段 embedding 做非參數近鄰遷移與片段到序列聚合，而不是主要依 dataset meta-features + factorization 預測整體表現。兩者都仰賴具標註歷史效能知識，query 不必標註。

### Ma et al.（2023）：內部評估式 outlier model selection

- 【事實】*The Need for Unsupervised Outlier Model Selection: A Review and Evaluation of Internal Evaluation Strategies* 評估 7 類 internal selection strategies、297 個模型、39 個真實資料集；一致性／consensus 方法較單一策略有希望，但整體沒有顯著超過預設 Isolation Forest。研究對象是一般 outlier detection，並非 TSAD 時序檢索知識庫。[論文 PDF](http://kdd.org/exploration_files/p19-InternalEvaluationOD_Ma2023.pdf)；[TSB-AutoAD 脈絡整理](https://www.vldb.org/pvldb/vol18/p4364-liu.pdf)
- 【推論】這是重要反例：無標註的 internal score 不等於可可靠選模；也與 E21 的 RR .46/.59 AUROC 貼近隨機相容。但 Ma 的 benchmark 不是本研究 E21 任務，不能拿來宣稱 E21 已被既有實驗直接否定。

### Goswami et al.（ICLR 2023）：TSAD 的無監督 surrogate selection

- 【事實】*Unsupervised Model Selection for Time-series Anomaly Detection*（TSADAMS）提出三類 surrogate：預測／重建誤差、模型 centrality、合成異常注入後的偵測分數，並用 robust rank aggregation 合併排序；在 UCR 與 SMD 等時序資料上評估。選擇 query 時不需要真實 anomaly labels，但模型訓練仍可使用無標籤 train portion，且部分 metric 必須執行候選 detector 或合成注入。[OpenReview](https://openreview.net/forum?id=gOZ_pKANaPW)；[arXiv](https://arxiv.org/abs/2210.01078)；[code](https://github.com/mononitogoswami/tsad-model-selection)
- 【事實】合成注入本身的限制是注入類型可能與真實異常不一致、原序列中可能已有未標註異常。這和本輪 S4_SELECT 使用六類 synthetic injection 作每序列代理、低於最佳固定 PCW-x30（−.051）的失敗具有直接方法關聯，但本輪只否定其已測代理版本，不否定 TSADAMS 的完整多 surrogate + RRA。[Goswami arXiv §3](https://arxiv.org/html/2210.01078v3)；[Stage 4 §8.6](../../STAGE4_REPORT.md)
- 【推論】RAMSAD 與 TSADAMS 的分界清楚：TSADAMS 試圖在 query 序列自身用無標籤 proxy 估計模型好壞；RAMSAD 使用其他已標註歷史序列的 detector 成績來遷移。後者用更多外部監督換取不必在 query 上猜 proxy。

### AutoUAD（ICLR 2025）

- 【事實】AutoUAD 是一般 unsupervised anomaly detection 的模型／超參數選擇方法，非 RAMSAD 式歷史效能檢索。它提出 relative-top-median、expected-anomaly-gap 兩個 internal metric，以及比較資料分佈與 isotropic Gaussian score 的 normalized pseudo discrepancy（NPD），用 Bayesian optimization 尋優；報告在 38 個 benchmark datasets、4 種 UAD 演算法上測試。[ICLR Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/bf375a8dabbae40def018957ea68842a-Abstract-Conference.html)；[論文 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/bf375a8dabbae40def018957ea68842a-Paper-Conference.pdf)
- 【推論】它說明 internal criteria 仍是活躍路線，但其自動搜尋需對每個候選方法計分／重複執行，與 RAMSAD 透過已算好的歷史 VUS 矩陣直接遷移不同，也不驗證 E21 RR 有資訊。

### Sylligardos et al.／MSAD（PVLDB 2023、VLDB Journal 2025）

- 【事實】*Choose Wisely* 把 time-series classifier 當 detector selector：用歷史時間序列及其最佳 detector 標籤訓練分類器；原研究比較多個 classifier、TSB-UAD detector 與大量單變量時序，並檢查 OOD。其核心是監督式分類，不是以 query 內部統計做 label-free 選擇。[PVLDB 2023 paper](https://doi.org/10.14778/3611479.3611536)；[GitHub](https://github.com/boniolp/MSAD)
- 【事實】2025 journal extension *MSAD: A Deep Dive into Model Selection for Time Series Anomaly Detection* 擴展 classifier selection、top-k detector 組合／加權，仍以歷史 detector 結果和分類器訓練來選擇。[VLDB Journal paper](https://doi.org/10.1007/s00778-025-00949-1)；[MSADv2 GitHub](https://github.com/sylligardos/MSADv2)
- 【推論】RAMSAD 並非第一個 TSAD model selector，也不是第一個能在 query 無標籤時選 detector；差異在於 selector 不需訓練分類模型，而是以 embedding retrieval 傳遞歷史成績，並把 segment matches 聚合為整條序列的鄰居集合。相對 MSAD，它換掉的是「由歷史序列訓練分類器」成「直接查歷史鄰居」，不是移除了歷史標籤效能知識。

### 新穎性總結

- 【事實】既有先例已涵蓋：(a) 有歷史 detector 成績的 meta-learning / collaborative filtering（MetaOD、MSAD），(b) 時序 classifier 型選模（MSAD），(c) query 自身的無監督 surrogate／合成注入（Goswami、AutoUAD），以及 (d) 以鄰居遷移歷史序列效能的 RAMSAD。故不能把「TSAD model selection」、「無標籤 query」、「近鄰想法」單獨主張為 RAMSAD 的首創。[MetaOD](https://proceedings.neurips.cc/paper/2021/hash/23c894276a2c5a16470e6a31f4618d73-Abstract.html)；[Goswami](https://openreview.net/forum?id=gOZ_pKANaPW)；[MSAD](https://doi.org/10.14778/3611479.3611536)；[RAMSAD](https://arxiv.org/html/2610.20243v2)
- 【推論】RAMSAD 的可辨識貢獻應限縮為：TSFM segment representation + segment-to-series retrieval aggregation + 鄰居 detector-profile transfer；可選文字 alignment 以 domain semantics 增強 OOD。它相對 E21 的核心代價／前提是標註歷史效能知識庫，而不是免費取得更強的 label-free 信號。

---

## 6. 對本研究下一步的建議

1. 【推論】優先考慮 RAMSAD-lite，而非直接 port ViRe 或 RR-MoA。它與問題的 action space（選 detector／variant）最接近，也能明確檢驗「有監督歷史相似序列能否預測 variant 效能」；須稱為不同監督設定，不能當成 E21 成功。
2. 【事實】DEV-A 作知識庫、DEV-B 作 query 在工程上可行，因 DEV-A 四臂效能已算出；但兩邊皆歷史曝光、DEV-B 部分進過選模，故不能作新 confirmation。[Stage 4 §0、§8.8](../../STAGE4_REPORT.md)
3. 【推論】若後續 cohort 無法提供每條歷史序列的標註效能矩陣，RAMSAD 的核心前提不成立；應回到無監督 surrogate 文獻，並把 S4_SELECT／E21 的負結果作為對 proxy 可預測性的明確限制。
4. 【推論】ViRe 的有用方法學訊息不是「CLIP + 數值融合必然有效」，而是可能要區分 late score fusion 與任務監督下的 cross-attention evidence selection。若做後者，論文定位要明列成 supervised TSAD，並需要新、未曝光、來源互斥的逐點標註資料。
5. 【推論】RR-MoA 的可轉用假說是 raw-input branch 可能保留被 token transformation/normalization 丟掉的 regime 資訊；它支持的不是任何 raw statistic 都足以做路由。當前 E21 已表明其特定 scalar RR 不具實用辨識力，後續任何學習式 gate 應先與 fixed PCW-x30 做嚴格 group-wise 評估。

## 主要出處索引

- [RAMSAD arXiv / HTML](https://arxiv.org/abs/2610.20243) · [NeurIPS 2026 official poster](https://neurips.cc/virtual/2026/loc/sydney/poster/151927) · [official code](https://github.com/Hendrix8/RAMSAD)
- [ViRe arXiv / HTML](https://arxiv.org/abs/2609.34652) · [NeurIPS 2026 official poster](https://neurips.cc/virtual/2026/loc/sydney/poster/153559) · [OpenReview](https://openreview.net/forum?id=KUlrtLsdT8) · [official code](https://github.com/Levi-Ackman/ViRe)
- [RR-MoA arXiv / HTML](https://arxiv.org/abs/2609.39445) · [NeurIPS 2026 official poster](https://neurips.cc/virtual/2026/loc/sydney/poster/151748)
- [MetaOD, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/23c894276a2c5a16470e6a31f4618d73-Abstract.html)
- [Ma et al., 2023](http://kdd.org/exploration_files/p19-InternalEvaluationOD_Ma2023.pdf)
- [Goswami et al., ICLR 2023](https://openreview.net/forum?id=gOZ_pKANaPW)
- [AutoUAD, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/bf375a8dabbae40def018957ea68842a-Abstract-Conference.html)
- [Sylligardos et al., PVLDB 2023](https://doi.org/10.14778/3611479.3611536) · [VLDB Journal 2025](https://doi.org/10.1007/s00778-025-00949-1)
- 本研究內部來源：[Stage 4 report §§0, 7–9](../../STAGE4_REPORT.md) · [S4_MAIN E21 日誌](../S4_MAIN/MAIN_LOG.md)
