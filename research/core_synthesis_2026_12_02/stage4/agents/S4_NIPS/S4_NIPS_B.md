# Stage 4 × NeurIPS 2026：正常參照、時間點表示與 tokenization 文獻核查

核查日期：2026-12-07｜範圍：COMET、TENET、TimeFT、EntroPE、PMT、FLAME｜本報告只讀論文、官方 NeurIPS 頁面與作者程式碼說明；**沒有執行實驗**，沒有改動模型或 backbone。

分級：**【事實】**指論文、官方收錄頁或作者程式碼直接支持；**【推論】**指與 Stage 4 機制的對照解讀；**【假說】**指待驗證預測；**【無法核實】**表示目前找不到足夠來源。作者報告的分數均稱「作者報告」，不視為獨立複現。

## 0. 結論先行

1. **【事實】六篇均可在 NeurIPS 2026 官方頁面核實為 poster。** 最新可取得版本分別是 COMET v3、TENET v1、TimeFT v2、EntroPE v3、PMT v2、FLAME v4；官方 poster、arXiv 與程式碼查核連結列於 §2。
2. **【事實】與 Stage 4「異常測試視窗也進入正常記憶、重複異常可互相解釋」最接近的是 COMET 的正常訓練 codebook。** 但 COMET 假設訓練資料以正常樣本為主，並另行訓練多尺度編碼器；其成績不能外推至凍結 CLIP 的折線圖 token 或 Stage 4 的同序列自參照設定。
3. **【事實】TENET 是另一個直接 TSAD 方法，將每個時間點建成當前狀態後評估 one-class 相容性。** 其訓練只用正常視窗，作者在四個 MTSAD benchmark 上報 AUC-ROC、AUC-PR、VUS-ROC、VUS-PR；但它需要重新訓練時序編碼器，不是可直接替換 CLIP 的 readout。
4. **【事實】TimeFT 與 EntroPE 都有 TSAD 下游實驗，但貢獻分別是頻域 tokenizer 與 entropy-guided patch segmentation，不是 Stage 4 的正常模式模型。** TimeFT 報五個 benchmark 的平均 F1 86.12%；EntroPE 報五個 benchmark 的平均 F1 88.47%。兩篇的 F1 評估契約均不能直接等同 Stage 4 的官方 VUS-PR 與合法操作點；TimeFT 的 point-adjust 細節【無法核實】，EntroPE 主文只報 F1。
 5. **【事實】PMT 與 FLAME 沒有直接 TSAD 實驗。** PMT 是多尺度自監督表示學習，FLAME 是時間序列預測 foundation model；分類／預測成績不能推論成異常偵測改善。
 6. **【推論】不更換凍結 CLIP ViT-B-16-plus-240 的前提下，最小且可辨識的兩個方向是：**(A) 只替換「正常參照如何建模」，在固定 CLIP token 上建獨立正常 prototype bank；(B) 只恢復輸入的時間尺度解析度，以較短局部窗放大到相同 240×240，再用同一凍結 CLIP 與同一分數器。第一個對準記憶污染；第二個對準單點尖峰被渲染／patch 稀釋。以下僅提出設計，沒有執行。

## 1. Stage 4 比較基準

- **【事實】**Stage 4 將 240 點窗渲染成 240×240 折線圖，以凍結 CLIP ViT-B-16-plus-240 產生 15×15 patch tokens，再在同一測試序列內做 kNN。正常記憶包含測試序列自身，也可能包含異常；視窗彼此高度重疊。[`STAGE4_REPORT.md` §3、§7](../../STAGE4_REPORT.md#3-vit4ts-在真實資料上的成功與失效)
- **【事實】**Stage 4 主報告指出：線上記憶閘門／衰減沒有建立實質整體增量；多事件序列上 PCW-k3 相對 raw-k3 為 −.085；PCW 會傷害尖峰型樣本；外部確認的 PCW 主假說未達標。[`STAGE4_REPORT.md` §0、§8.1、§8.5、§9](../../STAGE4_REPORT.md#8-實驗消融與反例)；詳細日誌：[`MAIN_LOG.md`](../S4_MAIN/MAIN_LOG.md)
- **【推論】**這不是「以乾淨正常訓練集建模」的標準 one-class 設定。新方法若依賴乾淨正常 reference、重新訓練視覺 backbone，或不同的 benchmark／threshold 契約，與 Stage 4 的差異必須明列，不能把論文表格當成直接增益證據。

## 2. 六篇逐篇核查

### 2.1 COMET：正常 prototype 記憶＋多尺度 MTSAD（直接 TSAD）

- **收錄與版本【事實】**：NeurIPS 2026 poster [#150690](https://neurips.cc/virtual/2026/loc/sydney/poster/150690)；arXiv [2602.01635 v3](https://arxiv.org/abs/2602.01635v3)，2026-11-09 修訂。
- **程式碼【事實】**：[JINU6497/COMET](https://github.com/JINU6497/COMET) README 自稱官方 PyTorch implementation，提供訓練、評分、TTA 與五個 benchmark 的重現腳本。
- **機制【事實】**：多尺度 patch encoder（patch size 2/4/6、stride 1/2/3）產生變量與跨變量表示；VQ codebook 從訓練資料學習，訓練期間啟用的 codeword 組成正常 prototype coreset。分數結合量化誤差與對記憶庫的 local-scaling 距離，再映射回時間點。TTA 以訓練時啟用的 codeword 作 pseudo-normal，先對當前 batch 評分，再更新模型／codebook，避免當前更新影響當前 batch 分數。
- **訓練與評估【事實】**：論文把「unsupervised」界定為訓練不使用異常標籤，並假設訓練資料**以正常樣本為主**。評估 PSM、SWaT、SMAP、MSL、WADI；作者報告不含 TTA 的模型相對七個 baseline 在 45 個指標中 39 個最佳。指標包括 F1(K=0)、F1(K=100)、Affiliation-F1、AUC、Range-AUC、VUS；需閾值的指標採 best-F1 threshold search。F1(K=100) 的 point adjustment 與未調整／range-aware 指標應分開解讀。論文亦測 5–25% 合成訓練污染：四個資料集上 VUS-PR 仍勝過 baseline，MSL 污染設定則落後最佳 baseline 5–7%。
- **對 Stage 4 的意義【推論】**：在已知或可合理取得獨立正常 calibration data 時，正常 prototype 可避免「異常視窗放入自身 reference 後被相似異常解釋」；這是六篇中最直接對準 Stage 4 記憶污染的機制。可是它依賴正常資料與可學習的時序 encoder；Stage 4 的同序列轉導式記憶、重疊視窗和視覺 token 不符合論文原設定。其 TTA 也不應直接移植：Stage 4 的 M1–M3 已未證明增量，而 COMET 的 codeword pseudo-label 假設仍可能因 codeword 碰撞或訓練污染而誤收異常。

### 2.2 TENET：當前時間點狀態 one-class scoring（直接 TSAD）

- **收錄與版本【事實】**：NeurIPS 2026 poster [#153006](https://neurips.cc/virtual/2026/poster/153006)；arXiv [2610.32337 v1](https://arxiv.org/abs/2610.32337v1)，2026-10-23 提交。
- **程式碼【無法核實】**：本輪未找到可確認為作者官方實作的 repository；OpenReview 論文頁受到瀏覽器驗證阻擋。NeurIPS 官方 poster 與 arXiv 頁可核實論文存在及收錄，但不等於程式碼已公開。
- **機制【事實】**：輸入視窗不是被重建或整窗摘要的目標；最後一個時間點作 query，對每個變量以 anchor-centered lag embedding 和 cross-attention 擷取歷史，再做跨變量 attention 與聚合，建立 current-point system state。固定標準常態 N(0,I) 的 NLL（等價於狀態向量平方範數加常數）作為異常分數。
- **訓練與評估【事實】**：論文假設 train split 只有正常運作資料，滑窗長度 20；主要結果採 TAB-based 共用資料載入、正規化與評估 rerun，四個資料集為 PSM、SMD、SWaT、SWAN；batch size 1024、10 epochs、五個 random seeds。報 AUC-ROC、AUC-PR、VUS-ROC、VUS-PR，均為 threshold-free ranking 指標，不以 point-adjust F1 作主要結果。作者另在 PSM 以相同 one-class objective 比較不同 encoder。
- **對 Stage 4 的意義【推論】**：將偵測目標明確對齊「目前點」與短期上下文，概念上適合檢查孤立尖峰；但 TENET 的原始多變量 encoder 是重新訓練的神經網路，並非凍結 CLIP patch token 的可插拔 readout。可以借用「分數要落在當前點、不要先把尖峰平均進整窗」的設計原則，不可把其結果視為 CLIP 上的證據。

### 2.3 TimeFT：近無失真的頻域 tokenizer（tokenization＋TSAD 下游評估）

- **收錄與版本【事實】**：NeurIPS 2026 poster [#149503](https://neurips.cc/virtual/2026/loc/sydney/poster/149503)；arXiv [2610.28997 v2](https://arxiv.org/abs/2610.28997v2)，2026-10-29 修訂。
- **程式碼【事實】**：[ME1682/TimeFT](https://github.com/ME1682/TimeFT) 提供 source code／evaluation scripts，README 自述 NeurIPS 2026 接收。
- **機制【事實】**：時間序列先做頻域分塊、頻譜平移，再以 Nyquist 條件取樣，作為 patch／phase tokenization 的可插拔替代；不增加可學參數。論文以 PatchTST 為主要 backbone（plug-in 實驗另接 PatchTST、PhaseFormer），主張降低 patch 截斷造成的頻譜洩漏／解析度限制及 phase downsampling 的 aliasing。
- **訓練與評估【事實】**：異常偵測在 SMD、MSL、SMAP、SWaT、PSM 五個 benchmark 報 F1；作者報告平均 86.12%，表中第二名 EntroPE 為 85.38%。這是 tokenizer＋下游模型的作者實驗，不是固定 CLIP backbone 的實驗。
- **評估限制【無法核實】**：主文／可核查的表格只報 F1，沒有建立與 Stage 4 相同的 VUS-PR、normal-prefix 操作點或 point-adjust 契約；本輪未能核實該 F1 是否使用 point adjustment。因此不可將 86.12% 與 Stage 4 的 VUS-PR 排名或操作點直接比較。
- **對 Stage 4 的意義【推論】**：其資訊保留動機與「render/patch 過程可能稀釋尖峰」相關，但 TimeFT 改的是 1D 時序模型的 tokenizer，不是把頻域 token 直接塞進 CLIP 視覺 patch embedding。直接移植會改動模型輸入語義與架構，不是最小可辨識實驗。

### 2.4 EntroPE：以預測熵決定動態 patch 邊界（動態 tokenization＋TSAD 下游評估）

- **收錄與版本【事實】**：NeurIPS 2026 poster [#152779](https://neurips.cc/virtual/2026/loc/sydney/poster/152779)；arXiv [2509.26157 v3](https://arxiv.org/abs/2509.26157v3)，2026-11-07 修訂。
- **程式碼【事實】**：[Sachithx/EntroPE](https://github.com/Sachithx/EntroPE) README 自述為 NeurIPS 2026 official implementation。
- **機制【事實】**：先在無標籤資料上訓練小型自迴歸 entropy model，再凍結它；以量化後序列的 next-token predictive entropy 或 entropy increase 找高不確定邊界，形成變長 patches；Adaptive Patch Encoder、global Transformer、fusion decoder 再處理 patch／點級表示。異常偵測 head 是重建頭，以 MSE 重建輸入。
- **訓練與評估【事實】**：TSAD benchmark 使用 100 點 input context，entropy model block size 100；評估 SMD、MSL、SMAP、SWaT、PSM 五資料集。作者報告 F1 平均 88.47%（SMD 87.10、MSL 85.30、SMAP 77.93、SWaT 94.30、PSM 97.70）。論文表列其他方法 F1，但沒有報 VUS-PR 主結果。
- **評估限制【事實／無法核實】**：作者將 anomaly detection 寫為遵循 TSLANet protocol；主文報 F1 與重建訓練，不提供與 Stage 4 相同的合法操作點。此報告不將分數外推到凍結 CLIP。point-adjust 與最佳閾值細節【無法核實】。
- **對 Stage 4 的意義【推論】**：熵邊界或許能把轉折附近的資訊分配到較細粒度 token，但這個熵估計器是額外訓練模組，且 patch encoder／decoder 也是學習式時序架構。對 Stage 4 較小的借鑑是「依局部變化調整時間視野」，而非重做 EntroPE。

### 2.5 PMT：具可寫入窗級記憶的多尺度自監督表示學習（非直接 TSAD）

- **收錄與版本【事實】**：NeurIPS 2026 poster [#150202](https://neurips.cc/virtual/2026/loc/sydney/poster/150202)；arXiv [2609.31351 v2](https://arxiv.org/abs/2609.31351v2)，2026-11-06 修訂。
- **程式碼【事實】**：[dsb-ifi/pmt](https://github.com/dsb-ifi/pmt) 為作者程式碼 repo。
- **機制【事實】**：Progressive Memory Attention 讓 sample-specific 的 writable memory 隨重疊視窗推進並跨層傳遞；以 HGCL、PCL、ICL 分別監督 token、窗級記憶與全序列表示。這裡的 memory 是表示學習中的時序狀態，不等同 COMET 的「正常樣本 prototype bank」。
- **訓練與評估【事實】**：兩個 stochastic views 的自監督對比訓練；評估包含八個 UCR/UEA/UCI 分類資料集（1%／5% 標籤線性探測）、人工 cue retention probe，以及 ETTh1、Electricity forecasting。**沒有直接 TSAD benchmark、TSAD anomaly score 或異常偵測指標。**
- **對 Stage 4 的意義【推論】**：窗級記憶可啟發「保留中尺度 motif」的表示設計，但要重訓整個時序 backbone，且逐窗更新可能讓重複異常寫入狀態；依本任務約束，不能替換 CLIP，也不應把 cue-retention probe 當作 TSAD 成績。

### 2.6 FLAME：Legendre 記憶與 flow-based forecasting（非直接 TSAD）

- **收錄與版本【事實】**：NeurIPS 2026 poster [#151862](https://neurips.cc/virtual/2026/loc/sydney/poster/151862)；arXiv [2512.14253 v4](https://arxiv.org/abs/2512.14253v4)，2026-09-25 修訂。
- **程式碼【事實】**：[decisionintelligence/FLAME](https://github.com/decisionintelligence/FLAME) README 自述為 NeurIPS 2026 accepted model 的 repository。
- **機制【事實】**：channel-independent、多領域預訓練的 forecasting foundation model；以 FFT 主頻估 period，使用 LegT 壓縮對齊到固定 patch 的局部環境；decoder 使用以 LegS 初始化的 SSD，預測 head 使用 normalizing flow 描述未來分布。論文列 2M／6M／10M 參數版本。
- **訓練與評估【事實】**：主任務是 deterministic／probabilistic forecasting，評估 TSFM-Bench、TFB、ProbTS 等資料／benchmark，使用 MSE、MAE、CRPS、NMAE 等預測指標；**沒有直接 TSAD 實驗或異常偵測指標。**
- **對 Stage 4 的意義【推論】**：FLAME 的「memory」是壓縮歷史函數的 Legendre state，不是從正常 patch 建立的記憶庫；FFT period alignment 是預測模型的輸入設計，不能推成尖峰 TSAD 改善。重新預訓練或換成 FLAME 均超出本任務範圍。

## 3. 與 Stage 4 失敗模式的映射

| Stage 4 問題 | 文獻中可對照的機制 | 可轉移程度與邊界 |
|---|---|---|
| 測試序列自身（含異常）同時當正常記憶；異常可能被自身／重複項解釋 | COMET：以 train-activated codebook 作正常 prototype；TENET：以 normal-only train windows 學 one-class state | **最值得借鑑，但條件不同。** 要有獨立且可信的正常 calibration/reference；COMET 的 encoder、codebook 訓練不能整套移植。無乾淨正常參照時，不能假設 prototype 自動解決污染。Stage 4 已測的 M1–M3 也不等同 COMET codeword-based pseudo-label。 |
| 同形重複異常可互為近鄰而降低分數 | COMET 的 test codeword 只要落在訓練啟用集合便會視為較可信 pseudo-normal；論文承認訓練污染會削弱此判斷。TENET 使用固定正常狀態相容性分數 | **【推論】**正常訓練參照可切斷「同一測試序列重複異常互相遮蔽」路徑；但若異常與已學正常 codeword 碰撞，或 reference 本身污染，仍可能漏檢。兩篇都未在 Stage 4 的圖像化 CLIP 同序列記憶下驗證。 |
| PCW 可能削弱單點尖峰；240×240 圖像經 ViT 後為 15×15 tokens | TimeFT 分析 patch/phase tokenization 的截斷、頻譜洩漏與 aliasing；EntroPE 以高 entropy 邊界調整 patch 長度 | **僅提供表示／tokenization 層的動機。** 兩篇改動的是 1D 時序 tokenizer 及下游時序網路，不等於已證明 CLIP 視覺 patch 會丟失相同資訊；也不應把其 F1 當作 Stage 4 改善。 |
| Stage 4 需要保留對尖峰敏感度，同時不傷長形態 | TENET 把當前點保留為決策目標；TimeFT／EntroPE 強調局部時間 token 的資訊完整性 | **可以只移植問題設定或調整時間視野。** 不替換 CLIP、不重訓 CLIP；先以局部時間放大測試是否改善 singleton／短事件，再看長形態是否因 context 縮短而退化。 |
| 每窗更新或遞迴 memory 可能吸收後續異常 | COMET 的 inference-then-train、PMT 的跨窗 writable state | COMET 先用訓練 codeword 選 pseudo-normal，PMT 則是 SSL 表示狀態，兩者語義不同。**不建議第一輪加線上更新**：Stage 4 自身的記憶策略尚無整體增益，且會新增污染與校準混淆。 |

## 4. 不更換 backbone 的最小實驗設計（僅設計，未執行）

### A. 只替換正常模式建模：獨立正常 prototype bank

**目的【假說】**：若 Stage 4 受「異常也在同一測試序列 memory 中」影響，使用獨立正常參照應降低重複異常互相解釋的機會。

1. **固定項目**：CLIP ViT-B-16-plus-240 權重、240×240 renderer、token layer、距離定義、query windows、stitch/readout 和評估程式全部不變；使用已快取的 CLIP tokens，不新增 image encoding。
2. **唯一介入**：對同一批 frozen tokens，把 reference 從「同一測試序列其他視窗」換為「獨立 calibration split 的 presumed-normal tokens」。以固定 kNN readout 為 anchor；另可用簡單 k-means prototypes 作第二階段，不先加入 COMET 的可學 encoder、TTA 或對比學習。
3. **必要對照**：同序列 OEWK anchor；同一正常 bank 的 k3；同一正常 bank 的固定比例近鄰平均。各臂匹配 reference 數量，排除 query 自身與時間重疊，並鎖定所有距離／正規化選項，避免把 bank、幾何與 readout 一起改掉。
4. **污染敏感度**：設計 0%、少量、較高比例的污染 reference 對照（僅作穩健性分析），明示其為 synthetic/controlled contamination，不冒充真實 normal-only。若無可辯護的正常 calibration split，停止此實驗，不把 test sequence 的自選子集稱為正常資料。
5. **評估**：以來源 group 配對；主要報官方 VUS-PR 及 AUC-PR，輔以預先指定正常前綴校準後的 event recall、point FAR／false episodes。test-label best threshold 或 point-adjust F1 只能作非操作性附錄，不能當主要結果。
6. **資料契約**：DEV-A/B 已曝光，INCART/MCM 已解封並參與 Stage 4 確認；若要作新確認，須另找來源互斥 cohort 並先凍結來源、reference、污染規則及 metric。否則明確標成開發／探索，不宣稱外部確認。

**成功判準【假說】**：獨立正常 bank 在未參與選擇的來源組上提升 VUS-PR，並且在合法前綴校準操作點不以大幅增加 FAR 換取召回；污染敏感度不能顯示極小污染即崩潰。若只有 test-only F1 或已曝光開發集改善，不算成功。

### B. 只恢復時間解析度：固定 CLIP 的局部時間放大

**目的【假說】**：若尖峰分數受 240 點視窗渲染後的時間壓縮／patch 聚合影響，將較短 raw window 拉伸至同一 240×240 輸入，可讓尖峰佔更多 CLIP token 範圍。

1. **固定項目**：仍用原始凍結 CLIP ViT-B-16-plus-240、同款折線圖、同一距離幾何、normal memory/readout、標準化與評估；不做 TimeFT／EntroPE 的模型移植。
2. **唯一介入**：比較 raw window 長度 240（anchor）、120、60 點，分別渲染至相同 240×240。每個 image patch 沿時間方向約覆蓋 16 個輸入像素；相應 raw 覆蓋約為 16、8、4 點。縮短視窗時保持固定時間重疊比例（例如 stride 60、30、15），readout 回投影到原始時間索引。
3. **避免混淆**：局部 crop 沿用整序列固定 y 軸／振幅範圍，不得每 crop 重新 min-max（否則會同時放大振幅）；維持 renderer 線寬、座標軸與 anti-aliasing 一致。reference 數上限、抽樣 seed 與重疊排除規則一致；明報視窗數增加造成的計算成本。
4. **評估**：事前把 singleton／短事件與多週期／長形態分層；主要指標仍為來源組配對 VUS-PR／AUC-PR；同時報合法前綴校準操作點與每序列失敗例。這只是時間 scale 的表示消融，不把其他任務的 TimeFT／EntroPE 成績當先驗改善量。

**成功判準【假說】**：短事件／單點尖峰層有可重現的排序增益，且長形態層不出現不可接受的退化；若只在 singleton 子集有利，應定位為一個有代價的局部尺度，不宣稱通用改善。

## 5. 建議優先序與明確不做事項

1. **先做設計審查，再考慮 A（正常 prototype bank）**：它最直接對應 memory contamination，但前提是能建立來源獨立、污染程度可說明的 normal calibration。若前提不成立，優先 B，而不是以同一測試序列事後挑「正常」patch。
2. **B（局部時間放大）較容易維持模型固定、介入單一**：不增加可學參數、不解凍 CLIP；其輸入語義仍是折線圖，較適合回答 Stage 4 的尖峰解析問題。視窗縮短對周期形態的代價必須同時報告。
3. **第一輪不加入在線 TTA、PMT 式可寫入狀態、PCW 變體或 fusion**：它們會混合記憶污染、表示幾何、時間尺度與操作點；且 Stage 4 已有線上記憶及多種幾何／融合負結果。
4. **不將 TimeFT 或 EntroPE 的下游 F1 宣稱為 Stage 4 的改善證據；不把 PMT／FLAME 的分類或預測分數外推為 TSAD。**
5. **不更換或微調凍結 CLIP ViT-B-16-plus-240。** 本報告沒有啟動模型、訓練、資料評分或新實驗。

## 6. 來源索引

| 論文 | 最新 arXiv 版本 | NeurIPS 官方 poster | 程式碼核查 |
|---|---|---|---|
| COMET | [2602.01635 v3](https://arxiv.org/abs/2602.01635v3) | [150690](https://neurips.cc/virtual/2026/loc/sydney/poster/150690) | [JINU6497/COMET](https://github.com/JINU6497/COMET)，README 自述 official PyTorch implementation |
| TENET | [2610.32337 v1](https://arxiv.org/abs/2610.32337v1) | [153006](https://neurips.cc/virtual/2026/poster/153006) | **無法核實**作者官方 repo；OpenReview 頁瀏覽器驗證受阻 |
| TimeFT | [2610.28997 v2](https://arxiv.org/abs/2610.28997v2) | [149503](https://neurips.cc/virtual/2026/loc/sydney/poster/149503) | [ME1682/TimeFT](https://github.com/ME1682/TimeFT)，提供 source code／scripts |
| EntroPE | [2509.26157 v3](https://arxiv.org/abs/2509.26157v3) | [152779](https://neurips.cc/virtual/2026/loc/sydney/poster/152779) | [Sachithx/EntroPE](https://github.com/Sachithx/EntroPE)，README 自述 official implementation |
| PMT | [2609.31351 v2](https://arxiv.org/abs/2609.31351v2) | [150202](https://neurips.cc/virtual/2026/loc/sydney/poster/150202) | [dsb-ifi/pmt](https://github.com/dsb-ifi/pmt) |
| FLAME | [2512.14253 v4](https://arxiv.org/abs/2512.14253v4) | [151862](https://neurips.cc/virtual/2026/loc/sydney/poster/151862) | [decisionintelligence/FLAME](https://github.com/decisionintelligence/FLAME)，README 自述 official repository |

Stage 4 基準與失敗模式來源：[`STAGE4_REPORT.md`](../../STAGE4_REPORT.md)、[`S4_MAIN/MAIN_LOG.md`](../S4_MAIN/MAIN_LOG.md)。除特別標示【無法核實】外，收錄、版本、方法、公開 repo 身分與作者報告數字以上表／各論文連結為準。
