# S4_NIPS_C｜NeurIPS 2026 時序異常偵測論文核驗與 Stage 4 對照

**日期：** 2026-12-07  
**範圍：** 核實 Owner 整理中的 Tiny but Trusted、dStructAD、GAPS、STAR、CAPS、Flow+Diff、VACE、Detect, Explain, Interpret，以及 Anlu、NCL；評估論文成功前提與 Stage 4 證據的關係，提出但不執行凍結 CLIP ViT-B-16-plus-240 的最小後續實驗。  
**標記：**【事實】指一手來源或本地研究報告可查證的內容；【推論】指跨來源比較或適用性判斷；【假說】指待測預測。

## 0. 摘要

- 【事實】在本次核對的八項工作中，NeurIPS 2026 官方 poster 頁可確認 Tiny but Trusted、dStructAD、GAPS、STAR、CAPS、Flow+Diff、VACE 與 Detect, Explain, Interpret。Anlu 與 Normality Constraint Learning (NCL) 可確認為 arXiv 預印本，但本次未找到相符的 NeurIPS 官方論文頁；故其 NeurIPS 收錄狀態標為**無法核實**，不推斷為未收錄或遭拒。
- 【事實】公開程式碼已找到：Tiny、dStructAD、STAR、CAPS、Flow+Diff、VACE、SHAD。dStructAD 官方頁雖連到 GitHub，但目前可見程式含有「Details will be released upon publication」等未完成註記，不能將「有 repo」等同「結果已可完整重現」。GAPS、Anlu、NCL 的作者程式碼本次未能核實。
- 【推論】這些工作的成功前提與 Stage 4 並不等價：多數依賴時序原生輸入、特定領域訊號／離散狀態、正常訓練資料、領域資料預訓練或可訓練的小模組；Tiny 依賴以標註和語言解釋微調的大型 VLM。它們的 benchmark 增益不能直接反駁 Stage 4 在凍結視覺 CLIP 折線圖特徵上的負結果。
- 【事實】Stage 4 已有兩次凍結 CLIP 文字塔路徑的明確負結果（Δ VUS-PR −0.363、−0.370）；P3 adapter DEV-A 整體 Δ=+0.0062、CI 含 0；合成注入選擇器比最佳固定設定低 0.0507；token-space transition surprise 的 25 組 MULTI 篩選對比為 −0.0316。外部 INCART／MCM 亦未支持 PCW 主假說。
- 【推論】不建議直接移植上述完整方法或重新投入 CLIP 文字提示。若要在凍結 backbone 條件下保留一個最低成本、可停止的文獻啟發測試，VACE 的「embedding 軌跡方向異常度」最適合做**凍結特徵可移植性篩選**：沿用既有 token cache、不訓練參數、≤40 個 DEV-A group，且明確不將它宣稱為 VACE 重現。由於 Stage 4 的 DEV-A 已曝光，此 pilot 只能作探索性方法篩選，不可作獨立確認。

## 1. 核驗口徑與清單統計

- 【事實】收錄核對以 [NeurIPS 2026 官方 poster 頁](https://neurips.cc/Downloads/2026)及下列逐篇官方 poster 頁為準；方法與實驗細節優先採論文原文／作者專案頁；程式碼狀態採作者 repo 或官方頁直接連結。
- 【事實】第三方的 NeurIPS 2026 Time Series 分類數字不相同：Jay Alammar 指南列 68 篇，並註明是分類器標記；Scime 頁面列 181/9,092 並說明採 AI 輔助自動分類。這些是第三方分類結果，**不等於官方時序論文總數**，也不能據此判定下表名單完整。
- 【事實】以下「無法核實」只表示本次未找到所需的一手證據；不代表論文不存在、未投稿或未獲接受。

## 2. 逐篇核驗、成功前提與 Stage 4 關聯

### 2.1 Tiny but Trusted

- 【事實】[NeurIPS poster 151460](https://neurips.cc/virtual/2026/poster/151460)、[論文](https://arxiv.org/abs/2605.30344)、[作者專案頁](https://plan-lab.github.io/projects/VisAnom)與[作者程式碼](https://github.com/PLAN-Lab/VisAnom)相互吻合。VisAnomBench 由 KPI、GutenTAG、UCR-EGI、UCR-TSAD 四個來源構成，含 2,576 條訓練序列與 740 條 held-out 序列；資料同時含真實與合成序列。異常解釋由多個 VLM 生成，再依區間正確度、視覺根據、座標軸正確性與清晰度的 reward 擇優。
- 【事實】VisAnomReasoner 對 Qwen2.5-VL-3B／7B 做 parameter-efficient supervised fine-tuning，輸入是時序圖，輸出異常區間及文字推理。7B 在 VisAnomBench 的 interval Precision/F1 為 72.09%/73.94%；在 TSB-AD-U，標準 Precision/F1 為 75.75%/62.91%，比 Qwen2.5-VL-7B 高 9.57/13.39 個百分點。指標與 Stage 4 的 VUS-PR 排序契約不同。
- 【推論】成功依賴有標註區間與人工／VLM 篩選的解釋監督，且訓練對象是 Qwen VLM；它支持「有任務對齊監督時，模型能學會圖表異常定位」，不支持「凍結 CLIP patch token 自帶時序異常語意」。本地凍結 CLIP 文字塔負結果只否定直接重用既有文字空間的實作，並不否定 Tiny 的微調路徑。

### 2.2 dStructAD

- 【事實】[NeurIPS poster 150983](https://neurips.cc/virtual/2026/poster/150983)將 dStructAD 描述為 KAN-inspired 的 domain-level normality 表示：Phase 1 從 DomainSet 學共享、半結構化常態；Phase 2 對 TargetSet 作保留結構的校準。官方頁稱跨六個 benchmark、每個 evaluation cell 相對最強 baseline 的平均相對提升為 2.56%，並連至[作者 repo](https://github.com/dStructAD/dStructAD)。
- 【事實】目前可見的 repo 顯示兩階段訓練流程與 VUS、affiliation 等評估工具，但所讀版本部分 Phase 2 實作留有「Details will be released upon publication」註記；官方 abstract 沒有列六個 benchmark 的名稱、各指標、分數或不確定度。
- 【推論】成功前提是可取得同領域的多個 DomainSet，並能用目標正常資料校準；此為跨資料集、可訓練的數值時序框架，不是單一測試序列內凍結 ViT token 的近鄰幾何。Stage 4 的族群效應相反，與「常態表示會受 domain 組成和 target calibration 影響」相容，但沒有資料或模型層級的一對一驗證。

### 2.3 GAPS

- 【事實】[NeurIPS poster 150837](https://neurips.cc/virtual/2026/poster/150837)可確認論文、作者與方法摘要。GAPS 定義 fine-tuned 與 zero-shot reconstruction loss 的差值 \(Diff=L_{FT}-L_{ZS}\)，將其視為 noise-robust 補充訊號，再以 calibration-only routing layer 選擇性加入 fine-tuned loss；poster abstract 聲稱具有平均噪聲抵消與 calibration-anchored mean-separation 理論分析。
- 【事實】官方摘要列出 synthetic suite、HRV 與 UCDDB（正常類本身較異常類 noisy），以及 TSB-AD-U 的預先定義 noise-stress condition；稱標準條件下維持效能、noise stress 下有明顯增益，但本次取得的官方頁未列數值、完整指標、細分資料數或程式碼連結。作者程式碼狀態：**無法核實**。
- 【推論】此成功前提是有可比較的 zero-shot／fine-tuned 時序 foundation model 重建損失，而且目標困難確實來自「正常類更 noisy」。Stage 4 的 CLIP 是凍結視覺 encoder＋近鄰排序，不產生兩組重建 loss；故 GAPS 可提示噪聲混淆需專門 stress test，不能直接移植或用其摘要增益解釋 Stage 4 結果。

### 2.4 STAR

- 【事實】[NeurIPS poster 153598](https://neurips.cc/virtual/2026/poster/153598)、[論文](https://arxiv.org/abs/2510.16014)與[作者 repo](https://github.com/chy181/STAR)可核實。STAR 專門處理多變量序列中的離散 state variables：Identity-guided State Encoder、由 state 條件化的 bottleneck adapter，以及 numeral–state matching。訓練時 backbone 凍結，但 STAR 模組會用下游資料微調。
- 【事實】實驗含 MSL、SMAP、SWaT、Genesis、NYC 五個有 state variables 的真實資料集及 DADA、UniTS、Moment、Timer 四個 backbone；以 10% downstream data fine-tuning。主要報 AUC-ROC、VUS-ROC、VUS-PR 等；論文報告相對 standard fine-tuning，VUS-ROC 在 task-specific／task-general TSFM 平均提升 6.93%／6.07%。資料集上仍有小幅或不一致的個別 metric 變化。
- 【推論】「凍結 backbone」不代表「無訓練」：STAR 有可學 adapter、state 記憶與 matching head，而且它仰賴原始數值通道旁的離散狀態變數。Stage 4 的 univariate 折線圖與 CLIP patch tokens 沒有這類結構化 state metadata，故不能把 STAR 的凍結 backbone 結果當作 P3 adapter 轉移的反證。

### 2.5 CAPS

- 【事實】[NeurIPS poster 151678](https://neurips.cc/virtual/2026/poster/151678)的正式題名是 *Supervision Recovery for Time Series Anomaly Detection via Context-Anchored Pairing*；[arXiv 原文](https://arxiv.org/abs/2609.33610)將方法稱 CAPS（Context-Anchored Pair Supervision）。[作者 repo](https://github.com/gyf-0623/caps)提供兩階段訓練、prior fitting、評估腳本。
- 【事實】CAPS 先由**配對的模擬 normal–anomalous 序列**學 temporal structure 與 anomaly semantics，使用 reconstruction、background consistency 和 within-pair counterfactual recombination；之後抽樣語義，透過條件式 residual diffusion/MoE 在 target reference trajectory 上生成對應 anomaly counterpart，再以生成的點級 support 訓練輕量 TCN detector。它不是把 source synthetic anomaly 直接當 target positive。
- 【事實】九個 benchmark 為 IOPS、MGAB、NAB、Power、SED、UCR、NEK、TODS、YAHOO；指標為 Affiliation-F、F1T、Standard-F1、VUS-PR。論文跨資料集等權 aggregate 為 85.33、46.53、42.91、46.82；對照 TCN-Injection 為 80.30、36.66、32.36、33.87。作者的受控消融顯示打亂 residual/reference 配對、移除 residual parameterization 或 counterfactual loss，aggregate 表現都下降。論文亦指出模擬語義 prior 的 coverage 是限制，且主要設定未建模跨變量依賴。
- 【推論】CAPS 與 Stage 4 對「合成監督的 source–target 背景差」最有概念關聯：它試圖轉移 anomaly semantics，再依 target context 重生成，而非用合成分數替每個 target 選方法。這不會被 S4_SELECT 的負結果直接否定；但它依賴較重的時序 encoder、diffusion、target reference 與 detector 訓練，不能視為凍結 CLIP feature 的簡單替換。其 UCR／YAHOO 等 benchmark 與 Stage 4 開發族群也有重疊風險，不能把論文 aggregate 當成 Stage 4 的獨立確認。

### 2.6 Flow+Diff

- 【事實】[NeurIPS poster 152468](https://neurips.cc/virtual/2026/poster/152468)及[作者 repo](https://github.com/vanerkz/FlowPlusDiff)可核實。Flow+Diff 比較 normalizing flow 與 diffusion 在 latent space 的表示差異；一者保留依賴結構，另一者將表示拉向正常分布，兩者不一致時形成 anomaly score。作者 repo 列出 SWaT、WADI、PSM、SMD、MSL、SMAP 六資料集、五個 seed 的結果檔與 checkpoints。
- 【事實】官方摘要稱六個 benchmark 中四個達 competitive baselines 的 SOTA；repo 提供 AUC-PR、AUC-ROC、Affiliation-F、PA-F1、R-AUC、Standard-F1、VUS-PR、VUS-ROC 等評分結果。該方法需要在正常訓練資料上訓練 flow/diffusion 模型；資料標籤用於測試評估。
- 【推論】它證明的是多變量時序原生生成模型間的 latent disagreement 可用，並不代表凍結圖像 encoder 的 cross-window cosine 鄰距會有同類訊號。Stage 4 沒有可直接對應的 flow／diffusion 兩路表示，且不能把訓練成本隱去為「只換分數」。

### 2.7 VACE

- 【事實】[NeurIPS poster 149386](https://neurips.cc/virtual/2026/poster/149386)、[論文](https://arxiv.org/abs/2605.23504)與[作者 repo](https://github.com/ari-dasci/S-VACE)可核實。VACE 用 channel-aware 1D-CNN encoder，從正常訓練 patch 進行 velocity-consistency self-supervision（20 iterations、無負樣本與合成異常），測試時組合 Mahalanobis positional score 與 normal velocity bank 的方向距離。
- 【事實】在 TSB-AD-M 200 序列 benchmark（180 Eval、20 Tuning）上，論文報告 10-seed 平均 VUS-PR 約 0.48、VUS-ROC 約 0.78、AUC-ROC 約 0.76、AUC-PR 約 0.43、F1 約 0.46、Range-F1 約 0.46；PaAno VUS-PR 為 0.43。作者 repo 的 README 另列 seed=2027 的重現值（VUS-PR 0.478、VUS-ROC 0.782、AUC-ROC 0.756、AUC-PR 0.429、F1 0.465、Range-F1 0.456），不應把單一 seed 精度當作 10-seed 表格精度。VACE 的訓練資料是 normal train split，不是完全 training-free。
- 【推論】在這批論文中，VACE 的「位置異常＋局部運動方向異常」最接近可在固定 CLIP feature 上做低成本可移植性篩選的幾何假說；但論文增益依賴其**訓練出的** channel-aware embedding 幾何。凍結 ViT 特徵上直接加方向分數，只能檢驗方向訊號是否存在，不能驗證 VACE 論文結果。

### 2.8 Detect, Explain, Interpret（SHAD）

- 【事實】[NeurIPS poster 139119](https://neurips.cc/virtual/2026/poster/139119)、[論文](https://arxiv.org/abs/2610.01168)及[Scality SHAD repo](https://github.com/scality/shad)可核實。SHAD 含 215 條來自真實分散式雲端儲存系統的多變量序列，每條約 1,021 點、171 個維度；含 disk、server、storage-node 三類受控故障與 per-dimension 標註、嚴重度及語義文件。故障是部署在真實系統上的實驗性注入，並非完全自然發生的生產異常。
- 【事實】Detection 以 VUS-PR（buffer 25）比較方法；dimension attribution 以 NDCG 評估；凍結 LLM interpretation 以分類 F1 與 dimension/time localization accuracy 評估。半監督深度方法在細微故障上較強、無監督 KMAD 對系統級變化較穩；多種分數 attribution 接近 random；沒有提供上下文監督時，LLM 的 type、severity、dimension/time localization 成績整體偏低。
- 【推論】SHAD 是有價值的新外部資料來源，可檢驗單一系統下的標註、診斷和 domain transfer；但其 171 維輸入、real-system injected faults、83 條 nominal train series 及另一種 VUS buffer 設定，都與 Stage 4 的 univariate line-plot／同序列檢索契約不同。不能將其 baseline 結果與 Stage 4 排序直接比較。

### 2.9 Anlu（NeurIPS 狀態無法核實）

- 【事實】可核實的一手來源是 [arXiv:2610.06180](https://arxiv.org/abs/2610.06180)：Anlu 為 query-reference conditioned TSAD，對同一 query 配兩個支持不同 normal rules 的 reference，並以標籤不一致位置作 counterfactual supervision；在凍結、已預訓練的 TSFM 上加入 reference memory 與 zero-initialized gated adapters。論文報告 TSB-AD-U 350 條 evaluation sequences 的平均 VUS-PR：frozen TSFM 0.542、Anlu 0.607；把 reference 歸零後為 0.499。
- 【事實】截至本次檢索，未找到可對應標題的 NeurIPS 2026 官方 poster 頁，也未找到論文或作者頁直接連結的程式碼；收錄與程式碼均標為**無法核實**。
- 【推論】Anlu 的成功依賴 query 的判斷確會隨 operating regime/reference 改變，且訓練時取得兩套相反標籤的 counterfactual 配對。Stage 4 的 own-series patch retrieval 不等於 Anlu 的語義 reference labels；此外 Anlu backbone 是 time-series anomaly foundation model，不是 CLIP 圖像塔。故其 +0.065 VUS-PR 不可作為 Stage 4 的直接先驗增益。

### 2.10 Normality Constraint Learning（NCL；NeurIPS 狀態無法核實）

- 【事實】可核實的一手來源是 [arXiv:2610.06453](https://arxiv.org/abs/2610.06453)。NCL 凍結 forecasting/reconstruction TSFM，在少量 normal patch feature 上以 SVD 建 normal subspace，訓練 NormSpace、PatchNT、ConNC 小模組，再融合正常性校準預測與原 TSFM 預測，以 reconstruction/forecast error 及 feature-centre misalignment 評分。論文測試 IOPS、UCR、NAB、MSL、SMAP、PSM、SMD、SWAT、PUMP、NYC 十個資料集，以 VUS-PR 為主要指標；每資料集抽五個 normal samples、訓練五 epochs，結果平均三次 run。
- 【事實】本次未找到 NCL 對應的 NeurIPS 官方 poster 頁或作者公開 repo；NeurIPS 收錄與程式碼均標為**無法核實**。論文原文報告 diverse TSFM／benchmark 上有改善，但未在本報告重新彙整成跨資料集單一增益數字。
- 【推論】NCL 雖保留 TSFM backbone 凍結，仍用 normal samples 訓練額外 module，且前提是 backbone 有可重建／預測的時序表示。它與 Stage 4 的 P3 adapter 一樣不是「凍結就免於轉移風險」；Stage 4 的 +0.0062 [−0.0069,+0.0187] 顯示小型可訓練模組也未自動帶來整體正增益，但不構成對 NCL 的直接反證。

## 3. 與 Stage 4 證據的交叉判讀

- 【事實】Stage 4 主報告指出：PCW 在 UCR-linked 開發組上大幅提升（DEV-A +0.226、DEV-B +0.185），在多事件序列上則下降（−0.085）；外部 INCART 主假說為 −0.043 [−0.128,+0.039]、MCM 為 −0.078 [−0.124,−0.028]，均未支持普遍 PCW 優勢。[Stage 4 主報告](../../STAGE4_REPORT.md)
- 【事實】凍結 CLIP 文字塔兩條獨立實驗都明確低於視覺近鄰 anchor：S4_BLINDX 的 CLIP_TEXT−RAW_k3 為 −0.363 [−0.493,−0.237]；S4_WINCLIP 的固定融合−RAW_x30 為 −0.370 [−0.473,−0.270]。[S4_BLINDX](../S4_BLINDX/S4_BLINDX_REPORT.md)；[S4_WINCLIP](../S4_WINCLIP/S4_WINCLIP_REPORT.md)
- 【事實】S4_ADAPT 的凍結 CLIP P3 adapter 在 99 條／59 組 DEV-A 上 VUS-PR Δ=+0.0062 [−0.0069,+0.0187]，沒有證明正向整體轉移；S4_SELECT 的合成注入 per-series selector 比最佳固定設定 PCW_x30 低 0.0507 [−0.0823,−0.0225]。[S4_ADAPT](../S4_ADAPT/S4_ADAPT_REPORT.md)；[S4_SELECT](../S4_SELECT/S4_SELECT_REPORT.md)
- 【事實】S4_TRANS 對 token-space 前文後繼預測意外度，在 MULTI 的 25 組 pilot 中 TS_RAW_K20−RAW_X30 為 −0.031616，未過預登記 screen 而停止。[S4_TRANS](../S4_TRANS/report.md)
- 【推論】文獻中「凍結 backbone」可與可訓練 adapter、少量正常校準或完整領域預訓練並存；因此它不是 Stage 4「同一 CLIP checkpoint、不更新參數」的同義詞。最常見的錯誤外推，是只看到凍結主幹或 benchmark 平均增益，便忽略成功方法所需的額外標籤、reference、正常資料、DomainSet、state channels 或生成器。
- 【推論】CAPS 對 Stage 4 合成偏差議題提供最具體的設計教訓：source anomaly 本身不等於 target anomaly，應隔離可轉移語義並以 target context 重實現；不過它沒有驗證 Stage 4 的 patch geometry，且模型、訓練資料與評估契約皆不同。SHAD 則提供可能的新外部 benchmark，不應拿來重定義已登記的 Stage 4 主判準。
- 【推論】目前沒有任何一篇已核實 NeurIPS 工作同時符合「單變量折線圖、同一個凍結 ViT-B-16-plus-240、Stage 4 的視窗／score/readout／VUS-PR 契約、無新增 task-specific training」四個條件。因此文獻成功不能覆蓋 Stage 4 的負結果，Stage 4 負結果也不能否定這些方法在各自成功條件下的效能。

## 4. 最小後續實驗設計（只設計，不執行）

### 4.1 問題與理由

- 【推論】若只保留一個最接近 frozen-feature 條件、且可用既有 cache 篩選的候選，建議測 VACE 啟發的**局部 embedding 方向異常度**，而不是重試文字塔或訓練 adapter。它與 S4_TRANS 不同：S4_TRANS 衡量「相似前文的後繼是否意外」；這裡只問連續視窗的 feature velocity 是否偏離正常方向 bank，並不做後繼預測。
- 【假說】在部分週期／形態型異常上，凍結 CLIP patch-token 軌跡的方向偏離可能補充 RAW_x30 的位置／稀有度分數；在多事件或 reference 污染嚴重的序列上未必有效，故必須先看 MULTI 主分層且不可用 DEV-A pilot 宣稱確認。

### 4.2 預登記最小規格

1. **資料與樣本**：【推論／設計】只取 DEV-A，最多 40 個不同 group，事前按 MULTI 25、UCR 10、NONUCR 5 分層並固定 seed；不讀 DEV-B／外部確認標籤來選方法或閾值。DEV-A 已曝光，故結果只作探索性 screen。樣本抽取、group 清單、程式雜湊與主要對比先凍結。
2. **模型與特徵**：【推論／設計】凍結相同 `ViT-B-16-plus-240` 與 layer-12 cache；不新增 encoder forward、不訓練任何參數、不修改 detrend/min-max、240 點視窗、readout 或其他 Stage 4 前處理。對每個視窗以固定規則將 15×15 patch tokens 池化為單一單位向量 \(z_w\)；僅取每四個 stride-60 視窗中的一個，形成名義 240 點間隔的軌跡。
3. **候選分數**：【推論／設計】取相鄰非重疊視窗差分 \(v_w=\mathrm{norm}(z_{w+1}-z_w)\)。對每個視窗，以同序列其餘、且時間上不相鄰的 \(v_j\) 建 leave-one-window-out 參考 bank；方向分數為至 cosine 最近三個 bank directions 的平均距離。這是 frozen-CLIP 的 VACE-inspired screen，不是 VACE 論文重現；其 self-reference bank 含異常污染的風險須明確記錄。
4. **唯一主對比**：【推論／設計】RAW_x30 anchor vs. 固定等權 rank-gate：在每條序列內各自將 RAW_x30 與方向分數轉為 percentile rank \(r_x,r_v\)，新分數固定為 \(r_x(1+r_v)\)；不依標籤調權、不搜尋超參數。另報方向分數單獨結果作診斷，不作 Go 判斷。
5. **指標與統計**：【推論／設計】主要指標沿用 Stage 4 lab VUS-PR、slidingWindow=100；AUC-PR 為次要。主要估計量為 MULTI 25 groups 的 paired ΔVUS-PR，次報全部 40 groups 與各 strata；group-paired bootstrap 10,000 次。指標和 sample-level CSV 均保留，完成所有 proxy 運算後才讀評估標籤。
6. **停止／進階門檻**：【假說／規格】只有 MULTI 主對比 Δ≥+0.01 且 95% group-bootstrap CI 下界>0，並且全體差值不低於 −0.01，才考慮另行預登記新資料確認；未達任一條件即停止。不得把 pilot 中的最佳子群、替代 readout 或 post-hoc 公式改作成功結論。
7. **解讀限制**：【推論】即使過 screen，也只代表凍結 CLIP feature 中存在可利用的方向訊號，不能證明 VACE 的訓練幾何機制可移植；若未過，也不否定 VACE 在其 normal-only TSB-AD-M 設定的結果。由於 S4_TRANS 已測得負向的轉移意外度，此候選是低成本的機制區分測試，不是高先驗成功方案。

## 5. 來源索引

### NeurIPS 官方頁面

- [Tiny but Trusted — poster 151460](https://neurips.cc/virtual/2026/poster/151460)
- [dStructAD — poster 150983](https://neurips.cc/virtual/2026/poster/150983)
- [GAPS — poster 150837](https://neurips.cc/virtual/2026/poster/150837)
- [STAR — poster 153598](https://neurips.cc/virtual/2026/poster/153598)
- [CAPS / Supervision Recovery — poster 151678](https://neurips.cc/virtual/2026/poster/151678)
- [Flow+Diff — poster 152468](https://neurips.cc/virtual/2026/poster/152468)
- [VACE — poster 149386](https://neurips.cc/virtual/2026/poster/149386)
- [Detect, Explain, Interpret — poster 139119](https://neurips.cc/virtual/2026/poster/139119)
- [NeurIPS 2026 Downloads](https://neurips.cc/Downloads/2026)

### 論文、作者頁與程式碼

- [Tiny but Trusted arXiv](https://arxiv.org/abs/2605.30344) · [PLAN Lab project/code/data](https://plan-lab.github.io/projects/VisAnom)
- [dStructAD GitHub](https://github.com/dStructAD/dStructAD)
- [STAR arXiv](https://arxiv.org/abs/2510.16014) · [STAR GitHub](https://github.com/chy181/STAR)
- [CAPS arXiv](https://arxiv.org/abs/2609.33610) · [CAPS GitHub](https://github.com/gyf-0623/caps)
- [Flow+Diff GitHub](https://github.com/vanerkz/FlowPlusDiff)
- [VACE arXiv](https://arxiv.org/abs/2605.23504) · [VACE GitHub](https://github.com/ari-dasci/S-VACE)
- [Detect, Explain, Interpret arXiv](https://arxiv.org/abs/2610.01168) · [SHAD GitHub](https://github.com/scality/shad)
- [Anlu arXiv](https://arxiv.org/abs/2610.06180)
- [NCL arXiv](https://arxiv.org/abs/2610.06453)

### 分類清單與本地 Stage 4 證據

- [Jay Alammar：NeurIPS 2026 Time Series 分類](https://jalammar.github.io/neurips_2026/areas/time-series.md) · [Scime：NeurIPS 2026 Time Series 分類](https://atlas.scime.ai/venues/neurips-2026/time-series)
- [Stage 4 主報告](../../STAGE4_REPORT.md) · [S4_BLINDX](../S4_BLINDX/S4_BLINDX_REPORT.md) · [S4_WINCLIP](../S4_WINCLIP/S4_WINCLIP_REPORT.md) · [S4_ADAPT](../S4_ADAPT/S4_ADAPT_REPORT.md) · [S4_SELECT](../S4_SELECT/S4_SELECT_REPORT.md) · [S4_TRANS](../S4_TRANS/report.md)

