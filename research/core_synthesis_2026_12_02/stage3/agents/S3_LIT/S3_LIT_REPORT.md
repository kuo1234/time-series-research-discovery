# S3_LIT｜ViT4TS 廣泛文獻與新穎性審查
查核基準日：2026-12-05  
執行模型：`openai/gpt-6-luna`；本環境未提供可獨立核實的 reasoning variant，`xhigh` 不予宣稱。  
範圍：以 Stage 3 brief 的 ViT4TS pipeline 為基準，補查六個相鄰研究領域及 2025–2026 來源；不是窮盡性搜尋、專利檢索、法律優先權意見或效能實驗。  

## 摘要

1. 【事實】ViT4TS 已包含重疊視窗、同序列 reference views、多尺度 L/M/P 分數讀出與 overlap stitch；它們本身不是新元件。[S3-01]
2. 【事實】Coulaud et al. 的 reconstruction-TSAD 已直接比較 overlapping inference 與覆蓋同點分數平均，報告最高約 28% 相對提升；它不是 ViT4TS 的事件條件化歸因。[S3-06]
3. 【事實】跨 tile 同位置輸出差異、mask/replace/rescore、視覺 TSAD、異常 context window、reference-conditioned TSAD、多視角分數融合及正常性記憶各有先例。[S3-02, S3-03, S3-05–S18, S3-24]
4. 【事實】2026 新近工作包括 VETime、VisualTimeAnomaly、FlowFuse、NCL、ReFi-TS、LARM/ALARM；ReFi-TS 官方 repo 與 MIT 授權已確認，FlowFuse 論文列出的 repo URL 查核回傳 404。[S3-02–S3-03, S3-08–S10, S3-14]
5. 【推論】一般性的畫圖／局部脈絡／記憶／分數融合／重疊平均新穎性風險高；最可辯護但仍屬中等風險的方向，是「同一 timestamp × 多個 covering views × 共窗事件狀態」的未 stitch 分數分解與受控路徑識別。
6. 【方法界線】Stage 3 brief 未定義原提案機制 (a)–(d)。本報告僅以 renderer／query-context／reference-memory／readout-stitch 作操作性對應，不代表原提案定義。
7. 本輪只做文獻與公開來源查核；未執行先例程式、未跑模型／CLIP encode、未訓練、未讀取 CONFIRM，亦未 commit／push／merge。

## 1. 查核口徑與研究基準

Stage 3 brief 將基準流程界定為：T=1440 的時間序列先全域 detrend 與 min-max；切為 21 個 240 點、stride 60 視窗並渲染成 240×240 灰階折線圖；凍結 OpenCLIP ViT-B-16-plus-240 取得 15×15 patch tokens；以同序列不重疊 reference views 做 OEWK kNN（k=3）；平均 L/M/P 多尺度距離圖，逐欄取前 25% rows 平均成每個 view 的時間點分數，再對涵蓋同點的 views 平均 stitch。[S3-01；Stage 3 brief §1]

這是本報告比較契約，不表示每個論文／repo variant 都使用相同影像尺寸或相同讀出。尤其 VLM4TS repo `main` 的使用範例預設 `window_size=224`；不得與 brief 的 240×240 研究設定默默混用。[S3-01]

- **全文深度**：`FT-targeted` 代表查讀支持本報告主張的方法／結果／限制段落，不代表逐字逐頁讀完；`FT-partial` 代表只讀摘要或特定段落。
- **程式狀態**：`CODE-targeted` 僅表示檢視 README、指定程式或 artifact metadata；不等於完整 source audit 或重現。`not confirmed`／404 只描述本次查核，不能推論程式不存在。
- **證據分層**：【事實】限原始論文、官方 repo 或 brief 可直接支持的敘述；【推論】為先例與本題的比較；【假說】是待實驗檢驗的機制。
- 完整來源、URL、閱讀深度及程式狀態見 [`sources.csv`](sources.csv)。Stage 2 已查核的近鄰另見 [`S2D_LITERATURE_REPORT.md`](../../../stage2/agents/S2D_lit/S2D_LITERATURE_REPORT.md)。

## 2. 六個領域：元件先例與新穎性界線

| 領域 | 主要先例及可支持的重疊 | 對 ViT4TS 問題的邊界 | 元件新穎性風險 |
|---|---|---|---|
| **1. 視覺化時間序列／ViT、VLM TSAD** | ViT4TS 將序列畫成短窗影像，以 frozen ViT 跨 patch 比較；VETime 加 temporal alignment、anomaly-window contrastive learning 及動態多模態融合；VisualTimeAnomaly 評估點、區間、變量及不規則序列；WWW’26 的 *ViTs* 以合成圖文資料與三階段微調處理不同長度序列；VAN-AD 亦討論長異常佔滿視窗時 local perception 可能失效。[S3-01, S3-02, S3-03, S3-04, S3-17] | 【事實】視覺 TSAD、短窗局部偵測、全域脈絡和時間定位已有人研究；VETime 的 anomaly context window 與跨模態融合，已涵蓋「事件周邊脈絡」概念。【推論】這些工作未提出 brief 所定義的同點多 covering views 中，強弱共存事件對 ViT4TS 中間分數的分量分解與路徑識別。 | **高**：換 renderer、增加時間映射或加一般 context 不足以構成核心新穎點。 |
| **2. 弱監督定位、時間脈絡與異常事件建模** | TAIL-MIL 從 bag-level labels 學時間點與變量 instance localization；VETime 對短點異常及長 context anomaly 設計 intra-/inter-window contrastive learning；Anlu 讓同一 query 在不同 normal references 下接受反事實標籤；Time-RCD 使用 relative context discrepancy；WinCLIP 有 context-excluding masked windows；Conditional Attribution 以相似正常 reference 對輸入時間／特徵做 attribution。[S3-02, S3-05, S3-11, S3-12, S3-13, S3-23] | 【事實】異常定位、事件脈絡、context exclusion 和 reference-conditioned 判斷不是空白問題。【推論】上述模型的監督單位分別是 MIL bag/instance、訓練用 anomaly window、query/reference 正常規則、數值相對脈絡或輸入 attribution；不等同對 frozen ViT4TS 的同一點輸出做共窗事件歸因。 | **高**：弱監督定位、局部 context、counterfactual TSAD 各有先例；本題差異若存在，應限於輸出單位與可識別設計。 |
| **3. Overlap inference、window consistency 與 stitching** | ViT4TS 已做 overlap mean；Coulaud et al. 系統比較 reconstruction-TSAD inference stride，對涵蓋同點的 reconstruction errors 平均，報告平均最高約 +28% 相對增益；Buglakova et al. 定義 valid-overlap 中同位置 tile mismatch；BoundarySupport 以改變背景後 pixel-preserved 鄰域特徵補 normal support。[S3-01, S3-06, S3-07, S3-24] | 【事實】重疊讀取、同點跨 view 差異診斷及視窗聚合各有直接先例。【推論】Coulaud 的結果是重建式 detector 的 stride/aggregation 效果，不可寫成 ViT4TS 事件歸因；tile mismatch 是分割預測一致性診斷，也不是 TSAD 事件反事實。 | **高**：單純 mean/min/max、改 stride、跨窗 dispersion 或「同點不同窗不一致」不能主張新。 |
| **4. 多視角表徵與異常分數融合** | FlowFuse 將 temporal/frequency、clustering/reconstruction 四種 detector 分數以 coupling flows 融合，並以分歧估計不確定性；VETime 融合 temporal/visual features；ReFi-TS 兩階段融合深層差異、全域 ReFi rarity、局部 ReFi disaffinity。FE-CLIP 與 FreqAnchorAD 另已在影像 AD 研究頻率增強／頻率錨定。[S3-02, S3-08, S3-10, S3-21, S3-22] | 【事實】多 view 分數融合、非線性 joint score model、分歧/不確定性、兩階段融合與頻率分支已有直接方法先例。【推論】這些 view 通常是 detector、模態或表徵分支；不是同一模型相同 timestamp 的一組重疊窗輸出，在控制 nuisance 後依共窗事件狀態分解。影像頻率先例也不能證明 temporal frequency 效能。 | **高**：只做多視角／分數融合、加頻率支路或用 disagreement 當信心不足。 |
| **5. Normal memory、reference conditioning 與 frozen representation adaptation** | VISTA 使用 normal feature memory；Anlu 使用 reference-conditioned counterfactual supervision；NCL 由少量 normal patch features 建 normality subspace，再以 PatchNT/ConNC 校正 frozen TSFM；ReFi-TS 將 temporal relational fingerprints 對齊到深層 patch 表徵與 normal modes；Conditional Attribution 使用條件式正常參照；BoundarySupport 使用改變背景後 pixel-preserved features 作 normal support。[S3-09, S3-10, S3-11, S3-13, S3-16, S3-24] | 【事實】正常記憶、條件參考、正常性空間、patch 統計關係與 frozen-feature 修正都有先例。【推論】本題的 same-series、window-disjoint OEWK kNN memory 可能受異常視窗污染，是待驗證的 ViT4TS 特定路徑；不能由別篇有 memory 就推論 memory contamination 已證實。BoundarySupport 的 pixel-preserved 也不代表 embedding 不變。 | **高**：memory、reference、normality constraint 或局部統計特徵本身不新；對同一 query 固定/移除 reference 的輸出識別可能保有中等風險。 |
| **6. 讀出、評估與誤報代價** | ViT4TS 已有 L/M/P 多尺度、top-row column aggregation、overlap stitch 及後處理；MMA DAF 已 mask/replace/rescore 以減少鄰域誤報；LARM/ALARM 形式化時間序列評估 metric 性質；Coulaud 顯示 inference 方案會改變 model 排名。[S3-01, S3-06, S3-14–S15] | 【事實】分數後處理、異常替換後重評及時間序列指標選擇已有文獻。【推論】新方法應優先報 stitch 前的各 view 原始分數，避免將插值、EWMA、threshold 或 event metric 效果誤解為 ViT representation 的變化；LARM/ALARM 是評估工具，不是 detector 證據。 | **高**：換 readout/threshold/smoothing 或 mask-rescore 單獨不新；精確的事件條件化輸出分解仍屬中等風險。 |

### 元件／機制層級對照

因 brief 沒有提供原提案 (a)–(d) 的正式定義，以下只採可操作的審查標籤：

| 審查標籤（非原提案定義） | 相鄰先例 | 審查判斷 |
|---|---|---|
| **(a) Renderer／影像生成** | ViT4TS/VLM4TS 的線圖視窗；VETime 的 traceable image conversion；VisualTimeAnomaly 與 *ViTs* 的影像輸入／縮放。[S3-01, S3-02, S3-03, S3-04] | 圖像化與 rescaling 不是新。需固定 brief 的全域 detrend/min-max、y 範圍、240×240 與繪圖像素，將 renderer 重估和固定 renderer 分成不同干預。 |
| **(b) Query-context／token interaction** | ViT4TS global ViT attention 與 L/M/P pooling；VETime context window / temporal alignment；AnomalyCLIP DPAM、SCRA-CLIP context deviation、α-entmax CLIP attention。[S3-01, S3-02, S3-18, S3-19, S3-20] | attention surgery、局部 context、deviation/gated residual 有密集影像先例。可測其是否造成本任務中的共窗效應，不可直接宣稱 halo 由 attention 導致。 |
| **(c) Reference-memory** | ViT4TS same-series disjoint-view OEWK；VISTA normal memory；Anlu counterfactual reference；NCL normal subspace；ReFi-TS normal modes；BoundarySupport pixel-preserved support。[S3-01, S3-09, S3-10, S3-11, S3-16, S3-24] | memory contamination 是合理但未證實的候選機制。對照須在 query token 固定時只改 reference 集合，避免 renderer/encoder 同時改變。 |
| **(d) Readout／stitch** | ViT4TS multiscale pooling + overlap mean；Coulaud overlap reconstruction score average；Buglakova tile mismatch；FlowFuse multi-view score fusion；MMA rescore。[S3-01, S3-06, S3-07, S3-08, S3-15] | overlap aggregation 和分數融合皆非首創。貢獻須放在 stitch 前 score decomposition 及控制讀出，而非新造一種平均算子。 |

## 3. 新穎性判斷

### 【事實】

1. **ViT4TS 的上下游路徑本身已複合。** brief 定義 renderer、重疊 windows、同序列 reference memory、OEWK kNN、多尺度 LMP、column aggregation 與 stitch。比較候選時須 pin 240×240 pipeline；官方 repo `main` wrapper 預設 224，不能混稱同一設定。[S3-01]
2. **Overlap score aggregation 已有 TSAD 實證。** Coulaud et al. 在 reconstruction-based univariate TSAD 中研究不同 inference stride 與 overlap errors 的 pointwise averaging；其最高約 +28% 是該論文設定的 benchmark 相對效能，不能移植成 ViT4TS 效果或事件歸因主張。[S3-06]
3. **Tile mismatch 先佔了廣義同點 view disagreement。** Buglakova et al. 比較有效重疊區相同位置預測，故「跨窗同點分數分散度」單獨不足以新穎。[S3-07]
4. **mask-and-rescore 不是新算子。** MMA DAF 由初始 score 定位疑似異常區，替換後再次重建／評分，以緩解鄰近正常區 false alarms。[S3-15]
5. **多 view fusion 與 disagreement 已出現。** FlowFuse 以 coupling-flow 學四組 TSAD score 的 joint distribution，並利用 ensemble disagreement 表示不確定性；不等同跨 covering-view 的事件條件化解釋。[S3-08]
6. **新近視覺 TSAD 涵蓋的面向更廣。** VETime 已結合 time/vision alignment、anomaly-window contrastive learning 與 adaptive fusion；VisualTimeAnomaly 提供不同 anomaly granularity 的 MLLM benchmark；*ViTs* 研究長序列影像重縮放與微調。[S3-02, S3-03, S3-04]
7. **實作狀態各異。** ReFi-TS repo 宣告 MIT 並有 training/scoring entry points；NCL 未在有限檢索中確認官方 repo；FlowFuse 論文列出的 GitHub URL 回傳 404；VisualTimeAnomaly 的 paper/arXiv v2 為 WWW’26，而 repo README 尚寫 WWW’25；這些均須按查核狀態陳述，不推斷不存在。[S3-03, S3-08–S10]
8. 【假說】強事件可能透過 query-context、renderer、reference memory 或 readout 分別抬高鄰近正常分數、壓低同窗弱事件分數；本輪文獻審查不能證明哪一條路徑存在或為主因。

### 【推論】目前較能守住的主張邊界

在有限查核範圍內，較有辨識度的研究對象是對每個 timestamp \(t\)，保留每個 covering view \(j\) 的 stitch 前分數 \(s_{j,t}\)，將「跨窗穩定項」與「同窗事件狀態相關項」分開估計，再以受控干預辨認 renderer、query-context、reference-memory、readout 的來源。建議的審慎措辭：

> 「既有研究已涵蓋重疊視窗聚合、同位置 tile mismatch、異常區修補重評、多視角分數融合及 reference-conditioned TSAD。本研究不主張上述元件首創；我們研究的是，在固定 ViT4TS 契約下，如何對同一時間點的 covering-view 中間分數依共窗事件狀態分解，並透過路徑受控對照定位分數變化來源。就本次列明的查核來源，未找到完全相同的 TSAD formulation；此為有限查核結果，不是全球優先權判定。」

不宜主張：首次做 overlap score mean / mismatch、首次使用 context 或 memory、首次 mask-and-rescore、首次 counterfactual TSAD、首次 CLIP local attention，或「attention halo 已被證實」。把已知元件組合起來也不自動構成方法新穎性。

## 4. 建議研究方向與可識別性要求

1. **先定義估計量。** 例如 \(s_{j,t}=\mu_t+\beta^\top e_j+\gamma^\top p_{j,t}+\epsilon_{j,t}\)：\(\mu_t\) 是同點跨 view 的穩定項，\(e_j\) 表示共窗事件狀態，\(p_{j,t}\) 控制 query 在 window 內位置、視窗邊界與其他預先指定 nuisance。自然 placements 的 \(\beta\) 只能解讀為條件關聯；不要稱為因果分量。
2. **優先用配對路徑干預，而非直接改 detector。** 同 base、同 timestamp、成對 placements；比較原始 view 與固定 global renderer 下移除／替代鄰近事件的 view；另做 renderer 重估、query token 固定下的 memory leave-out、以及固定中間分數的 readout/stitch ablation。一次只改一條路徑，記錄輸入和中間表示差異。
3. **保留主模型能力為明確判準。** 對短弱異常定位之外，同步評估強／長事件覆蓋、SHIFT128 inner64、正常 point FAR、false-alarm episodes、VUS-PR。降低 halo 若以犧牲長事件內部覆蓋或提高誤報為代價，不能算無條件改善。
4. **label-free routing 必須對所有條件相同。** N0、N1、BEN、W、S、WS 與 scope 都走同一路徑；不得依標籤、事件類別或 cache 是否存在決定是否修補。合法門檻採 brief 規定的 outer leave-one-base-out normal calibration；matched-FP 只列診斷。
5. **統計單位用 base，不把 timestamp/view 當獨立樣本。** 延用 brief 的 base 等權、paired base bootstrap 95% CI 與正／負 base 數；並保留 BASE_LMP、BASE_P、NUM_knn1_m4、ZFUSE_NUM 及對應同成本控制。LARM/ALARM 可作補充的事件評估候選，不替代 brief 必報指標。[S3-14]
6. **只有歸因穩定後再測修正器。** V-V/self-correlation、α-entmax、局部 context 或小型 identity-preserving adapter 都應先視為已有元件的機制介入；若固定路徑測試無法跨 base 重現，就不應把 attention halo 當核心故事。[S3-18, S3-19, S3-20]

## 5. 結論

### 【事實】

- 六個涵蓋領域均有已發表或 2025–2026 近鄰；最直接的部分先例包括 ViT4TS 自身 overlap stitch、Coulaud overlap reconstruction inference、Buglakova tile mismatch、MMA DAF、FlowFuse score fusion、VETime anomaly windows，以及 Anlu/NCL/ReFi-TS 的條件 reference／normality learning。[S3-01–S15]
- 本輪沒有執行任何文獻程式或 detector，也沒有產生新增效能證據。

### 【推論】

- 低風險主張不在「新 renderer、context、memory、attention 或融合器」，而在有明確 estimand、配對單位與路徑控制的同點跨 covering-view 輸出分解。其新穎性風險評為**中**而非低：tile mismatch、overlap averaging、context/rescore 與 counterfactual 各覆蓋一部分。
- 研究順序應是先辨認哪條路徑造成弱事件定位或 halo 誤報，再決定是否修正；不可預設 context halo 是唯一原因。

### 【假說】

- 若共窗事件效應在控制 window position 後仍跨 base 穩定，且固定 renderer、固定 query 下的 memory/readout 對照能將變化定位到單一路徑，才值得提出對應的 deployable correction。若效果只存在於 stitch 後、特定 renderer 或少數 base，應收斂成 readout sensitivity／失效診斷，不宣稱普遍 halo 解法。
