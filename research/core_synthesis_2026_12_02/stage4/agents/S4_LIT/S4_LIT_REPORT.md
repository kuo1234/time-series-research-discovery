# Stage 4 文獻與新穎性調查：視覺 patch 自參照 TSAD

## 摘要
- 檢索截止 2026-12-06；本文件只做文獻調查，沒有執行模型、讀取資料集標註或驗證模型分數。
- 「時間序列轉圖像、凍結視覺骨幹、patch 距離／記憶庫」均已有直接 TSAD 先例，不能單獨主張首創。
- 最接近的視覺先例是 ITF-TAD（小波 scalogram + ImageNet 視覺特徵）及 ViT4TS（折線圖 + 多尺度 cross-patch 自參照）。
- ACF 自動選窗至少見於 STAN（2025）；STAN 明確以 ACF 第一個局部低谷後最高局部峰值作為子序列長度。
- 週期折疊也有近年先例：VETime 以 ACF 估 period，並做可追溯的 folding 與 patch-to-time 對齊。
- 因此，新穎性應落在明確的組合、排除時間重疊的參照規則、分數回投影及嚴格操作評估，而非寬泛的「首次視覺 TSAD」。
- 文獻常用 F1-max、最佳閾值或不同資料切分；不能直接等同本研究要求的無標註合法操作點。
- TAB、mTSBench、VUS 與 TSB-AD 支持以資料組、逐序列結果和 range-aware 指標重新評估，但不替任何方法提供獨立實證。
- 目前沒有足夠證據宣稱指定組合已有或沒有完全相同的論文；應定位為「未找到完全同設定先例」，並以後續實驗驗證增量。

## 1. 範圍、研究對象與判讀原則

本調查以 Stage 4 共用 brief 中的 ViT4TS 視覺篩選流程及 OEWK 參照變體為比較對象：序列 detrend／min-max、滑動視窗折線圖、凍結 OpenCLIP patch token、多尺度 patch 距離、跨視窗參照及回投影為逐點分數。[P00] 目標不是重述整個 TSAD 領域，而是檢查下列七類可能的新穎性來源：

1. 1D 序列轉 2D 圖像或週期折疊。
2. ACF／週期估計及自動視窗長度。
3. 凍結視覺預訓練骨幹用於 TSAD。
4. patch 層級特徵、最近鄰及記憶庫分數。
5. 同一測試序列內的自參照／跨視窗比對。
6. 2024–2026 視覺、時間序列與多模態 TSAD 的直接近鄰。
7. 真實資料、基準與操作性評估契約。

判讀分三級：**直接先例**指論文本身在 TSAD 實際採用該機制；**類比先例**指來自影像異常檢測或其他任務，不能當作已驗證的 TSAD 結果；**未找到完全匹配**只表示本輪檢索未確認相同的完整配置，不等於證明不存在。論文作者報告的數字一律標成「作者報告」，不視為獨立複現。

## 2. 七類主題與新穎性判斷

### 2.1 1D 時序轉 2D 視覺表示：已知方向，表示細節仍可研究

- ITF-TAD 將時間序列轉成小波 scalogram，再使用 ImageNet 預訓練視覺特徵進行相似度式檢測；它是直接 TSAD 先例，但影像表徵不是 ViT4TS 的線圖。[L02]
- ViT4TS 使用無裝飾折線圖、重疊視窗與 patch feature map；VISTA 將 STL 的趨勢、季節、殘差轉為 temporal-correlation matrix；VAN-AD 將多變量窗口轉為 variable-time heatmap。[L01, L06, L07]
- VETime 更明確把 period folding、時間索引可追溯性及 patch-to-time 對齊整合；這使「把序列折成影像」不能作為單獨的新穎性主張。[L05]
- 這些表示並不等價：小波圖保留頻率局部結構，線圖便於視覺形態比對，correlation matrix 表示時間點間關係，折疊圖則把跨週期位置放到二維空間。可辯護的研究問題應比較它們保留了哪些異常訊號、時間定位誤差與成本，而非僅比較圖像種類。

**新穎性判斷：**「TS-to-image」為低新穎性；特定的全序列 detrend／正規化、圖像尺度、週期折疊方式與 patch-to-point 聚合之組合，仍可能是增量設計，但需要逐項消融與直接控制組。

### 2.2 ACF 自動視窗與週期折疊：不是首次

- STAN（BTW 2025）直接用 ACF 自動設定子序列長度。論文步驟是計算 ACF、找局部峰谷，再選取「第一個局部低谷之後最高的局部峰值」作為主週期，將該 lag 設為視窗長度；不是把這個值四捨五入到二次方。[L03]
- STAN 的作者報告 UCR 250 條單事件序列中命中 151 條（60.4%）；這是單一事件定位型結果，不能與逐點 VUS-PR 或逐點合法操作點比較。作者也報告固定長度 MERLIN 為 63.6%。[L03]
- VETime 將 ACF 估計的週期用於 adaptive folding，並在非週期樣本設定預設折疊長度（論文所列為 √L）；其 fold 長度還會對齊 ViT patch 尺寸。[L05]
- Ermshaus 等人的視窗選擇回顧與 benchmark 已系統整理多種無監督視窗選擇方法，指出視窗選擇是跨任務的重要設計問題，不限於 TSAD。[L04]
- TSB-AD 的 range-aware 評估視窗也使用自相關類估計；MMPAD 報告在 benchmark 以相同 autocorrelation-based estimator 決定 subsequence length。[L10, L11]

**新穎性判斷：**不能主張首創 ACF 選窗或 ACF 週期折疊。可主張的差異只能是「將哪個 ACF estimator 與 ViT4TS/OEWK 哪個子模組組合」，並需說明何時從 train prefix 估計、何時只讀測試序列，以及非週期序列的 fallback。不可將 STAN 的局部峰值規則描述成研究本身的實作；本輪也沒有對程式碼確認其官方 repo 的具體細節。

### 2.3 凍結視覺骨幹作 TSAD：已有直接論文，但訓練契約不同

- ITF-TAD 是最直接的「training-free image foundation model TSAD」先例：作者使用雙母小波 scalogram、ImageNet 預訓練 Wide ResNet-50-2 中間層特徵與相似度式異常分數，評估 UCR、PSM、MSL、SMAP、SMD。作者報告 UCR 250 個案例命中 150 個；但其評分流程含依標註選最佳 F1 閾值、point adjustment 及 score partitioning，故不代表合法的無標註操作點，也不可直接與本研究排序。[L02]
- VISTA 使用 ImageNet 預訓練 CNN，建立訓練窗口記憶庫並以最近鄰打分；雖然不更新骨幹權重，仍用正常訓練樣本建庫，且論文實驗會搜尋視窗大小、coreset 比例及近鄰數，故不能把「training-free」誤讀為「無 train data、零調參」。[L06]
- VAN-AD 將 ImageNet 預訓練視覺 MAE 用於熱圖重建，提出 ADMM 後處理與 Normalizing Flow；完整方法包含可訓練／依訓練資料擬合的 flow，論文亦區分完整設定與移除 NFM 的 zero-shot variant。[L07]

**新穎性判斷：**凍結 ImageNet 特徵與 TSAD 已有先例。若本研究只在圖像上跑 PatchCore／kNN，核心 novelty 會偏弱；若與同序列自參照、無 train-prefix、視窗排除、對齊分數回投影及新評估契約結合，需精確比較其增量。

### 2.4 Patch 特徵、最近鄰與記憶庫：影像 AD 與 TSAD 都有先例

- ViT4TS 對每視窗擷取 CLIP patch-level penultimate feature，做多尺度 pooling，並對不同視窗中的 patch 做 cosine nearest-neighbor 比對；作者主結果採用較省記憶體的 median-reference 變體。[L01]
- ITF-TAD 直接使用影像中間特徵相似度式打分；VISTA 將預訓練 CNN 特徵存入訓練記憶庫，以最近鄰距離作為分數。[L02, L06]
- PatchCore、AnomalyDINO、MuSc、INP-Former 等視覺異常檢測研究提供 patch nearest-neighbor、記憶庫或無標籤影像互相打分的先例；它們的實驗主要在自然／工業影像，不是時間序列，不應冒充 TSAD 的直接實證。[L12–L15]
- PaAno 是 2026 年 TS-native patch representation 方法：以訓練資料中的 normal patches 建構表示／參照，並非視覺 patch 方法，但表明「patch 化 TS + normal patch 最近鄰」在時間序列領域本身也已有進展。[L16]

**新穎性判斷：**patch 層級特徵與最近鄰都不是新概念。需把 patch 相似度定義清楚：是否跨所有空間位置取 min、跨參照視窗取中位數或第 k 小、是否排除重疊視窗、尺度如何合併，這些細節才是可比較的演算法差異。

### 2.5 同序列自參照：ViT4TS 是直接且高度相關的先例

- ViT4TS 不依賴已標註正常集：它把同一條序列的其他視窗當作參照，先對 query patch 與每個參照視窗的 patch 取最小 cosine distance，再跨參照聚合；主實驗的 median-reference 實作則先對 patch 位置取跨視窗 median，再以 query patch 尋找最近的 reference patch。[L01]
- Stage 4 brief 所述 M0（位置對齊的跨視窗 median memory）與 ViT4TS median-reference 有明顯概念重疊，但資料流與特徵座標是否逐項相同需以實際程式 parity 檢查；本調查不宣稱它們完全等價。[P00, L01]
- OEWK（每個參照視窗跨位置取 min、跨視窗取第 k 小、排除時間重疊）與 ViT4TS 的 all-pairs / median-reference 形式並不相同；但「同序列自參照 + 跨 patch 最近鄰」本身已有直接先例。未找到能證明 OEWK 的完整細節組合已被先前論文逐字提出的來源。
- MuSc 在無標籤影像集合上做 mutual scoring，是跨影像自參照的類比先例；它不是時間序列方法。[L12]

**新穎性判斷：**不應主張「首次用同一序列其他窗口作 normal memory」或「首次 patch cross-window matching」。可將 OEWK 作為相對於 ViT4TS median-reference 的新變體，但要用 leave-one-out、重疊排除、k 值、跨位置／同位置參照的配對消融證明差異不是記憶體或取樣細節。

### 2.6 2024–2026 直接競爭方法：明確區分 zero-shot 與 training-free

| 方法 | 與本題的關係 | 訓練／測試契約及限制 |
|---|---|---|
| ViT4TS / VLM4TS [L01] | 直接視覺 TSAD；patch cross-match 篩選後再由 GPT-4o 等 VLM 全域驗證 | 第一階段是同序列自參照；作者主要報 F1-max。完整 VLM4TS 不是純視覺最近鄰。 |
| VETime [L05] | 直接結合視覺與 TS encoder、ACF adaptive folding、patch-time alignment | 「zero-shot」表示不在目標資料微調，不表示免預訓練；作者用約 0.5B 點合成語料訓練 anomaly-specific 模組。不可和未訓練的 frozen-encoder 方法混作同一契約。 |
| TimeRCD [L08] | TS-native zero-shot foundation model，以相鄰窗口相對差異與合成標註預訓練 | 沒有視覺支線；其 synthetic pretraining 與本研究 self-reference 的資料可用性不同。 |
| VAN-AD [L07] | ImageNet visual MAE + 時序熱圖 + 重建後處理 + density flow | 主要完整設定含 NFM；需分開比較無 NFM variant 與 full-shot 設定。 |
| VisualTimeAnomaly [L09] | 多模態 LLM TSAD benchmark／研究，測試影像、文字及混合輸入 | 是 prompt-based MLLM 路線，含合成 anomaly 測試；不等於凍結 patch 特徵檢索器。 |
| PaAno [L16] | 以 TS-native patch representation 與 normal patch 參照做 TSAD | 非視覺骨幹，適合作為 patch 化／近鄰思想的時間序列控制。 |

另一篇「ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts」是 2025 預印本，但屬視覺語言模型與合成資料微調路線，與免訓練視覺 patch 檢索不等價；在未完成相同 split／label protocol 核對前，只列作相關工作、不用其作者排名作直接比較。[L17]

### 2.7 真實資料與基準：證據強度取決於評估契約

- TAB 收錄 29 個多變量資料集及 1,635 條單變量序列，主張統一評估並指出資料集異質性與常見評分選擇可改變結論。[L18]
- mTSBench 涵蓋 19 個公開資料集、344 條多變量序列及 12 個應用領域，並納入 detector selection；其主要訊息之一是沒有單一方法在所有資料集上勝出。[L19]
- VUS 系列提供 range-aware、threshold-swept 的 PR/ROC 評估；Stage 4 brief 指定 TSB-AD 官方 VUS-PR 作主要排序指標，同時要求 AUC-PR 與合法操作點指標。[L20, P00]
- MMPAD 是 2026 年 TSB-AD Matrix Profile 開源 benchmark 報告，採 tuning split 選 k／維度設定，並報告在 evaluation split 的結果。它是實用的強基線參考，不是 self-reference 視覺方法的獨立驗證；其調參設計也不等同於無標註測試操作點。[L11]
- 不同論文使用的 UCR top-1、F1-max、最佳 F1 閾值、point adjustment、VUS-PR 或作者自行選擇的視窗，測量的不是同一件事。即使資料集名稱相同，若 split、時間座標、標註粒度及 threshold access 不同，也不得把表格數字直接排成單一 leaderboard。

**建議採用的研究契約（依共用 brief）：**

1. 保留 ViT4TS 上游 FIXED/M0 anchor 與 OEWK anchor；先確認輸入、時間座標及逐點分數與既有結果 parity。[P00]
2. 每個結果標明資料可用性：`zero-shot self-reference`、`normal train-prefix reference`、跨序列正常校準或監督；「zero-shot」不能掩蓋 synthetic pretraining。
3. 主要排序採 TSB-AD 官方 VUS-PR 與既定 sliding-window 慣例；另報 AUC-PR、逐序列結果及資料組級彙整。[P00, L18–L20]
4. 閾值不可用該測試序列標註或最佳 F1 決定。事件召回、point FAR、false episodes 的操作點只可由該序列正常 train-prefix 或其他序列正常資料校準；Matched-FP 僅作分開標示的標註輔助診斷。[P00]
5. 強基線包含 NUM_knn1_m4、依 `find_length`／多尺度的 Matrix Profile discord、Sub-PCA、POLY、IForest、KShapeAD 及同成本控制；統計單位為資料組，同時保留逐序列、來源及資料族群。[P00]
6. Stage 4 新確認集在凍結前不可讀標註、跑偵測器或渲染；歷史曝光資料只能作開發與診斷，不能當新獨立確認集。[P00]

## 3. 新穎性矩陣

| 候選主張 | 文獻狀態 | 判斷 |
|---|---|---|
| 首次把時間序列轉成圖像做異常檢測 | ITF-TAD、VISTA、VAN-AD、ViT4TS 等直接先例 | **不可主張** |
| 首次使用 ACF 自動決定窗口／週期折疊 | STAN、VETime 及 benchmark 評估器已有先例 | **不可主張** |
| 首次使用預訓練視覺 backbone／patch 特徵／近鄰分數 | ITF-TAD、ViT4TS、VISTA；影像 AD 另有 PatchCore 系方法 | **不可主張** |
| 首次在同一條序列內跨窗口找 patch 參照 | ViT4TS 是直接先例 | **不可主張** |
| OEWK 的確切參照次序：逐參照視窗跨位置 min、跨視窗第 k 小、排除時間重疊 | 本輪未找到完全同設定論文；與 ViT4TS 的參照族群高度相關 | **可主張為具體變體，不能宣稱首創整個思路** |
| 將現有 ViT4TS/OEWK 與多尺度回投影、校準與真實資料組級確認結合 | 文獻存在各個分件；沒有在本輪確認同一完整契約的直接論文 | **可能是組合／評估貢獻，需實證與文獻持續檢索** |
| 在新、來源可信且封存的真實資料上優於強基線，並在合法門檻下保有事件召回／可控 FAR | 目前沒有本調查可引用的 Stage 4 結果 | **尚未成立；屬待驗證的主要經驗主張** |

**最保守而可辯護的定位：**不是「第一個視覺 TSAD」或「第一個 ACF patch 方法」，而是檢驗一個具體的、同序列 patch 自參照變體，是否在固定且無標註洩漏的評估契約下，相對 ViT4TS anchor、Matrix Profile discord 與 TSAD 強基線帶來可重現增量。

## 4. 重要限制與待核實項

- 本輪已直接核讀 STAN 論文 PDF，取得 ACF 選窗的精確規則；但 TU Berlin 官方 GitLab 對自動抓取回傳安全驗證頁，**未核讀程式碼**。論文方法與官方實作狀態分開記錄。[L03]
- `arXiv:2603.26842v3` 的論文為 **VAN-AD**，不是 SPIRAL。[L07] 本輪以 SPIRAL、TSAD、ACF 等組合詞搜尋，未找到可確認的 SPIRAL-TSAD／ACF 選窗論文；這是「未確認」，不是「證明不存在」。
- ITF-TAD、STAN、VLM4TS、VETime、VAN-AD 的報告數字來自各自作者設定；方法是否使用同一 benchmark split、閾值資訊與標註調整，必須逐篇核對，不能跨論文直接比較。
- VISTA 的論文聲稱將釋出程式碼，但本輪未確認可用官方 repo；其實驗中有 grid search，故本文依方法和資料契約描述，不照搬「training-free」作為無調參的同義詞。[L06]
- 本文未窮盡所有 2026 新發表文獻，也沒有做 citation graph／系統性回顧；優先核對摘要中列出的直接近鄰和公開一手來源。

## 5. 結論

### 【事實】
- ViT4TS 已公開 patch-level、多尺度、跨窗口視覺自參照，且主結果採 median-reference 版本。[L01]
- ITF-TAD 已公開小波圖與 ImageNet 視覺特徵用於 training-free TSAD；STAN 已公開 ACF 自動子序列長度規則；VETime 已公開 ACF adaptive folding 與時間對齊。[L02, L03, L05]
- 各直接先例的訓練資料、參照來源與指標不同；單看論文表格不能得出本研究在同契約上的優劣。[L01–L11]
- 這份調查沒有跑模型、沒有使用 Stage 4 確認資料，也不提供方法勝負或新穎性「已成立」的實驗判決。

### 【推論】
- 單一組件新穎性低；相較於直接先例，應把主要方法差異限縮在 OEWK 的鄰居聚合／時間重疊排除與多尺度逐點映射。
- 即使該細節組合未找到完全相同的先例，若未在相同資料與合法評估契約下優於簡單自參照、PatchCore/ITF-TAD 型、Matrix Profile 與 TSAD 強基線，仍不足以形成強論文貢獻。
- 最可能具說服力的貢獻是「可操作的評估契約 + 新真實資料組級證據 + 可診斷的自參照變體」，而非用 F1-max／oracle threshold 重述既有視覺 TSAD 成績。

### 【假說】
- 排除時間重疊的參照窗並用第 k 小距離，可能降低近重複 patch 的自我匹配，改善罕見型態辨識；也可能丟掉真正相似的正常參照，令稀有正常週期產生更多誤報。
- 以週期／ACF 導引視窗或折疊，可能更適合有穩定週期的序列；在非週期、週期漂移或長期趨勢明顯的序列可能不如固定窗口或多尺度 discord。
- 視覺特徵的增量若存在，可能集中在形態異常與跨視窗重複結構；若真實增量只出現在 oracle threshold 或 point adjustment，則不支持實務或方法新穎性。

## 6. 最終摘要（12 行）

1. 直接先例已覆蓋視覺 TSAD、patch 最近鄰、同序列跨窗比對、ImageNet 特徵、ACF 選窗與 ACF 週期折疊。
2. ViT4TS 是同序列 patch 自參照最直接的比較對象；ITF-TAD 是小波圖 + 視覺預訓練的直接對象。
3. STAN 的選窗規則是 ACF 第一個局部低谷後最高局部峰值，不是二次方取整。
4. VETime 是以 synthetic pretraining 換取 target-domain zero-shot 的視覺—時間序列方法，不等同 training-free。
5. 因此「首創 visual TSAD／首創 ACF／首創 self-reference」都不成立。
6. 可檢驗的增量是 OEWK 的跨位置 min、跨窗第 k 小及重疊排除，再加上多尺度回投影。
7. 必須和 ViT4TS M0/OEWK anchor、簡單 self-reference、周期尺度 Matrix Profile 及 TSAD 強基線同契約比較。
8. TSB-AD VUS-PR 應為主要排序指標；同時報逐序列、資料組及 AUC-PR。
9. 閾值只可用正常 train-prefix 或外部正常資料校準，不得以測試標註挑最佳 F1。
10. 作者報告的跨論文分數不是獨立複現，也不可當成相同 benchmark 排名。
11. 本輪未讀確認集、未執行模型；沒有提出實驗效果結論。
12. 論文貢獻仍須由新真實資料組級確認及可操作的合法門檻結果支持。

## 7. 參考來源

來源代碼、來源類型、官方程式碼狀態及可支持的主張整理在同目錄 `sources.csv`。以下是報告內引用索引：

- [P00] Stage 4 共用 brief（研究對象、資料限制、評估與交付規格）。
- [L01] He, Alnegheimish & Reimherr, *Harnessing Vision-Language Models for Time Series Anomaly Detection*（ViT4TS/VLM4TS）。
- [L02] Namura & Ichikawa, *Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models*（ITF-TAD）。
- [L03] Blagov, Muñiz-Cuza & Boehm, *Fast, Parameter-free Time Series Anomaly Detection*（STAN）。
- [L04] Ermshaus, Schäfer & Leser, *Window Size Selection in Unsupervised Time Series Analytics: A Review and Benchmark*。
- [L05] Yang et al., *VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection*。
- [L06] Chin et al., *VISTA: Unsupervised 2D Temporal Dependency Representations for Time Series Anomaly Detection*。
- [L07] Chen et al., *VAN-AD: Visual Masked Autoencoder with Normalizing Flow for Time Series Anomaly Detection*。
- [L08] Lan et al., *Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy*（TimeRCD）。
- [L09] Xu et al., *Can Multimodal LLMs Perform Time Series Anomaly Detection?*（VisualTimeAnomaly）。
- [L10] Liu & Paparrizos, *The Elephant in the Room: Towards a Reliable Time-Series Anomaly Detection Benchmark*（TSB-AD）。
- [L11] Yeh, *Matrix Profile for Time-Series Anomaly Detection: A Reproducible Open-Source Benchmark on TSB-AD*（MMPAD）。
- [L12] Li et al., *MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images*（影像類比）。
- [L13] Damm & Laszkiewicz, *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2*（影像類比）。
- [L14] *Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection*（INP-Former，影像類比）。
- [L15] Roth et al., *Towards Total Recall in Industrial Anomaly Detection*（PatchCore，影像 AD 類比）。
- [L16] Park & Kang, *PaAno: Patch-Based Representation Learning for Time-Series Anomaly Detection*（TS-native patch 近鄰）。
- [L17] *ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts*（相關但非同訓練契約的 2025 預印本）。
- [L18] Qiu et al., *TAB: Unified Benchmarking of Time Series Anomaly Detection Methods*。
- [L19] Zhou, Brif & Lourentzou, *mTSBench: Benchmarking Multivariate Time Series Anomaly Detection and Model Selection at Scale*。
- [L20] Boniol et al., *VUS: Effective and Efficient Accuracy Measures for Time-Series Anomaly Detection*。
