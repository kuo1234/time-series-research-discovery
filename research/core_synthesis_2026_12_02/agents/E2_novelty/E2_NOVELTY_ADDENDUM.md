# E2｜候選 1、3、4、6 新穎性補充查核

**查核基準日：2026-12-02**

## 摘要

1. 候選編號沿用本次指定標籤；共用 `AGENT_BRIEF.md` 未凍結正式候選清單，本補充不把編號升格為正式決議。
2. **候選 1 的最近先例是 BoundarySupport，且重疊度高。**它以合成異常改變背景脈絡，再把像素未變鄰近位置的脈絡化特徵作 normal memory／重建目標；這比單純合成異常訓練負例更接近候選核心。[E2-12][FT][CODE]
3. 必須區分「鄰近 patch 像素未改」與「patch embedding 未改」：BoundarySupport 排除像素足跡受改動的 token，但在完整改變後影像上編碼，保留位置的特徵**可以且預期會因 context 改變**。[E2-12][FT]
4. **候選 3 的元件已有分散先例：**CFA 用凍結預訓練 CNN 上可訓練 descriptor 與 hard-negative feature；AnoMix 用凍結教師分數作 TSAD pairwise ranking distillation；SimpleNet 用 frozen feature extractor、feature adapter 與合成特徵負例。[E2-13][E2-14][E2-15][FT]
5. **候選 4 的 CLIP attention 改造先例密集。**AnomalyCLIP、SCLIP、ClearCLIP、ProxyCLIP、NACLIP 均改動／重組 CLIP attention 或末層路徑；主要評估是影像 dense prediction，不能據此推論能安全降低 ViT4TS halo。[E2-16–E2-20][FT]
6. **候選 6 的視覺式 TSAD 與異常脈絡並非空白。**VETime 有 Point／Context／Mixed 分類及單一連續異常周圍的 context window；VISTA 有視覺化時間依賴與 normal memory；VAN-AD 處理 sliding-window 局部感受野及整窗長異常。[E2-21–E2-23][FT]
7. 但上述來源均未等同於「同一 timestamp 的多個 ViT4TS covering windows，依強弱共窗狀態分解分數並對 renderer／query／memory／readout 做配對歸因」；這只能說本次有限查核未見完全相同設計，不是全球首創證明。

## 1. 範圍、證據與判斷口徑

本補充依本次要求查核候選 1、3、4、6；按既有研究脈絡將其理解為：(1) 合成異常脈絡及鄰近正常支持；(3) 凍結 backbone 的 hard-negative／ranking-distillation adapter；(4) CLIP attention 修改；(6) 視覺式 TSAD 對混合異常、halo、memory/context 的處理。若候選實際定義不同，需先對齊定義再更新比較。共用 brief 未凍結候選清單；原報告及既有研究材料未更動。

- **[FT]** 讀取原始論文全文中的方法、實驗或限制段落；不代表逐頁通讀。
- **[CODE]** 查核作者／官方程式之 README、相關程式或檔案；只支持表列範圍，不等於完整 code audit。
- **[ABS]** 只讀摘要或搜尋摘錄。
- **[META]** 查核發布頁、GitHub 頁／檔案狀態或授權線索；論文授權不等於軟體授權。
- 「高風險」指候選所述算子或概念已有直接／密集先例；「中風險」表示需靠明確問題定義和識別設計區隔。這是有限文獻比對，不是法律優先權或可專利性意見。

## 2. 候選 1｜合成異常背景下的鄰近正常支持

### 2.1 先例與必須拆開的兩種做法

| 做法 | 已查核先例 | 與候選 1 的關係 |
|---|---|---|
| 合成異常作**訓練負例** | SimpleNet 凍結預訓練 feature extractor，以淺層 feature adapter 轉換特徵；在特徵空間對正常特徵加入 Gaussian noise 生成 anomaly features，訓練 discriminator 區分正常／異常；合成器在 inference 捨棄。[E2-13][FT][CODE] CFA 則以凍結預訓練 CNN 特徵、可訓練 patch descriptor 及記憶特徵形成 hypersphere，另以排名在 normal neighbors 之後的 hard-negative features 作排斥訊號。[E2-14][FT][CODE] | 這一類是讓**異常合成物／特徵充當負例或排斥對象**；並不等同於將異常周邊的 patch 當 normal memory。僅主張「合成異常訓練負例」新穎性低。 |
| 合成異常改變背景，**保留鄰近位置作 normal 支持** | BoundarySupport 從 clean image 合成缺陷以改變 context，排除落入 nominal insertion 或 RGB 實際改動區域的 token；將剩餘 pixel-preserved 鄰近位置上、由**完整 altered-context image 編碼所得**的特徵，加入固定容量 normal memory，或作 reconstruction auxiliary target；inference 不變。[E2-12][FT][CODE] | 若候選也用合成強事件／異常作 context intervention，然後把事件本體以外、像素未直接改動位置的 contextualized patch features 當 normal memory，這是直接且高度相關的先例。不能只以「從影像異常移植到時間序列圖」作充分方法區隔。 |

### 2.2 「未改變」的精確含義、差異與風險

BoundarySupport 的「preserved」是**像素／輸入位置未直接改動**，不是「Transformer 輸出 embedding 保持原值」：論文明確將完整合成影像送入 contextual encoder，受保留位置的 feature identity 正是 altered-context feature，並以 matched feature-identity control 和固定 memory budget 檢查其作用。[E2-12][FT] 因此候選應把兩件事分開寫：

1. **空間位置／像素未變：**該 patch 的原始圖像足跡沒有被合成事件直接覆寫。
2. **表示／token 未變：**同位置的 CLIP token 在異常存在與移除時相同。這是更強、且不能由像素未變推出的命題；全域 self-attention 可能讓它改變。

若候選刻意只把**原始 clean-view embedding**加入 memory，並不把異常背景下重新編碼的 contextualized feature 加入，與 BoundarySupport 的關鍵表示機制不同；若候選用異常背景重新編碼保留 patch，則在「用 altered context 暴露 normal features」及 memory 支持上相似度高。另需和既有 anomaly-mask/reconstruct/rescore 分開：那類方法把可疑異常移除／替換以減少鄰域污染，目的不是從異常背景**收集新增 normal 支持**。

**主要新穎性風險：**BoundarySupport 已是高度相關的跨領域先例，且含「synthetic context intervention → 排除改動足跡 → 鄰近 normal 支持 → 固定 memory budget」整條方法鏈；單獨把 renderer 換成 time-series plot 不足以建立方法新意。領域差異仍可能重要但須實測：plot 的線段、背景尺度與全域 y-range 可能造成不同的遠距影響；CLIP self-attention 的 embedding shift 也不等於 BoundarySupport 的 DINOv2 feature shift。像素級不變更不能當成表示不變或標籤正確的保證。

**候選至少要做的區隔／驗證：**

- 明確設定兩個獨立 arms：合成事件作 anomaly **negative**；以及事件外像素保留位置的 altered-context feature 作 normal **support**。不得用「synthetic anomaly training」一詞把兩者混成一個貢獻。
- 在同一 patch、同一 renderer／tokenization 下比 clean-view feature 與 altered-context feature；memory 大小、選點位置、scorer、readout 都固定，另與 clean-only bank 和直接增大 bank 的容量控制比較。
- 明訂事件 footprint、RGB 改動與 patch coverage 的排除規則；若想主張 token feature 未變，須直接逐 patch 比較兩種 context 下的 embedding，而不是從 pixel mask 推論。
- 在時間序列 plot 上確認近鄰支持收益不以短弱事件／強弱共存排序、長事件覆蓋或事件外 FAR 退步為代價；以 base 序列為統計單位。上述是必要區隔設計，不代表已取得效能或新穎性確認。

## 3. 候選 3｜Frozen-backbone hard negatives 與 ranking distillation adapter

### 3.1 最近先例分別覆蓋哪些元件

| 先例 | 已有內容 | 尚未等同於候選的部分 |
|---|---|---|
| **CFA** | 凍結 ImageNet 預訓練 CNN，訓練 patch descriptor；以近鄰 normal memory feature 作 attraction，以第 \(K+j\) 近鄰 hard-negative features 作 repulsion，更新目標域表徵及 memory。[E2-14][FT] | 影像工業 anomaly localization；hard negatives 是 feature/memory 鄰居，並非 ViT4TS 強事件附近的非事件 timestamp，也不是 teacher score ranking distillation。官方 repo 有訓練碼；本次未找到標準 root LICENSE，不能推定軟體授權。[E2-14][CODE][META] |
| **AnoMix** | TSAD 上凍結多個教師，在 unlabeled training scores 上建 teacher-consensus pairwise anomaly preferences，以 CoRank ranking-distillation 訓練單一小型 TCN scorer；teacher inference 時移除。[E2-15][FT] | 不是 frozen CLIP backbone 上的小型 representation adapter，也不使用 CLIP patch memory 或候選所述事件鄰域 hard negatives。文中沒有確認作者官方訓練 repo；有限搜尋未能驗證程式釋出。[E2-15][META] |
| **SimpleNet** | Frozen image feature extractor、trainable shallow feature adapter、feature-space Gaussian synthetic anomaly negatives、binary discriminator。[E2-13][FT][CODE] | 不是時間序列 ranking distillation，負例也非事件外 halo hard negatives。 |

### 3.2 判斷與候選界線

因此，「frozen backbone + adapter」、「hard-negative mining」、「pairwise/ranking distillation」分開看都已有直接先例；AnoMix 更使「首次用 ranking distillation 做 TSAD」不可主張。把 CFA 式 hard negatives 與 AnoMix 式排名監督疊加，也不自動構成新方法。可辨識的差異只能是狹義的**時間序列事件條件化樣本建構與分數契約**：例如以非事件且與強事件共窗／近距的位置作 hard negatives，同時讓 adapter 保持 baseline LMP 非事件 ranking，並明確區分 renderer、query-context、memory 和 readout 的資料來源。若候選只泛稱利用 hard negatives 解決 halo，仍有高風險。

**主要風險與必要控制：**hard-negative 標籤可能把 contextual anomaly 或真實弱事件誤當負例；teacher ranking 可把教師錯誤與校準排序蒸餾進 adapter；adapter 即使凍結 backbone 也可能廣泛改寫 token 幾何、分數尺度與 FAR。必須與同預算 adapter-only、hard-negative-only、ranking-only、兩者合併、無 adapter 比較，並保留 context-dependent anomaly／長事件反例。既有 adapter 研究已提示 halo FAR、弱局部排序與各臂自身正常分數尺度需同時檢查；內部探索結果不是外部新穎性證據，也不證明新目標有效。[`C_ADAPTER_REPORT.md` §3–§6][`G_REVIEW.md` §7]

## 4. 候選 4｜CLIP visual attention 修改

已查到多種 CLIP dense prediction attention 改造。這些工作並不驗證 TSAD halo 的成因或修正效果，但使「首次改 CLIP attention 以改善局部特徵」風險很高。

| 方法 | attention／末層改動（論文範圍） | 對候選的含意 |
|---|---|---|
| **AnomalyCLIP** | Frozen CLIP visual encoder 上，以 DPAM 比較 Q-Q、K-K、V-V 等 self-self attention 替代 Q-K；論文預設採 V-V 以改善 anomaly segmentation。[E2-16][FT][CODE] | 不能宣稱首次將 CLIP self-self/V-V attention 用於 anomaly detection；仍是影像 ZSAD。 |
| **SCLIP** | 以 correlative self-attention 重組 token 相關性，替換 CLIP 最後 attention block，以 frozen CLIP 做 training-free segmentation。[E2-17][FT][CODE] | 改 attention 關係及保留局部辨識並非新操作。 |
| **ClearCLIP** | 分析 CLIP 末層表示，藉由移除 residual connection／FFN 等路徑改善 dense vision-language inference。[E2-18][FT] | 末層 residual/FFN surgery 也有先例；此先例不是 TSAD 效能證據。 |
| **ProxyCLIP** | 用外部 frozen VFM 的 feature correspondence 當 proxy attention，重新加權 CLIP value features，改善 open-vocabulary segmentation。[E2-19][FT][CODE] | 不只 CLIP 自有 Q/K/V，外部特徵作 proxy context 亦已出現。 |
| **NACLIP** | 最後 encoder block 加 Gaussian spatial-neighbourhood bias、採 K-K similarity，並簡化末層路徑，強化局部一致性。[E2-20][FT][CODE] | 顯式 local-neighbour attention 與 frozen CLIP inference 改造已有先例。 |

**建議定位：**可把 attention 變體作為 ViT4TS 的**機制介入／對照**，而非僅憑算子宣稱新穎。真正待驗的是在固定 renderer、memory、readout 下，某種注意力介入是否降低同一時間點的共窗效應，且不犧牲短弱／contextual／長事件及不增加 FAR。影像 segmentation 的局部化收益不能外推成 TSAD 不傷全域語義或已證明 halo 因果。原報告已查核的 α-entmax、SC-CLIP、局部 context/gated residual 先例亦應納入 baseline/related work，不重複主張其元件新穎。[E2-01][E2-02]

**程式／授權界線：**本次查到 AnomalyCLIP、SCLIP、NACLIP repo root 有 MIT license，ProxyCLIP 與 ClearCLIP 的已查 root 未見標準 LICENSE 檔；不把此有限檢查外推成無授權。論文公開不等於軟體可再散布。[E2-16–E2-20][CODE][META]

## 5. 候選 6｜Visual TSAD 對 mixed anomaly、halo、memory/context 的處理

| 方法 | 已查到的 TSAD 設計 | 與本研究問題的差異 |
|---|---|---|
| **VETime** | 將 NAB/YAHOO 資料重新分成 Point、Context、Mixed anomaly 類別並報分類別指標；source pretraining 時對一段連續異常建立 Anomaly Context Window，向正常 context 雙側延伸、長度最多為異常段 \(2L_a\)，每個 window 包含一個連續異常 instance 及其局部 context。[E2-21][FT] | 是重要視覺／時間序列近鄰，證明 mixed 類別與異常周圍 context window 已被處理；但 Point/Context/Mixed 的資料分類不等於一個 covering window 內強、弱事件同時存在的 halo 因果歸因。ACW 是以單個連續異常為中心的訓練視窗，不是同一 timestamp 跨多個 covering views 的分數分解。 |
| **VISTA** | 將每個固定長度、非重疊時間窗的 STL trend/seasonal/residual 自相關轉為 temporal correlation image，用預訓練 CNN 特徵建立 greedy coreset memory，以 nearest-memory 距離及記憶稀疏度校正分數。[E2-22][FT] | 直接先例涵蓋 2D temporal dependency representation、視覺特徵及 normal feature memory；但不是 ViT4TS line-plot sliding overlap、context-conditioned normal support 或強弱共窗 halo attribution。論文所連結的 `SinChee/VISTA` 頁面在本次檢查回傳 404；不能確認可取得的官方程式或軟體授權。[E2-22][META] |
| **VAN-AD** | Visual MAE + checkerboard masked reconstruction；ADMM 用當前 window 的局部統計調整重建分數，NFM 用 normalizing flow 建模正常 pattern 的 global distribution。論文明確指出整窗持續異常可能因局部變化穩定而難辨，故以 global density 補足 local perception。[E2-23][FT][CODE] | 直接處理視覺式 TSAD、sliding-window local perception 和長時間／整窗異常；但不是跨 covering-window 輸出分解，也不是事件條件化 halo 或鄰近 patch 正常 memory（其 global distribution 是 flow scoring）。作者 repo README 標 Apache-2.0。[E2-23][CODE][META] |

**VETime 的 Mixed 限定：**論文的 Mixed 是資料集重新分類後的評估分組，足以表明其對多類異常表現作了比較；本次讀到的 ACW 描述是圍繞「一個連續 anomaly instance」。故不能把它寫成已解決同窗強弱共存 halo，也不能反向寫成它完全沒評估 mixed anomalies。[E2-21][FT]

**新穎性判斷：**泛稱「視覺式 TSAD」「用視覺表徵／context／memory 處理多種或長異常」風險高。可守差異若存在，仍須落到具體識別單位：同一 timestamp、每個 covering window、共窗事件狀態及原始未 stitch 分數；並以固定 renderer、固定 query/reference、memory leave-out 及 readout ablation 分開測路徑。VETime、VISTA、VAN-AD 都沒有在本次全文查核中看到這套完整設計；這只是有界「未見」，不是先例不存在的證明。

## 6. 來源狀態與四項判定

來源的全文／官方 artifact 深度、repo URL 與授權注意事項見 [`sources.csv`](sources.csv) E2-12–E2-23。所有「程式未確認」均指本次指定 repo／發布頁檢查範圍，不推論作者或第三方永無其他程式；arXiv paper license 不是 software license。

1. **候選 1｜高風險；最近先例 BoundarySupport。**若核心是 altered-context pixel-preserved neighbors 作 normal memory/target，已高度近似，不能只靠換到時間序列圖區隔；若只是 synthetic anomaly negatives，最近是 SimpleNet/CFA，需與 normal-support 路徑分開主張。
2. **候選 3｜元件層高風險；最近先例 CFA + AnoMix（另有 SimpleNet）。**hard negatives、frozen feature adapter、TSAD ranking distillation 都有先例；可區隔處限於事件條件化 hard-negative／baseline-ranking 保留及可識別契約，且尚需實驗驗證。
3. **候選 4｜算子新穎性高風險；最近先例 AnomalyCLIP DPAM、SCLIP、ClearCLIP、NACLIP、ProxyCLIP。**建議只先作 ViT4TS halo 機制對照，不宣稱 attention surgery 新穎或有效。
4. **候選 6｜廣義方向高風險、精確歸因問題中風險；最近先例 VETime（異常類別/context window）、VISTA（視覺 temporal dependency/memory）、VAN-AD（視覺 TSAD/global context）。**Mixed 分組、長窗異常與記憶先例均不等同同窗強弱 halo 的 covering-window 輸出分解；此差異尚未完成窮盡檢索或外部確認。
