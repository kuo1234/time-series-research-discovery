# ViT4TS Stage 1：跨範式整合深讀與反證方案

日期：2026-11-24  
範圍：Issue #89 修正後的目標是改善 VLM4TS Stage 1（ViT4TS）的實際整合，不提出另一套獨立 TSAD 方法。本文依官方 ViT4TS 論文、pinned source、CANDI 與近期 normal-only TTA primary source，提出三個可配對反證的方向。未執行實驗、程式或測試，也未開啟原始 benchmark 資料、標籤檔、逐點 score arrays 或獨立結果檔。探索時的廣泛 `rg` 摘錄意外顯示少量本地歷史彙總分數列；這些數值未被複製、引用或用來判斷候選。本文的方法結論依 primary source 與 pinned architecture。

> **後續修正（2026-11-24）：** §1 的模型是未驗證假說，先前對 `few_shot(row_wise=True)`、median-map／per-window memory、第三近鄰聚合，以及固定 ±1 帶寬的描述已由 [Track B 對應機制與相位容忍度審閱](../reviews/track_b_prior_art_audit_2026_11_24.md) 逐項校正。請以該審閱中的 pinned code 語義和配對 ladder 為準；這份 scout 不構成新方法或正面結果的證據。

## 摘要與排序

| 優先 | 整合構想 | 改動邊界 | 判斷 |
|---|---|---|---|
| 1 | 相位容忍的時序軸 patch correspondence | 改 `few_shot` 的特徵對應核；輸出仍是 ViT4TS 點位圖 | 最值得做小型反證的假說；不宣稱有新機制或方法新穎性。OT、patch 記憶與 motif matching 的先例很強，不能把「用 OT」本身當新穎性。 |
| 2 | 重疊 views 的 phase-conditioned block calibration | 保留 embedding、memory 和局部 map，替換 stitch 後的 null / threshold calibration | 最低算力且容易判斷是否只是閾值效應；conformal thresholding 已有先例，創新只能落在 ViT4TS 的四視角相關性與 phase。 |
| 3 | CANDI 啟發的 no-gradient hard-normal reference transfer | 凍結 CLIP，只調整乾淨正常參照記憶的內容與查詢分數 | 確實可測；不是新方法保證。簡單正常記憶替換已被 NREF-16 覆蓋，擴充版可能只是 CANDI-FPM 與 NREF 的工程移植，需非常保守地主張。 |

**建議次序：**先依序分離 #1 的參考集合表示、位置限制、容量約束與時間路徑；只在前一階仍顯示可辨識增量時繼續下一階。#2 是告警校準／可靠度研究，不應包裝成新表徵。#3 僅用來回答乾淨目標正常 support 是否能透過 memory 改善 frozen ViT4TS；不要以「normal-only 更新」的 reconstruction loss 下降作成功標準。

## ViT4TS Stage 1：實際架構與可修改表面

官方 AAAI-26 論文把 ViT4TS 定義成高解析候選定位器：對滑動視窗繪製的影像抽取 CLIP patch features，以多尺度 cross-patch comparison 形成 anomaly map，再送出候選區間；全域語境驗證是後續 VLM4TS Stage 2 的工作，不是本案要重做的目標。[官方論文](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280)

Pinned upstream 是 [`ZLHe0/VLM4TS@0be0fc57112debc488b646202884547465d4a0fa`](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa)。工作目錄沒有 vendored upstream，以下以該 commit 的實際 source 為準：

1. **前處理與畫圖**：[`preprocess.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py) 的 `preprocess_time_series` 先對輸入序列 detrend，再做 min–max 標準化；[`draw_image.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/draw_image.py) 的 `draw_windowed_images` 依序切窗，`draw_image` 畫 line plot、去掉刻度與邊界留白、轉成 240×240 RGB tensor。`window_size` 與 `step_size` 是可設定值：此工作流的既定比較用 240 點窗、60 點步長；upstream renderer 函式本身的 default 是 200/100，不可混為一談。輸入影像陣列會落盤，但不是 CLIP token cache。
2. **凍結視覺 encoder 與三種 token grid**：[`clip_vision.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/clip_vision.py) 的 `CLIP_AD` 載入 `ViT-B-16-plus-240` / `laion400m_e31`，設定 width 896、12 blocks、patch size 16。`encode_image` 取得 15×15=225 個 patch tokens；「class token」是 patch tokens 的平均值，但主 anomaly map 使用 patch tokens。`multi_scale_aggregation` 以 3×3 與 2×2 的 patch 鄰域、stride 1 聚合，輸出分別是 13×13=169 與 14×14=196 個 pooled locations。這裡的 3×3 / 2×2 是 pooling kernel，不是 pooled token 數；這點與舊的本地架構摘要不同，應以 pinned code 為準。
3. **memory 與 patch score**：[`model_utils.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py) 的 `build_memory` 在 `torch.no_grad()` 下逐窗編碼並累積 L/M/P tokens；程式註解明確標記 memory 窗口「assumed normal」。[`vision_inference_subproc.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py) 以 `model.eval()`、`torch.no_grad()` 做推論，沒有 optimizer、梯度更新或 encoder fine-tuning。`CLIPTimeSeriesDataset` 在 [`vision_ts_dataset.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/vision_ts_dataset.py) 的 `no_anomaly=True` 路徑使用零 mask；memory builder 不以標籤／mask篩選窗口。
4. **實際 reference geometry**：`few_shot` 先在每個固定 token 位置對 memory windows 做 coordinate-wise median，再 L2 normalize；之後每個 query token 對 median map 中所有 token 做 universal nearest matching，輸出 `0.5 × (1−cosine)` 最小距離。也就是「位置 median prototype + 跨所有 patch 位置的獨立最近鄰」，允許多個 query patch 指向同一個 reference patch，並不要求相鄰時間 patch 對應、單調時間順序或一對一容量。論文另列 all-other-window median 與 median-reference 形式；pinned scorer 是 median-memory 形式，且 `build_memory` 把 dataloader 的全部窗口放入 memory，包含目前會被評分的窗口，因此此實作具有 query inclusion／transductive-normal 假設。這是最直接的 integration boundary。
5. **融合、投影、stitch**：`harmonic_aggregation` 以 pooling masks 將 L/M token scores 回投到 15×15 網格；P、M、L 分數取算術平均，再 bilinear resize 至影像大小。`stitch_anomaly_maps` 先對每個影像欄位平均最高 `ceil(H × agg_percent)` 個 row scores，預設 `agg_percent=0.25`，再把重疊窗的同一絕對時間分數取平均。論文以 row-wise q-quantile 描述 readout，pinned code 則實作 top-fraction mean；這是論文描述與實際 integration 需保留的版本差異。來源同上 [`model_utils.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py) 與 [`vision_inference_subproc.py`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py)。

**cache／成本邊界：**pinned pipeline 落盤 rendered image tensors 和最終 stitched score；`anomaly_maps` 只在推論程序記憶體內使用，source 沒有把 token tensors 持久化。memory pass 與 query scoring pass 都會呼叫 encoder。若加入上述候選，建議同一次 no-grad forward 同時產生 token cache 和 map，避免重複 encoder inference。現有 `.npy` renderer 可重用；若沒有外部 token cache，新增正常 support 或逐窗 map 至少要重新跑一次 frozen CLIP inference。所有候選都不需要訓練 backbone；#1、#2 也不需要梯度。此處只確認 upstream source 的保存路徑，沒有盤點遠端私有執行目錄是否另有 cache。

## Primary-source prior-art 邊界

- **CANDI（AAAI 2026）**：官方會議頁 DOI [10.1609/aaai.v40i17.38524](https://doi.org/10.1609/aaai.v40i17.38524)；可讀作者完整稿 [arXiv HTML](https://arxiv.org/html/2604.01845)。CANDI 的 FPM 先用 normal validation scores 建立高分 hard-normal / false-positive reference set，再用 latent Mahalanobis 鄰近性挑選高分但疑似 false-positive 的測試窗；中等分數正常樣本另有 reference set。選中的 test windows 被送去更新 SANA，而非直接用 reference 替換 anomaly score。SANA 把 temporal convolution 與 inter-variable attention 接在 frozen reconstruction backbone 的輸入／輸出側，只更新輕量模組參數。論文報告其方法在特定 reconstruction-based MTSAD shift benchmark 中有效；這不等同 CLIP patch memory 的結果。
- **“When Normal-Only Updates Are Not Enough”**：目前找到的是 [2026-11-18 arXiv v1 primary full text](https://arxiv.org/html/2611.23761)，不是已查證的正式期刊版本。它對 reconstruction-based detector 做 matched intervention：同一 online optimizer、更新範圍與時間流程，把實際的 predicted-normal selector 換成 benchmark-label normal mask。作者發現 normal-only parameter updates 仍不保證 detection ranking 變好；重建 loss 降低也不代表正常／異常排序改善。其實驗對象和機制是「有梯度的 reconstruction-parameter 更新」，沒有測 frozen-encoder 的 feature/reference memory 更新，也沒有測 ViT4TS cosine memory。
- **圖像 patch memory**：PatchCore 在 nominal patch features 上做代表性 memory／nearest-neighbor anomaly scoring，[CVPR 2022 primary paper](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)。所以 generic「用 normal patch bank 做 nearest neighbor」已被充分佔據。
- **set / structured feature**：SINBAD 把圖像 patch 或時間窗看作 orderless set，建投影直方圖做 set-level density scoring；它的時間序列任務是整條序列／樣本層級，不是 ViT4TS 的逐點定位。[Primary paper](https://arxiv.org/abs/2311.14773)。PRADOT 用 feature+spatial cost 與 OT 學 image local/global prototypes，[Primary paper](https://arxiv.org/abs/2508.12927)。PATS 用 optimal transport 做圖像 patch correspondence，[CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Ni_PATS_Patch_Area_Transportation_With_Subdivision_for_Local_Feature_Matching_CVPR_2023_paper.pdf)。因此「把 patch 當集合」或「加入 OT」都不是新穎性；可辨識空缺是 frozen CLIP 的 time-axis token grid、自然重疊 view、點位 score localization 三者的共同約束。
- **非局部時間參照**：Matrix Profile 已把 subsequence similarity join、discord、motif discovery 做成標準原語，[primary-source overview](https://arxiv.org/abs/1811.03064)；它是任何「有序窗口找相似正常 motif」的必比控制。不能只說 ViT token 做了相似檢索就主張突破。
- **時間序列 conformal calibration**：非平穩資料上的 conformal k-NN abnormality score 已有直接先例，[PMLR 2017](https://proceedings.mlr.press/v60/ishimtsev17a.html)；以 latent features conformalize TSAD alarm threshold 也已有 2026 primary paper，[PMLR 2026](https://proceedings.mlr.press/v329/xu26a.html)。另有針對 adjacent calibration/test time dependence 的 coverage theory 與 block inference，[arXiv 2026 full text](https://arxiv.org/html/2609.33868)。因此校準屬可靠性改進候選，不能聲稱提出 conformal TSAD。
- **Change point 邊界**：Bayesian Online Changepoint Detection 把近期 run length 當作 sequence regime change posterior，[Adams & MacKay 2007 primary source](https://arxiv.org/abs/0710.3742)。它能定位生成分布變更，卻不辨別「良性新 regime」和「異常」；與本案直接把 memory 往新資料更新相比，還多一層語義混淆。因此本輪不把它列成 detector 候選，也不將 change point 當作正常性的證據。

## 1. 時序軸受限、容量受限的 patch-set transport

**失效機制。** `few_shot` 的獨立 universal `min` 對每個 patch 都可選任意位置的 prototype，會丟掉 line plot 的水平時間順序，也不懲罰 many-to-one 對應。這能容忍季節相位／窗口偏移，也可能讓一個異常 column 透過不相關時間位置的偶然 CLIP 相似度找到近鄰，或讓整段局部形狀被破壞仍逐 patch 匹配成功。候選先只改 P 分支的讀取；M/L 分支、融合、upsample、stitch 保持原樣，避免把不同 token grid 的回投一起改掉。

**新 ViT4TS 內部機制（候選假說，不是既定方法）。** 第一階只用 P 分支的 15×15 grid。對每個 query/reference 窗，令 query column `a` 與 reference column `b` 的垂直 token sets 分別為 `Q_a={z^q_{r,a}}_{r=1}^{15}`、`R_b={z^j_{r,b}}_{r=1}^{15}`。若前置 phase-tolerant NN 顯示位置資訊有增量，再用均勻質量的 entropic OT 求 plan `Π_ab`，定義 column cost：

\[
C_{ab}=\langle \Pi_{ab},\,1-\cos(Q_a,R_b)\rangle+\lambda |(b-a)-\delta|,
\]

其中 `(1−cos)(Q_a,R_b)` 是 15×15 token-pair cost matrix，`Π_ab` 的雙邊質量約束避免任意 many-to-one。`δ` 表示預先指定或 label-free 估計的正常全域 phase lag；單調路徑只在 `|(b-a)-δ|≤w` 的 lag-centred band 內搜尋，帶寬 `w`、邊界與 reference-column 重用規則都須預先固定。路徑成本和回寫分數只能保留一處同義位移懲罰，避免雙重收緊相位容忍。不跨不同 reference windows 接 path。對路徑選中的 column pair，再用 `Π_{a,π(a)}` 的 query-side row-normalized 代價，為 query token 回寫一個 P-map 分數。跨 reference 的聚合規則在所有幾何 arm 中固定；paper all-window median 與 OEWK third-nearest 是不同規則，後者不是 pinned `few_shot` 或 paper all-window 預設。M/L 分支、L/M/P 融合、upsample、stitch 保持原樣。垂直 balanced OT 與時間 path 必須分階測，不將背景遮罩或 memory summary 一起混入。

**互補增益假說。** ViT4TS 的 CLIP patch embedding 提供視覺特徵，Matrix Profile 提供數值 subsequence 的時序對齊，PatchCore／PRADOT／PATS 提供 feature memory 或結構化對應。三者合起來可測一個很窄的命題：在不改 ViT 表徵、不訓練、不新增時間尺度的情況下，保持 token 集合的時間順序和 reference 質量，是否能減少偶然 patch 匹配並提高局部定位。它可直接插在 `few_shot` 中，輸出形式與 Stage 1 完全相容。

**最小配對反證（分階段）。** 幾何 ladder 的所有 arm 使用完全相同的 per-window clean reference IDs、query split、feature cache 與跨 reference aggregator：(1) 對每個 query token，在每個 reference window 的所有 P 位置做 universal NN，然後固定聚合 per-window 分數；(2) 改為 lag-centred soft/banded time-position NN，仍允許垂直 row 自由匹配；(3) 以 same-time-column NN 作零帶寬控制；(4) 只在 NN 有增量後，測同欄 balanced OT；(5) 只在 capacity control 有增量後，測 lag-centred short monotone path。論文的 exact-position NN / position-aligned ablation另列為 paper control，不能與 same-column NN 混稱。將 pinned position-wise median prototype 與 per-window memory 比較作獨立 factor，不納入幾何 ladder 的 matched increment。合成必須重繪波形以建立正常 phase/period shift 與熟悉局部 patch 被打亂順序兩條 fixture；水平 column shuffle 只是額外負控制。另報 numeric DTW／Matrix Profile。逐階按序列配對報 point localization、event recall／FAR 和成本；前一階不勝緊鄰 ViT4TS 控制就停止。

**不確定性與止損。** 15×15 patch 的 vertical axis 是經標準化 line plot 的像素幅度位置，不是傳感器維度；同一 column 的 token multiset 可能把折返、多值曲線或渲染 aliasing 當成集合語義。單調 path 也可能把真實異常「扭曲對齊」掉。若 candidate 未勝過其緊鄰的 ViT4TS control、paired increment 落在不確定範圍內、或點位收益以明顯降低 event recall 換來，停止該階。若增量只在一個固定 phase／renderer 成立，就只支持該狹窄結果。另行報告 numeric DTW／Matrix Profile：它們若達到相同結果會降低 ViT 特有機制的歸因與獨立效用，但 Issue #89 接受可重現的 scoped ViT4TS increment，因此不以「未勝 numeric DTW」單獨抹除該配對增量。創新風險高：SINBAD 已直接涵蓋 orderless set anomaly，PRADOT 已結合 feature/spatial structure，Matrix Profile 已涵蓋 subsequence alignment；主張只能是 ViT4TS 特有的跨窗 time-axis transport/localization integration。

**資源。** 不需梯度或 checkpoint 訓練。token 可重用時，只新增小型 15×15 set matching 和短 DP；reference × query 的 feature transport 為主要計算。pinned source 沒有持久化 token，故 cache 缺席時要先做一次 frozen encoder forward，建議同時輸出所有 matched controls 的 token cache，避免每條 arm 重複編碼。

## 2. 重疊 views 的 phase-conditioned block calibration

**失效機制。** 對 W=240、S=60，每個內部時間點會在最多四個不同的窗內座標各出現一次。實際流程先對每張 window map 的每個 image column 取 top-row fraction mean，得到逐窗的一維分數，再將重疊窗內同一原始時間點的分數平均。原本一個全域 cutoff 沒有表達這個「同一時間點的四個相依 view 分數共同極端」在乾淨 normal blocks 上是否常見。

**新機制。** 不新增 feature 或平滑器。以乾淨、與 query 分離的 normal support blocks 重跑原本的逐窗 score map。對每一點收集它已完成 top-row aggregation 的 4-view score vector `(s[t,0],...,s[t,3])`，四個元素對應四種窗內 slot／`t mod 60`；先逐 slot 估計 empirical normal rank，再將 rank vector 轉成共同 severity `A_t`，例如最大 tail rank或預先固定的 robust joint-distance。calibration 的單位是非重疊 superblock，而非把重疊點假裝成獨立樣本；閾值用相同窗口幾何下 normal block scores 決定。輸出保留原點位分數作 localization，另附 calibrated tail confidence／block alarm 閘給 candidate interval；不要用雙向 EWMA 改寫時序。

**互補增益假說。** 這把 conformal／robust thresholding 與 ViT4TS 的自然 test-time augmentation（同一時間點的重疊窗多視角）結合。phase-stitch 只選一個 center view；此構想保留所有 view 但校準它們的共同 null。ZP 改變分數序列的時間平滑；此構想改變 score tail 的參照分布，不使用前後分數平均。Conformalized TSAD 已有直接先例，新增資訊是以 ViT4TS 的 view group／phase 做結構化 calibration。

**最小配對反證。** 不重算或讀任何已提交分數檔；一次 no-grad pass 保存每窗 anomaly map，固定同一批窗口比較：(a) 原平均 stitch + 原 threshold；(b) 以同樣數量 normal calibration points 做普通 pooled quantile；(c) phase-conditioned joint-view block calibration。對 W=240、S=60，最小校準組可用 420 點非重疊 superblocks，各切四窗、起點為 0/60/120/180，只校準四窗共同覆蓋的 60 點 core，讓每個校準點剛好有四個 views。控制為打亂四個 view 的 slot 標籤，並與 phase-stitch、ZP 作已知鄰近機制對照。切分依 series/block，不把共享原始點的相鄰窗拆到 train/calibration/query 三側。先在 held-out clean normal blocks 檢查 nominal block false-alarm；再看事件級候選 recall 和時間定位是否在相同 false-alarm 區域改進。

**不確定性與止損。** exchangeability 對相鄰時間窗未必成立；conformal 的標準隨機排名不能直接宣稱在序列相依下有 exact guarantee。相依 coverage 的論文主張也要求相依條件與 block inference，不能當成任何工業資料都有效的承諾。小型比較若顯示 block false-alarm 明顯偏離預先設定範圍、phase shuffle 不造成預期退化、或 calibrated gate 只減少 recall 而沒有相同 FAR 下的定位提升，就停。創新風險中高：threshold calibration 是既有 TSAD 工具；需限制 claim 為 ViT4TS 重疊多視角的 dependence-aware calibration。

**資源。** 如能保留 scoring pass 的 per-window maps，無須新的 encoder forward、無梯度，新增工作是 empirical rank／block resampling。pinned source 只把 maps 留在程序 RAM、最後存 stitched vector，因此要修改只存一次 map cache；不需要重新訓練或改 CLIP。

## 3. CANDI 啟發的 no-gradient hard-normal reference transfer

**直接回答 no-gradient memory transfer。** **可以測，且是與近期 normal-only parameter TTA 不同的 estimand。** 最新的 “When Normal-Only Updates Are Not Enough” 測的是有梯度的 reconstruction-parameter 更新；它沒有覆蓋 frozen CLIP 特徵空間中替換／擴充 reference bank。它提供的是警告：即使 update data 是正常的，讓 training objective 變好也不能代替 anomaly ranking；因此 memory 版本應直接以 held-out normal–anomaly rank 和 FAR 證偽。它不保證 memory-only transfer 會成功。

**構想與已做過的界線。** 只在有明確、時間分離的 clean normal calibration support 時試。以原 source bank (B_0) 跑 frozen ViT4TS，把 normal calibration 的 query scores 分成 typical (B_{typ}) 與 high-tail-but-normal (B_{hard})。對一個 source-score 高的 query，只有在 patch/token-level latent similarity 對上 (B_{hard})、且跨其重疊 views 有一致支持時，才做有上限的 hard-normal correction：

\[
s^*(q)=s_0(q)-\gamma\,\mathbf 1[s_0(q)>\tau\ \land\ d(q,B_{hard})<\delta\ \land\ c(q)\ge c_0]\,\min\{s_0(q)-\tau,\Delta_{max}\}.
\]

其中 (B_{hard}) 只含校準正常 support，不從當前 query 更新；`γ`, `δ`, `c0`, `Δmax` 只以預先定好的 normal-calibration rank 固定。這是直接改 reference-based Stage 1 的一個 no-gradient transfer probe，不接 SANA、不改 encoder、不把 query 寫回 memory。若只有跨資料集 target-normal 概念而沒有乾淨 target support，則本候選無部署選擇器，不應假稱可 online 安全適應。

**相互作用與最強先例。** CANDI 的 FPM 已用高分 normal validation examples 建 hard-normal reference，並用 frozen encoder latent proximity 篩 test false positives，但被篩 test data 是拿去更新 SANA，而不是用來校準 frozen score。ViT4TS 的 complement 是 L/M/P patch memory 和自然重疊 views；把 CANDI 的 hard-normal exemplar selection 改成 multi-scale patch-token reference，再用多 view 一致性限制 correction，可能有助於保留罕見正常視覺型態，而不是把所有高分 query 一律當異常。這一版是 CANDI + ViT4TS + no-gradient score correction 的組合假說；不是 CANDI 原文已證明的效果。

**與上一輪候選區分。** 直接用 16 個乾淨、非重疊 windows 建 normal bank 是 NREF-16 的範圍，已足夠做 no-gradient memory transfer 的第一個陽性／陰性估計，但不是新穎性。此 hard-normal 支援 correction 才比單純替換 bank 多一個有明確 query gate 的功能；它和 CTX-OEWK 也不同：不以原始值 context descriptor 篩 reference 子集，而以固定 ViT token 表徵和已知-normal calibration tail 建 reference。若實作退化成挑一批窗做 median memory，就應標為 NREF 的新數據重現，而非新候選。

**最小配對反證。** 同一 frozen feature cache、同一 query split、相同 reference token 數和相同 normal calibration budget，配對比較：(a) 原 pinned memory；(b) NREF-16 clean normal bank；(c) `B_hard` gated correction。另做兩個對照：在 clean calibration windows 中隨機選相同數量的 hard bank；將同量 hard bank 換成普通 normal examples。若可取得安全的 normal target support，可把 oracle-clean bank 當機制上限診斷；實際 selector 結果要另外報，不能把 oracle 當可部署結果。Holdout labels 僅在分析階段解封作 ranking／event test；此 scout 未開啟 labels 或 per-point score arrays。探索過程中意外顯示的少量本地 aggregate score rows 已排除，未引用或用於候選判斷。

**不確定性與止損。** CANDI 的 hard-normal latent distance 用於選 update samples，不能假設同一個 threshold 對 ViT patch embeddings 有意義；high-scoring normal prototype 附近也可能有真正 anomaly。修正 high-score query 可能直接降低異常排名，尤其異常與某些 normal exemplar feature 相似。若 oracle-clean memory 不勝原 bank、gate correction 只修正 FAR 卻令 event recall／rank 明顯退化、random hard bank 同樣有效、或任何結果必須讀取異常標籤才可決定 correction 閾值，立即停。創新風險最高：主體最可能被視為 CANDI-FPM 的 reference transfer，加上 NREF-16；定位為 Stage1 integration ablation，不應預先宣稱方法 novelty。

**資源。** 無梯度、無模型更新；需將 clean normal support images 重新 encode 成 L/M/P reference tokens，除非部署目錄另有可核驗 cache。由於 pinned inference 目前 memory pass 後又重新 encode query pass，此 probe 可趁同一模型 pass 寫 token cache。score correction 本身近乎零額外推論成本。

## 本輪結論與來源狀態

1. 最具機制辨識力的待測假說是 **phase-tolerant time-axis patch matching**：它能與 per-window universal nearest-neighbor 做一個小型 matched test，且不改 encoder、renderer、fusion、VLM Stage 2。OT / sequence alignment 先例很強；在實驗前不作方法新穎性判定。
2. 最可靠、最小成本的 candidate 是 **joint phase/block calibration**；若成功應主張為 score calibration / operating reliability，而不是 ViT4TS representation 改進。因 temporal dependence，報告 empirical block FAR 與 uncertainty，不做無條件 conformal guarantee 聲稱。
3. **No-gradient memory-only transfer remains testable: yes.** 最新 parameter-TTA paper 不回答它；NREF-16 已覆蓋最簡單 clean memory replacement。Hard-normal support + cross-view-gated score correction 是可反證的上限小試，但先驗新穎性低，應先以 matched reference budget 的 NREF 對照確認它究竟增加了什麼。
4. 不建議這一輪把 BOCPD／change point 當成 memory update 的可信安全閘。它估計的是 regime change，不是語義正常；同一慢漂移可能是良性新常態或異常，單靠 run-length posterior 無法判定。

### 後續結果校正 — 2026-11-24

後續 V2 合成 probe 未找到 lag-centred band 相對 universal NN 的增量，且在 benign phase/period controls 的 shared-threshold alert fraction 更高；reference-token collision share 低於預先設定的 OT gate。依序接續 OT 或 monotone path 沒有依據，因此該方向暫停在目前 V2 configuration。新的候選優先設計為 ViT4TS P/M/L scale-disagreement × overlapping-view support；完整 Track A/B/C 狀態與止損條件見[第四輪整合紀錄](../ROUND4_INTEGRATED_FINDINGS_2026-11-24.md)。

### Primary sources

- He, Alnegheimish & Reimherr, [Harnessing Vision-Language Models for Time Series Anomaly Detection, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280).
- Kim et al., [CANDI: Curated Test-Time Adaptation for MTSAD Under Distribution Shift, AAAI 2026 DOI](https://doi.org/10.1609/aaai.v40i17.38524); author full text [arXiv HTML](https://arxiv.org/html/2604.01845).
- Mao et al., [When Normal-Only Updates Are Not Enough, arXiv:2611.23761v1](https://arxiv.org/html/2611.23761).
- Roth et al., [PatchCore, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html).
- Liu et al., [Set Features for Anomaly Detection](https://arxiv.org/abs/2311.14773).
- Trombetta & Lartizien, [PRADOT: Learning local and global prototypes with optimal transport](https://arxiv.org/abs/2508.12927).
- Ni et al., [PATS: Patch Area Transportation With Subdivision for Local Feature Matching, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Ni_PATS_Patch_Area_Transportation_With_Subdivision_for_Local_Feature_Matching_CVPR_2023_paper.pdf).
- Yeh et al., [Matrix Profile: A near-universal time-series data-mining tool](https://arxiv.org/abs/1811.03064).
- Ishimtsev et al., [Conformal k-NN Anomaly Detector for Univariate Data Streams, PMLR 2017](https://proceedings.mlr.press/v60/ishimtsev17a.html).
- Xu & Boström, [Conformalized Time Series Anomaly Thresholding with Latent Space Features, PMLR 2026](https://proceedings.mlr.press/v329/xu26a.html).
- Zhai, Cheng & Wu, [Conformal Coverage for Time Series: Validity and Inference, arXiv 2026](https://arxiv.org/html/2609.33868).
- Adams & MacKay, [Bayesian Online Changepoint Detection, 2007](https://arxiv.org/abs/0710.3742).
