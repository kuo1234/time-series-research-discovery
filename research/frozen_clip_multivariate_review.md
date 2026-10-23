# Issue #13：Frozen CLIP 多通道候選生成的獨立 P0 審查

查閱日期：2026-10-23（Asia/Taipei）。範圍：原始論文、官方 source、資料 metadata 的靜態審查與待審設計；沒有新推論、訓練、模型或大型資料下載。關聯：[Issue #13](https://github.com/kuo1234/time-series-research-discovery/issues/13)、[歷史 Draft PR #11](https://github.com/kuo1234/time-series-research-discovery/pull/11)。

## 唯一判定

**`P0_REFRAME_REQUIRED`**。

直接把多通道圖交給 frozen CLIP 在技術上可行，但尚無證據證明官方 patch scorer 保留關係異常定位；目前真實資料標籤與成本對照也不足以支持 H1/H2。這不是「CLIP 必然無用」的陰性實驗結論，也不是新穎性通過。只有一個下一切片值得送 owner 審查：**固定一對通道的雙列圖，以成對正常窗口記憶做窗口級共同距離，先做 CPU-only 表示／資料可辨識性 preflight**。不再承諾點級 patch localization，不加 VLM、adapter 或 cascade。

此切片仍有未解決的資料歸因與新穎性缺口，所以本輪不給 PASS。PR #11 的 `G0_PROTOCOL_INVALID`、H1/H2 `NOT_PROVEN`、所有歷史資料均不變。本文件的門檻是新提案，不是已執行結果；P0 完成不構成 P1 或 CPU preflight 的執行授權。

## 1. 證據等級與官方實作

下表刻意區分查證、推論、未驗證假說。所有 VLM4TS source links 固定在 **`8ab8c16414eb2c1a861dfc3e76f458180035a879`**；2026-10-23 的官方 `main` 與此 SHA 相同，沒有新版本差異。

| 項目 | 查證事實 | 推論／未驗證事項 |
|---|---|---|
| 輸入／繪圖 | [`orion_to_internal`, data_utils.py L8–33](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/data_utils.py#L8-L33) 取單一 `value`；[`draw_image`, preprocess.py L104–138](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/preprocess.py#L104-L138) 畫一條線。 | 現有公開入口不支援 joint-channel screening；改 RGB renderer 不等於 scorer 已支援。 |
| 全序列前處理 | [`preprocess_time_series`, L13–42](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/preprocess.py#L13-L42) detrend/min-max；[`predict_scores`, vit4ts.py L134–211](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L134-L211) 先處理整條，再切窗。 | 單窗 raw support 並非全程資訊支持域；局部排除 splice 仍不能隔離全域前處理。 |
| CLIP | [`CLIP_AD`, clip_vision.py L60–144](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/clip_vision.py#L60-L144)：`ViT-B-16`, `pretrained='openai'`；224×224 產生 14×14 patch；2×2、3×3 pooling 是 token 後處理，不是額外三次 backbone。 | eval/no-grad、沒有 optimizer/backward；不可把 feature adaptation 論文的成功轉嫁到此零更新流程。 |
| Memory／距離 | [`build_memory`, model_utils.py L121–176](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L121-L176) 收集全部測試窗口；[`compute_patch_dissimilarity`, L45–117](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L45-L117) 先逐空間位置跨窗取 median，再對全部 memory patch 取最小 cosine distance。 | 默認沒有 same-channel 或 same-time matching。`row_wise` 選項已存在但原路徑不啟用；不能把 row-wise matching 當新發明。 |
| map → 時間 | [`aggregate_anomaly_map` / `stitch_anomaly_maps`, L180–254](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L180-L254)：每欄 top 25% 列平均、重疊窗平均；[`align_anomaly_vector`, L384–431](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L384-L431) 插值，尾端可外推。 | 上下分格的通道身分會被最後的高度聚合消掉；ViT self-attention 亦使 token 受整張圖影響，patch 座標不是因果定位證明。 |
| intervals | [`get_intervals`, vit4ts.py L213–252](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L213-L252) → [`compute_detection_intervals`, L298–354](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L298-L354)：EWMA span=max(1,int(.01T))；mean+Gaussian quantile×std；連續超限成 interval。 | 不是直接 empirical top-1% threshold。union/top-K 是額外 wrapper，不能稱官方原生輸出。 |
| Stage 2 | [`vlm4ts.py`, L121–373](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vlm4ts.py#L121-L373)：候選非空才畫全系列單線圖、送 interval prompt；單次 verification API，要求 confidence/abnormal_description。 | 現成文字說明不是新功能；本切片不需要 Stage 2。 |

### 三條流程（箭頭代表資料流，不代表已實現的改良）

```text
Released ViT4TS:
single value series → full-series preprocessing → overlapping line images
→ CLIP tokens → all-window median memory / global nearest patch distance
→ multi-scale maps → top-row aggregation → overlap stitch → align
→ EWMA + Gaussian threshold → native intervals
→ [VLM4TS only: full-series single plot + interval prompt → VLM verification]

Author multivariate appendix (paper design, not released code):
each channel → independent ViT4TS → channel-labelled proposals
→ stacked full multivariate subplots + textual candidate summary → VLM

MLLM4TS (paper evidence, not source-verified):
multivariate values ─→ numeric normalization/tokenizer/projection ─┐
color-coded composite plot → frozen CLIP → learned projection ──┤
temporal visual alignment / early or late fusion → selectively tuned GPT-2
→ trained reconstruction head → reconstruction-error anomaly score
```

[AAAI 最終論文](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280) 是 9 頁，提及附錄但未包含附錄；上述 multivariate 細節查自 [arXiv v2 Appendix B.2](https://arxiv.org/html/2506.06836v2)。其 MSL Max-F1 0.619→0.660 是初步整體結果，不能歸因於 joint CLIP 或純關係事件。原論文附錄寫 LAION-400M checkpoint、row quantile；release 用 `openai`，實作 top-row mean。release 丟棄 OpenCLIP 回傳 transforms，renderer 使用 ToTensor。這些是重現差異，不是已量測的失效原因；若未來修正，須另列變因，不得默默改 B0。

全序列 memory 是 offline transductive 設定，**不自動等於使用 test labels**；但不符合 prefix-only／串流主張。公平比較須分開 native-transductive 表與 matched-prefix 表。標籤選通道、選門檻、挑成功窗口才是明確禁止的測試資訊使用。

## 2. 2025–2026 競品矩陣與來源限制

下列指標是作者報告／本輪查閱，不是本專案重跑驗證；不同 benchmark 數字不可橫向排名。本文不宣稱完整 systematic review，也不把「未找到同題」當作新穎性證明。

| 方法／狀態、來源 | task／layout／channel mechanism | frozen / trained；anomaly score | 成本與已報指標 | 交集／剩餘問題 |
|---|---|---|---|---|
| [VLM4TS, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39319) | AD；單線圖；附錄逐通道 screening、VLM 合看 | CLIP 無 TS 更新；patch-memory distance；VLM verification | 原生 Stage 1 為 2CN image-equivalent encodes；Max-F1；附錄 MSL 初步數字如上 | 最直接基線；未測 joint-image Stage 1 的關係辨識。 |
| [MLLM4TS v1](https://arxiv.org/html/2510.07513v1)，[作者頁列 TMLR 2026](https://qhliu26.github.io/) | AD/classification/forecast；color-coded composite；visual temporal alignment + numeric branch。文中稱 horizontally stacked，不能簡化為任意 overlay | Frozen CLIP；plot/numeric projection、任務 head 及 GPT-2 positional/LN 更新，attention/FFN 保留；重建 MSE | TSB-AD-M VUS-PR：Plot-TS .349、TS-only .296；另有 training/inference 圖，非同硬體重跑 | 視覺／數值融合已存在；全體資料增益不是 relation-only 增益。zero/few-shot 小節不能外推為 AD 零訓練。 |
| [VETime v2, 2026-10-13 preprint](https://arxiv.org/html/2602.16681v2) | AD；value/trend/residual RGB heatmap + folding、temporal alignment；附錄 CI 多變量 | MAE visual encoder frozen；時序/對齊/融合及 anomaly head 需訓練；0.5B 合成點預訓練；anomaly classification score、重建為輔助 | Affiliation-F1、F1_T、standard-F1、VUS-PR；Table 2 報 .02–.04 sec/series（其設定，SMAP/MSL 為 univariate） | 更直接的視覺 TSAD 競品；v2 明言 CI 可能漏跨變量依賴。zero-target-training ≠ 零訓練。 |
| [VisionTS++ v1, 2025 preprint](https://arxiv.org/html/2508.04379v1)、[官方 repo](https://github.com/HALF111/VisionTSpp) | Forecast；colorized multi-subfigure、跨變量表示 | MAE continual pretraining、quantile heads；非 frozen 全模型；無 AD scorer | MSE/MAE/概率預測指標；大規模預訓練成本不能歸零 | 多通道圖／色彩編碼不是空白；沒有 TSAD 關係定位證據。 |
| [CATCH, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/2b25c39788e5cf11d3541de433ebf4c0-Paper-Conference.pdf)、[官方 repo](https://github.com/decisionintelligence/CATCH) | Multivariate AD；數值 FFT frequency patches；學習 channel masks / attention | 需 target training 的重建模型；時間＋頻域重建誤差 | Affiliation-F1/ROC 等；訓練與逐窗頻域計算成本；非 CLIP/VLM | 強關係建模對照，不能因為不是影像而省略；不直接證明每個真實標籤是純關係異常。 |
| [ChaTSFM, ICML 2026](https://proceedings.mlr.press/v306/li26bu.html) | Forecast；numeric descriptors、稀疏跨通道 gated adapter | TSFM frozen、adapter 預訓練；無 anomaly score | 9 forecasting benchmarks；adapter 不是零成本 | 僅相鄰機制；不可列為已勝出的 TSAD baseline。 |

**MLLM4TS 可核查範圍**：讀到 §3.1–3.2、§4.1.2、§4.1.4、Tables 1/4、Appendix A/B；alignment 是視覺 token 與時間 segment 對齊，不是可直接移植的 anomaly heatmap。作者頁只有 Paper link；GitHub exact-name 搜尋無結果，本輪**未定位作者認證程式庫**，因此 SHA/file/function/line 均 `NOT AVAILABLE`，不能虛構。作者頁 TMLR 記錄連到 [OpenReview](https://openreview.net/forum?id=bhd6naKDoL)，本輪該頁遭 browser challenge；技術細節依 arXiv v1，未驗證 final 與 v1 完全一致。

**VETime 版本與 code**：v1 的 Reversible Image Conversion 與 v2 的 Traceable Image Conversion／CI 說明不可混寫。官方 `main` 為 `7b81a7efbae4760eafc438ffe32fa19df8de7465`；查閱 [`model/Vision_encoder/V_encoder.py` L30–52](https://github.com/yyyangcoder/VETime/blob/7b81a7efbae4760eafc438ffe32fa19df8de7465/model/Vision_encoder/V_encoder.py#L30-L52) freeze 選項、[`model/VTS_module.py`](https://github.com/yyyangcoder/VETime/blob/7b81a7efbae4760eafc438ffe32fa19df8de7465/model/VTS_module.py) alignment/fusion、[`Test_TSB.py` L180–207](https://github.com/yyyangcoder/VETime/blob/7b81a7efbae4760eafc438ffe32fa19df8de7465/Test_TSB.py#L180-L207) anomaly logits/probabilities。這是 source inspection，未驗證 released weights 與 v2 數字一致。

## 3. 最強三項反駁與方案取捨

1. **數值關係已足夠**：lag residual / covariance change 直接表達目標，無 rasterization；即使 joint CLIP 贏逐通道 CLIP，若無法超過 numeric-only 的同成本 Pareto frontier，研究沒有可歸因的視覺增量。不能以加融合 head 救回。
2. **圖像位置不等於關係定位**：overlay 遮擋、顏色分辨、每圖 autoscale 都會製造／消除關係；2/3/4 個垂直格只剩約 7/4.7/3.5 個 patch rows（未扣空白）。global nearest patch + height pooling 可能把 A 的 patch 匹配 B；全圖 attention 與全系列 memory 擴大支持域。這些否定直接套原 scorer 的理由充分，但不足以證明任何 joint image 都失敗。
3. **少圖未必較快，也可能只是少看資訊**：只選一對對比 38 通道全掃是不公平成本收益；painting、memory median、matching、資料搬移可能主導 wall time。兩次編碼中的 memory pass 是逐圖，scoring 才 batch；forward 次數、image-equivalent 次數必須分開。pair selection 若掃全部 pair 仍是 O(C²) 前置工作。

| 方案 | 可行性／新意 | 成本判斷／本輪處置 |
|---|---|---|
| A overlay + 原 scorer | 容易畫；關係及 localization 未建立 | 不推薦直接做，混合多項無法歸因因素。 |
| A 雙列圖 + 窗口共同距離（下節） | 可明確固定支持域／配對 reference；新穎性仍弱而待證 | **唯一保留的 preflight 切片**，只測固定 pair 的成本／品質交換。 |
| B learned/selective grouping | 選擇偏差／coverage 損失；pairing 並非新概念 | 先不加入；單 pair 按正常 prefix 固定，不做 grouping 演算法研究。 |
| C numeric residual + vision fusion | 數值 baseline 可能全部解釋增益；MLLM4TS 已有 trained fusion | 不進 adapter／融合訓練。 |
| D cascade + VLM | 一般 cascade 已有；無法隔離 Stage 1 問題 | 不納入。 |
| 更簡單的工程替代：重用 memory-pass embeddings | source 有重複 encode；可能少約一半 image-equivalents，需檢查 batch 數值差異與 cache 記憶體 | 優先於昂貴模型堆疊的工程選項，但**不是多通道研究貢獻**；不列第二個研究切片，也未實作。 |

## 4. 唯一待審切片：固定 pair 的窗口級共同正常性

問題改為：**在相同兩通道資訊、正常 reference、候選窗口與誤報預算下，一張雙列圖能否比兩張單通道圖保留品質並實測節省總時間？** 關係事件增益只是有有效標記後的次分析，不先宣稱 H1。

設計固定（未實作）：W=224、S=56、畫布 224×224；兩個 112px panel 共用 x 軸，無座標字／legend，固定 channel 順序及黑線，保留彩色辨識給未來而非本輪變因。定義 fit=train 前 80%、calibration=train 後 20%；所有 scaler、reference、pair 與 lag 選擇僅使用 fit。每通道用 fit mean/std，再用固定 [-4,4] y 範圍映射；不作 per-window autoscale；缺值 mask、飽和比例另報。窗口及 lag 所需 raw support 必須完全位於各自 split，跨界窗丟棄，不能用 calibration 建 memory 或 refit。這不是官方 preprocessing，B0 native 必須獨立呈現。

不沿用官方 map/stitch/align。每張 joint 圖的 14×14 patch tokens 分上下各 7 rows，在各 panel 平均、L2 normalize，得 `(u,v)`；reference 來自**同一正常窗口的成對 `(u_r,v_r)`**。共同距離固定為

`s_joint(w) = min_r [(1-cos(u,u_r)) + (1-cos(v,v_r))] / 2`。

不能分別 min_r 再相加（後者容許不同正常時間，各自正常卻破壞共同狀態）；這是一個明確、無梯度更新的 tuple-memory scorer，**不是已證明的新方法**。只出窗口 `[start,start+223]`，不把 patch 色塊稱為點級／channel root cause。self-attention 仍跨 panel，panel pooling 只是可追蹤表示位置，不能證明獨立 channel attribution。小 memory 以 fit 時間均勻取最多 32 個完整窗口，不依測試分數挑 reference；若 fit 有 M 個窗，索引為 floor(j(M-1)/(R-1))，j=0..R-1，R=min(32,M)，R=1 取索引 0。

必要改動將是新 renderer、prefix scaler/reference 管理、tuple scorer 與窗口候選 wrapper；全部尚未寫。normal-prefix 記憶 fitting／數值迴歸須列成本，不能因沒有梯度訓練就叫零資料適配。

### 最少對照：同一切片的必要消融，不是多個研究方向

| ID | 定義／目的 |
|---|---|
| B0-native | 兩通道各跑原生官方 `get_intervals`，逐通道報告；全序列 transductive，僅描述表。若要 C 通道全掃另列，不與 pair 壓縮主張混算。 |
| B0-matched | 同 pair、prefix normalization/reference、window score；各通道獨立圖與同一 tuple-memory 距離；也是新 wrapper，非官方 B0。 |
| B1 | 作者 appendix 是逐通道 CLIP + 多通道 VLM。無可重現公開 implementation，本輪 `NOT REPRODUCED`，不呼叫 VLM，也不把自寫版本當官方。 |
| B2 | 上述 joint 雙列圖／共同距離。 |
| B3 | 雙向 ridge lag residual：各方向用對方單一 lag 值＋截距預測本通道，lag 0..8、ridge=1e-3（標準化後，截距不罰）；fit 內前半擬合、後半以 MSE 選 lag，同分取較小 lag，再僅用全部 fit 重擬合。各方向 window RMS residual 除以 fit 後半固定驗證 RMS（零值則停），最後取兩方向最大值。另固定 Pearson correlation-change：window r 與 fit 全段 r 的絕對差；window 零變異則該窗不可評分並報缺失。兩者分開報，測試後不挑贏家。 |
| B4 | 半高解析度單通道 control（另一 panel 留白、保留固定位置）、同 pair 的獨立 min-reference scorer、固定 pseudo-random-pair control。後者在相同 eligible channels 的所有 a<b、排除主 pair 後，取 SHA-256(UTF-8 `issue13-pair-control-v1:a:b`) 字典序最小者（a/b 以十進位零起算索引置換）；不足兩通道則 N/A。前者隔離解析度；中者隔離共同記憶；後者僅量化選 pair 偏差，不能跨不同 pair 直接宣稱 representation 勝出。 |

matched 比較除 pair 外，各臂同可見 prefix、同候選 support、同 32 references、同 train-only threshold。B0-matched 每張單通道圖平均全部 14×14 tokens，再 normalize；B4 半高圖只平均含訊號的 7 rows。equal-compute 表另讓單通道 baseline 交替處理 A/B（按窗口序號 parity，非 start timestamp parity；每個起點只編碼一通道），以該通道 descriptor 對其 reference 的最小 cosine distance 評分，Q 校準窗也交替處理並合併校準，明列缺少的 channel-time coverage。主效能表仍需完整兩通道 baseline，不能只贏降資訊 control。

## 5. 真實資料與預註冊方案（僅設計）

**唯一首輪資料：SMD machine-1-1**，選擇依檔名字典序，不按事件結果。來源為 [OmniAnomaly 官方資料說明](https://github.com/NetManAIOps/OmniAnomaly/blob/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/README.md)：28 台、38 維，train/test 是前後半，提供異常時間與 interpretation dimensions。此標籤不提供「只改關係且單變量不可辨識」保證。取得無帳號門檻；API metadata 查得 train/test 各 9,739,818 bytes，interpretation_label 311 bytes；未下載內容。train blob `01303e82d3033210d1bfd6272199fc42f2cf82d1`，test blob `0c48ff71d3d72128731b7045f49a33d9383a969e`；未來需另外記錄實際下載 SHA-256，不把 Git blob hash 當檔案 SHA-256。

**預定 CPU-only preflight cap：單 machine、下載 ≤25 MiB、單 CPU process、wall ≤30 min、RSS ≤2 GiB、產生 ≤64 張診斷圖，0 model calls。** 這是資源上限，不是實測時間。依順序做：

1. 固定資料 revision、解析行列／缺值／常數通道／train-test 邊界、索引基準及 label span；若 provenance 或標籤對齊不清楚即停止。讀值前將本設計 hash/commit 封存。
2. 只以 train 前 80% 的非重疊 224 點區塊，選兩半均有同符號、|Pearson r|≥.5 的最穩定 pair（最大化兩半 |r| 的較小值；tie 用 channel index）。後 20% 只校準門檻，不能重選 pair。沒有 pair 就停，不讀 test labels 找替代機器。常數／缺值通道預先排除並記錄，不能默默換資料。
3. 固定 panel pixel→raw time 對照，列缺值與 clipping；用 train 依時間均勻抽取最多 32 windows 畫圖，再作座標置換／單通道重複／正常模式診斷，總圖數 ≤64。不載入 CLIP，故只能證明表示與支持域合約，**不能證明 embedding 可分性**。
4. numeric-only 與 univariate probe 僅在後續獲准的 CPU preflight 執行：單通道 z-score、AR residual、window mean/std、標準化 PSD 距離，參數只由 train 決定。先存 frozen config，再一次評估 test。所有真實標籤先稱 general anomaly；多個 interpretation dimensions 只能稱 multi-channel-labelled event。沒有專家機制標註，relation-anomaly recall=`NOT OBSERVABLE`。
5. 報每事件 univariate probe hit/miss、pair 是否涵蓋標註通道、候選支持域、數值基線得失；univariate probes 沒命中不證明「所有單通道 detector 不可辨識」。如果資料不能支持關係歸因，保留壓縮品質問題，撤回 H1 的 relation-specific 措辭；不能將未知標成純關係事件。

**本切片不需要合成干預**，避免再次把有限局部不變量當因果識別。若 owner 後續堅持 relation-only 證明，需另一份協定，不能在本切片臨時注入：正常↔正常 donor 與同操作 sham、相同 boundary、normal-mode change、局部 mean/std/PSD/自相關／可學習單變量 probe 的 held-out detectability、完整 raw+preprocess+memory 支持域都必須獨立控制。PR #11 已看過的任何 seeds／資料（包括 101/211/401/503/607 等）一律不得作確認性證據；也不因換 seed 就聲稱獨立。此處沒有指定或生成新 synthetic seed。

### 待批准模型 pilot 的評估合約

所有主比較採窗口候選，test 不改門檻：train 後 20% 均勻取 Q=20 個完整窗口（沿用 reference 的均勻索引公式），用其 score 的 99th percentile（線性插值分位數）；NaN／不足 20 個校準窗即停止。20 窗分位數只供 feasibility，不能主張校準誤報率已有統計保證。超限窗以 score 遞減、start 遞增破同分，greedy 保留不重疊窗，每 4096 點固定 block 最多 K=8；跨 block 窗按 start 歸屬，不可跨切分借資料。B3 的兩個固定 detector 各獨立同 K 表；不可取 test 上較好者再合併。

主指標：event precision/recall/F1（先最大化 one-to-one 匹配數，再最大化 IoU 總和，剩餘 tie 先較早起點；IoU≥.1，額外附 IoU≥.3 敏感度，禁止事後改主門檻）、每 1000 正常點 false proposals（與任何 GT 事件皆無交集的候選數／完整 test 正常點數）、normal/sham（未設 sham 則 N/A，不記 0）、univariate-labelled recall（interpretation 恰好一個維度，並非純單變量因果證明）、per-event win/loss、候選覆蓋量與支持域。長事件若不可能被 224 點窗達到 IoU 門檻，列為不適用於本切片的長事件並同時報原始全事件分母與 eligible 分母，不隱藏 miss；native intervals 的表不混入 wrapper 表。

補充 threshold-free 指標固定為 **window average precision（AP）**，不稱 point PR-AUC：對所有完整、有效的 grid windows，label=是否與任一 GT 事件 IoU≥.1，使用原始 window score，按 score 降序、相同 score 合為一個 threshold，計算 sum(Δrecall×precision)。不先 threshold/top-K、不作 point adjustment、不把分數插值回點級；尾端不足 224 點無 window score，另報 uncovered tail 長度。相同有效 window 集套用所有 matched arms；任一臂缺值須共同排除並報分母。沒有正窗或負窗時 AP=N/A。重疊 windows 不是獨立樣本，不據此計算顯著性。

relation recall 只有外部機制標註或另案有效干預才報數值。單 machine 是 feasibility，不是確認性研究；後續確認需在未看過的 machines 上另行封存，不把此機器調參結果搬成論文成績。

## 6. 成本帳與停止線

令 `N=floor((T-224)/56)+1`（T≥224）、C 通道、G 組、R≤32 fit references、Q=20 disjoint calibration windows、B scoring batch size。圖片數、image-equivalent backbone passes、Python forward invocation 分開記錄；CLIP token pooling 不是另一次 backbone。

| 臂／每序列 | 梯度訓練 | 圖／window | CLIP image-equivalents | 實際時間／記憶體 | VLM |
|---|---|---|---|---|---|
| 官方 B0 全掃 | 無 | CN | 2CN | `NOT MEASURED`；call 次數 C[N+ceil(N/B)] | Stage1=0；若 full VLM4TS 則逐通道至多 C 次 verification，token 未測 |
| 作者 appendix B1 | 無 TS 更新 | Stage1 CN；Stage2 composite | 2CN（依 released Stage1 估計） | 未重現；VLM aggregation code 缺 | 論文描述合併驗證，不能虛構實測 calls/tokens |
| B0-matched 固定 pair | 無；prefix fitting 有成本 | 2(N+R+Q) | 2(N+R+Q)，cache 各圖一次 | `NOT MEASURED`；memory/scoring CPU 成本另計 | 0 calls / 0 tokens |
| B2 joint pair | 無；prefix memory | N+R+Q | N+R+Q，cache 各圖一次 | `NOT MEASURED`；對 B0-matched 理論少一半圖，但非一半 wall-time 保證 | 0 / 0 |
| B3 numeric | ridge fit，非神經訓練 | N numeric windows，0 images | 0 | train pairing 約 O(C²T_train)，固定 pair score 約 O(T×lag)；未量測 | 0 / 0 |
| B4 半高單通道／equal-compute | 無 | 前者 2(N+R+Q)，後者約 N+Q+2R | 同圖片數 | coverage、reference 額外成本分列 | 0 / 0 |

例：T=4096 → N=70。官方兩通道 140 圖、280 image-equivalents；官方 38 通道 2660 圖、5320 image-equivalents。matched R=32、Q=20 時 pair baseline 244 圖／encodes、joint 122。**不能用 122 vs 5320 宣稱 joint 表示省 98%**，其中多數是捨棄通道與 reference protocol 改變。若將所有 C 通道不重複配對，理論 G=ceil(C/2)，但本切片不驗證所有 pairing 的覆蓋／品質，也不授權全掃。

未來模型 pilot 必須另核准，建議 hard cap 為 test 前 4096 點（按時間，不按標籤選）、最多 6 個視覺 control 臂、總 ≤1500 image-equivalent encodes、GPU wall ≤20 min、0 VLM、0 training、0 paid API；超 cap 停止而非改 benchmark 求成功。每臂包括 R references、Q calibration、warmup 與失敗嘗試；正常校準圖若使預算超限也必須停。計時需包含 render/encode/memory/matching/selection/end-to-end、CUDA synchronization、cold load 與 steady-state 分開、peak GPU allocated/reserved、CPU RSS、cache bytes；重複量測同時算進 cap。

| 停止閘門 | 預先要求及後果（全部是提案，未通過） |
|---|---|
| 資料品質 | 無可用 stable pair、索引不明、缺值無法對齊、校準窗不足、任何通道 clipping >1%：停止／先修設計，不用 test labels 選替代。真實資料沒有 relation GT 就不得報 relation recall。 |
| 單通道 confound | 有局部 univariate probe 命中時，該事件不得用作「純關係」證明；保留 general anomaly 成績和每案得失。probe 未命中也不能升格純關係。 |
| 品質／成本 | 未來 tiny pilot 必須同時滿足：B2 相對完整 B0-matched 的 Event-F1 與 recall 各退步≤.02、normal false proposals 不增加、實測 total time 降≥20%、peak GPU memory 不升；任何一項失敗即停止擴樣。這是投資門檻，不是統計顯著性標準。 |
| numeric dominance | 若 B3 任一預定 detector 在同 K、同 false-proposal cap 下 F1/recall 均不差於 B2 且更便宜，停止視覺主線；不加 adapter／VLM 救題。 |
| 新穎性 | 若查到已公開同 tuple-memory／pair compression 設計且無可量測差異，或收益完全來自解析度、捨棄通道、cache、threshold 變動，撤回方法主張並 PARK。一般 tuple NN 與分格圖本身不聲稱新穎。 |
| 證據不足 | tiny panel 無事件或 eligible events 太少：只報 feasibility，不讀更多 label 挑案例；需新批准擴樣。弱負結果不等於模型本質不可能，弱正結果不等於研究通過。 |

## 7. 審查完成條件與結論

本輪完成原版／附錄／競品的來源核對，揭露 MLLM4TS code 可得性缺口與 paper/release 差異，並提供單一待審方案。未做任何新實驗，不能報 accuracy／latency 改善。最值得先花 CPU 的是**資料與表示能否公平比較**，不是堆更多模型。若 owner 不接受窗口級壓縮重述，或要求現在就證明純關係 anomaly localization，現有證據不足，應停止而非沿用 Issue 假設。

因此唯一 P0 判定維持 **`P0_REFRAME_REQUIRED`**。下一步是 owner 審查這個單一切片與停止線；不是啟動推論。歷史 PR #11 與 Issue #9 的結果、狀態及資料均保持原狀。
