# TSB-AD 高分方法：哪些訊號值得移植到 frozen ViT？

調研日期 2026-12-21；上游 TSB-AD 固定於 `2d7471eb05`；只讀公開程式、PR、論文與已發布結果表，未執行任何 detector。

## 一、核心結論

**建議先加兩路原始數值訊號：短窗差分／尖峰殘差，以及保留振幅的多尺度統計距離。** 接著用同一批 frozen ViT embeddings 做雙參照近鄰搜尋。

目前短事件常完全沒有警報，只調整既有五路分數的峰值位置，無法補回影像化或長窗平均已丟掉的訊號。這是待合成資料驗證的假說，不能把榜單差距當成可直接取得的增益。

### 哪些因素有比較證據？

- **前綴統計能補預訓練模型。** TiFAD ZS → semi 在 U 從 0.5785 到 0.6841（**+0.1056**），同一模型增加前綴統計 kNN、差分與分數轉換；WSD +0.292，IOPS 反而 −0.090。
- **低維統計本身就很強。** 據 [Syntropic PR #82](https://github.com/TheDatumOrg/TSB-AD/pull/82)，單用窗口統計 kNN 已有 0.6035，DiffZ 0.4081，Time-RCD 0.4907，合併後 0.6692。
- **形狀對照有較乾淨的配對證據。** Syntropic 加前綴 Matrix Profile 後增加 0.0194（154 勝、123 平、73 負）。UCR 從 0.4598 到 0.5244，佔總增量約 67%；WSD、IOPS 幾乎不變。
- **逐檔神經網路訓練的邊際收益較小。** PrismAD 加 ChannelMAE 成為 NeuroPrism，U 增加 0.0103。
- **雙參照值得驗證，貢獻量仍未知。** 兩個榜首都同時問「和已知正常段有多不同」與「在本檔其他不重疊時段有多罕見」，再加點級殘差。兩者 U 均值只差 0.0021，逐檔絕對差平均 0.1063。沒有控制其餘因素的雙參照消融，不能把 0.72 全歸給這一項。

---

## 二、方法、測試資料與成本

資料來自 [TSB-AD `2d7471eb05` 榜單](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/docs/static/leaderboard/TSB-AD-updated.html#L265-L322)與[逐檔結果](https://github.com/TheDatumOrg/TSB-AD/tree/2d7471eb05/benchmark_exp/leaderboard_results)。

- U/M：350/180 檔等權平均，四捨五入至三位。
- **P**：本檔官方正常前綴；**F**：完整序列含前綴。P+F、F 均為離線。
- **p**：估計週期；五統計＝標準差、極差、最大、最小、平均。
- 成本為公開 U 結果 `Time` 欄的**中位／平均秒每檔**。硬體和並行方式不同，不能據此直接比較速度。
- ⚠ 表示開發看過 Eva、切分重疊或其他需注意的風險。
- 每列均有程式及逐檔 CSV；證據欄另列作者說明或論文。

|方法|U / M|核心機制|測試資料|超參數來源與風險|預訓練|成本（秒）|證據|
|---|---|---|---|---|---|---|---|
|DualRefKNN|.719 / .569|16–512、p、2p；八統計與 z-normalized 32 點形狀，各比 P、F 的 3NN。覆蓋平均、尺度 z 後取最大，四路加點級殘差。|P+F；回歸也擬合 F|參照各 ≤10k；Tuning 去重。⚠ 看首輪 Eva 分組結果後再調|無|1.04 / 4.31，A6000|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/DualRefKNN.py#L185-L216)、[PR 87](https://github.com/TheDatumOrg/TSB-AD/pull/87)|
|DR-kNN|.717 / .566|4–512、p、2p；統計、形狀、原值、FFT，P 第 1 近鄰、F 排重疊後第 3 近鄰。加 AR 殘差，robust z 正部等權平均。|P+F|P/F 抽 6k/8k。⚠ Tuning＋472 檔；43 份 Eva 有近重複；開發評三版|無|18.98 / 62.11，單 CPU 執行緒|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/DRkNN.py#L169-L277)、[PR 91](https://github.com/TheDatumOrg/TSB-AD/pull/91)|
|MSGeomAD|.701 / —|統計、PAA 形狀、PCA、雙向 AR／差分、STFT 五路。robust z 截斷，75% 加權平均＋25% 前二均值。|P+F|權重 2/1.4/.6/1/.5；作者稱全部由 U-Tuning 選出|無|3.60 / 6.03，CPU|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/MSGeomAD.py#L608-L637)、[PR 106](https://github.com/TheDatumOrg/TSB-AD/pull/106)|
|Syntropic-MP|.689 / —|Syntropic 加 p 長窗到 P 的 z-normalized 最近距離，排除 ±⌈p/4⌉，覆蓋取最大。|P+F|2/1/.5/1。⚠ U-Tuning＋另 472 檔篩選，45 份 Eva 有同長同標籤對應檔|Time-RCD，合成|1.94 / 11.97，CPU|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/Syntropic_MP.py#L17-L69)、[PR 104](https://github.com/TheDatumOrg/TSB-AD/pull/104)|
|CHARM kNN|.678 / .539|64/128/256 embedding cosine 3NN；16–512 五統計 L2 3NN。各尺度全檔 z、跨尺度最大後相加。|P+F；API|參照 ≤10k；依通道數調整尺度。⚠ 有舊版 Eva 比較，最終選參集未交代|C3 CHARM，真實多來源|三尺度 API＋近鄰；秒數未知|[runner](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/Run_CHARM.py#L166-L193)、[README](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/Run_CHARM_README.md)|
|CHARM ZS|.606 / .459|128 窗，以 20 組 IsolationForest 挑最不異常的 70% 當參照。cosine 3NN 加 .4×窗標準差。|F；無 P，逐檔擬合森林|同上；參照可能含自己|同上|單尺度 API＋4,000 棵樹＋近鄰|[runner](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/Run_CHARM.py#L196-L214)、[PR 74](https://github.com/TheDatumOrg/TSB-AD/pull/74)|
|TiFAD|.684 / .502|ZS logit、P 五統計 3NN、DiffZ 各做 robust z，U 按 2/1/.5 加總；M 用高分通道與聯合統計。|P+F|權重與 checkpoint 都由 Tuning 選出|自製 8M patch Transformer，合成注入|.34 / 3.70|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/TiFAD.py#L599-L621)、[PR 94](https://github.com/TheDatumOrg/TSB-AD/pull/94)|
|TiFAD ZS|.578 / .408|median/IQR＋asinh，差分、局部統計、非重疊最近窗距離送 Transformer；10,192 點窗、半窗步長、三角加權。|無 P；榜列延遲 online，約 6,500 點前視延遲|同一 Tuning 選出的 checkpoint|同上|.19 / .52|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/TiFAD.py#L410-L454)、[榜 L317](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/docs/static/leaderboard/TSB-AD-updated.html#L317)|
|Syntropic|.669 / —|p/2、p、2p、16/64/256 五統計 3NN，覆蓋與尺度取最大；加差分最大濾波與 Time-RCD。|P+F|2/1/.5。⚠ 等權版 Eva .646 後，在 U-Tuning 試 16 變體再評|Time-RCD，合成|6.59 / 16.20，CPU|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/Syntropic.py#L75-L139)、[PR 82](https://github.com/TheDatumOrg/TSB-AD/pull/82)|
|NeuroPrism|.671 / .576|PrismAD 加逐檔約 100k ChannelMAE，遮罩重建誤差 .45＋latent cosine/L2 5NN .55，成為第六路。|P 訓練＋F 校準|M-Tuning 20 檔；seed 2024、25 epochs、最多 4,096 窗|無外部預訓練|M 平均約 10.2，T4；U 未報|[v6](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/tppot/methods_v6_stpot.py#L161-L205)、[PR 103](https://github.com/TheDatumOrg/TSB-AD/pull/103)|
|PrismAD|.661 / .564|波形 kNN、水準統計、低變異、Hankel PCA99、近期對照。ST-POT 尾端校準、漂移修正，平均和最大各半。|P+F；含 PCA 擬合|M-Tuning 20 檔；95/99.5 百分位、τ=2、knee=6|無|M 平均約 1.18，T4；U 未報|[v7](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/tppot/methods_v7_canonical.py#L34-L72)、[預印本與 README](https://github.com/zhenyu-02/TP-POT)|
|HYDRA|.653 / .446|單一窗長，以近鄰圖入度逐層壓縮代表窗。原窗到各層代表的 1NN 距離，層內 z、跨層最大、覆蓋平均。|F；無 P|U 週期 rank 1、M 64；stride 1、K=2、HNSW 16/100/40。選參紀錄不全|無|3.29 / 18.60|[approx](https://github.com/TheDatumOrg/HYDRA/blob/5f76abee37/HYDRA/models/HYDRA_approx.py#L182-L324)、[PACMMOD 2026](https://doi.org/10.1145/3802074)|
|HYDRA Exact|.653 / .435|同架構，sklearn 精確近鄰。壓縮時 `kneighbors()` 不傳 X 再取第 2 欄，會取第二個非自身鄰居。|F；無 P|同系列；Exact 完整命令未公開|無|1.19 / 120.86；長檔近平方|[exact](https://github.com/TheDatumOrg/HYDRA/blob/5f76abee37/HYDRA/models/HYDRA_exact.py#L73-L76)、同論文|
|KNN-MeanRef|.641 / —|全檔 min-max，原值窗 max(8,p)，排重疊窗。最近 5 窗平均距離與對最近 10 窗平均波形的最大殘差，robust z 後取大。|F；無 P|窗 ≤20k；5 由 U-Tuning、10 由合成研究固定。⚠ 見過 Eva 後改設計，四變體上 Eva 驗收|無|.62 / .77，CPU|[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/KNN_MeanRef.py#L66-L134)、[PR 101](https://github.com/TheDatumOrg/TSB-AD/pull/101)|

### 幾個容易忽略的實作細節

**DualRefKNN** 的點級分支值得特別注意：

- 左右相鄰跳幅取較小值，辨認單點尖峰。
- 與周圍七點中位數的差。
- 用近鄰及週期前後位置做雙向線性插值，保留預測殘差。

三條殘差取最大超額後乘四。其尺度取全檔 99 百分位、前綴第五大值與 robust range 的十分之一之最大值。這部分直接移植會違反我們的真實資料校準限制，而且線性回歸本身在全檔擬合。

**DR-kNN** 的四種描述刻意保留不同資訊：

- `stat`：五個窗口統計。
- `shape`：平均縮至最多 48 點後做窗內 z-normalization。
- `raw`：保留振幅的縮小原始波形。
- `spec`：窗內標準化後最多 24 個 FFT 幅度。

它用分塊矩陣乘法與參照抽樣控制成本，查詢步長通常為 `max(1,w//8)`。相較於 DualRefKNN，這是一個更適合用來研究多種特徵互補性的設計。

**MSGeomAD** 的 WSK 特徵在五統計之外加入一階、二階差分 RMS。形狀分支則把原始、窗內標準化、斜率三個 PAA 表示分開評分。其統計分支的窗到點回填採最大與平均各半；其他分支使用不同的回填方式，最後再融合。

**CHARM** 的作者明確指出，逐尺度 z-score 後再取最大相當重要，跳過這一步約損失 6 個百分點。不過該數字來自作者說明，未提供完整配對消融表。對我們而言，可以驗證「合成資料預先固定的尺度轉換＋跨尺度最大」，不能照搬全檔 z-score。

---

## 三、弱資料集比較

依檔名對齊全部 350 份公開 U 結果，並與[原始基準表](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/benchmark_eval_results/uni_mergedTable_VUS-PR.csv)交叉核對。七組共 140 檔。

N2 為提供的雙向結果。原始基準表把榜上的 KNN 0.35 列為 `Sub-KNN`。

|方法|UCR 70|WSD 20|IOPS 15|SVDB 18|MITDB 7|MGAB 8|SED 2|
|---|---:|---:|---:|---:|---:|---:|---:|
|**N2 雙向**|.414|.183|.359|.284|.172|.006|.243|
|Sub-KNN|.366|.100|.095|.563|.361|.244|.871|
|Sub-PCA|.124|.094|.227|.522|.363|.005|.031|
|MatrixProfile|.340|.018|.104|.360|.390|.289|.724|
|DualRefKNN|**.659**|.674|.501|.709|.553|.183|.910|
|DR-kNN|.509|**.728**|**.622**|.748|.434|.259|.958|
|MSGeomAD|.563|.698|.596|.689|.398|.113|.945|
|Syntropic-MP|.524|.627|.523|.462|.482|.224|.950|
|CHARM kNN|.491|.668|.457|.692|.482|.222|**.989**|
|CHARM ZS|.501|.502|.449|.766|.520|.089|.922|
|TiFAD|.524|.628|.499|.456|.454|.319|.960|
|TiFAD ZS|.505|.336|.589|.353|.433|.344|.942|
|Syntropic|.460|.627|.522|.422|.454|.191|.950|
|NeuroPrism|.566|.568|.503|**.786**|.454|.166|.978|
|PrismAD|.516|.559|.501|.746|.466|.178|.978|
|HYDRA|.488|.632|.468|.752|.522|.469|.686|
|HYDRA Exact|.478|.621|.475|.704|.568|**.594**|.680|
|KNN-MeanRef|.556|.688|.438|.735|**.577**|.486|.721|

### 觀察

|資料集|觀察與值得研究的訊號|
|---|---|
|UCR|DualRefKNN .659，較 N2 高 .245。單獨增加前綴 MP 也讓 Syntropic 提高 .065，支持形狀記憶與多尺度比對。|
|WSD|DR-kNN .728、MSGeomAD .698、KNN-MeanRef .688；差分、短窗能量、局部波形殘差都有研究價值。|
|IOPS|DR-kNN .622、MSGeomAD .596。TiFAD ZS 甚至比 semi 高 .090，顯示前綴參照也可能在工況漂移時傷害表現。|
|SVDB|NeuroPrism .786、CHARM ZS .766、HYDRA .752，波形形狀、局部變異與多層參照值得重視。|
|MITDB|KNN-MeanRef .577、HYDRA Exact .568、DualRefKNN .553，支持保留原始波形的近鄰對照。|
|MGAB|HYDRA Exact .594、KNN-MeanRef .486；遠高於兩個榜首。單純統計或 PCA 類表示可能不足，宜研究原始值近鄰與代表窗。|
|SED|多數新方法很高，但只有兩檔，不宜據此推導一般結論。|

140 檔的加權平均：

|方法|弱資料集平均 VUS-PR|
|---|---:|
|N2|約 .321|
|DualRefKNN|.622|
|KNN-MeanRef|.585|
|MSGeomAD|.574|
|DR-kNN|.572|

同時，N2 在既有強項仍具優勢：

|方法|SMAP|Exathlon|SMD|
|---|---:|---:|---:|
|N2|.980|.985|.858|
|DualRefKNN|.909|.899|.839|
|DR-kNN|.912|.974|.841|
|MSGeomAD|.880|.987|.831|

這支持保留 ViT 訊號、研究互補分支。上述資料集比較只能作為事後解讀，不能用於逐資料集選模型、設定權重或決定實驗勝負。

### 短事件的額外證據

從公開結果表的 metadata 篩選 `num_anomaly=1` 且 `0<anomaly_len≤60`，共 54 檔，其中 UCR 29、YAHOO 18。

|方法|單一短事件檔平均 VUS-PR|
|---|---:|
|DualRefKNN|.785|
|MSGeomAD|.738|
|KNN-MeanRef|.716|
|Syntropic-MP|.710|
|TiFAD ZS|.682|
|DR-kNN|.681|
|PrismAD|.617|
|CHARM kNN|.569|
|MatrixProfile|.373|
|Sub-KNN|.344|

**這是單短事件檔的排名品質。** 無法推算同一警報預算下的事件命中率，也未涵蓋多事件檔。現有的 87% 未觸及事件問題仍需在合成資料獨立檢驗。

---

## 四、標籤、前視與選參風險

### 4.1 推論時是否使用標籤？

[Run_Detector_U.py L45–87](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/Run_Detector_U.py#L45-L87) 與 [Run_Detector_M.py 同段](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/Run_Detector_M.py#L45-L87)：

- 從檔名取 `tr` 作為正常前綴長度。
- Semi-supervised 傳入 `data_train` **和完整序列**。
- Unsupervised 傳入完整序列。
- `Label` 用於最後的 `get_metrics()`。

未見上述 detector 使用 `1st`、真實標籤或資料集名稱決定推論策略。

不過，P 是額外正常段資訊，且榜上連 P 一起評分。DualRefKNN L199–213、DRkNN L181–202 的 P 分支允許自匹配，可能壓低正常前綴分數。

需要分清三種情況：正常前綴資訊、未來資料前視、直接使用標籤。

### 4.2 HP 與 runner 的實際關係

[HP_list.py L117–159、305–376](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/HP_list.py#L305-L376) 及 [model_wrapper.py](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/model_wrapper.py#L643-L667) 顯示各方法使用全域設定：

- DR-kNN、PrismAD 為空字典，實際採 detector 內預設。
- NeuroPrism 設 `seed=2024`。
- DualRefKNN 設 `k=3, max_ref=10000, shape_len=32`。
- Syntropic、Syntropic-MP、MSGeomAD 明列融合權重。
- TiFAD 兩版設 `max_len=10192`。
- KNN-MeanRef 設 `k_dist=5, k_ref=10, min_window=8, max_windows=20000`。

字典名稱 `Optimal` 無法證明執行過官方 grid。官方 [HP_Tuning_U.py L34–72](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/HP_Tuning_U.py#L34-L72) 使用 Tuning 標籤計算指標。

**CHARM 是重要例外。** 榜上兩列來自獨立 `benchmark_exp/Run_CHARM.py`。通用 wrapper L575–599 是舊的單窗版本。上游 [2d7471eb05 提交說明](https://github.com/TheDatumOrg/TSB-AD/commit/2d7471eb05) 也特別澄清此事。

### 4.3 Eva 接觸與切分重複

|方法|證據與判讀|
|---|---|
|DualRefKNN|[PR 87](https://github.com/TheDatumOrg/TSB-AD/pull/87)。作者明述首版 Eva U=.7162、M=.5483，看過分資料集結果後，再回 Tuning 開發一次，成為 .7192/.5692。存在 Eva 回饋。|
|DR-kNN|[PR 91](https://github.com/TheDatumOrg/TSB-AD/pull/91)。使用 Tuning 和另 472 檔，其中 43 份 Eva 有同標籤近重複。開發期評了 .653、.678、.717 三版。作者報移除 43 份後 U=.727。|
|MSGeomAD|[PR 106](https://github.com/TheDatumOrg/TSB-AD/pull/106)。作者稱所有設計、截斷、權重都由 48 份 U-Tuning 選出，凍結後 Eva 一次。|
|Syntropic|[PR 82](https://github.com/TheDatumOrg/TSB-AD/pull/82)。首版等權 Eva=.646 後，在 Tuning 上比較 16 個變體，最終 .6692。作者明示測試集曾提供開發回饋。|
|Syntropic-MP|[PR 104](https://github.com/TheDatumOrg/TSB-AD/pull/104)。另 472 檔確實用於接受或淘汰候選。[補充說明](https://github.com/TheDatumOrg/TSB-AD/pull/104#issuecomment-7680160869) 指出 45 份 Eva 同長、同標籤，包含 32 UCR、13 YAHOO。移除後 MP 的配對增益仍有 +.0189。|
|TiFAD 兩版|[TiFAD.py L15–16](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/TiFAD.py#L15-L16) 明載權重與 checkpoint 都由 Tuning 選出。即使 ZS 沒有在目標序列訓練，仍不符合我們的 checkpoint 選擇規則。|
|PrismAD／NeuroPrism|[PR 103](https://github.com/TheDatumOrg/TSB-AD/pull/103) 聲明使用 M-Tuning 20 檔鎖定。另見 [v7 L6–8](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/tppot/methods_v7_canonical.py#L6-L8) 報 M-Eva 消融，無法確認消融結果與架構決策的時間先後。|
|KNN-MeanRef|[PR 101](https://github.com/TheDatumOrg/TSB-AD/pull/101)。看過前綴版本 Eva 後加入排重疊、移除前綴；後續合成研究設計四種候選，全部在 Eva 評估，預先指定的候選通過驗收且排行最高。|
|CHARM|舊版 [Run_CHARM.py L21–34](https://github.com/TheDatumOrg/TSB-AD/blob/5e34825edc/benchmark_exp/Run_CHARM.py#L21-L34) 已列 Eva 結果與 pooling 比較，最終參數選擇資料未明。|
|HYDRA|上游 [榜單提交](https://github.com/TheDatumOrg/TSB-AD/commit/dcff9398d3) 說明由 benchmark 方重現，指定 HYDRA `5f76abe`。附帶 HP 表列 U rank 1–3、M 16–256；選 U=1、M=64。未取得完整選參實驗紀錄。|

另外，DualRefKNN 作者指出 U-Tuning 有一份、M-Tuning 有三份與 Eva 重複；因此所有直接使用完整 48/20 檔 Tuning 的方法都有潛在切分重疊問題。

DR-kNN 的 43 份與 Syntropic-MP 的 45 份採不同判準，不能直接視為矛盾。

這些證據顯示部分方法存在開發獨立性問題，未證實有 detector 直接以 Eva 標籤擬合。

### 4.4 真正的因果性

- [find_length_rank L7–54](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/utils/slidingWindows.py#L7-L54) 最多取前 20,000 點，可能跨過正常前綴。
- DualRefKNN L246–308 使用全檔分位數及雙向線性回歸。
- DR-kNN L230、245 使用完整序列估週期與標準化。
- [ST-POT L325–361](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/tppot/methods_v6_stpot.py#L325-L361) 明確讀取後段 Q25/Q50/Q80。
- 即使開啟 `PrismAD.py:78–94` 的 `causal_only`，`methods_v6_stpot.py:148–155` 仍有覆蓋窗回填與置中最大濾波。
- TiFAD ZS 在榜上列為延遲 online，實際有窗內前視，不能直接和 forward-only N2=.495 比較。

### 4.5 評分版本風險

KNN-MeanRef 的 [PR 101](https://github.com/TheDatumOrg/TSB-AD/pull/101) 報告，舊 pip 版本的週期估計器會讓同一 detector 的 U VUS-PR 從 .6410 變成 .6566。週期同時影響偵測窗和 VUS 緩衝區。

後續比較應固定評分版本，並確認我們目前採用的 `find_length_rank` 與 `get_metrics` 是否對應該 commit。

---

## 五、預訓練資料與重疊可能性

### CHARM

[Giving Sensors a Voice: Multimodal JEPA for Semantic Time-Series Embeddings](https://arxiv.org/html/2605.31580v1)，ICML 2026。

- 使用 JEPA 訓練、通道描述、TCN 與 Transformer encoder。
- 論文附錄 H 列出 UEA、ETT、SKAB、MetroPT-3、Weather、Electricity、機械故障與穿戴裝置等真實資料。
- 作者稱與下游 benchmark 重疊時只使用其 train subset。
- 附錄 J 的 UCR-AD 屬另外訓練重建頭的下游評估；不能據此認定 CHARM embedding 預訓練包含 UCR。
- 榜單使用 API，權重未公開，runner 沒有鎖定確切模型版本。

**判讀：** 無法排除同源資料。建議借用其 embedding 和統計分支的比較方式，沿用我們自己的 frozen ViT。

### Syntropic／Syntropic-MP：Time-RCD

[Time-RCD 論文](https://arxiv.org/html/2509.21190v3)，ICML 2026。

- Encoder-only Transformer，patch size 16，8 層、8 heads。
- 論文主要模型報告使用 25 億合成資料點，含人工注入異常。
- [公開生成器](https://github.com/thu-sail-lab/TSAD_dataset_gen_public) 提供合成資料產生方式。
- `Syntropic.py:33–35` 鎖定 Hugging Face revision `0880420070a524efe14d7e163b34dcca90d2be1b`。

**判讀：** 未見直接使用 TSB 原始序列預訓練的證據。新版 checkpoint 的完整訓練及驗證清單無法逐筆確認；其融合權重確實使用真實 Tuning 選擇。

### TiFAD

[TiFAD.py L4–53](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/TiFAD.py#L4-L53)：

- 約 8M 參數，預設 patch 16、8 層、8 heads、hidden size 256。
- 合成序列加人工注入異常。
- 實際輸入包括一二階差分、9/33 點局部統計、32/128 點最近窗距離。
- [權重庫](https://huggingface.co/vilhess/patch-anomaly-detector/tree/720dc5bbbde2451456d02a12f63de15b4d869e2f) 鎖定 `720dc5bbbde2451456d02a12f63de15b4d869e2f`，沒有公開資料卡。

**判讀：** 合成訓練架構有參考價值，但 checkpoint 選擇用過真實 Tuning，不能直接納入我們的嚴格 synthetic-only 系統。

---

## 六、最值得移植的五個構想

### 共同約束

所有尺度、權重、分數轉換、門檻及選型只用合成資料決定。

即使不讀標籤，也不在真實 P/F 估分數分位數、MAD、z-score 校準、擬合 PCA／AR／森林或訓練 MAE。

以下 P 方案假設允許把本檔無標籤前綴當純查詢庫；若不允許，改用既往非重疊窗。嚴格因果版只給已結束窗的右端打分，前綴未讀完時不能利用其未來部分。

### 1. 短事件原始值分支

**優先度：最高。**

借用 DualRefKNN 的點級訊號、MSGeomAD 的差分能量及 TiFAD 的局部特徵：

- 一、二階差分絕對值。
- 短窗中位數殘差。
- 短窗差分 RMS。
- 雙向版加入左右跳幅較小值，因果版使用落後差分。
- 保留一條完全不平滑的分數。

**相容性：** 可以。使用固定運算和合成資料決定轉換，不做真實資料回歸或分位數校準。

**接入方式：** 獨立數值分支接 N2/N4/N6。無需修改或重新訓練 ViT。

**成本：** 固定少量短窗約 O(n)。

**主要風險：** 正常尖峰、高頻雜訊與量綱差異造成誤報。最大濾波可能只是放大警報範圍，須另外量測是否真的發現更多事件。

### 2. 振幅與形狀分開比較

借用 MSGeomAD、DR-kNN、CHARM 的多視角設計：

- 同一組短、中、長窗口計算五統計及差分 RMS。
- 分開保留原始值與窗內中心化 PAA。
- 各支分別對正常前綴或既往參照庫做近鄰比較。

**相容性：** 條件式可以。以固定、無標籤的查詢演算法運作，特徵權重及尺度由合成資料固定。

**接入方式：** 平行數值分支，可補圖像縮放、視覺特徵不敏感的量級變化。

**成本：** 滾動統計 O(n)／尺度；分塊近鄰搜尋 O(QRd)，Q、R、d 分別為查詢數、參照數與維度。統計維度很低，可採 KD-tree。

**主要風險：** 正常前綴未涵蓋後續工況、不同量綱，以及相同異常在不同尺度重複計票。

### 3. 重用 ViT embedding 的雙參照 kNN

這是最直接利用現有 ViT 的新打分方法。

對 frozen embedding 做固定 L2 單位化，分開輸出：

\[
s_P(t)=\operatorname{mean}_{kNN(P)}d_{\cos}(e_t,e_j)
\]

\[
s_F(t)=\operatorname{mean}_{kNN(F\setminus overlap)}d_{\cos}(e_t,e_j)
\]

前者對照已知正常段，後者對照本檔其他不同時間的波形。因果版將 F 換成有間隔的過去庫。

**相容性：** 條件式可以。前綴只提供查詢樣本，不在其上學參數；參照庫大小、k、抽樣方式及融合全部用合成資料決定。

**接入方式：** 直接利用既有 ViT embeddings。若目前只保存五路分數，需重新取得特徵。

**成本：** 約 O(QRd)。分塊計算、固定抽樣上限能降低成本，通常不需要增加 ViT forward 次數。

**主要風險：**

- 重複異常互相匹配。
- 鄰近影像窗口高度重疊，產生幾乎相同的鄰居。
- 前綴不具代表性。
- 圖像生成流程本身可能引入未來點。

排除區應按照**原始時間軸的實際覆蓋範圍**計算，不能只排除相鄰 embedding 索引。

### 4. 近鄰平均波形殘差

借用 KNN-MeanRef：

\[
r_t=\left|x_t-\frac{1}{k}\sum_{j\in N_k}x_{j+\Delta t}\right|
\]

利用近鄰集合中的原始波形做平均參照，保留逐點殘差及窗內峰值。

**相容性：** 可以作為無參數打分。鄰居數、距離定義及聚合方式只用合成資料選擇。

**接入方式：** 重用上一項的近鄰索引，額外保留對應原始窗。若 ViT embedding 無法保留相位，改以固定 PAA 查詢。

**成本：** 已有鄰居時額外 O(Qkw)，k 是近鄰數、w 是窗長。

**主要風險：** 波形相位錯位、週期變化、正常 ECG 節律差異可能產生很大的假殘差。

### 5. 融合保留單路強訊號

借用 MSGeomAD 的 top-2 與 PrismAD 的平均／最大混合：

\[
s(t)=(1-\lambda)\sum_i w_i s_i(t)
+\lambda\operatorname{mean}(\operatorname{Top2}_i s_i(t))
\]

亦可測試逐尺度最大後再做線性融合，以及預先固定尺度的 asinh 壓縮。

**相容性：** 可以。所有轉換參數與混合權重必須只用合成資料選擇，不照搬 ST-POT 的真實前綴百分位及測試段漂移校準。

**接入方式：** 直接接現有五路分數或擴充後分數，適合與 N2/N4/N6 比較。

**成本：** O(n × 分支數)。

**主要風險：** 相關分支重複計票，或單一噪聲通道主導。由於目前瓶頸是事件完全沒有被偵測，建議排在新增訊號之後。

### 優先順序總表

|排名|構想|Synthetic-only|可直接使用既有 ViT|額外成本|
|---|---|---|---|---|
|1|短窗差分與尖峰殘差|可以|接 scores，另加原始值分支|低|
|2|多尺度統計＋原值／形狀對照|條件式可以|平行數值分支|低至中|
|3|ViT embedding 雙參照 kNN|條件式可以|直接使用 embeddings|中至高|
|4|近鄰平均波形殘差|可以|重用鄰居索引|低至中|
|5|平均＋top-2／最大融合|可以|直接使用 scores|極低|

建議合成驗證同時記錄 **≤60 點事件命中率、固定誤報預算、首報延遲、VUS-PR**，雙向與嚴格因果分開。真實資料的分組比較僅供機制解讀，不可用於挑版本或資料集路由。

---

## 七、未能核實的事項

1. DualRefKNN、DR-kNN 每個分支的獨立增益，尤其移除全檔參照、點級殘差後的結果。
2. CHARM API 實際服務版本、完整預訓練語料與最終選參資料。
3. HYDRA 完整選參實驗及 Exact 的完整重現命令。
4. PrismAD、NeuroPrism 和 CHARM 在 U 的逐檔執行時間。
5. TiFAD 與新版 Time-RCD checkpoint 的完整訓練、驗證資料清單。
6. 未找到 DualRefKNN、DR-kNN、MSGeomAD、Syntropic 系列、TiFAD、KNN-MeanRef 各自獨立的正式論文。現階段最有用的證據是 pinned code、PR 原文和逐檔結果。
7. 公開結果表沒有逐點警報，無法直接驗證這些方法在我們既定警報預算下能改善多少短事件漏報。

全程僅閱讀公開程式、文章、PR 與已發布結果表；未執行任何 detector、下載資料集或權重、呼叫推論 API 或發文。
