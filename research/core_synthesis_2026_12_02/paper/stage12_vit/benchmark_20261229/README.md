# TSB-AD-U 基準查核與研究取捨

2026-12-29 · [論文路線](../ROADMAP_v3.9.md) · [逐欄數表](comparison.csv) · [外部方法逐檔配對](paired_external.csv) · [核對器](audit.py) · [36 份固定來源及 SHA-256](sources.csv)

**寫作判斷。** 排名目標應由產生整條逐點分數的 ViT 路線負責。優先研究哪些正常背景被錯判、參考集合如何污染，以及短暫偏離如何保留到回投後的曲線。把生成模型加在固定候選之後，沒有改動送進 VUS-PR 的分數。要留下這種覆核器，理由必須來自固定額度的定位效益。

本附記供選擇研究方向。正文只引用公開實作與協議。沒有提交排行榜、推論未公開方法、重跑他人模型或替本地方法指派名次。

## 1　先看原機全量，另列榜單相同分母

**全量 870 檔，保留的 J14 原生 VUS-PR 為 0.667907。** 本次核對以整批結果為起點。剔除 48 個調校檔後，正式開發比較依原規約看 Full822。U350 僅在對照榜單或追溯原批次時使用。所有面板都已曝光。

|資料|M2|J14|J14 減 M2|來源整群 95% 區間|勝／平／負檔|60 列中最高觀察值|
|---|---:|---:|---:|---|---|---|
|全量 All870|0.640511|0.667907|+0.027396|[+0.010425, +0.042151]|637／64／169|T17 0.669019|
|排除調校 Full822|0.639282|0.667133|+0.027852|[+0.011344, +0.043115]|607／61／154|R_TAPER 0.668469|
|原榜單 U350|0.677520|0.694850|+0.017330|[+0.008192, +0.025287]|246／19／85|T17 0.696657|
|額外 New472|0.610927|0.646581|+0.035654|[+0.011878, +0.054365]|361／42／69|R17_SHORT 0.655561|
|調校 Tuning48|0.661567|0.681158|+0.019592|[−0.003500, +0.038096]|30／3／15|R18_UNLOCK 0.682941|

[全量數表](all_panels.csv)由 [NIGHT16.1 排序值](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night16_all870/public/rank_values.csv)逐組重算 J14 和 M2 的檔均。這些值各自排序，不能按行相減。勝負與區間取自原機 [paired.csv](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night16_all870/public/paired.csv)，平手為餘數，另核分組合計。依[統計實作](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night16_plan/stats16.py)以來源整群重抽 10,000 次，分母隨抽樣檔數變動。原始配對鍵沒有公開。另對 [NIGHT21 封存排名表](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night21/public/ranking.csv) 的 60 列方法及控制各驗兩個加權恆等式。Full822 是 U350 加 New472，All870 再加 Tuning48，皆按檔數加權。最高觀察值限事後描述，不能取代原主比較，也不能跨列挑最好的排名、警報和定位拼成一個方法。

**為何 0.694850 在全量變成 0.667907？** 新增的 472 檔在 J14 的平均為 0.646581，低於 U350，且檔數較多。調校 48 檔平均為 0.681158，加入後反而稍微提高檔均。這是名冊組成造成的加權變化。同一 J14 方法在額外 472 檔相對 M2 仍有正增量。對照外部 350 檔時必須回到同一 U350，不能拿全量差值判勝負。

### 全檔影像能否提供正常背景

可以在同一檔內尋找可信的常態參考，無須提供正常片段的起訖或改動模型權重。每檔都重新建庫及清空，避免從其他檔案、標記、來源名稱或調校清單借答案。全檔可見不代表每次距離計算會遍歷所有圖。既有 M2 會抽取參考窗、排除重疊，再彙整多個匹配距離。尚待驗收的 [NIGHT22 實作](https://github.com/kuo1234/time-series-research-discovery/blob/d980542a9a8327472195cd7ce6f0eba123d272f2/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night22/read22.py) 按寬度、格網與圖欄取不相交參考，預設上限 64，少於 8 個不採用。這只能證明設計已經納入這個問題。

已封存的 [NIGHT20 觸發表](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night20/public/trigger.csv)可檢驗簡化假設。限定 All870、W60、原峰最高五分位、具足夠支持的查詢，R20 在正常查詢降分 15,847／88,875（17.83%），長事件查詢也降分 1,797／11,039（16.28%）。保留檢索條件但錯配中央的 R_BREAK 分別為 7.03% 與 4.42%。這是查詢層級的開標後診斷，多個查詢可能來自同一件，不能解作誤報率或長事件損失率。R20 的全量排名為 0.667793，略低於 J14。反覆出現能提供參考，單靠反覆仍會把長異常當成常態。

## 2　外部查核範圍

[榜頁](https://thedatumorg.github.io/TSB-AD/static/leaderboard/TSB-AD-updated.html)與[版本 4df77fb5](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/docs/static/leaderboard/TSB-AD-updated.html)在本次查核時位元相同。選擇高分方法、正常前綴與無前綴對照、具有公開視覺實作或相近對照的方法共 12 列，限官方 Uni CSV 有明確 file、VUS-PR 欄且能一對一對回 Eva 的樣本。這是選讀，排名以官方頁為準。某些檔名相近的 CSV 不含 VUS-PR 欄，例如 Uni_CHARM，沒有把其他欄位當成同一版本的分數。

[官方入口](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/Run_Detector_U.py#L31-L88)的預設為 Eva 350 檔，按檔計算原生 VUS-PR。Eva-Full 822 檔還含其餘 472 檔。全量 870 檔再含調校 48 檔。四份名冊摘要都對上[原機鎖定值](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night16_all870/prepare.py#L13-L17)。外部方法先驗 350 個唯一檔名完全相同，再重算未截斷的數字，另驗四捨五入到兩位與榜頁相符。榜頁 Train Split 勾選代表額外取得假定正常的起始片段。線上限制另列。預訓練、是否知道前綴及是否能讀未來是三個不同條件。

## 3　相同分母，不同可用資訊

表內為原生逐檔 VUS-PR 均值。來源等權先算每個來源的檔均，再給 23 個來源等重，僅供敏感度分析。其餘 250 檔排除 UCR 和 YAHOO。小數顯示六位。最後兩列是本地歷史開發結果，沒有經榜方驗證，參考集合未指定官方正常前綴。

|方法|官方正常前綴|Eva 350|來源等權|UCR 70|YAHOO 30|其餘 250|
|---|---|---:|---:|---:|---:|---:|
|TopoVoid-0.2B-Acoustic|有|0.730812|0.675031|0.666712|0.891416|0.729487|
|DualRefKNN|有|0.719246|0.642082|0.658801|0.880940|0.716767|
|DR-kNN|有|0.717170|0.688724|0.509320|0.867321|0.757350|
|MSGeomAD|有|0.701098|0.650966|0.563441|0.898103|0.716002|
|Syntropic-MP|有|0.688568|0.640410|0.524407|0.916812|0.707144|
|Syntropic|有|0.669197|0.629866|0.459813|0.915002|0.698328|
|TiFAD|有|0.684055|0.639761|0.524410|0.904208|0.702337|
|TiFAD (ZS)|無|0.578486|0.519072|0.504609|0.896818|0.560972|
|KNN-MeanRef|無|0.641005|0.599759|0.556436|0.814966|0.643809|
|HYDRA|無|0.652748|0.629991|0.487771|0.673572|0.696442|
|HYDRA (Exact)|無|0.653023|0.634421|0.477840|0.680636|0.698761|
|VETime|無|0.567461|0.519061|0.358649|0.610207|0.620800|
|M2|本地自參照|0.677520|0.609423|0.544984|0.791435|0.700960|
|J14|本地自參照|0.694850|0.626050|0.569339|0.835776|0.713082|

![外部檔均相對本地 J14 的差距，依三組檔案對全體平均的貢獻拆解](contributions.svg)

圖中每段為「該組外部檔均減 J14 檔均」乘該組佔 350 檔的比例，單位為百分點。右側正值表示外部方法較高。三段相加即右欄淨差。這六種方法都取得正常前綴。組別按照已看過的結果挑選，差距無法識別單一設計的效果。

- **DualRefKNN 的差距集中。** 相差 2.440 個百分點，其中 UCR、YAHOO、其餘檔案分別貢獻 1.789、0.387、0.263。另看其餘 250 檔自身平均，差 0.003685。只研究這個對手容易誤以為主要問題限於特定來源。
- **DR-kNN 的差距分散到其他來源。** 它在 UCR 比 J14 低約 0.0600，但其餘 250 檔高約 0.0443。以來源等權，差距擴至 0.06267。不能用一個 UCR 特例解釋或修補這兩組差距。
- **達到 0.70 和全面改善有別。** MSGeomAD 檔均比 J14 多 0.006249。排除 YAHOO 後兩者為 0.682629、0.681638，僅差約 0.000991。反過來，J14 檔均高於無前綴的 HYDRA (Exact)，改為來源等權後卻低於它。新方法需同列逐檔和來源等權結果，避免只報有利分母。
- **數值目標的量級。** J14 在 350 檔距 0.70 尚差 0.005150，合計約 1.803 分。若其餘 100 檔完全不變，另 250 檔平均需增加約 0.00721。Full822 的 J14 為 0.667133，距 0.70 合計約 27.016 分。不得把 Full822、All870 或正式榜單的目標混在一起，亦不得用來源名稱選方法。

### 兩個同樣顯示 0.72 的方法，適合學哪一個

[外部配對表](paired_external.csv)按完整檔名配對。差值為前者減後者，絕對差不超過 10⁻¹² 計平。逐一移除來源後仍以剩餘檔數加權。以下均為描述性診斷，沒有隨機分派或多重檢定。

|比較|檔均差|勝／平／負檔|勝／平／負來源|去任一來源後的差值範圍|
|---|---:|---|---|---|
|DualRefKNN − DR-kNN|+0.002076|125／24／201|5／0／18|−0.034776 到 +0.009885|
|Syntropic-MP − Syntropic|+0.019371|157／119／74|19／0／4|+0.008065 到 +0.021481|
|TiFAD − TiFAD (ZS)|+0.105569|233／19／98|19／0／4|+0.088172 到 +0.127010|
|TopoVoid − DualRefKNN|+0.011566|184／27／139|17／0／6|+0.007852 到 +0.025814|

DualRefKNN 在較少檔案大幅勝出，正差累計除以 350 為 +0.054181，負差為 −0.052105。移除 UCR 後兩者差距翻轉為 −0.034776。DR-kNN 更值得用來檢查跨來源背景，而 DualRefKNN 的逐點設計適合啟發短事件診斷。Syntropic-MP 是值得追的近似消融，仍缺兩版同機逐點重播。TiFAD 同時改輸入、校準與組合，不能把整段提升歸給前綴。

## 4　逐一查閱的實作與可借鑑之處

|公開依據|實際做法|符合 Frozen CLIP 限制的借鑑|
|---|---|---|
|[TopoVoid #96](https://github.com/thedatumorg/TSB-AD/pull/96)|提交方說明單變量跑的是波形核心，使用前綴校準，沒有語言模型。公開入口為編譯檔，內部結構無法獨立驗證。|不要從 0.2B 名稱推論語言模型有助於定位。可參考外部核驗方式，無從把差距歸因於某種特徵。|
|[DualRefKNN #87](https://github.com/thedatumorg/TSB-AD/pull/87) · [原始碼](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/DualRefKNN.py#L1-L18)|兩種窗描述各比對前綴及全檔，另加入逐點偏離曲線。|固定視覺表示，檢查同一候選經回投平均後是否消失。逐欄尖峰需另驗正常背景。|
|[DR-kNN #91](https://github.com/thedatumorg/TSB-AD/pull/91) · [原始碼](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/DRkNN.py#L169-L207)|前綴取第一近鄰，全檔排除重疊取第三近鄰。多種視圖與尺度，另加前綴自迴歸殘差。|拆開近鄰順位、參考來源及取樣量，測同一視覺模式是否只依賴單一重複片段。|
|[MSGeomAD #106](https://github.com/thedatumorg/TSB-AD/pull/106) · [原始碼](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/MSGeomAD.py#L602-L635)|視窗統計、形狀、子空間、動態殘差及頻譜，結合加權平均與最強兩路。|先辨認哪些層有獨立錯誤，再檢驗相同算量的單一路徑。不能照搬數值支線。|
|[Syntropic-MP #104](https://github.com/thedatumorg/TSB-AD/pull/104) · [原始碼](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/Syntropic_MP.py#L1-L18)|在 Syntropic 的統計和 Time-RCD 之上再加以前綴為參考的子序列距離，對覆蓋點取最大。|比較視覺近鄰的分布與最佳鄰居是否一致。最大回投的正常尖峰必須同時檢查。|
|[TiFAD #94](https://github.com/thedatumorg/TSB-AD/pull/94) · [原始碼](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/TiFAD.py#L1-L18)|合成注入訓練，半監督版另外使用前綴校準統計。|只借鑑反事實評估。同背景逐次切換正常尖峰、異常重現及正常模式轉換。|
|[KNN-MeanRef #101](https://github.com/thedatumorg/TSB-AD/pull/101) · [原始碼](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/KNN_MeanRef.py#L1-L22)|全檔自參照，排除重疊。平均距離與近鄰平均形狀的最大殘差分開計。|在同一視覺參考集合上，量測最近圖塊距離與對應位置殘差。這是無前綴的比較思路。|
|[VETime #105](https://github.com/thedatumorg/TSB-AD/pull/105) · [原始碼](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/VETime.py#L1094-L1113)|保留時序及影像表示。單變量接入版把多個起點的逐點分數轉成檔內排名，取中位數。|與該論文原分割分開。只借鑑位移後映回同一實體點的對照，保留對照相同的有效圖數。|

無前綴對照另列 [HYDRA](https://github.com/thedatumorg/HYDRA) 的兩列官方 CSV。此處僅採榜頁設定與數表。整份附記並未證明前綴可造成固定幅度的改進，也沒有將數值型方法併入本研究偵測器。

## 5　核對與限制

本地列鎖定 [NIGHT14](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night14/README.md)、[NIGHT16](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night16_all870/public/ranking.csv)、[NIGHT20](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night20/public/ranking.csv)、[NIGHT21](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night21/public/ranking.csv) 中相同的原生 NONE 曲線。四批 U350 均值一致，重用同一批資料，不算四次驗證。來源等權由 NIGHT21 的 [cluster.csv](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night21/public/cluster.csv) 取各群總和除以檔數後平均。只查公開合計，沒有利用匿名鍵還原個案。

NIGHT20 的 [NoUCR 和 NoYAHOO](https://github.com/kuo1234/time-series-research-discovery/blob/cc18a6a9a0b956ba30fc3a2661c3d462977dcae3/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night20/report20.py#L35-L41) 均從 Full822 排除該來源。U350 的 UCR 分數總和等於 Full822 總分減 NoUCR 總分再減 New472 的 UCR152 總分。YAHOO 同理，以 YAHOO224 計。再驗各總和均能對回 NIGHT21 的相應群量及總分。這樣避免把 Full822 去除來源後的均值誤當 U350 的數字。匿名本地資料沒有可供公開逐檔連接的配對鍵，故本地對外部不算勝負檔數、配對信賴區間或顯著性，亦未由 VUS-PR 推斷作者警報 F1、單點或長事件保護。

在本目錄以 Python 3.10 以上和 curl 執行。首次補齊固定公開檔案並核 SHA-256，此後可去掉 `--fetch` 離線重驗。下載物只供核讀，沒有載入外部模型或執行下載程式。

```bash
python3 -IB audit.py /tmp/tsbad-4df77fb5 --fetch
python3 -IB audit.py /tmp/tsbad-4df77fb5
python3 -IB contribution_chart.py
```

`--print-full`、`--print-table` 和 `--print-pairs` 各自把重建結果寫至標準輸出，圖稿使用 `contribution_chart.py --print-svg`。所有附記數表與圖稿均屬內部研究附記，不併入匿名投稿包。
