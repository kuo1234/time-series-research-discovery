# 全文｜文獻核對與定稿清單

[獨立章節](RELATED_WORK.md) · [整合工作稿](MANUSCRIPT.md) · [完整書目](references.bib) · [實驗證據，另編 E 號](EVIDENCE.md)

**查核範圍**　2026-12-26 的主題式文獻回顧另於 2026-12-29 補查 TSB-AD 榜單、基準入口及五種實作。目的是界定問題、辨認先例並提出公平的比較條件。涵蓋範圍限於本稿涉及的工作，不作系統性回顧或統合分析。

以 time series anomaly detection 搭配 discord、multi-scale、frozen vision、line plot、patch matching、vision-language、localization、range、point adjustment、VUS-PR 等字詞，追查方法名稱、作者版及參考文獻。優先核對 AAAI、PMLR、NeurIPS、PVLDB、ACM 等發表紀錄、DOI 及作者原文。只作為相鄰技術背景的預測、分類、影像分割與多變量工作，不作單變量偵測的等條件基線。會議版和預印本按同一研究去重，ViT4TS 與 VLM4TS 是同篇論文的兩個階段。

依[整合稿](MANUSCRIPT.md)首次引用排序。共 38 筆研究與 10 筆指定版本軟體或官方網頁。表內 **FT** 表示已在原文檢視與引用相關的段落、圖或定義，並非逐頁審讀或重現實驗。除標出期刊頁碼者，頁次取所連 PDF 的檔案頁序。書目優先按確認的發表年；用作者版查內容時可能與正式版有版面差異。以 arXiv 列示者是本次採用的版本，不代表未獲接收。僅保存書目與自行歸納，不收錄論文 PDF。

|編號|BibTeX 鍵|核讀位置|可支持的敘述及限制|網址|
|---:|---|---|---|---|
|1|`He2026ViT4TS`|FT · AAAI pp. 21692–21694，Fig. 3、兩階段方法及作者 v2 p. 11 的區間計分|圖內池化、先取中位參考圖的主版本、全圖及文字候選、可補提區間。[預印本 v2 p. 11](https://arxiv.org/pdf/2506.06836v2#page=11) 的 TP 依命中預測框的索引 j 去重，與 [20] 的累加方式有別。|[書目](https://ojs.aaai.org/index.php/AAAI/article/view/39319) · [原文](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280)|
|2|`Radford2021CLIP`|FT · Fig. 1、§2|影像與文字配對的對比預訓練；僅用影像編碼器不代表進行文字推論。|[書目](https://proceedings.mlr.press/v139/radford21a.html) · [原文](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)|
|3|`Liu2024TSBAD`|FT · NeurIPS 摘要、PDF pp. 5、8–9|870 單變量與 200 多變量、VUS-PR；不替特定子集的分割或無洩漏背書。|[書目](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html) · [原文](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf)|
|4|`Yeh2016MatrixProfile`|FT · 作者擴充版 pp. 2–3，Fig. 2、定義 4 及最近鄰|同序列排除鄰近平凡匹配；不能由此推出唯一正確的排除寬度。|[書目](https://doi.org/10.1109/icdm.2016.0179) · [原文](https://www.cs.ucr.edu/~eamonn/PID4481997_extend_Matrix%20Profile_I.pdf)|
|5|`Nakamura2020MERLIN`|FT · 作者長版 pp. 1–3|搜尋指定範圍內各長度的 discord；不是多條逐點分數融合。|[書目](https://doi.org/10.1109/icdm50108.2020.00147) · [原文](https://www.cs.ucr.edu/~eamonn/MERLIN_Long_version_for_website.pdf)|
|6|`Xu2022AnomalyTransformer`|FT · ICLR 稿 pp. 1–2，prior/series association|學得關聯與鄰近先驗的差異；不能簡化為只看注意力大小。|[書目](https://arxiv.org/abs/2110.02642v5) · [原文](https://arxiv.org/pdf/2110.02642v5)|
|7|`Goswami2024MOMENT`|FT · PMLR、作者 v3 §3.1|多資料集時序預訓練及下游評估；不引為視覺偵測結果。|[書目](https://proceedings.mlr.press/v235/goswami24a.html) · [原文](https://arxiv.org/pdf/2402.03885v3)|
|8|`Lan2026TimeRCD`|FT · PMLR 306、作者 v6 §2.3、Fig. 4|利用合成標記學習相對上下文差異；零樣本不代表無異常監督。|[書目](https://proceedings.mlr.press/v306/lan26b.html) · [原文](https://arxiv.org/pdf/2509.21190v6)|
|9|`Wang2015Imaging`|FT · v1 pp. 1–4|GASF、GADF、MTF；研究分類與缺值補全，不是 TSAD 排名。|[書目](https://arxiv.org/abs/1506.00327v1) · [原文](https://arxiv.org/pdf/1506.00327v1)|
|10|`Wu2023TimesNet`|FT · ICLR 稿 p. 1，二維張量|依週期重排；不等於將序列畫成折線圖。|[書目](https://arxiv.org/abs/2210.02186v3) · [原文](https://arxiv.org/pdf/2210.02186v3)|
|11|`Chen2025VisionTS`|FT · PMLR、作者 v4 pp. 3–4|影像遮罩重建用於預測；不從預測成績推得異常定位能力。|[書目](https://proceedings.mlr.press/v267/chen25be.html) · [原文](https://arxiv.org/pdf/2408.17253v4)|
|12|`Chin2025VISTA`|FT · v1 摘要、§3.1|STL、時間相關矩陣、跨變量聚合；不能當作原樣折線圖輸入。|[書目](https://arxiv.org/abs/2504.02498v1) · [原文](https://arxiv.org/pdf/2504.02498v1)|
|13|`Smendowski2026PRISM`|FT · v1 pp. 3–6|多變量映射與通道設計；不可把多變量成績直接移列單變量比較。|[書目](https://arxiv.org/abs/2608.03926v1) · [原文](https://arxiv.org/pdf/2608.03926v1)|
|14|`Dosovitskiy2021ViT`|FT · ICLR 稿 pp. 1–3，圖塊嵌入及位置|圖塊作為序列輸入；網路結構不能唯一識別權重或預訓練任務。|[書目](https://arxiv.org/abs/2010.11929v2) · [原文](https://arxiv.org/pdf/2010.11929v2)|
|15|`Cherti2023OpenCLIP`|FT · v2 pp. 3、5–6、Journal reference、Related DOI|OpenCLIP 與 LAION 的規模研究；個別檢查點仍須另核模型卡與授權。|[書目](https://arxiv.org/abs/2212.07143v2) · [原文](https://arxiv.org/pdf/2212.07143v2)|
|16|`Roth2022PatchCore`|FT · §§3.1–3.3|正常圖塊記憶庫、代表子集與距離；不可假設未標記測試窗同樣乾淨。|[書目](https://arxiv.org/abs/2106.08265v2) · [原文](https://arxiv.org/pdf/2106.08265v2)|
|17|`Jeong2023WinCLIP`|FT · 摘要、§4|提示與多粒度影像特徵；正常範例屬 WinCLIP+，不可混稱純零樣本。|[書目](https://arxiv.org/abs/2303.14814v1) · [原文](https://arxiv.org/pdf/2303.14814v1)|
|18|`Li2024MuSc`|FT · ICLR 稿 pp. 1–2、Fig. 1|未標記影像間互評；不保證同一事件的重疊視窗符合相同假設。|[書目](https://arxiv.org/abs/2401.16753v1) · [原文](https://arxiv.org/pdf/2401.16753v1)|
|19|`Namura2024ITFTAD`|FT · v1 pp. 2–4，尤其 §3.3|小波圖、PatchCore 與時間回映；無新網路訓練不等於不讀訓練集。|[書目](https://arxiv.org/abs/2408.14756v1) · [原文](https://arxiv.org/pdf/2408.14756v1)|
|20|`He2025VLM4TSCode`|原始碼 · `0be0fc5` 的繪圖、模型、回投、評估與對齊|早期公開設定為 240 點、60 步長、240 像素。[評估器 L304–315](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L304-L315) 逐框累加 `overlap_count`。這是式 (16) 的依據，未驗證 N0 與作者輸出逐檔等價。|[指定版本](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa/src)|
|21|`He2026VLM4TSCode`|原始碼 · `8ab8c16` 的 `vit4ts.py`、`clip_vision.py`、`run_experiment.py`|類別預設與實驗入口的時間窗不同。影像均為 224 像素。本文未用這一版另行跑分。|[指定版本](https://github.com/ZLHe0/VLM4TS/tree/8ab8c16414eb2c1a861dfc3e76f458180035a879/src)|
|22|`Yang2026VETime`|FT · v4 §3、pp. 7–8 與 NeurIPS 海報頁|時間對齊、異常視窗對比、時序與視覺融合及合成預訓練。會議摘要作 Reversible，v4 §3 作 Traceable；正文僅述操作。|[書目](https://arxiv.org/abs/2602.16681v4) · [原文](https://arxiv.org/pdf/2602.16681v4) · [會議](https://neurips.cc/virtual/2026/poster/149823)|
|23|`Xu2026VisualTimeAnomaly`|FT · WWW DOI、作者 v2 pp. 1–2|點、區間、變量與不規則取樣；不把變量辨識當成時間定位。|[書目](https://doi.org/10.1145/3774904.3792376) · [原文](https://arxiv.org/pdf/2502.17812v2)|
|24|`Liu2025MLLM4TS`|FT · v1 pp. 3–4|分通道繪圖、部分參數微調；不可歸入完全凍結。|[書目](https://arxiv.org/abs/2510.07513v1) · [原文](https://arxiv.org/pdf/2510.07513v1)|
|25|`Wang2025ViTs`|FT · v1 pp. 1–2|變長 KPI 影像與分階段訓練；ViTs 不等於 ViT4TS，原稿占位 DOI 不採用。|[書目](https://arxiv.org/abs/2510.04710v1) · [原文](https://arxiv.org/pdf/2510.04710v1)|
|26|`Zhou2026VisAnom`|FT · v3 pp. 1、3–4，Reward-Guided Explanation Selection|模型生成、獎勵選取及微調；解釋不是人工因果真值。引用核讀的預印本版本。|[書目](https://arxiv.org/abs/2605.30344v3) · [原文](https://arxiv.org/pdf/2605.30344v3)|
|27|`Mishra2026TRACE`|FT · v1 pp. 1–2，多變量軌跡與根因排序|依相依性排序變量、正常參考、變量排序。以 2026 預印本列示，不預填下一年卷頁。|[書目](https://arxiv.org/abs/2612.10987v1) · [原文](https://arxiv.org/pdf/2612.10987v1)|
|28|`Wang2026VistaVerify`|FT · v1 §5.3 pp. 6–7 與 §6 p. 9，提案、加寬脈絡及召回限制|多變量統計篩選與語言模型覆核。區分候選上限與最終命中。與 [12] 的 VISTA 分屬兩篇。|[書目](https://arxiv.org/abs/2612.12423v1) · [原文](https://arxiv.org/pdf/2612.12423v1)|
|29|`Tatbul2018Ranges`|FT · pp. 2–4，§§4.1–4.2 式 (6)–(9)，existence、overlap、cardinality|區間位置、重疊與多重對應；具體 F1 還需交代參數與配對規則。|[書目](https://proceedings.neurips.cc/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html) · [原文](https://proceedings.neurips.cc/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf)|
|30|`Huet2022Affiliation`|FT · 作者 v1 §§3.1–3.3，affiliation zones、precision/recall 距離分布|按事件鄰域及隨機距離參照解讀；不是硬性一對一匹配。|[書目](https://doi.org/10.1145/3534678.3539339) · [原文](https://arxiv.org/pdf/2206.13167v1)|
|31|`Kim2022Evaluation`|FT · AAAI 書目與作者 v2 pp. 1–3，PA|真值點調整可膨脹成績；事件存在性召回並非同一程序。|[書目](https://ojs.aaai.org/index.php/AAAI/article/view/20680) · [原文](https://arxiv.org/pdf/2109.05257v2)|
|32|`Paparrizos2022VUS`|FT · PVLDB §2.2 p. 3 的 Precision@k、Fig. 4、PDF pp. 6–7|門檻與緩衝區形成曲面；實作取樣密度與緩衝上限仍須記錄。|[書目](https://doi.org/10.14778/3551793.3551830) · [原文](https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf)|
|33|`Wu2022Benchmarks`|FT · 作者 v5 §2.3、§2.4|異常密度與標記品質可能改變比較。引用作者長版修訂年，ICDE 延伸摘要不重複計入。不可據此認定本研究任何檔案有錯標。|[原文](https://arxiv.org/pdf/2009.13807v5) · [期刊 DOI](https://doi.org/10.1109/TKDE.2021.3112126)|
|34|`Schmidl2022Evaluation`|FT · PVLDB §§4.1.2–4.1.3、4.2.3|交代資料選擇、合成資料調參及按異常類型與資料特性分組。原文標題含副標題，依 PDF 引用格式著錄。|[書目](https://doi.org/10.14778/3538598.3538602) · [原文](https://www.vldb.org/pvldb/vol15/p1779-wenig.pdf)|
|35|`Sorbo2024MetricMaze`|FT · 作者 v1 pp. 5–7、10 及 §5.2.1 p. 12 的 P@K、事件式 Recall@K 和 UCR score|事件長度與容差改變指標的解讀。作者稿第 10 頁討論隨機預測在容差下的影響，未估計本文的效果量。|[書目](https://doi.org/10.1007/s10618-023-00988-8) · [原文](https://arxiv.org/pdf/2303.01272v1)|
|36|`Rewicki2023UCR`|FT · 作者 v3 p. 9，UCR score 式 (3)|每序列最高分位置對單一異常，容許時間偏差。子序列輸出取中點。本文對每個警報分配名額並採零容差。|[書目](https://arxiv.org/abs/2212.11080v3) · [原文](https://arxiv.org/pdf/2212.11080v3#page=9)|
|37|`Zhang2019Urban`|FT · IJCAI p. 6047，評估指標及圖 5|時空異常評估依前 K 名計算精確率與召回率。此例提供固定數量評估的先例，未固定每個警報的選點數。|[DOI](https://doi.org/10.24963/ijcai.2019/837) · [原文](https://www.ijcai.org/proceedings/2019/0837.pdf#page=5)|
|38|`Zhang2016Pointing`|FT · ECCV 書目與作者 v1 §4.1 pp. 9–10，Pointing Game|取指定類別注意力圖的最高點，命中任一該類實例即成功。這與逐件計算相異時間事件的目標有別。|[DOI](https://doi.org/10.1007/978-3-319-46493-0_33) · [原文](https://arxiv.org/pdf/1608.00507v1#page=10)|
|39|`MirEval2025Match`|原始碼 · mir_eval 0.8.2，`util.match_events`，L644–691|將已報時間點與容差內參考點視為二分圖兩側，各點最多配對一次。本文把框與事件相交作為可行邊，另問依真值任選框內點的上限。|[指定版本](https://github.com/mir-evaluation/mir_eval/blob/8db0b3812e2032544c1fc00d02d4256cab043f3d/mir_eval/util.py#L644-L691)|
|40|`Ledoit2004WellConditioned`|出版者摘要及書目 · 線性收縮|提供樣本共變異數向等方目標收縮的技術先例。M2 固定係數，沒有照搬最適係數估計或其保證。|[DOI](https://doi.org/10.1016/S0047-259X%2803%2900096-4)|
|41|`Kessy2018Whitening`|FT · 白化的旋轉自由度與 ZCA 對稱逆平方根|支持白化變換的形式。本文先處理共變異數並限制特徵值，尚無單獨證據將增益歸因於此步。|[DOI](https://doi.org/10.1080/00031305.2016.1277159)|
|42|`TSBAD2026Board`|官方榜單 · 欄位定義|Train Split 與 Online 分列。頁面顯示的兩位小數不作配對檢定。|[固定版本](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/docs/static/leaderboard/TSB-AD-updated.html)|
|43|`TSBAD2026Runner`|原始碼 · 主迴圈及兩類入口|預設 Eva 名冊，先 dropna。半監督方法另收前綴，兩類皆收完整序列。|[固定版本](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/Run_Detector_U.py)|
|44|`TSBAD2026MeanRef`|原始碼 · KNN_MeanRef.fit|同序列排除重疊，比較近鄰距離與鄰居平均形狀之殘差。|[固定版本](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/KNN_MeanRef.py)|
|45|`TSBAD2026DualRef`|原始碼 · score_uni 與 point_curve|單變量版同用正常前綴和全序列，另有逐點偏離曲線。|[固定版本](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/DualRefKNN.py)|
|46|`TSBAD2026DR`|原始碼 · profile、knn_dist、drknn_score|兩個參考庫的排除規則、鄰居順位與前綴殘差。|[固定版本](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/DRkNN.py)|
|47|`TSBAD2026Geom`|原始碼 · run_MSGeomAD_raw|五類分數經標準化與裁剪後合併。多通道設計不能單獨識別機制。|[固定版本](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/MSGeomAD.py)|
|48|`TSBAD2026VETime`|原始碼 · VETIME.forward、_predict_u|榜單接入版的時序編碼與多起點排名中位數，和 [22] 的論文比較名冊分開。|[固定版本](https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/VETime.py)|

[20]、[21] 對應同一項研究。[39] 只作匹配先例，本文未使用該套件計分。可按[實作核對表](BASELINE_PROVENANCE.md)回查版本與細節。

## v3.8 的查讀範圍

核讀 [32] 的 Precision@k，沿 [35] 的 top-K 與 UCR 引文回查 [36]、[37]，另查 [38] 的視覺單點定位和 [39] 的時間事件匹配。[1] 的正式版 p. 21694 與 [28] §5.3、§6 用於區分提案、可見脈絡與可新增的區間。本文的對照限定於已核讀的設定，無法由此排除所有相同設計的先例。

[22] 的[附錄 B.4](https://arxiv.org/pdf/2602.16681v4#page=17) 以最優一對一概述 affiliation。描述該指標時採用 [30] 原文的局部鄰域與有向距離，避免與本文式 (17) 的硬性一對一混淆。[29] 式 (9) 也已處理一個預測區間對應多個真值的權重。將最大匹配解讀為真值選點上限的推導見[第 V-F 節](EVALUATION_METRICS.md)。

## 本輪補查與同協議判讀

以作者版本、出版者全文和 Crossref 書目交叉核對。主題包括事件密度、時間容差、資料集篩選、來源權重與候選覆核。文獻僅提供方法與評估依據，未將外部報分移入實驗表。下列項目補充既有編號。

|研究|本輪另核的位置|與本稿比較時要保留的區別|
|---|---|---|
|ITF-TAD [19]|[作者 v1 第 4 頁](https://arxiv.org/pdf/2408.14756v1) 的訓練資料特徵子集|若允許獨立訓練資料建立參考庫，必須獨立列出這項資源，不能歸入僅用待測序列的對照。|
|ViT4TS [1]|[作者 v2 第 5、11 頁](https://arxiv.org/pdf/2506.06836v2) 的平滑、門檻掃描與 TP、FP、FN 定義，另核 AAAI DOI|另核 AAAI 正文與預印本附錄第 10、13 頁。本文的 Bi、CAP240、固定 α、來源彙總與一對一配對逐項說明，避免將本地操作點歸給作者。|
|VETime [22]|[作者 v4 第 7 頁](https://arxiv.org/pdf/2602.16681v4) 的資料範圍及合成預訓練|單變量比較排除了多變量衍生版本。即使都報 VUS-PR，仍須先對齊逐檔名冊。|
|TSB-AD [3]|[NeurIPS 第 5–7 頁](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf) 的表 2、評估集抽樣與調參集|檔案取樣能緩和來源間檔數不均，沒有固定短事件或長事件的來源權重。後一點是本稿的解讀，實際分母見 E6b、E6c。|

## 直接先例與可檢驗的差異

|容易混淆的說法|文獻已做的事|若保留此研究方向，定稿要補的證據|
|---|---|---|
|「首次用多尺度」|[5] 搜尋子序列長度；[17] 整合視覺視窗、圖塊與影像；[1] 在同圖做多尺度池化。|精確描述改變的是時間涵蓋、步長、池化或層深。固定逐檔圖片數，以單一窗長加密對照，另報前向、匹配成本與記憶體。|
|「不訓練所以不需要參考」|[16], [19] 從訓練資料建立記憶庫；[1], [18] 利用未標記樣本。|交代是否需正常資料、能否讀未來、重疊排除及合法參考不足時的處理；排除重疊不能保證參考正常。|
|「重現原始 ViT4TS」|[1] 主實驗先建中位數參考圖；另一式先逐窗匹配再對距離取中位數。|區分論文描述、作者程式與本地重播。每窗取最近圖塊、再取最近三成參考窗的平均是本地讀出，不能當作兩個原式之一。|
|「首次把圖塊對回時間點」|[1], [19] 已回映分數；[22] 還做特徵級時間對齊。|報時間座標映射、容差、原峰保留、名額、命中得失與長事件代價；不要把局部幾何上限稱為實測收益。|
|「首次結合 ViT 與 VLM」|[1] 已做候選、確認、拒絕及補提；[23]–[27] 的任務與訓練條件各異。|若納入聯測，對同一批候選報模型可見資訊、可選位置、拒答、新增權限與成本。未聯測不得宣稱語言模型實際提升。|
|「排名改善即部署改善」|[3], [29], [30], [31], [32] 定義不同終點，真值點調整可能膨脹分數。|固定門檻或同風險比較、空框及正常點誤標、全正常檔啟動率、同額精確命中另報。逐檔平均與來源穩定性分開。|

## 交件前更新（預估 2027 年 4～5 月）

1. 按實際交件日再查新增工作、正式版、勘誤與撤稿；特別查 `@misc`、[22] 海報、[26] 與 [27] 的出版紀錄。若正式版更改方法，更新對應段落，不只換年份。
2. 依最終論文範圍補最接近的同期研究及同協議基線。若只交 ViT 稿，保留下游任務背景，不將跨線假說寫成結果。個別檢查點的模型卡、資料使用條款和實作版本由方法與重現附錄處理。
3. 第 2 章的「同圖數對照」「局部修正上限」「逐來源敏感度」是從文獻差異引出的比較原則，不是聲稱某篇論文做過這些實驗。保留原文與本文推論的界線。
4. 送交前按指定格式用 BibTeX 鍵統一編排整篇引用。增刪文獻時同步更新獨立章、合稿、書目和本表；研究工作稿內的 E 編號和私有核稿資訊不隨盲審稿送出。

## 基準版本

[42]–[48] 以官方庫為發行來源。各實作的原作者及提交連結見[查核附記](benchmark_20261229/README.md)。[22] 的論文實驗設定與 [48] 的官方接入版分開引用。外部數字僅供規劃，正文只引用公開方法和協議。
