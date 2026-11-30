# LITERATURE_R6B：Normalization-induced Calibration Shift 的先例核對（Issue #100 R6-B）

> 範圍：只做文獻調查，未做實驗、未碰 GitHub。論文名／方法名保留原文。對應 CSV：`literature_r6b_sources.csv`（60 筆）。

## 0. 結論先行與範圍限制

**結論（針對本次檢索範圍，非窮盡性結論）**

1. 『每序列自適應門檻』（SPOT/DSPOT、NDT、ViT4TS 原生 μ+kσ）、『median/MAD/IQR 尺度化』、『conformal 離群 p 值及其對污染的穩健性』、『Mondrian／加權／條件 conformal／分位數回歸』、『conformal risk control』都是**既有方法**；本研究若只是把其中任何一種套到 ViT4TS 分數上，**不構成新方法**。
2. 在本次檢索的 5 個主題範圍內，**沒有發現**任何論文討論「全序列 min-max 渲染正規化會使整條序列的分數尾端位移，進而使跨序列門檻的實測 FAR 偏離名目」。最接近的是 ViTST 附錄（極端值擴大 y 軸、使折線圖變平，但只做剪裁嘗試且是分類任務）與 VLM4TS 論文（所有窗口共用整條序列 [min,max]，但未討論門檻影響）。這是『未發現』，不是『已證明不存在』。
3. 方向性提醒：Bashari 等（ICML 2025）證明**參考集含污染會讓 conformal 偏保守（FAR 偏低）**；本研究觀察到的是**FAR 偏高**（1–4% 以上），故（推論）此現象較不像『參考集污染』，較應定位為『測試序列的分數分佈相對校準序列發生位移（covariate/conditional shift）』。
4. TSB-AD 全文明確把門檻設定視為與模型評估正交的問題，只用跨全部門檻的指標或取最佳門檻；因此『AP/VUS 不變、只改操作點』與 threshold-free 文獻立場相容，但這也代表這些文獻**沒有提供**門檻轉移的先例。

**範圍限制／偏離（須如實聲明）**

- arXiv 查詢 API 在連續查詢後被節流（回傳空），之後改用 OpenAlex 搜尋＋直接下載 arXiv PDF；搜尋因此不是系統性文獻回顧，只涵蓋任務指定的 5 個主題各自的代表性來源。
- 『全文』的定義：已取得全文並**以關鍵字定位方式閱讀相關段落**（門檻、normaliz、contaminat、exchangeab 等）及摘要／引言，**不是逐頁精讀**。有 PDF 但只讀了摘要者一律標『僅摘要』。
- 取得等級統計：全文 25、僅摘要 31、未取得 4（共 60）。凡僅摘要或未取得者，下文不對其內容作超出摘要的斷言。
- OpenReview（RevIN 原文）回 403，未取得；TSB-AD 全文取自 NeurIPS proceedings PDF；RareCLIP 取自 CVF open access。一次對 `papers.nips.cc` 的連線被沙箱擋下，該網址是我猜測的連結而非必要來源，未申請放行（改用上述 proceedings.neurips.cc 取得）。
- 以下標註『本專案先前觀察』者來自既有專案記憶（非文獻、本次未重驗），僅用於把文獻對照到實作控制。

## 1. 逐篇來源（取得等級與要點）

欄位：key｜取得等級｜相關度(1–3)｜要點（自己的話；完整書目與連結見 CSV）。

### 1. TSAD 門檻選擇／轉移與 threshold-free 立場

| key | 等級 | 相關 | 要點 |
|---|---|---|---|
| siffer2017spot（2017，KDD） | 全文 | 3 | POT/GPD 以單一流自身前 n≈1000 點校準初始門檻 z_q，超過 z_q 者不併入更新；DSPOT 以最近 d 個『正常』點的移動平均做漂移補償；無標籤、無跨序列轉移、假設殘差尾部平穩。 |
| hundman2018ndt（2018，KDD） | 全文 | 3 | 每序列（每段平滑預測誤差）以 μ+zσ 為形式，選使「移除高於 ε 的值後 μ、σ 降幅最大」的 ε，並加 pruning 降低誤報；無標籤、逐序列自適應，但 μ、σ 由含異常的同一序列估計（隱含把高值視為污染），無跨序列轉移。 |
| kim2022rigorous（2022，AAAI (arXiv 2109.05257)） | 全文 | 2 | 指出 point-adjust 高估效能且隨機分數可匹敵 SOTA；明言現行方法常在看過測試集後才設定門檻或取最佳 F1，建議輔以 AUROC/AUPR 以降低對門檻的依賴；本身不提供門檻轉移方法。 |
| sarfraz2024quovadis（2024，ICML (arXiv 2405.02678)） | 全文 | 2 | 文中 F1 以測試集最佳門檻計算並自承不滿意；消融顯示誤差向量的 median-IQR 正規化在較吵資料集優於 mean-std，可作為 robust scaling 先例（非門檻轉移）。 |
| liu2024tsbad（2024，NeurIPS D&B） | 全文 | 2 | 明確把門檻設定視為與模型評估正交的問題，只用跨全部門檻的指標或取最佳門檻；主張 VUS-PR 最可靠。故 threshold-free 立場不處理操作點校準，本研究只改操作點、AP/VUS 不變與其一致。（全文取自 NeurIPS proceedings PDF） |
| paparrizos2022vus（2022，PVLDB） | 僅摘要 | 2 | 摘要層級：大規模比較評估指標，結論為與門檻無關的 AUC 類較適合，並提出 VUS；全文未取得（無 OA 位置）。 |
| paparrizos2022tsbuad（2022，PVLDB） | 僅摘要 | 1 | 摘要層級：建構單變量 TSAD 基準以避免『方法在單一資料集有效』的假象；未讀全文，與門檻轉移無直接證據。 |
| boniol2024decade（2024，arXiv） | 全文 | 1 | 綜述僅把門檻視為 pipeline 後處理步驟（分數超過門檻即標異常），未見門檻選擇/轉移的專門討論（以關鍵字定位閱讀）。 |
| islam2026cloud（2026，arXiv） | 全文 | 2 | 實證指出靜態門檻在分佈位移下失效、校準穩定性決定偵測表現；屬雲端遙測、非視覺 TSAD，只佐證『門檻轉移不穩』現象，無機制或修正方法。 |
| eswa2024extensive（2024，Expert Systems with Applications 256:124922） | 全文 | 1 | 取得全文；內容以異常類型與方法分類評估為主，其門檻僅為定義式 δ=λσ，無跨序列門檻轉移討論（僅關鍵字定位閱讀）。 |
| talagala2019oddstream（2019，JCGS） | 僅摘要 | 1 | 摘要層級：以 EVT 估典型行為邊界，再用滑動窗檢測一批序列的特徵分佈變化；序列層級而非點層級，未讀全文。 |
| ahmad2017htm（2017，Neurocomputing） | 僅摘要 | 1 | 摘要層級：串流無監督偵測（NAB 相關）；僅讀摘要，不據此斷言其門檻機制。 |
| goswami2023modelsel（2023，ICLR (arXiv 2210.01078)） | 僅摘要 | 1 | 摘要層級：無標籤下選模型；與選門檻互補但不直接相關。 |
| sorbo2023metricmaze（2023，Data Mining and Knowledge Discovery） | 僅摘要 | 1 | 摘要層級：評估指標分類與適用情境；未讀全文。 |
| sameScores2026（2026，LNCS） | 未取得 | 2 | 題名顯示直接討論 TSAD 的門檻選擇與同分最佳解；付費牆、無 OA、OpenAlex 無摘要，內容完全未讀，不作任何斷言。 |

### 2. 污染下的正常分數尾端校準／分數尺度化／conformal 離群偵測

| key | 等級 | 相關 | 要點 |
|---|---|---|---|
| bates2023outlier（2023，Annals of Statistics） | 全文 | 3 | 校準內點與測試內點需可交換才有邊際有效 p 值；另給對校準集條件有效（集中不等式）及『FPR 作為門檻函數的一致信賴界』。時間相依與序列層級位移不在其假設內。 |
| bashari2025contam（2025，ICML (PMLR 267; arXiv 2502.04807)） | 全文 | 3 | 證明在非對抗條件下，以含污染的參考集校準會產生保守（偏低）的第一型錯誤，代價是檢定力下降；並提出少量標註的資料清洗。方向與本研究『FAR 偏高』相反，（推論）本現象較像位移而非污染。 |
| clarkson2024contam（2024，arXiv） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：量化校準分數含離群時對乾淨測試點之覆蓋/效率影響，並提出分類情境的污染穩健調整。 |
| qiu2022loe（2022，ICML (arXiv 2202.08088)） | 僅摘要 | 1 | PDF 已取得、僅讀摘要：訓練端處理含未標註異常的資料；與測試序列尺度位移無關，列為污染處理背景。 |
| perini2023contam（2023，ICML (arXiv 2210.10487)） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：分數轉預測需知污染率；提出貝氏估計污染率後取門檻。顯示『以分位數設門檻』本質上等同假設污染率。 |
| rochner2024robustscaling（2024，LNCS (arXiv 2408.15874)） | 僅摘要 | 2 | PDF 已取得、僅讀摘要與圖說：以穩健估計量（median 類）改善離群分數統計尺度化；屬『median/MAD 類 per-score-set 尺度化』先例，非序列情境條件化。 |
| leys2013mad（2013，J. Exp. Soc. Psychol.） | 未取得 | 1 | MAD 啟發式的常被引用來源；本次全文與摘要均未取得（付費牆、OpenAlex 無摘要），不據此作任何具體斷言。 |
| kriegel2011unify（2011，SDM） | 僅摘要 | 1 | 摘要層級（OpenAlex 摘要）：將任意離群因子轉成 [0,1] 機率式分數以利比較；全文未取得。 |
| gao2006scores（2006，ICDM） | 僅摘要 | 1 | 摘要層級：將分數轉為校準後機率，使可用貝氏風險模型選門檻；全文未取得。 |
| ishimtsev2017cknn（2017，COPA (PMLR 60)） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：以 conformal 於非平穩串流產生機率式異常分數，於 NAB/Yahoo S5 與複雜預測模型相當；屬單序列自適應，非跨序列。 |
| laxhammar2013icad（2013，Annals of Mathematics and Artificial Intelligence） | 未取得 | 2 | conformal anomaly detection 的經典序列應用；付費牆、全文與摘要均未取得。僅讀到 2014 Skövde 論文摘要（conformal AD 於軌跡），故此條標 not_found。 |
| zhang2025cades（2025，ICML (PMLR 267)） | 僅摘要 | 1 | 摘要層級（OpenAlex）：連續時間事件序列的 conformal 檢定，提供有限樣本 FPR 控制；與影像分數情境無關。 |
| martinez2026acas（2026，ICLR (arXiv 2604.20122)） | 全文 | 3 | 最接近的 TSAD+conformal 近期先例：加權分位數 conformal，從過去預測自適應學習權重，使 p 值直接對應虛警率；明說標準 conformal 的可交換假設在時序被違反。調整軸為時間，不是尺度壓縮之類序列情境。 |
| marandon2024adadetect（2024，Annals of Statistics） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：用典型樣本加含異常的未標註測試樣本做 transductive 學習，在可交換下控 FDR；與『用測試序列自身統計量』概念相近。 |
| jin2025wcs（2025，Biometrika） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：加權 conformal p 值並可延伸到『內點分佈位移』下的離群偵測，控 FDR。 |
| angelopoulos2022crc（2022，ICLR 2024 (arXiv 2208.02814)） | 全文 | 3 | 對一族可交換、單調遞減的隨機損失函數 L_i(λ) 選 λ 以控制期望損失；若以序列為單位、L_i(τ)=該序列背景 FAR，即得『邊際平均 FAR 受控』的跨序列單一 τ 基準，但不保證對 c 的條件 FAR。亦含分佈位移延伸。 |
| angelopoulos2021ltt（2021，arXiv (2110.01052)） | 僅摘要 | 1 | PDF 已取得、僅讀摘要：把風險控制重述為多重檢定，含離群偵測第一型錯誤控制的範例。 |

### 3. 非交換／時間依賴、條件分位數與共變數位移校準

| key | 等級 | 相關 | 要點 |
|---|---|---|---|
| tibshirani2019cov（2019，NeurIPS (arXiv 1904.06019)） | 僅摘要 | 3 | PDF 已取得、僅讀摘要：測試與訓練共變數分佈不同時，若概似比已知或可估，用加權 conformal 得到有效區間；本研究的 c(x) 即潛在共變數，但假設 P(score／c) 不變。 |
| barber2023beyond（2023，Annals of Statistics） | 僅摘要 | 3 | PDF 已取得、僅讀摘要：以加權分位數處理漂移與非對稱演算法，並在可交換時退化為標準保證；為時間依賴/非交換 conformal 的主要理論來源。 |
| gibbs2021aci（2021，NeurIPS (arXiv 2106.00170)） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：線上單一參數更新，長期覆蓋頻率不依賴資料生成過程；是『不看情境、純回饋修正門檻』的對照類方法。 |
| zaffran2022agaci（2022，ICML (arXiv 2202.07282)） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：論證 ACI 適用一般相依時序並提出 AgACI 聚合；為時序 conformal 實務對照。 |
| xu2021enbpi（2021，ICML 2021 / TPAMI 2023 (arXiv 2010.09107)） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：不要求可交換的 ensemble 型時序預測區間，給條件/邊際覆蓋差界。 |
| angelopoulos2023pid（2023，NeurIPS (arXiv 2307.16895)） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：以控制理論對 conformal 分數做前瞻建模，適應季節/趨勢/系統性誤差。 |
| gibbs2023cond（2023，arXiv (2305.12616)） | 全文 | 3 | 把條件覆蓋改寫為對一類共變數位移的覆蓋；有限維函數類（如分組指標、線性特徵）可得精確有限樣本保證，無限維則給誤差量化。是『τ(c)』最直接的理論對應，但單位為一個可交換的純量分數。 |
| barber2021limits（2021，Information and Inference） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：無分佈假設下精確逐點條件覆蓋不可能；故 τ(c) 只能是近似/分組/類別條件。 |
| hore2024rlcp（2024，JRSS-B） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：RLCP 提供鬆弛的局部覆蓋與共變數位移下的有效性。 |
| romano2019cqr（2019，NeurIPS (arXiv 1905.03222)） | 僅摘要 | 3 | PDF 已取得、僅讀摘要：條件分位數回歸+conformal 校正，保留邊際有效並隨共變數自適應；是『分數尾端對 c 回歸』的標準做法。 |
| lei2018dfpi（2018，JASA） | 僅摘要 | 2 | PDF 已取得、僅讀摘要：split conformal 的有限樣本邊際覆蓋框架（任意迴歸估計量），後續條件/局部化方法的基準。 |
| vovk2012mondrian（2012，arXiv (1209.2673)） | 僅摘要 | 3 | PDF 已取得、僅讀摘要：探討 inductive conformal 的各種條件有效性及達成方式；分類/分箱（Mondrian）條件有效性的主要來源。 |
| podkopaev2021label（2021，arXiv (2103.03323)） | 僅摘要 | 1 | PDF 已取得、僅讀摘要：label shift 會損害覆蓋與校準並提出修正；本研究的位移是分數尺度而非標籤比例，相關性低。 |
| panelCP2026（2026，SSRN） | 未取得 | 2 | 題名顯示以『面板（多序列）資料』為單位的非可交換 conformal，可能與跨序列單位校準相關；摘要與全文均未取得，內容未讀。 |

### 4. 正規化引致的分佈位移；vision-based TSAD 的渲染／尺度

| key | 等級 | 相關 | 要點 |
|---|---|---|---|
| kim2022revin（2022，ICLR） | 僅摘要 | 2 | 摘要層級（OpenAlex）：為預測任務逐實例正規化與反正規化；OpenReview PDF 回 403，未取得全文。未涉異常分數。 |
| fan2023dishts（2023，AAAI (arXiv 2302.14829)） | 全文 | 2 | 區分輸入空間內位移（intra-space）與輸入/輸出間位移（inter-space）；擷取文字中無 anomal 字樣，屬預測任務，未涉異常分數或門檻。 |
| liu2022nst（2022，NeurIPS (arXiv 2205.14415)） | 全文 | 1 | 預測任務之正規化/去正規化；擷取文字中無 anomal 字樣，與 TSAD 門檻無直接證據。 |
| berthelier2026revinrole（2026，arXiv） | 全文 | 1 | 預測任務的 RevIN 消融（時間/空間輸入位移與條件輸出位移三類挑戰）；擷取文字中無 anomal 字樣。 |
| he2025vlm4ts（2025，AAAI (arXiv 2506.06836)） | 全文 | 3 | 所有窗口圖共用整條序列 [min,max] 作 y 軸範圍；ViT4TS 以分數 s 的 (1−α) 高斯分位數 μ+kσ 作門檻（論文描述為對該序列平滑分數的 μ、σ），評估報 F1-max。未討論全域 min-max 對分數尾端/門檻的影響。官方 code 本次未核對。 |
| li2023vitst（2023，NeurIPS (arXiv 2303.12799)） | 全文 | 3 | 附錄指出極端值擴大 y 軸使折線圖變平；試 IQR/SD/modified-z 剪裁（以資料集層級每變數界限）在分類任務上未優於預設。處理的是分類影像品質，未涉門檻或異常分數校準。 |
| yang2026vetime（2026，arXiv） | 全文 | 2 | 三通道（原序列/趨勢/殘差）各自 min-max 正規化到 [0,255]；時間分支另有 instance normalization；關鍵字定位閱讀未見分數校準或門檻轉移討論。 |
| xu2025visualtimeanomaly（2025，arXiv） | 全文 | 1 | 以 MLLM 輸入模態為主題（VisualTimeAnomaly 基準）；關鍵字定位閱讀未見門檻/正規化對分數校準的討論。 |
| zhuang2024tama（2024，arXiv） | 僅摘要 | 1 | 摘要層級：把時序轉為影像交給 LMM 做少樣本偵測與解釋；與本研究的門檻無關。 |

### 5. 工業視覺 AD 的分數歸一化／per-sample 校準／rarity

| key | 等級 | 相關 | 要點 |
|---|---|---|---|
| jeong2023winclip（2023，CVPR (arXiv 2303.14814)） | 全文 | 2 | 分數 score:X→[0,1] 以門檻化判定；評估報 AUROC/AUPR/F1-max，未討論跨影像門檻轉移。（以關鍵字定位閱讀） |
| zhou2024anomalyclip（2024，ICLR (arXiv 2310.18961)） | 全文 | 1 | 關鍵字定位閱讀：未見逐影像門檻校準；『calibration』一詞指文字空間的校準，與操作點無關。 |
| li2024musc（2024，ICLR (arXiv 2401.16753)） | 全文 | 2 | 以其他未標註測試影像的相似補丁互相評分（transductive）；評估採 AUROC/AP/F1-max（最佳門檻），未做逐影像門檻校準。 |
| li2023acr（2023，NeurIPS (arXiv 2302.07849)） | 全文 | 2 | 利用『異常稀少』的假設，對測試批次做 batch normalization 重新置中/縮放特徵；是用測試批次自身統計量做標籤無關適應的先例，但作用於特徵表徵而非門檻/操作點。 |
| he2025rareclip（2025，ICCV） | 全文 | 2 | 以線上記憶庫中近鄰的『稀有度』（超過 X% 比例的 patch–image 相似度門檻）計分；其 rarity threshold X% 是分數內部參數，非操作點門檻，結果以 AUROC/F1-max/AP 報告；未見情境條件化門檻。 |

## 2. 最接近先例的機制比較（5 項）

下表『不適用』指該方法的設計目標不含此項；『（推論）』為我依所讀內容的判斷，不是原文陳述。

| 項目 | (1) SPOT / DSPOT（Siffer 2017，全文） | (2) NDT（Hundman 2018，全文） | (3) ViT4TS 原生 μ+kσ（VLM4TS 論文，全文；官方 code 未核對） | (4) Conformal 離群 p 值＋污染穩健（Bates 2023；Bashari 2025；全文，部分段落） | (5) 條件／加權 conformal 與 conformal risk control（Gibbs 2023；Tibshirani 2019 僅摘要；Angelopoulos 2022 全文部分段落） |
|---|---|---|---|---|---|
| 輸入 | 單一串流的觀測值（或 DSPOT 的『值−移動平均』殘差） | 單條序列的平滑預測誤差 | 單條序列的平滑逐點分數 s | 校準內點的分數＋測試點分數 | 校準資料＋共變數 X（或函數類／權重）；CRC 為一族可交換的單調損失 L_i(λ) |
| 是否需要標籤／正常資料 | 不需標籤；前 n≈1000 點當未標註校準批 | 不需標籤；用同序列歷史誤差 | 不需標籤；用同序列分數 | 需要『內點』校準集（可含少量污染，見污染欄） | 需要可交換的校準單位（如多條已知正常序列）；不需異常標籤（若損失為背景 FAR） |
| 交換性／時間依賴假設 | SPOT 假設平穩；DSPOT 假設去除局部水準後的變動平穩 | 無形式保證；啟發式 | 無形式保證；Gaussian 尾端假設 | 校準與測試內點可交換且（對 p 值獨立性）相互獨立；時間相依不在其假設內 | 單位間可交換；GCC 對『有限維函數類』給精確有限樣本條件保證；Barber 2023/ACI 處理非交換 |
| 處理污染方式 | 超過 z_q 的點不併入更新（排除式） | 以『移除高值後 μ、σ 降幅』選門檻＋pruning（隱含視為污染） | 無明確處理；μ、σ 由含異常的同一序列估（推論） | Bashari：含污染校準→保守（FAR 偏低、檢定力降）；可少量標註清洗 | 不針對污染；CRC/GCC 假設校準單位本身可交換（含污染則需另處理） |
| 對『每序列單一 τ』的適用性 | 高：天然每流一個 z_q；但需 n≈1000、點層級尾端平穩；ViT4TS 分數高度自相關／重疊，需宣告去群集問題（推論） | 高：本來就是逐序列門檻；但無跨序列轉移、無情境 | 高：就是逐序列單一 τ；相當於本研究必測的『序列自校準』對照 | 中：保證針對『單一純量分數的新內點』；逐點 FAR 在自相關分數下無保證（推論）；需把『序列』當單位才相容 | 中高：把序列當可交換單位、c(x) 當共變數，τ(c) 可寫成 GCC 的函數類（如 {1, c}）或 CRC 的條件版本；保證為序列層級而非逐點，且 c 由含異常的測試序列算出，是否仍滿足假設未被任何文獻處理（推論） |

**對照小結**：(1)(2)(3) 都是『序列用自己的分數校準自己』，沒有跨序列轉移，也沒有尺度壓縮情境；(4)(5) 提供跨單位轉移的統計框架，但未處理『情境變數由測試序列自身（含異常）計算』這個結構。ACAS（ICLR 2026，全文部分段落）把 conformal 做成時間加權自適應，但自適應軸是時間而不是序列尺度情境。

## 3. 本研究必須實作的簡單控制（含已知失效條件）

下列控制皆為既有方法；結果須與 τ(c) 同口徑比較（同樣的 FAR 目標、同樣的資料切分、AP/VUS 逐值不變檢查）。

| # | 控制 | 做法（標籤無關） | 文獻依據 | 已知失效條件 |
|---|---|---|---|---|
| C0 | 全域 pooled q99（現況基準） | 把多條正常序列的背景分數 pool 後取 q99，直接用於測試序列 | Bates 2023（邊際有效 p 值；條件於校準集的界） | 測試序列分佈相對校準序列位移時失效（本議題主體）；pool 點會讓長序列權重過大，建議同時報『序列為單位的平均 FAR』 |
| C1 | 每序列 median + k·MAD | 每序列取分數中位數與 MAD，門檻=median+k·MAD（k 由 Gaussian 或經驗對應名目 FAR） | Leys 2013（未取得，不作斷言）；Sarfraz 2024（median-IQR 正規化較優於 mean-std）；Röchner 2024（僅摘要） | 分數右偏／有界非負、MAD 近 0（大量同分或區塊常數）、長異常占比大於尾端；k 與 FAR 的對應不跨序列穩定（本專案先前觀察：每序列 robust_z 融合在部分條件下 FAR 約 2 倍） |
| C2 | 每序列 robust quantile | 每序列取自身分數的經驗 (1−α) 分位數（可截尾）作門檻 | SPOT/NDT 的自校準精神；Perini 2023（以分位數設門檻＝假設污染率） | 異常占比 ≥ α 時門檻被異常拉高；任何序列都被強迫標出約 α 的點（無法表示『整條序列正常』）；FAR 的名目＝α＋異常占比，本身就不是 FAR 校準 |
| C3 | ViT4TS 原生 per-series μ+kσ | 重現論文描述的 Gaussian 分位數門檻（k=z_α），先核對官方 code 的 μ、σ 來源 | He 2025 (VLM4TS) | μ、σ 受強異常污染；分數非高斯；平滑參數（EWMA）與 k 耦合；須先確認官方 code 是否逐序列計算（本次未核對） |
| C4 | SPOT／DSPOT（POT+GPD） | 每序列以前 n 點估初始 t 與 GPD，風險 q 對應 z_q；異常點不更新；DSPOT 用移動平均去漂移 | Siffer 2017（全文） | 分數自相關／重疊窗造成尾端群集需去群集；初始批含異常；n 太小 GPD 估計不穩；序列長度不足；平穩性被渲染正規化破壞時失效 |
| C5 | 分箱／Mondrian 式校準 | 以 c(x) 的分位數分成 B 個箱（序列為單位），每箱各自在『序列的背景 q99 或 FAR 損失』上校準 | Vovk 2012（僅摘要）；Gibbs 2023（分組指標是其有限維特例） | 每箱序列數太少；箱內仍異質；箱界在高 c 端（強異常）樣本稀少；分箱不是平滑函數，c 邊界附近不連續 |
| C6 | 分數尾端對 c 的條件分位數回歸＋conformal 校正 | 在序列層級以 c(x)（如 log 壓縮比）回歸每序列背景 q99；以 CQR 或 GCC（函數類 {1,c} 或 {1,c,c²}）做有限樣本校正 | Romano 2019（僅摘要）；Gibbs 2023；Barber 2021（逐點條件覆蓋在無假設下不可能） | 外插到訓練未涵蓋的高 c；c 對 q99 的關係不單調或跨基底（base）／事件類型不穩；GCC 保證僅對所選函數類；序列內自相關使『逐點 FAR』無保證 |
| C7 | Conformal risk control（序列為單位） | L_i(τ)＝序列 i 背景 FAR（τ 的單調遞減函數），以 CRC 選單一全域 τ，使平均序列 FAR ≤ α；再按 c 分層檢查條件 FAR | Angelopoulos 2022（全文，部分段落） | 只保證邊際（跨 c 平均）期望風險，不保證對 c 條件；需序列可交換；若校準序列分佈不含高 c 序列，高 c 端仍失效（這正是需要報『按 c 分層的實測 FAR』的原因） |
| C8 | 加權 conformal（共變數位移） | 若把 c(x) 當共變數且 c 分佈在校準與測試不同，用概似比權重重新加權校準序列 | Tibshirani 2019（僅摘要）；Jin & Candès 2025（僅摘要） | 需要 P(score ／ c) 在兩邊不變（本研究最關鍵、尚未驗證的假設）；權重估計方差大；概似比極端時有效樣本數崩潰 |
| C9 | 安慰劑與診斷對照 | (a) 將 c 在序列間隨機打亂後做 C5/C6；(b) 僅用序列長度、基底等無關變數做 C5/C6；(c) 標籤定義的 q99 與配對 pristine N0 分母（oracle κ）僅作診斷；(d) 逐序列檢查 AP/VUS 是否逐值不變 | ——（研究設計要求；(d) 在每序列單一 τ 且不改分數時理應成立，屬推論，需實測確認） | 若打亂 c 的結果與真實 c 相近，則『c 預測位移』不成立；若序列間 AP/VUS 是跨序列 pool 計算，則平移 τ 以外的重新排序會影響，須確認指標是否以序列為單位 |
| C10 | 管線側修復作競爭解釋 | 在渲染前改用穩健範圍（如 q0.5/q99.5 + clip）取代全域 min-max，觀察位移是否消失 | Li 2023 ViTST 附錄（IQR/SD/modified-z 剪裁，分類任務上未優於預設） | 會改變分數本身（違反 threshold-only 契約）；長強事件不會被分位數剪掉；僅作『位移是否可由正規化解釋』的機制對照，不是主方法 |

**共通失效條件**：(i) 分數序列內自相關與多視圖拼接使逐點獨立性假設失效；(ii) c(x) 由含異常的測試序列本身計算，強異常同時抬高 c 與遮蔽弱異常，τ(c) 隨 c 上升可能犧牲弱異常的召回（推論，需用 recall 同時報告）；(iii) 所有序列層級保證需序列可交換，而 benchmark（Yahoo、NAB 等）內序列常有生成器或領域聚集，違反可交換性（推論）。

## 4. 新穎性判斷

### 4.1 不構成新穎的部分（不可包裝為新方法）

1. **每序列自適應門檻**：SPOT/DSPOT（Siffer 2017）、NDT（Hundman 2018）、ViT4TS 原生 μ+kσ（He 2025）已涵蓋。
2. **median/MAD/IQR 穩健尺度化與分位數門檻**：屬標準穩健統計；Sarfraz 2024 已用 median-IQR 正規化誤差向量並於消融中比較；Röchner 2024 為穩健統計尺度化（僅摘要）；Perini 2023 指出以分位數設門檻即假設污染率。
3. **conformal 離群偵測與污染穩健性**：Bates 2023、Bashari 2025、Clarkson 2024（僅摘要）已有理論；時序／非交換延伸有 Barber 2023、ACI、AgACI、EnbPI、PID、ACAS（ICLR 2026）。
4. **條件分位數、Mondrian／分箱、加權 conformal、共變數位移**：Vovk 2012、Romano 2019、Tibshirani 2019、Gibbs 2023、Hore & Barber 2024 已涵蓋；GCC 甚至給出『以共變數函數類 {1,c} 做條件校準』的精確有限樣本保證，τ(c) 的統計形式本身不是新的。
5. **以測試批次／測試集自身統計量做標籤無關適應**：ACR（batch normalization，NeurIPS 2023）、MuSc（對未標註測試影像互評分）、AdaDetect（Marandon 2024，僅摘要）。差別只在其作用於特徵／分數排序而非操作點。
6. **threshold-free 評估立場**：Kim 2022、TSB-AD、VUS 已確立；『AP/VUS 不變、只改操作點』只是相容於此，不是貢獻。

### 4.2 可能構成實質差異的部分（需實證支撐才可主張）

1. **現象層面**：在本次讀到的文獻中**未發現**對『全序列 min-max 渲染正規化 → 序列層級分數尾端位移 → 跨序列固定門檻 FAR 偏離名目、且不同 scorer／融合臂位移不同』的記載。ViTST 附錄只提到極端值使圖變平並嘗試剪裁（分類）；VLM4TS 說明共用 [min,max] y 軸但沒討論校準；RevIN／Dish-TS／Non-stationary Transformers 全是預測任務，擷取文字中無 anomal 字樣。若本專案的 #97/#95 實測屬實，這是一個『被既有文獻忽略的校準失效模式』的**實證診斷貢獻**。
2. **情境變數的來源**：c(x)（如 detrended ptp/(q99.5−q0.5)）是**管線內生**、由渲染前處理本身決定，且在設計上與位移機制因果相連（壓縮越強位移越大）。在已讀的 conditional-conformal 文獻中，共變數看起來多為外生特徵或手選分組（推論，非逐篇核對）；『使用管線自身的尺度壓縮量作條件變數』在已讀文獻中未見，但它在統計上只是 GCC/Mondrian 的一個特例。
3. **可證偽的機制預測**：『每序列背景 q99 的位移可由一個標籤無關的序列層級尺度壓縮量預測，且預測跨基底與事件類型成立』是可被打亂 c 的安慰劑與跨臂檢驗推翻的主張；這使其比單純套用 conformal 更像一項科學假說。若跨基底／類型失敗，依契約應結案為 NOT_IDENTIFIED/INCONCLUSIVE。
### 4.3 判斷

- **方法層面：不新穎**。τ(c) 在統計上是『序列層級的條件分位數回歸／Mondrian／GCC 校準』，不得以新方法名義發表；應在論文中明確寫為既有方法的應用與其對照。
- **診斷／實證層面：可能有增量，但僅在以下條件成立時**：(a) 位移現象在 #97/#95/#93 之外的資料上可重現；(b) C1–C8 的簡單控制不能同樣解決（尤其 C1、C2、C3 與 C7 的分層 FAR）；(c) τ(c) 不犧牲弱異常召回；(d) 對照 C10 顯示管線側修復不能取代。這些在本次文獻調查中**均未驗證**。
- **與工業視覺 AD 的對照**：WinCLIP／AnomalyCLIP／MuSc／RareCLIP 以 AUROC、AP、F1-max（最佳門檻）報告，擷取文字中未見逐影像或情境條件化的門檻校準；RareCLIP 內的『rarity threshold X%』是分數內部參數。這支持『情境條件化操作點』在該領域也是空白，但不代表有現成可轉用的方法。
- **關於提案中『rarity 門檻是情境 c 的函數 τ(c)』的主張**：本次未找到明確以此命名的先例（RareCLIP 是線上記憶庫稀有度分數，不是情境門檻函數）；但同樣屬於『未發現』，且統計形式見 4.1-4。

## 5. 未取得／僅摘要者的使用限制

未取得（不作任何內容斷言）：
- leys2013mad：Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median（J. Exp. Soc. Psychol.，https://doi.org/10.1016/j.jesp.2013.03.013）
- laxhammar2013icad：Inductive conformal anomaly detection for sequential detection of anomalous sub-trajectories（Annals of Mathematics and Artificial Intelligence，https://doi.org/10.1007/s10472-013-9381-7）
- sameScores2026：Same Scores, Different Selection: Event Credit, Threshold Choice, and Tied Optima in Time-Series Anomaly Detection（LNCS，https://doi.org/10.1007/978-981-92-7735-3_8）
- panelCP2026：Online Conformal Prediction for Non-Exchangeable Panel Data（SSRN，https://doi.org/10.2139/ssrn.7664719）

僅摘要者清單見 CSV `access_level=abstract`；其中多篇已有 PDF 但僅讀摘要（Tibshirani 2019、Barber 2023、Romano 2019、Vovk 2012 等），若新穎性判斷或控制設計要依賴其定理細節（如 GCC 以外的條件覆蓋條件、加權 conformal 的權重要求），**需在實作前補讀全文**。

另外，以下理論背景未另行檢索：EVT 的 POT／GPD 基礎理論（僅透過 SPOT 全文轉述）、Mondrian 式分箱在多序列資料上的專門文獻、以『序列／面板』為單位的 conformal（僅有一篇題名相關而未取得內容）。
