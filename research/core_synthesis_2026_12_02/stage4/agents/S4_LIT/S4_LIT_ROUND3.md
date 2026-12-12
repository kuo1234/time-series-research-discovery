# Stage 4 文獻調查 Round 3：線上記憶更新、漂移／新常態可辨識性與特徵幾何校正

## 摘要
- 檢索截止 2026-12-07；本輪只核讀文獻、官方來源與既有程式碼，未執行模型、未讀取資料集或標註。
- 「更新記憶」涵蓋不同機制：異常分數閘控、模型偽標籤閘控、稀有度記錄、無明示分數閘控的寫入，以及參數／概念模型適應，不能混稱。
- MemStream 是明確的異常分數閘控先例；FOADS 以拓樸距離門檻產生偽標籤後篩選更新，兩者的初始化與更新規則不同。[L30–L31]
- LeMO、Online-InReaCh、RareCLIP 各以聯合原型學習、線上通道匹配、線上稀有度記憶為主；記憶語義和異常分數閘控並不相同。[L32–L33, L35]
- 核對的 Online-InReaCh 官方程式先更新／建立通道再評分當前影像；RareCLIP 則先用既有記憶評分，再追加當前特徵，未見分數 veto。[L33, L35]
- AnDri、VAE4AS 與《When Model Meets New Normals》是 TSAD 直接近鄰；它們以特定假設處理新常態或漂移，未建立普遍可靠的無標籤正常性判準。[L36–L38]
- AnDri 明言新正常模式與暫時異常都可能偏離現有模式；近期頻率、持續性可作其方法線索，不能外推成通用真值規則。[L36]
- 漂移檢測亦受取樣窗與切分影響；《The Window Dilemma》是跨領域方法論論證，不是「所有漂移皆不可偵測」的定理。[L39]
- WDiscOOD、Mahalanobis++、Dynamic Covariance Calibration 提供白化、特徵正規化及測試時協方差校正先例；均為 OOD 任務，不是 TSAD 記憶閘控直接先例。[L40–L42]
- DEV 觀察維持未確認探索；本輪未核驗任何 DEV 結果。
- 完整來源 metadata、URL 與證據狀態見同目錄 `sources.csv` 的 L30–L42；第一、二輪報告未修改。

## 1. 範圍與術語界線

本輪聚焦兩個相連但不可混為一談的問題：

1. **線上觀察如何進入可變狀態？**可變狀態可能是特徵記憶、原型、群集統計、正常模式集合，或模型參數。
2. **沒有標註時，系統如何將變化解釋為異常或新常態？**偵測到「與過往不同」不等於判斷出「應拒絕」或「應吸收」。

以下操作應分開描述：

- **評分（score）**：對當前樣本相對於既有狀態輸出分數。
- **寫入閘門（admission gate）**：決定當前樣本是否可進入記憶／更新資料。
- **狀態更新（update）**：記憶替換、原型學習、統計更新或參數調整。
- **概念解釋（normality decision）**：將變化稱為異常、新常態、漂移或未知。

寫入閘門可能依異常分數、偽標籤、最近鄰稀有度、近期頻率而定，也可能沒有明示的拒收判準。這些規則代表不同的錯誤模式，不能只以「online memory」歸為一類。

## 2. 記憶寫入與線上適應：方法機制比較

| 方法 | 記憶／狀態與初始條件 | 更新規則及評分順序 | 證據定位與限制 |
|---|---|---|---|
| **MemStream** [L30] | 以少量初始資料建立特徵記憶，記憶保存編碼向量。 | 先對當前編碼查詢記憶近鄰，以加權 \(\ell_1\) 距離計算分數；僅當分數低於使用者設定的 \(\beta\) 時，才以 FIFO 寫入／替換最舊元素。 | 是 streaming anomaly detection 中明確的「分數先於寫入」及異常分數閘控先例。閘門依賴使用者設定的 \(\beta\)；論文參數與程式預設不可混為一談。 |
| **FOADS / K-NG** [L31] | 以少量正常影像初始化 Neural Gas 特徵原型及拓樸圖；處理含正常與異常影像的無標籤串流。 | 依最近神經元的距離及拓樸相關自適應門檻產生偽標籤；門檻內特徵參與群集統計／圖更新，門檻外特徵判為異常並捨棄。 | 是「模型偽正常標籤」寫入閘門，不是外部真實標籤，也不是 MemStream 式固定分數閾值。任務是工業影像，不能直接當成 TSAD 實證。 |
| **LeMO** [L32] | 以正交隨機原型記憶啟動，並聯合更新局部特徵與記憶。 | 以 AnoNCE 對比目標拉近正原型、推遠負原型，進行線上聯合優化；論文方法描述未定義「異常分數低於閾值才可寫入」的外部閘門。 | 是「線上原型學習」先例；不能僅從記憶會更新推導出異常拒收保證。本輪未核實可用的官方實作。 |
| **Online-InReaCh** [L33] | 以跨影像 patch 特徵關聯建立／延展通道，並用通道特徵形成參照集合。 | 核對的官方 `OnlineInReaCh.py` 中，`step()` 在當前影像評分前先依互惠 patch 關聯更新／建立通道，之後才用通道評分當前 patch；未見以異常分數阻止通道寫入的條件。 | 是依賴通道匹配的影像異常偵測，不等於異常分數閘控。當前特徵在本次評分前已參與參照狀態；比較時應明示資訊可用性與順序。 |
| **RareCLIP** [L35] | 維護 patch 特徵與稀有度等線上記憶；以 CLIP patch 及文字分支計算分數。 | 核對的官方 `rareclip.py` 中，先利用既有記憶計算當前 patch 稀有度，再追加當前特徵及參照資訊；追加受 `update` 呼叫旗標控制，未見以當前異常分數判定是否寫入。 | 稀有度是相對於歷史 patch 記憶的少見程度，不等同異常真值，也不等同「正常才學習」閘門；方法與程式均屬影像 OAD。 |
| **METER** [L34] | 以歷史資料訓練中心概念偵測器，搭配 evidential controller、hypernetwork 及條件觸發的離線更新。 | 對輸入估概念不確定度，依此切換靜態／動態重建器；控制器訓練使用基於重建誤差產生的偽標籤，累積不確定度亦可觸發整體更新。這是參數適應，不是逐樣本 patch 記憶入庫。 | 可作線上概念適應的 OAD 近鄰；「不確定度高」不等同「異常」或「新常態已確認」。PVLDB 卷期年份為 2023，會議為 VLDB 2024。 |

### 2.1 更新次序本身是方法定義

來源中至少有兩種資料流：

- **先評分、後決定是否寫入**：MemStream 明確依當前分數決定是否 FIFO 更新；RareCLIP 先利用既有記憶產生當前 patch 稀有度，但其後更新不由該分數否決。[L30, L35]
- **先更新狀態、再評分當前樣本**：Online-InReaCh 的官方程式先將當前影像 patch 建立／延展通道，再用更新後通道評分。[L33]

這不只是實作細節：寫入順序會改變 query 評分時可使用的參照資訊，可能造成當前樣本自匹配或近鄰污染。這是由程式資料流得出的**方法比較提醒**，不是對該論文整體效能的判決；實際影響需在相同協議下另行測試，本輪未執行。

### 2.2 「記錄稀有度」不等於「拒絕異常寫入」

RareCLIP 估計當前 patch 相對於累積記憶的稀有程度；正常形態可能少見，異常形態也可能重複出現。保存稀有度與當前 patch，不自動構成異常分數閘控。[L35] 同理，LeMO 的可學原型、Online-InReaCh 的通道生命週期，以及 METER 的模型不確定度，都各有狀態語義；不能只因它們「適應串流」便解讀為具備同一種抗記憶污染機制。[L32–L35]

## 3. 無標籤漂移與異常／新常態可辨識性

### 3.1 TSAD 直接近鄰採用的是條件性方法假設

**AnDri** 將正常模式表示成可啟用、停用或新增的動態集合，依時間局部性、模式相似度及近期視窗中的出現情況管理模式。其最新 arXiv v3（2026-10-08）明確指出：新正常模式與暫時異常都可能偏離目前所有活躍模式，兩者在實務上難以區分。近期頻率、持續性和局部一致性是 AnDri 的建模線索，不是對任意資料流普遍可靠的無標籤定理。[L36]

**VAE4AS** 先依 VAE 重建閾值產生正常／異常預測；預測正常樣本進入增量訓練窗，預測異常樣本進入異常參照窗。它再以潛在表示的 KS 分布比較及異常參照樣本距離測試組成雙漂移偵測，觸發警報後重新建立／訓練 VAE。論文明確承認異常序列可能被誤當成漂移，導致模型性能惡化；因此「雙檢定」是特定方法設計，不代表模型可從無標籤資料普遍判明語義正常性。[L37]

**When Model Meets New Normals** 將趨勢 EMA 用於去趨勢，並在測試時依模型自己的預測選擇 normal instances 更新重建模型。作者指出，未先適應趨勢時可能引發大量誤報；若直接用全部測試資料更新，也可能被異常污染。這是具體的 test-time adaptation 先例，但其篩選依據仍是偵測器自身的偽標籤／閾值假設。[L38]

**METER** 使用 evidential concept uncertainty 與模型偽標籤決定是否以動態參數偏移處理輸入，並以時間窗中的累積不確定度觸發離線整體更新。這展示「概念不確定度」可作控制訊號；它與異常分數、異常真值和記憶寫入許可仍是不同概念。[L34]

### 3.2 不可由分布差異直接推出異常語義

未標記觀測可以支持「輸入分布與過去不同」這類描述；但是否應把差異視為故障／異常，或視為可接受的新常態，還取決於標籤語義、作業代價、系統上下文或額外假設。若沒有這些資訊，單靠持續時間、出現頻率或模型信心，不能建立對所有場景都正確的判準。

《The Window Dilemma》以跨領域資料流漂移檢測為對象，主張有限窗口及其切分會影響估計出的概念與觀察到的漂移，且真實資料流的漂移事件常缺乏可核驗標籤。該文也以實驗比較不同漂移感知與非漂移感知模型，質疑把偵測警報直接當成真實漂移證據。這應視為該研究的**論證及實驗結果**，而不是所有分布變化必然不可偵測的數學定理，也不是 TSAD 直接實證。[L39]

### 3.3 解讀規則

- 持續／反覆出現可以是特定資料域下的正常性假設；AnDri 以近期局部頻率處理短暫正常模式，但也說明漂移與異常存在歧義。[L36]
- 模型預測正常可成為更新資料的篩選器；但若模型把異常判正常，污染會進入訓練狀態；若把新常態判異常，也可能造成適應停滯。[L37–L38]
- 稀有度、低異常分數、概念不確定度及時間頻率各是不同的可觀測量，不能互相替代。[L30, L34–L38]
- 因此，論文中應寫「在明確假設與操作規則下，系統以某指標選擇更新資料」，而非籠統寫成「無標籤系統辨識出新常態」。

## 4. 白化、正規化與協方差幾何：OOD 類比而非 TSAD 記憶先例

### 4.1 WDiscOOD：監督類別統計下的白化 LDA

WDiscOOD 使用訓練資料的 within-class scatter／covariance 白化特徵，再以 whitened LDA 分解為判別子空間 WD 與其正交殘差 WDR。分數組合 WD 中到最近類中心的距離與 WDR 中到整體訓練中心的距離。[L40]

這是「先校正特徵幾何，再以多個子空間距離判定 OOD」的明確先例；但其幾何統計由有標籤的 ID 訓練資料估計，任務是視覺 OOD 偵測。它不是串流記憶寫入規則、逐序列位置均值扣除或 TSAD 的直接先例。官方程式庫為作者列出的 ICCV 2023 implementation。[L40]

### 4.2 Mahalanobis++：特徵 L2 正規化不等於 whitening

Mahalanobis++ 指出特徵 norm 變異可能破壞 Mahalanobis 模型的高斯假設，提出先將特徵作 \(\ell_2\) 正規化，再估計／使用類別中心與共享協方差的 Mahalanobis 分數。論文於 ICML 2025 發表。[L41]

這是特徵尺度校正可改變距離式 OOD 偵測結果的直接例子；但 **L2 正規化不是白化**，也不是依時間或位置估計平均值。它不證明相同處理會提升 TSAD patch kNN，僅提供可比對的 feature-geometry 控制。

### 4.3 Dynamic Covariance Calibration：測試時輸入條件幾何

Dynamic Covariance Calibration（ICML 2025）依即時特徵調整先驗 covariance，並限制調整落在 residual subspace，再以輸入條件的幾何計算 OOD 距離。這是測試時 OOD 幾何校正，不是把即時樣本直接當正常記憶，也不是 TSAD 記憶更新閘門。[L42]

因此可提出的**跨領域類比**是：距離分數可能受表示尺度、協方差與子空間選擇左右；不能只比較鄰居集合而忽略幾何校正。不能提出的主張則是「DCC 已證明輸入條件協方差適用於此 TSAD 方法」。

## 5. 直接先例、類比與本輪判斷

| 問題 | 證據 | 可支持的結論 | 不可外推的結論 |
|---|---|---|---|
| 異常分數閘控記憶 | MemStream [L30] | 串流異常偵測已有「先計分、低於閾值才 FIFO 寫入」實例。 | 不能據此假設所有少見樣本都應被拒絕，或其 \(\beta\) 可跨資料直接使用。 |
| 偽標籤閘控更新 | FOADS、VAE4AS、new-normal TTA [L31, L37–L38] | 特定方法會依模型判斷篩選更新資料。 | 偽標籤不是無誤真標籤；新常態／異常歧義未因此消失。 |
| 無明示分數閘控的在線更新 | LeMO、Online-InReaCh、RareCLIP [L32–L33, L35] | 在線適應可來自聯合學習、關聯通道或稀有度記憶，且時序可能不同。 | 不可把「在線記憶」統稱為 anomaly-gated memory 或抗污染更新。 |
| 新常態建模 | AnDri、METER、new-normal TTA、VAE4AS [L34, L36–L38] | 有直接 TSAD／stream OAD 工作針對漂移或新常態設計特定假設。 | 不能宣稱任何一種持續性／頻率／信心訊號可無監督地通用辨識語義正常性。 |
| 特徵幾何校正 | WDiscOOD、Mahalanobis++、DCC [L40–L42] | OOD 文獻已展示 whitening、L2 norm、residual-space covariance adaptation 等幾何策略。 | 它們不是時間序列 patch 記憶更新或同一序列逐位置中心化的直接先例／驗證。 |

## 6. 對 Stage 4 文獻定位的含意

1. **將更新政策分解而非命名。**至少分開記錄「先評分或先更新」、「寫入判準」、「替換／保留機制」、「狀態是原始特徵或學習參數」。MemStream 的 anomaly-score gate、FOADS 的 topology pseudo-label、RareCLIP 的 rarity memory 不是同一個 baseline。[L30–L35]
2. **把 query 可用資訊固定。**若採在線評分，需明示當前樣本是否已進入記憶，並排除 query 自身／重疊參照的自匹配影響；否則分數不能與 score-then-update 方法直接比較。[L30, L33, L35]
3. **把新常態規則寫成假設。**若採用近期連續、重複頻率、低分或模型信心作更新條件，應稱為可檢驗的操作性假設，並列出可能錯誤：異常被吸收、新常態被拒絕、記憶污染或過度遺忘。[L34, L36–L39]
4. **將偽標籤信心與異常語義分離。**以偽標籤更新的論文先例可支持「這是一種可行策略」，不能支持「系統已可靠識別正常／異常」。[L31, L34, L37–L38]
5. **對幾何校正作匹配消融。**若比較 whitening、L2 normalization、協方差距離或 residual subspace，需各自命名並說明統計量在哪個資料池估計；不要把 Mahalanobis++ 的 normalization 稱為 whitening，也不要把影像 OOD 結果當作時序增益。[L40–L42]
6. **維持 Stage 4 確認規則。**本輪沒有接觸 DEV 分數、真實資料、標註或確認集；DEV 訊號仍是待重現的探索性觀察。任何後續確認仍須依共用 brief 的封存、group split、合法閾值與操作評估契約。[P00]

以上為由文獻差異導出的比較與研究設計含意，不代表已實作、測試或確認任何 Stage 4 方法。

## 7. 結論分級

### 【事實】
- MemStream 以 KNN 加權 \(\ell_1\) 分數，僅在分數低於 \(\beta\) 時 FIFO 更新；論文與官方 repo README 均描述此機制。[L30]
- FOADS 透過 K-NG 拓樸距離門檻篩選線上偽正常特徵；LeMO 以 AnoNCE 聯合更新特徵與原型。[L31–L32]
- Online-InReaCh 的核對程式在當前影像評分前先更新通道；RareCLIP 在使用既有記憶評分後追加當前特徵，未見由當前異常分數控制寫入。[L33, L35]
- AnDri v3 說明漂移與異常歧義，並以時間局部性／近期模式管理適應性正常模型；VAE4AS 與 new-normal TTA 分別以雙漂移檢定、趨勢估計及模型偽標籤作為特定更新策略。[L36–L38]
- WDiscOOD、Mahalanobis++ 與 DCC 分別提供 whitening-LDA、L2 正規化 Mahalanobis、residual-space 動態協方差校正的 OOD 方法。[L40–L42]

### 【推論】
- 「寫入閘門」、「稀有度評分」與「概念模型更新」應視為獨立設計維度；若合併描述，容易誤判方法是否阻止異常進入記憶。
- 未標記資料只能在附加假設下支持更新決策；近期性／頻率可提升某些模式的可用性，但並不自行決定其業務語義。
- 跨領域 OOD 幾何文獻增加了對尺度／協方差校正的先例風險，但不能替代 TSAD 任務內的直接方法與 matched 實驗。

### 【假說】
- 先評分後寫入的異常閘門可能降低直接自匹配與污染，卻可能延遲吸收真實新常態；不同記憶政策的效益預期依異常持續時間、漂移速度及正常模式再現性而變。
- 若特徵幾何校正改善某些 patch 距離，增益可能依表示尺度與參照池組成而異；需以凍結條件的消融檢驗，不可從 OOD 論文結果直接推定。
- 本輪未驗證上述任何假說；DEV 觀察仍屬未確認探索。

## 8. 本輪新增來源索引

- [L30] Bhatia et al., *MemStream: Memory-Based Streaming Anomaly Detection*。
- [L31] Wei et al., *Few-shot Online Anomaly Detection and Segmentation*（FOADS / K-NG）。
- [L32] Gao et al., *Towards Total Online Unsupervised Anomaly Detection and Localization in Industrial Vision*（LeMO）。
- [L33] McIntosh & Branzan Albu, *Unsupervised, Online and On-the-Fly Anomaly Detection for Non-Stationary Image Distributions*（Online-InReaCh）。
- [L34] Zhu et al., *METER: A Dynamic Concept Adaptation Framework for Online Anomaly Detection*。
- [L35] He et al., *RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection*。
- [L36] Park, Chiang & Milani, *Adaptive Anomaly Detection in the Presence of Concept Drift: Extended Report*（AnDri，v3）。
- [L37] Li et al., *Unsupervised Incremental Learning with Dual Concept Drift Detection for Identifying Anomalous Sequences*（VAE4AS）。
- [L38] Kim, Park & Choo, *When Model Meets New Normals: Test-Time Adaptation for Unsupervised Time-Series Anomaly Detection*。
- [L39] Gower-Winter, Groen & Krempl, *The Window Dilemma: Why Concept Drift Detection is Ill-Posed*。
- [L40] Chen et al., *WDiscOOD: Out-of-Distribution Detection via Whitened Linear Discriminant Analysis*。
- [L41] Müller & Hein, *Mahalanobis++: Improving OOD Detection via Feature Normalization*。
- [L42] Guo et al., *Improving Out-of-Distribution Detection via Dynamic Covariance Calibration*。

完整 bibliographic metadata、primary URLs、官方程式連結及證據狀態見同目錄 `sources.csv`。第一輪 `S4_LIT_REPORT.md` 與第二輪 `S4_LIT_ROUND2.md` 未修改。
