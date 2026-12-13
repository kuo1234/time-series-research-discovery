# Stage 4 文獻調查 Round 2：視覺 patch 位置修正與 UCR 探索結果

## 摘要
- 檢索截止 2026-12-06；只核讀文獻與既有研究規格，沒有執行模型、讀取資料集或標註。
- 「ViT dense feature 有位置偏差／artifact，並以特徵修正改善 matching」已有直接視覺文獻，不能作為首創主張。
- 最接近的位置修正先例為 Franca 的 RASA（學習可預測 patch 座標的子空間後投影移除）及 INSID3（從噪聲影像估計位置子空間後投影）。
- DVT 以跨視角一致性與 neural field 分解位置相關 artifact；亦支持廣義位置 artifact 修正已有先例，但算法不同。
- PaDiM、PNI 已在影像異常偵測中明確建模位置條件；它們利用位置估正常性，不是位置均值扣除。
- 本輪有限搜尋未找到完全相同的「同一序列逐 patch 位置估均值、扣除後跨位置 kNN」方法；未找到不等於不存在。
- 廣義「去除視覺位置成分」新穎性風險：**高**；精確的序列內位置殘差化 + 跨位置檢索組合：**中**。
- UCR 上的正向探索觀察是待重現的經驗訊號，不是方法新穎性或泛化證據；若依它選方法／超參數，應明確標為探索性。
- UCR 已是公開且廣泛使用的 benchmark；依 Stage 4 規格，它屬已曝光開發資料，不是新獨立確認集。[P00]
- 最重要近鄰：Franca/RASA [L21]、INSID3 [L22]、DVT [L23]；位置條件異常偵測參照 PaDiM [L24]、PNI [L25]。

## 1. 問題定義與比較邊界

本輪聚焦的候選算子可寫為：對一條序列拆出的 patch/window 特徵 \(z_{w,p}\)，按視覺網格位置 \(p\) 從該序列可用的參照 windows 估計
\[
\mu_p=\operatorname{mean}_{w\in\mathcal R} z_{w,p},\qquad
\tilde z_{w,p}=z_{w,p}-\mu_p,
\]
再以 \(\tilde z\) 在不同 patch 位置間做 kNN。這不是對單一 patch 集合減一個全域均值，也不是 PaDiM 式位置條件 Mahalanobis 分數。實際方法若採不同參照集合、是否包含 query、或不同位置／window 排除方式，須在主張中明確說明；本報不替未提供的實作細節作假設。

「位置資訊」至少有三種不能混稱的現象：

1. **絕對座標洩漏／位置偏差**：不同影像的同一座標因特徵編碼位置而產生虛假相似。
2. **位置相關 artifact**：patch 特徵包含輸入內容無法解釋、但在輸出網格上穩定的圖樣。
3. **有用的位置條件正常性**：某位置本來就應出現特定物件／結構；位置是判斷正常與否的訊號。

RASA、INSID3、DVT主要處理前兩類；PaDiM、PNI主要利用第三類。將它們說成同一算法會失真。

## 2. 最接近的位置修正與表徵幾何先例

### 2.1 RASA：位置可預測子空間投影移除——最直接的概念近鄰

Franca 提出 RASA（Removal of Absolute Spatial Attributes）作為預訓練後處理：以 patch embedding 訓練線性頭預測正規化的 2D patch 座標，將預測頭方向正交化成位置子空間，再從每個 embedding 扣除其在該子空間的投影；重複此步驟至座標預測 loss 飽和，最後可將線性變換合併進 ViT 最後一層。[L21]

**相似處：**兩者都把 patch 特徵分解成位置相關部分與剩餘訊號，並在 feature matching 前作殘差化／去偏。
**差異處：**RASA 學的是跨影像共用、可線性預測座標的 channel 子空間；候選算子則是針對單一序列、每個離散 patch 位置各估一個均值向量。RASA 本身不是先做每位置均值扣除再跨位置 kNN，也非 TSAD。

因此，「首次把位置成分從 ViT dense feature 移除」有**高**新穎性風險；可辯護的差異需限於「序列條件的逐位置均值殘差 + 跨位置異常檢索」及其實證。

### 2.2 INSID3：噪聲影像估位置基底，再做正交投影

INSID3 指出 DINOv3 的跨影像 feature matching 會有絕對位置偏差：語義無關的 patch 仍可能因座標相近而相似。作者將一張隨機噪聲影像送入 frozen encoder，對 patch-feature 矩陣做 SVD，取前 \(s\) 個右奇異向量作位置子空間基底 \(B\)，再以 \(I-BB^\top\) 投影 reference 與 target 特徵，讓 matching 在該子空間的正交補空間完成。[L22]

這是與候選方法**目的與使用時點都高度相鄰**的 training-free 修正，但基底估計來自 noise input、跨影像／全域共用，並非每條序列依每個 grid 位置估樣本均值。論文在 SPair-71k 報告 debiasing 帶來各模型規模約 +0.9 至 +6.6 PCK 的改善；這支持「位置修正能改善視覺 matching」，不代表相同增益可移植到 TSAD。[L22]

### 2.3 DVT 與其他位置 artifact 工作

DVT 將 ViT 輸出近似拆成輸入相關語義、輸入無關的位置 artifact、以及交互殘差；第一階段用同一影像的隨機 crop／resize／flip 跨視角一致性與 neural fields 估乾淨特徵，第二階段再訓練輕量 denoiser。[L23] 它不是單一線性投影或逐位置均值相減，但使「位置 artifact 是 ViT dense feature 問題」及「修正後可改善 dense downstream task」都不再是空白研究問題。

What DINO Saw 以改用／微調相對位置編碼（ALiBi）降低位置偏差，屬模型／位置編碼層級處理，和 frozen features 的後處理不同；可作為廣義位置偏差文獻背景，不是候選算子的精確先例。[L29]

REBASE 從 reference 背景 patch 估低秩**場景背景**子空間，再投影 reference/query 特徵以降低共享上下文造成的錯誤 correspondence。[L28] 它不是座標偏差修正，但說明「估計 nuisance subspace、投影後做 feature matching」本身已是近期可見的通用路徑；不可只以「使用子空間投影」主張新穎性。

## 3. 異常偵測、位置條件建模與 kNN 先例

| 文獻 | 原始方法中的位置處理 | 與候選公式的差別 |
|---|---|---|
| PaDiM [L24] | 對每個影像網格位置，從正常訓練影像估 patch embedding 的均值、協方差；測試時在**同位置**用 Mahalanobis distance 評分。 | 使用位置條件統計，但不先扣除每序列位置均值，也不做跨位置 kNN。 |
| PNI [L25] | 以正常資料建立位置條件的代表特徵 histogram，另以鄰域特徵條件化正常分布，再合併分數。 | 位置是估正常性條件；不是逐位置 residualization 後的 cross-position retrieval。 |
| ViT4TS [L01] | 時序影像 patch 跨視窗、自參照的 cross-patch matching 已有直接 TSAD 先例。 | 參照與 patch matching 已知；位置均值扣除不是其已核實的主算法。 |
| Suzuki et al. / Hara et al. [L26–L27] | embedding centering／localized centering 已用於降低高維或大樣本 kNN hubness。 | 幾何置中 + kNN 的一般思想既有；不是依視覺網格位置估均值，也不是 TSAD 位置偏差方法。 |

因此，「位置資訊對異常判斷重要」不是新主張；「減除位置均值後再檢索」也需面對既有 embedding centering 與位置條件異常模型。較窄的候選貢獻是特定的**統計量、估計集合、跨位置鄰居池與時間序列映射規則**，而非均值扣除本身。

## 4. 新穎性風險判斷

| 候選主張 | 風險 | 判斷 |
|---|---|---|
| 首次發現 ViT patch feature 有位置偏差／artifact | **高** | DVT、RASA、INSID3 等已直接研究；Registers 等另研究其他 ViT feature artifact。 |
| 首次用 feature correction／projection 移除位置相關成分 | **高** | RASA 與 INSID3 分別以座標可預測子空間、noise-image positional subspace 做修正；DVT 用跨視角分解／denoising。 |
| 首次在異常偵測中使用 patch 位置統計 | **高** | PaDiM、PNI 已使用位置條件正常特徵模型；但方法方向相反。 |
| 首次「同一序列逐位置均值扣除後跨位置 kNN」 | **中** | 本輪未找到公式完全相同的已核實論文，但位置去偏、centering、patch kNN 與自參照分別都有近鄰；有限檢索不能證明不存在。 |
| 上述精確算子用於 frozen visual TSAD | **中** | ViT4TS 已使視覺 patch 自參照 TSAD 成為直接先例；可辯護增量只在精確位置條件殘差化與檢索設計，仍需直接 parity／matched ablation。 |
| UCR 上位置修正後的探索性分數改善 | **高（作為新穎性證據）** | benchmark 上的觀察不是算法新穎性；它是待驗證經驗結果，且不能替代不同來源／家族的外部驗證。[P00, L01–L03] |

### UCR 探索性觀察的限制

- UCR 是既有、公開且已廣泛用於 TSAD 的 benchmark；Stage 4 brief 將已讀 UCR 列為**已曝光開發資料**，不可包裝為新的獨立確認集。[P00]
- 若位置均值、\(k\)、尺度或門檻曾因同一批 UCR 分數而調整，該結果屬探索／選模，不能當成預先指定的確認性估計；不得用測試標註選門檻或挑最好變體。
- 同序列所有 windows 估 \(\mu_p\) 是 transductive 設計，應明確報告；query 若也參與自身的 \(\mu_p\)，或鄰居未排除自身及高度重疊 windows，會形成自匹配／近重複參照，需用 leave-one-window-out 與時間排除控制。
- 位置均值可能吸收重複或持續異常，也可能在多數正常樣本被去除後讓相異位置變得錯誤地相似；故應同時報失敗例、資料組／來源分層與逐序列結果。
- UCR 的正向觀察最多可表述為「在指定、已曝光 UCR 探索切分上的初步訊號」。要主張泛化，需要凍結算子與選擇規則後，在來源／資料組獨立的真實資料上確認；不可把同 family 的 sequence-disjoint 結果等同新 family/source confirmation。[P00]

## 5. 較可辯護的定位與後續核驗

**建議定位：**「我們研究一個序列條件的視覺 patch 位置基線殘差化：按網格位置估計特徵中心，移除該條件平均後執行跨位置近鄰檢索，並分析它在 frozen visual TSAD 中何時有／無增量。」不要稱其為首個位置 debiasing、第一個 ViT artifact correction，亦不要用一個 UCR 探索增益代替新穎性論證。

最低限度的公平對照應預先固定：原始 feature kNN；全域（非位置條件）centering；位置條件但只同位置檢索；逐位置扣均值後跨位置 kNN；以及可行時的 RASA／INSID3 式子空間去偏近鄰。所有條件須維持相同 memory、尺度、排除重疊、k 與回投影規則；參照均值只能用規定的正常前綴／合法 reference pool，或清楚標成 transductive self-reference。這是未來實驗建議，**本輪沒有執行**。

## 6. 結論分級

### 【事實】
- RASA 以座標回歸估位置方向並投影移除；INSID3 以噪聲影像的 SVD 估位置子空間並投影；DVT 以跨視角分解與 denoiser 處理位置相關 artifact。[L21–L23]
- PaDiM 與 PNI 將位置納入正常 patch 特徵模型；其分數與「扣除每序列逐位置均值後跨位置 kNN」不同。[L24–L25]
- ViT4TS 已有同序列視覺 patch 跨窗自參照 TSAD；一般 centering／kNN hubness 亦有先例。[L01, L26–L27]
- Stage 4 brief 明定 UCR 屬已曝光開發資料，且確認資料須遵守封存規則。[P00]

### 【推論】
- 位置 artifact 修正的廣義 novelty 已被壓低；精確序列條件位置殘差化仍可能是具體方法變體，但文獻空缺尚未被證明。
- UCR 探索觀察的價值是形成待檢假說，不是獨立複現、因果證據或新穎性證據。

### 【假說】
- 逐位置均值扣除可能降低絕對座標共同成分，使跨位置 kNN 更依賴形態；也可能刪除有用位置條件、污染稀有異常參照，或加劇相異位置間的錯配。
- 其效益可能依週期相位穩定、影像位置對應一致與參照資料量而異；需由凍結後、來源獨立的真實資料測試。

## 7. 新增來源索引

- [L21] Venkataramanan et al., *Franca: Nested Matryoshka Clustering for Scalable Visual Representation Learning*（RASA）。
- [L22] Cuttano et al., *INSID3: Training-Free In-Context Segmentation with DINOv3*。
- [L23] Yang et al., *Denoising Vision Transformers*（DVT）。
- [L24] Defard et al., *PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization*。
- [L25] Bae, Lee & Kim, *PNI: Industrial Anomaly Detection using Position and Neighborhood Information*。
- [L26] Suzuki et al., *Centering Similarity Measures to Reduce Hubs*。
- [L27] Hara et al., *Localized Centering: Reducing Hubness in Large-Sample Data*。
- [L28] Gopal et al., *REBASE: Reference-Background Subspace Elimination for Training-Free In-Context Segmentation*。
- [L29] Pawlowsky et al., *What DINO Saw: ALiBi Positional Encoding Reduces Positional Bias in Vision Transformers*。

完整 bibliographic metadata、primary URLs 與證據狀態見同目錄 `sources.csv`；第一輪 `S4_LIT_REPORT.md` 未修改。
