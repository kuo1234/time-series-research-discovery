# Stage 4 文獻調查 Round 4：近鄰尺度路由、無標籤選模先例與未測候選

## 摘要

- 檢索截止 2026-12-07。本輪核讀公開論文／官方 proceedings 與既有 Stage 4 設計文件；未執行模型、未讀取資料或標註。
- **E21 的完整規則尚未找到直接先例**：未找到同時以同一凍結 patch-token 幾何中的 k3／x30 分數比、比較高分視窗與全體視窗的中位數比例，再逐序列路由兩臂的既有方法。
- 但 E21 的構件並非全部新穎：無標籤內部選模、依資料選 k、未標註測試池互評，以及以比例份額做近鄰聚合均有先例。[L43–L48, L49–L50, L12, L35]
- E21 的 RR 統計量在推論時計算時不讀標籤；然而 τ 是以 DEV-A 的標註結果及 VUS-PR 選出。因此較準確的表述是**測試時 label-free 路由、開發集監督校準**，不是端到端全無監督的選模。[MAIN_LOG §E21 規則凍結]
- 建議優先評估四項未測、可沿用凍結 token／距離的候選：逐 patch 近鄰距離曲線、E21 路由穩定性閘門、互惠鄰居支持度、LOF 式局部密度正規化。均不需新增 ViT encode；本文僅提出假說，未宣稱有效。
- 近年分析工作顯示，無標籤選模已是明確研究方向，但代理指標依任務和候選池而變；不能由「有內部指標」直接推論選模可靠。[L43–L47, L49–L50]

## 1. 範圍、證據界線與既有實驗

本輪以 Stage 4 固定條件為前提：折線圖輸入、凍結 CLIP ViT patch tokens、同序列自參照、排除時間重疊視窗、近鄰分數與既有時間回投影；不提出更換 backbone、額外訓練或讀取確認標註的候選。[P00, L01, MAIN_LOG]

Round 4 聚焦兩個問題：

1. E21 的 label-free score-ratio 路由，在無監督選模／adaptive-k／相似 patch scoring 中有無直接先例？
2. 在不增加 encoder encode 的條件下，尚有哪些不同於 E19 recurrence plot、E20 k／平均分解及 E21 RR 路由的機制可測？

**既有結果只作候選對應，不當成外部確認。**E15／E16 顯示 PCW-k3 與 PCW-x30 的效應隨單事件／多事件型態而變；E20 已拆分近鄰數與聚合方式；E21 規則則在主日誌中凍結為預先指定的分析。Round 3 記載：多事件清單中 PCW-x30 相對 PCW-k3 有利，而 UCR 子集上的較大比例 readout 可能有害；這些都是開發探索。[STAGE4_REPORT §8.6–§8.7；MAIN_LOG E15、E16、E20、E21]

本輪核對的 MAIN_LOG 只載有 E21 規則凍結，沒有 E21 結果。因此以下不判定 E21 路由是否有效，也不把 DEV-A／DEV-B 的觀察寫成確認結論。

## 2. E21 路由及直接先例判定

### 2.1 E21 機制（依凍結規則轉述）

對每個 token 空間及視窗 \(w\)，先計算前 10% patch 分數平均 \(s_w^{stat}\)，再定義：

\[
\mathrm{ratio}_w=s_w^{x30}/s_w^{k3}.
\]

取 \(s_w^{x30}\) 最高的 \(\max(3,\lceil0.01n\rceil)\) 個視窗為 top，並計算：

\[
\mathrm{RR}=
\frac{\mathrm{median}(\mathrm{ratio}_w\mid w\in top)}
{\mathrm{median}(\mathrm{ratio}_w\mid w\in all)}.
\]

主路由 R1 在 PCW 空間中使用 RR：RR\(_{PCW}<\tau\) 時選 PCW-k3，否則選 PCW-x30。τ 由 DEV-A 的 E20 開發清單按組平均 VUS-PR 選出；次要 R2 在 raw 空間採同類規則。[MAIN_LOG §E21 規則凍結]

**術語需限縮：**RR 的輸入與測試時路由計算不使用標註，但 τ 是依 DEV-A 標註指標選取；「label-free」不等於「threshold 未經監督調校」。另，DEV-B 含 4 組曾參與前期選模，不能視為乾淨確認集。[MAIN_LOG §E21；§S4_REVIEW R1]

### 2.2 先例逐層比較

| 機制層級 | 已核實先例 | 和 E21 的差別 |
|---|---|---|
| **完全相同的 RR 路由** | 本輪未找到：沒有核實到以同一 token 幾何的 k3／x30 兩個分數、比較高分窗／全窗的中位數比值，再逐序列路由的論文。 | 可稱「本次檢索未找到完整規則的直接先例」，不可寫成證明不存在或宣稱廣義首創。 |
| **內部／無標籤選模** | Idan 的 Accurately-Diverse ensemble 以多模型輸出排名、極端／非極端觀測與模型間一致／分歧估計候選模型品質；AutoUAD 以內部評估量及半內部 NPD 作超參數代理；Ma et al. 系統評估多種 internal strategies。[L43, L45, L49] | 已有「從未標註輸出選模型」這個大類。它們不是 E21 的兩臂 score ratio，也不能直接支持 RR 的有效性。 |
| **adaptive k / 逐點選尺度** | Deep-kNN selective inference 論文指出一種常見 heuristic：對每個測試點計算多個 k 的分數，再取使該點 anomaly score 最大的 k；作者進一步校正此類資料依賴選擇造成的推論偏差。[L46] | 這是 E21 最接近的 k 選擇概念先例；其路由單位為測試點，規則是逐點最大化分數，非視窗分數比的組級摘要，也未比較 PCW-k3 與 PCW-x30。 |
| **未標註參照池的互評／比例聚合** | MuSc 對每個 patch 比較其他未標註影像，並對低距離區間做 interval average（實驗以最低 30% 為主）；PatchEAD 的 batch-zero-shot 對每張影像 leave-one-out，使用其他 batch 影像作參照及比例式聚合。[L12, L48] | 支持「無標籤參照池＋分位／比例 readout」是已有視覺 AD 思路；不是同一序列 TSAD、不是在 k3/x30 兩個時間 readout 間路由，也未提出 E21 的 RR 統計量。 |
| **重複／群集異常與近鄰數** | kNN／k-distance、局部密度方法與 adaptive-k 研究早已處理近鄰尺度對群集及密度的影響；LOF 以鄰域相對 reachability density 定義局部 outlierness。[L46, L51] | 問題背景成熟，單獨提出「改 k」或「看局部密度」新穎性有限。未找到其被用作 E21 式序列路由的直接證據。 |

### 2.3 判決

**E21 不是「無監督選模」或「adaptive k」領域的首例；本次檢索未找到它的特定 RR 公式與路由策略的直接逐項先例。**可辯護的窄定位是：「以同一凍結 patch token 距離向量中兩種近鄰聚合 readout 的相對尺度差異，估計整條序列的 k3／x30 適用區域，並作 label-free 推論時路由。」文稿應同時披露 τ 是在標註 DEV-A 上選定，故整體選模程序並非完全無監督。

## 3. 近年最接近的 5 篇分析／選模工作

以下以問題和方法相近度排序。作者報告的結果不是 Stage 4 的同條件比較。

| 論文 | 研究問題與作者方法 | 對 E21 的啟示及不可混同處 |
|---|---|---|
| **Idan, 2024，*Towards Unsupervised Validation of Anomaly-Detection Models*** [L43] | 提出 Accurately-Diverse ensemble：在多個候選偵測器間，以突出異常上的模糊排名相關及普通觀測上的精細排序分歧形成代表性 ensemble，兼作模型選擇／評估；作者報告十個公開資料集。 | 直接證明「利用候選模型輸出間的結構」是已發展的無標籤選模路線。它依賴多模型 pool 及 ensemble 假設，不是兩個 readout 的序列內比值；作者聲稱的效果也不代表 RR 有效。 |
| **Fung et al., 2024 版本，*Model Selection of Anomaly Detectors in the Absence of Labeled Validation Data*（SWSA）** [L44] | 以少量 normal 支援影像產生 CutPaste／DiffStyle 合成異常，建立帶 pseudo-label 的 synthetic validation set，再用 AUROC 選 image-based detector 或 CLIP prompt。凍結 pretrained backbone 的 kNN detector 是候選之一。工業 MVTec／VisA 的選模結果不如自然影像資料穩定。 | 是視覺特徵＋kNN 選模最貼近的跨域工作，提醒合成異常和細粒度工業異常的落差。它引入合成資料與偽標籤，不是純內部 RR；本輪按 arXiv v3 記錄，未確認其 peer-reviewed venue。 |
| **Dai & Fan, ICLR 2025，*AutoUAD*** [L45] | 提出 relative-top-median、expected-anomaly-gap 兩個 internal 指標及 semi-internal NPD，接 Bayesian optimization；作者報告 38 個資料集。 | 近年直接的內部指標／超參數選擇先例。它支持「評估分數分布以選設定」的大類，但候選模型和指標定義均與 E21 的 top-window／全窗 ratio 不同。 |
| **Niihori et al., NeurIPS 2025，*Quantifying Statistical Significance of Deep Nearest Neighbor Anomaly Detection via Selective Inference*** [L46] | 將 deep-kNN anomaly detection 轉成統計檢定，經 selective inference 計算有效 p-values，以校正鄰居與特徵選擇的 double-dipping；文中明述逐測試點選擇使 anomaly score 最大的 k 是常見 heuristic。 | 最直接的 adaptive-k 先例，同時提示在同一資料上選 k／閾值有選擇偏差。研究目標是顯著性與 false-positive control，不是 VUS-PR 選模；其 image setup 也非 TSAD 的 PCW 設定。 |
| **Phan et al., ICML 2026，*Automatic Unsupervised Ensemble Outlier Model Selection*（MetaEns）** [L47] | 用有標註 meta-datasets 離線學習候選模型的 ensemble marginal gain；目標資料上再以分數統計、冗餘折扣、family-risk 與 early stopping 做 label-free greedy selection。作者報告 39 個資料集。 | 最新的跨模型選擇對照，顯示「目標資料不看標籤」可與離線監督 meta-learning 並存。它不是 fully unsupervised selector，處理的是異質偵測器的 ensemble 建構，而非同一 encoder 的 k3／x30 路由。 |

**較早但重要的基線警示：**Ma et al. 的 2023 回顧／大規模評估測試 7 種 internal strategies、39 個任務與 297 個候選模型；stand-alone internal 方法多未勝過隨機選擇，利用一致性的 consensus 方法較有競爭力但仍未超過強單一偵測器。Goswami et al. 的 TSAD 選模研究則比較預測誤差、合成異常注入及模型中心性，並以 robust rank aggregation 整合；其作者報告合成異常指標整體較強，但明確依賴注入型態與異常先驗。[L49–L50] 兩者不是近兩年新方法，仍適合作為任何單一 selector 都必須對比的歷史基線。

## 4. 未測技術候選：依預期資訊量／成本排序

以下成本是利用現有 cache 的**工程估計**，不是已量測的執行時間。「0 encode」指不重跑 ViT；仍有額外 kNN／readout 成本。候選需先凍結公式和資料清單，不得回頭用 DEV-B 或確認集調參。

| 排序 | 候選機制與可操作定義 | 對應結果／預期效應（待驗假說） | 成本、encode | 主要風險、先例 |
|---|---|---|---|---|
| **1** | **逐 patch 距離曲線的局部尺度選擇。**對每個 query patch 取得按距離排序的 \(d_1,\dots,d_K\)，在預先限定的 k-grid 上找 log-distance 最大相對跳幅（knee），將 knee 後距離作為局部尺度 readout；與 k3、x30、E21 預先凍結路由配對比較。 | 直接檢驗「序列級 RR 足以選 readout 嗎，還是不同 patch 需要不同鄰域？」預期訊息量最高的分層是多事件／重複型態（E15 PCW-k3 較弱而 x30 較強）對 UCR 單事件（較大比例 readout 不利）。對各類型的效應方向仍不確定。 | **低–中**：重用排序距離或補取 kNN 順序；只重算 readout。0 新 encode。 | 局部正常多模態也會產生 knee；資料依賴選 k 有 winner’s curse。逐點最大化分數已有 adaptive-k 先例，因此 novelty 在預先定義的 knee rule／凍結 patch TSAD 檢驗，不在「adaptive k」本身。[L46] |
| **2** | **E21 RR 的參照集穩定性閘門。**按時間分塊且尊重重疊排除，對 reference windows 做固定數量（例如 5 組）block subsample，重算 RR；若 RR 對 τ 的路由方向在各子集不穩定，採用事前指定的固定 fallback（建議 PCW-x30），否則照原 R1。 | 可判別 RR 是穩定的序列特徵，還是少數視窗／參照組成造成。預期先改善 E21 的選擇穩健性，而非保證平均分數上升；重複／多事件序列及短序列應是資訊量最高的分層。 | **中**：最多約 5 次距離池／readout 聚合，若 cache 可重用則主要是抽樣與重聚合。0 新 encode。 | 重抽樣可能打散真正的週期／事件分布；fallback 規則不可看 DEV-B 結果才定。屬候選路由的穩定性診斷，鄰近 consensus-based selection 文獻 [L43, L47, L49]，不是已驗證提升。 |
| **3** | **互惠鄰居支持度（reverse k-occurrence）。**在時間去重的 reference pool 上，除 query-to-reference 距離外，計算 query token 被多少個互不重疊 reference windows 的 top-k 鄰域反向選中；測試固定單調校正的 anomaly score，並與原 kNN score 配對報告。 | 測試「正常 patch 是否有多個獨立視窗互相支持」能否補充單一最小距離，特別是正常形態多樣、距離本身偏高的分層。對重複異常則是反向風險：異常副本互相支持後可能被壓低，故應與 E21 的多事件 readout 作明確交互作用檢驗。 | **低–中**：可由已有近鄰索引計數反向命中；若要完整 patch-level mutual graph，增加記憶體／近鄰查詢。0 新 encode。 | 近鄰樞紐（hubness）、時間相依與重複異常會污染支持數；需以互不重疊窗作獨立支持單位。MuSc／PatchEAD 有未標註影像互評先例，但非時序直接證據。[L12, L48] |
| **4** | **LOF 式局部密度比。**以 reference features 的 k-distance／local reachability density 正規化 query 的跨窗距離，輸出 query 與其鄰居局部密度的比值；與原始距離在相同 k、相同 tokens 上比較。 | 預期可修正正常 patch 密度差異大的資料，使「相對於附近正常參照稀疏」而非單純絕對距離主導異常分數；可檢查非 UCR 多型態或視覺幾何不均衡分層。沒有足夠依據預測整體正增益。 | **中–高**：需參照點的 kNN graph／density 計算；query 距離仍可重用。0 新 encode。 | 高維特徵中的密度估計不穩；reference 含異常時，異常小群可能彼此成為高密度鄰居而被 masking。LOF 是直接密度方法先例，因此只可主張在凍結 patch 自參照及評估契約中的轉移檢驗。[L51] |

### 建議實驗次序與否證條件

1. 先以現有 token／距離 cache 比較候選 1 和固定 k3、m3、o30、x30、xall（E20 已有者不重算）；主要報組級官方 VUS-PR、AUC-PR，依 UCR 單事件、多事件、非 UCR 分層，同列逐序列 paired contrasts。
2. 再對 E21 做 block-subset 穩定性分析；將「路由同意率」與固定 PCW-x30 的差異拆開，不能把一個更穩定的路由直接稱為更準。
3. 只有前兩者呈現可解釋的異質性時，才進一步實作 reciprocal support 或 LOF；報記憶體／近鄰成本及不同支持視窗數的敏感度。
4. 對所有以標註選擇的參數，重新標記為開發集監督；不得以已看過的 DEV-B 或確認集重設 k-grid、τ、fallback、密度校正或候選排名。

## 5. 新增來源索引

- [L43] Idan, *Towards Unsupervised Validation of Anomaly-Detection Models*。
- [L44] Fung et al., *Model Selection of Anomaly Detectors in the Absence of Labeled Validation Data*（SWSA；arXiv v3）。
- [L45] Dai & Fan, *AutoUAD: Hyper-parameter Optimization for Unsupervised Anomaly Detection*。
- [L46] Niihori et al., *Quantifying Statistical Significance of Deep Nearest Neighbor Anomaly Detection via Selective Inference*。
- [L47] Phan et al., *Automatic Unsupervised Ensemble Outlier Model Selection*（MetaEns）。
- [L48] Huang et al., *PatchEAD: Unifying Industrial Visual Prompting Frameworks for Patch-Exclusive Anomaly Detection*。
- [L49] Ma et al., *The Need for Unsupervised Outlier Model Selection: A Review and Evaluation of Internal Evaluation Strategies*。
- [L50] Goswami et al., *Unsupervised Model Selection for Time-series Anomaly Detection*。
- [L51] Breunig et al., *LOF: Identifying Density-Based Local Outliers*。

完整 bibliographic metadata、URL、程式碼狀態與證據註記見同目錄 `sources.csv` 的 L43–L51。本輪只新增本報告及來源索引，不修改 Round 1–3、主日誌、基準程式或 Stage 4 結果。
